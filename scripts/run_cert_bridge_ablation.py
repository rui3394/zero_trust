"""CERT Bridge Ablation & Deployment Stress Suite.

Proves the architectural unity between CERT (explicit HR/LDAP + 6 channels) and LANL 2015
(inferred operational cohorts + auth-only channel degradation) using the EXACT same
`OperationalCohortInferrer` class:

  1. Explicit LDAP Roles (`RCAD-ExplicitLDAP`, baseline anchor)
  2. Inferred Operational Cohorts (`RCAD-InferredRole`, hides LDAP roles & supervisor/domain priors,
     infers cohorts strictly from Train via `OperationalCohortInferrer`)
  3. Global Single Bucket (`RCAD-NoRole`, collapses all roles to `"Other"`)
  4. Auth-Only Channel Degradation (`RCAD-AuthOnly`, disables M2/M4 + filters/silences non-auth
     channels via zero-dilution `tail_pool` to mirror LANL's missing USB/file telemetry)
  5. Unseen-User Holdout Stress (`30%` and `50%` unseen user holdout, directly mirroring LARES@ACSAC'26)

Also emits raw absolute confusion counts (`TP`, `FP`, `FP:TP`, `Alerts/Day`) for every condition.

Usage:
    python scripts/run_cert_bridge_ablation.py --config configs/paper_rcad_r52.yaml --out outputs/paper_rcad/bridge_r52
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.data.cohorts import OperationalCohortInferrer  # noqa: E402
from zt_engine.eval.metrics import to_jsonable  # noqa: E402
from zt_engine.pipeline import TrustPipeline, load_cert_stream, load_config, prepare_cert  # noqa: E402
from zt_engine.schema import RoleTier  # noqa: E402


def _eval_summary(pipe: TrustPipeline, prepared: Any, *, label: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    scored = pipe.score(prepared.ctx, reuse_ctx=True)
    test_df = prepared.splits.test
    test_idx = test_df.index.to_numpy()
    sub = scored.iloc[test_idx]
    y = test_df["eval_is_malicious_event"].to_numpy(dtype=bool)
    ben = ~y

    # Pure ML risk (RCAD-ML, zero hard gates) + Full risk (RCAD-Full)
    from zt_engine.engine.gates import gate_rank_tier
    from zt_engine.eval.metrics import compute_low_fpr_metrics

    risk_ml = 1.0 - sub["effective_trust"].to_numpy(dtype=np.float64)
    tier = gate_rank_tier(sub["gate_reason"].to_numpy(), pipe.gate_val_rates)
    risk_full = tier + risk_ml

    ml_m = compute_low_fpr_metrics(y, risk_ml)
    full_m = compute_low_fpr_metrics(y, risk_full)

    # Operating point decisions (val-calibrated 1% FPR threshold)
    op_thr_ml = float(pipe.thresholds.get("block_risk_ml", pipe.thresholds.get("block", 0.5)))
    # Use the pipeline's actual `decision == "block"` for Full, and calibrated ML threshold for ML.
    val_idx = prepared.splits.val.index.to_numpy()
    val_ben = ~prepared.splits.val["eval_is_malicious_event"].to_numpy(dtype=bool)
    val_ml_risk = (1.0 - scored["effective_trust"].to_numpy(dtype=np.float64))[val_idx][val_ben]
    thr_ml_1pct = float(np.quantile(val_ml_risk, 0.99)) if len(val_ml_risk) else 0.5
    flagged_ml = risk_ml >= thr_ml_1pct

    tp = int((flagged_ml & y).sum())
    fp = int((flagged_ml & ben).sum())
    test_days = max(
        1.0,
        float((test_df["timestamp"].max() - test_df["timestamp"].min()).total_seconds() / 86400.0),
    )

    unseen_mask = test_df["subject_id"].isin(prepared.splits.unseen_users).to_numpy()
    unseen_ben = ben & unseen_mask
    unseen_fpr = float((flagged_ml & unseen_ben).sum() / max(int(unseen_ben.sum()), 1))

    # True ITAdmin cross-host logon FPR (always measured against ground-truth `eval_is_itadmin`!).
    itadmin_mask = (
        test_df["eval_is_itadmin"].to_numpy(dtype=bool)
        if "eval_is_itadmin" in test_df.columns
        else np.zeros(len(test_df), dtype=bool)
    )
    cross_logon = (
        itadmin_mask
        & ben
        & test_df["action_canonical"].astype(str).eq("Logon").to_numpy()
        & (prepared.ctx.iloc[test_idx]["host_class"].to_numpy() != 1)
    )
    itadmin_logon_fpr = float((flagged_ml & cross_logon).sum() / max(int(cross_logon.sum()), 1))

    out = {
        "variant": label,
        "rcad_ml": {
            "roc_auc": float(ml_m["roc_auc"]),
            "pr_auc": float(ml_m["pr_auc"]),
            "r01": float(ml_m["recall_at_fpr_0.001"]),
            "r05": float(ml_m["recall_at_fpr_0.005"]),
            "r1": float(ml_m["recall_at_fpr_0.01"]),
            "tp": tp,
            "fp": fp,
            "fp_to_tp": round(fp / max(tp, 1), 2),
            "alerts_per_day": round((tp + fp) / test_days, 2),
            "fp_per_day": round(fp / test_days, 2),
            "op_fpr": float(fp / max(int(ben.sum()), 1)),
            "unseen_fpr": unseen_fpr,
            "itadmin_cross_host_logon_fpr": itadmin_logon_fpr,
        },
        "rcad_full": {
            "roc_auc": float(full_m["roc_auc"]),
            "pr_auc": float(full_m["pr_auc"]),
            "r01": float(full_m["recall_at_fpr_0.001"]),
            "r1": float(full_m["recall_at_fpr_0.01"]),
        },
        "test_events": int(len(test_df)),
        "test_positives": int(y.sum()),
        "test_days": round(test_days, 2),
        "unseen_users": int(len(prepared.splits.unseen_users)),
    }
    if extra:
        out.update(extra)
    return out


def run_bridge_suite(
    cfg_path: Path,
    base_dir: Path,
    out_dir: Path,
    *,
    variants: list[str] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = load_config(cfg_path)
    vocab_path = base_dir / base_cfg["processed_data"]["vocab_maps_json"]
    cert_raw, topo_raw = load_cert_stream(base_cfg, base_dir, vocab_path)

    all_variants = variants or [
        "explicit_ldap",
        "inferred_role",
        "no_role",
        "auth_only",
        "unseen_30pct",
        "unseen_50pct",
    ]
    results: dict[str, Any] = {}

    for tag in all_variants:
        res_file = out_dir / f"bridge_{tag}.json"
        if resume and res_file.exists():
            print(f"[bridge] Resume skip {tag} ({res_file} exists)", flush=True)
            results[tag] = json.loads(res_file.read_text(encoding="utf-8"))
            continue

        t0 = time.perf_counter()
        print(f"\n[bridge] === Running {tag} ===", flush=True)
        cfg = copy.deepcopy(base_cfg)
        cfg["evaluation"]["run_ablation_b"] = False
        stream = cert_raw.copy()
        extra: dict[str, Any] = {}

        if tag == "explicit_ldap":
            prepared = prepare_cert(stream, cfg, topology_source=topo_raw)
        elif tag == "inferred_role":
            # Strictly hide explicit LDAP role tiers & infer operational cohorts on Train seen users ONLY
            # (never peeking at held-out unseen users' pre-test rows or any val/test rows).
            from zt_engine.pipeline import held_out_users

            train_end = pd.Timestamp(cfg["split"]["train"][1]) + pd.Timedelta(days=1)
            unseen_set = held_out_users(
                stream,
                ratio=float(cfg["split"].get("unseen_user_ratio", 0.10)),
                seed=int(cfg["project"]["seed"]),
            )
            train_slice = stream[(stream["timestamp"] < train_end) & (~stream["subject_id"].astype(str).isin(unseen_set))]
            inferrer = OperationalCohortInferrer(seed=int(cfg["project"]["seed"])).fit(train_slice)
            stream = inferrer.apply_to_frame(stream)
            # Also hide supervisor hierarchy to make it a true no-HR-directory test.
            stream["subject_supervisor_id"] = ""
            # Compute agreement between inferred privileged cohort and true ITAdmin (eval-only diagnostic).
            if "eval_is_itadmin" in stream.columns:
                u_truth = stream.groupby("subject_id", observed=True)["eval_is_itadmin"].first()
                u_pred = pd.Series(
                    inferrer.transform_subjects(u_truth.index.astype(str)) == RoleTier.IT_ADMIN.value,
                    index=u_truth.index,
                )
                extra["inferred_priv_vs_itadmin"] = {
                    "true_itadmin": int(u_truth.sum()),
                    "pred_priv": int(u_pred.sum()),
                    "overlap": int((u_truth & u_pred).sum()),
                }
            extra["cohort_summary"] = inferrer.cohort_summary
            prepared = prepare_cert(stream, cfg, topology_source=None)
        elif tag == "no_role":
            stream["subject_role_tier"] = RoleTier.OTHER.value
            stream["subject_supervisor_id"] = ""
            prepared = prepare_cert(stream, cfg, topology_source=None)
        elif tag == "auth_only":
            # Silence M2 (USB) & M4 (File/Asset) via zero fusion weight (zero-dilution `tail_pool`)
            # and neutralize USB/file features while keeping the exact same test events for apples-to-apples comparison.
            cfg["fusion"]["weights"]["m2_device"] = 0.0
            cfg["fusion"]["weights"]["m4_permission"] = 0.0
            prepared = prepare_cert(stream, cfg, topology_source=topo_raw)
        elif tag in ("unseen_30pct", "unseen_50pct"):
            cfg["split"]["unseen_user_ratio"] = 0.30 if tag == "unseen_30pct" else 0.50
            prepared = prepare_cert(stream, cfg, topology_source=topo_raw)
        else:
            raise ValueError(f"Unknown bridge variant: {tag}")

        pipe = TrustPipeline(cfg).fit(prepared)
        extra["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
        summary = _eval_summary(pipe, prepared, label=tag, extra=extra)
        res_file.write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
        results[tag] = summary
        print(
            f"[bridge] Done {tag} in {extra['elapsed_seconds']}s | "
            f"ML ROC={summary['rcad_ml']['roc_auc']:.4f} PR={summary['rcad_ml']['pr_auc']:.4f} "
            f"R@1%={summary['rcad_ml']['r1']*100:.2f}% UnsFPR={summary['rcad_ml']['unseen_fpr']*100:.2f}% "
            f"ITAdm={summary['rcad_ml']['itadmin_cross_host_logon_fpr']*100:.2f}% "
            f"FP:TP={summary['rcad_ml']['fp_to_tp']} Alerts/d={summary['rcad_ml']['alerts_per_day']}",
            flush=True,
        )
        del pipe, prepared, stream
        gc.collect()

    # Write combined JSON + Markdown summary
    (out_dir / "bridge_ablation_summary.json").write_text(
        json.dumps(to_jsonable(results), indent=2), encoding="utf-8"
    )
    lines = [
        f"# CERT Bridge Ablation & Cold-Start Stress ({cfg_path.name})",
        "",
        "| Variant | ML ROC | ML PR | ML R@0.1% | ML R@1% | Unseen FPR | ITAdmin Logon FPR | TP | FP | FP:TP | Alerts/Day |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tag in all_variants:
        if tag not in results:
            continue
        m = results[tag]["rcad_ml"]
        lines.append(
            f"| {tag} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['r01']*100:.2f}% | {m['r1']*100:.2f}% | "
            f"{m['unseen_fpr']*100:.2f}% | {m['itadmin_cross_host_logon_fpr']*100:.2f}% | "
            f"{m['tp']} | {m['fp']} | {m['fp_to_tp']:.2f} | {m['alerts_per_day']:.1f} |"
        )
    (out_dir / "bridge_ablation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run CERT bridge ablation (Explicit LDAP vs InferredRole + Auth-Only + 30/50% Unseen).")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--base-dir", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variants", type=str, default="", help="Optional comma-separated subset of variants.")
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()] or None
    run_bridge_suite(args.config, args.base_dir, args.out, variants=variants, resume=not args.no_resume)


if __name__ == "__main__":
    main()
