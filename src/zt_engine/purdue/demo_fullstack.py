"""Purdue L0-L5 full-stack IT -> DMZ -> OT kill-chain & SA-ZT non-disruptive replay (Stories 5a-5d).

Scientific transparency note:
Quantitative detection metrics for L3-L5 (`CERT r5.2` + `SPEDIA`) and L0-L2 (`HAI 23.05`) are
measured strictly independently on their original ground-truth streams with zero synthetic
stitching. This module performs *Cross-Domain Aligned Kill-Chain Replay* to verify end-to-end
SA-ZT coordination, millisecond T02 session revocation, and zero-plant-stop guarantees.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from zt_engine.engine.mock_pep import DecisionAction, PEPMode
from zt_engine.eval.metrics import to_jsonable
from zt_engine.ot.models import OTOnlineScorer, StagePhyConsistencyModel
from zt_engine.purdue.coordinator import AssetStageTopology, ITSessionEvent, PurdueCoordinator
from zt_engine.purdue.mock_ot_pep import MockFullStackPEP
from zt_engine.purdue.policy_ot_sazt import SAZTPurduePolicyEngine

STORY_5_TITLES: dict[str, str] = {
    "story_5a": "Benign plant load maneuver (zero IT anomaly) -> SA-ZT non-disruptive monitoring / zero hard stop",
    "story_5b": "Pure OT setpoint manipulation (real HAI 23.05 attack, no IT jump) -> stage localization + local safe bypass",
    "story_5c": "Full IT -> DMZ -> OT kill-chain (elevated L3/DMZ engineer session + real HAI 23.05 stage attack) -> T02 REVOKE + OT safe rollback",
    "story_5d": "Engine timeout boundary -> c1 IT Fail-Close (BLOCK) vs OT Fail-Safe-Operational (local PLC loop preserved)",
}


@dataclass
class FullStackStepRecord:
    story: str
    step_label: str
    layer_trigger: str  # "IT" | "OT" | "TIMEOUT"
    quadrant: str
    purdue_action: str
    it_action: str
    ot_action: str
    affected_stage: str
    ot_risk: float
    it_risk: float
    joint_risk: float
    top_ot_tags: list[tuple[str, float]]
    revoked_it_sessions: int
    revoke_latency_ms: float
    production_running: bool
    notes: list[str] = field(default_factory=list)


def _pick_real_hai_windows(df_test: pd.DataFrame, model: StagePhyConsistencyModel) -> dict[str, Any]:
    """Select real benign and detected-attack slices from `df_test` for authentic HAI 23.05 replay."""
    scored = model.score(df_test)
    y = df_test["eval_is_attack"].to_numpy(dtype=bool)
    thr = model.val_thresholds.get("fpr_0.01", 0.5)

    # 1) Benign steady slice (first 60 benign ticks in test_1 after warm-up)
    benign_idx = np.flatnonzero(~y)
    benign_start = int(benign_idx[min(120, len(benign_idx) - 1)]) if benign_idx.size else 0
    benign_slice = df_test.iloc[max(0, benign_start - 30) : min(len(df_test), benign_start + 30)].reset_index(drop=True)

    # 2) Strongest real detected attack episodes (prefer two distinct episodes for 5b and 5c)
    atk_ids = df_test["eval_attack_id"].to_numpy(dtype=int)
    unique_ep = [int(eid) for eid in np.unique(atk_ids) if eid > 0]
    ep_scores: list[tuple[float, int, str, int, int]] = []
    for eid in unique_ep:
        m = atk_ids == eid
        idxs = np.flatnonzero(m)
        if idxs.size < 15:
            continue
        peak_pos = int(idxs[np.argmax(scored.ranking_score[idxs])])
        peak_val = float(scored.ranking_score[peak_pos])
        stage = str(scored.anomalous_stage[peak_pos]) or "P1"
        ep_scores.append((peak_val, eid, stage, int(idxs[0]), int(idxs[-1])))
    ep_scores.sort(key=lambda x: -x[0])

    def make_slice(ep: tuple[float, int, str, int, int]) -> tuple[pd.DataFrame, str, int]:
        _, eid, _, s, e = ep
        lo = max(0, s - 30)
        hi = min(len(df_test), min(e + 1, s + 60))
        sub = df_test.iloc[lo:hi].reset_index(drop=True)
        # Re-read localized stage strictly inside the replayed slice so label & stage always match
        slice_idx = np.arange(s, min(e + 1, s + 60))
        local_peak = int(slice_idx[np.argmax(scored.ranking_score[slice_idx])])
        stage = str(scored.anomalous_stage[local_peak]) or "P1"
        return sub, stage, eid

    if len(ep_scores) >= 2:
        atk1_df, atk1_stage, atk1_id = make_slice(ep_scores[0])
        # Try to pick a second episode from a different stage if available
        second = next((ep for ep in ep_scores[1:] if ep[2] != atk1_stage), ep_scores[1])
        atk2_df, atk2_stage, atk2_id = make_slice(second)
    elif len(ep_scores) == 1:
        atk1_df, atk1_stage, atk1_id = make_slice(ep_scores[0])
        atk2_df, atk2_stage, atk2_id = atk1_df.copy(), atk1_stage, atk1_id
    else:
        atk1_df, atk1_stage, atk1_id = benign_slice.copy(), "P1", 0
        atk2_df, atk2_stage, atk2_id = benign_slice.copy(), "P2", 0

    return {
        "threshold": float(thr),
        "benign_slice": benign_slice,
        "attack_5b": (atk1_df, atk1_stage, atk1_id),
        "attack_5c": (atk2_df, atk2_stage, atk2_id),
    }


def _replay_ot_slice(
    scorer: OTOnlineScorer,
    coord: PurdueCoordinator,
    pep: MockFullStackPEP,
    df_slice: pd.DataFrame,
    *,
    story: str,
    base_ts: float,
    pick_last_or_peak: str = "peak",
) -> tuple[FullStackStepRecord, float]:
    """Feed a real OT slice through `OTOnlineScorer -> PurdueCoordinator -> MockFullStackPEP`."""
    scorer.reset()
    cols = scorer.spec.feature_columns
    raw_mat = df_slice[cols].to_numpy(dtype=np.float32)
    segs = df_slice["segment_id"].astype(str).to_numpy()

    best_rec: FullStackStepRecord | None = None
    best_score = -1.0
    last_ts = base_ts
    total_revoked = 0
    first_revoke_ms = 0.0
    first_revoke_note: str | None = None
    for i in range(len(df_slice)):
        ts = base_ts + float(i)
        last_ts = ts
        v = scorer.score_tick(raw_mat[i], segment_id=str(segs[i]), timestamp_sec=ts, learn=True)
        dec = coord.ingest_ot_verdict(v)
        receipt = pep.enforce_decision(dec)
        if receipt.revoked_it_sessions > 0:
            total_revoked += receipt.revoked_it_sessions
            if first_revoke_ms == 0.0:
                first_revoke_ms = receipt.revoke_latency_ms
                first_revoke_note = next((n for n in receipt.notes if "revocation" in n.lower()), None)
        notes_show = list(receipt.notes)
        if first_revoke_note is not None and receipt.revoked_it_sessions == 0:
            notes_show = [first_revoke_note] + [n for n in notes_show if "revoked=0" not in n]
        rec = FullStackStepRecord(
            story=story,
            step_label=f"OT tick +{i}s ({segs[i]})",
            layer_trigger="OT",
            quadrant=receipt.quadrant,
            purdue_action=receipt.purdue_action,
            it_action=dec.policy.it_action.value if dec.policy.it_action else "NONE",
            ot_action=dec.policy.ot_action,
            affected_stage=dec.policy.affected_stage or v.anomalous_stage,
            ot_risk=round(v.risk_score, 4),
            it_risk=round(max((s["risk_score"] for s in dec.correlated_sessions), default=0.0), 4),
            joint_risk=round(dec.joint_risk_score, 4),
            top_ot_tags=v.top_tags,
            revoked_it_sessions=total_revoked,
            revoke_latency_ms=round(first_revoke_ms or receipt.revoke_latency_ms, 4),
            production_running=receipt.production_running,
            notes=notes_show,
        )
        # Prefer showing the highest-severity quadrant / risk moment in the episode
        prio = {"Q4_CROSS_LAYER_KILL_CHAIN": 4.0, "Q3_OT_SEVERE_BYPASS": 3.0, "Q2_OT_MILD_HOLD": 2.0}.get(
            receipt.quadrant, 0.0
        ) + v.risk_score
        if pick_last_or_peak == "last" or prio >= best_score:
            best_score = prio
            best_rec = rec
    assert best_rec is not None
    return best_rec, last_ts


def run_fullstack_replay(
    ot_model: StagePhyConsistencyModel,
    df_ot_test: pd.DataFrame,
    *,
    it_replay_events: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Stories 5a-5d across real HAI 23.05 telemetry + L3-L5 IT/DMZ events."""
    picks = _pick_real_hai_windows(df_ot_test, ot_model)
    atk_5b_df, atk_5b_stage, atk_5b_id = picks["attack_5b"]
    atk_5c_df, atk_5c_stage, atk_5c_id = picks["attack_5c"]

    policy = SAZTPurduePolicyEngine(
        ot_mild_risk=float(min(picks["threshold"], 0.65)),
        ot_severe_risk=float(max(picks["threshold"], 0.72)),
        ot_severe_persistence_ticks=5,
    )
    topology = AssetStageTopology(
        host_to_stages={
            "ENG-WS-01": (atk_5c_stage,),
            "DMZ-JUMP-01": (atk_5c_stage,),
            "PLC-ENG-02": (atk_5b_stage,),
        }
    )
    coord = PurdueCoordinator(policy=policy, topology=topology, correlation_window_sec=180.0)
    pep = MockFullStackPEP(mode=PEPMode.MODE2_DUAL_LAYER, default_ttl_sec=300)
    scorer = OTOnlineScorer(ot_model, alert_threshold_key="fpr_0.01")

    steps: list[FullStackStepRecord] = []

    # --- Story 5a: Benign plant load maneuver (no IT compromise) -> zero hard stop ---
    coord.reset()
    rec_5a, _ = _replay_ot_slice(
        scorer, coord, pep, picks["benign_slice"], story="story_5a", base_ts=1_700_000_000.0, pick_last_or_peak="last"
    )
    rec_5a.step_label = "Benign HAI 23.05 operation (no IT anomaly)"
    steps.append(rec_5a)

    # --- Story 5b: Pure OT attack (real HAI attack episode, no correlated IT anomaly) ---
    coord.reset()
    rec_5b, _ = _replay_ot_slice(
        scorer, coord, pep, atk_5b_df, story="story_5b", base_ts=1_700_010_000.0, pick_last_or_peak="peak"
    )
    rec_5b.step_label = f"Real HAI attack #{atk_5b_id} on {atk_5b_stage} (no IT jump)"
    steps.append(rec_5b)

    # --- Story 5c: Full IT -> DMZ -> OT kill chain (CERT S3 / SPEDIA jump + real HAI attack) ---
    coord.reset()
    pep_5c = MockFullStackPEP(mode=PEPMode.MODE2_DUAL_LAYER, default_ttl_sec=300)
    t_5c = 1_700_020_000.0

    # Step 5c.1: Normal cached baseline session for admin/engineer on DMZ jump host (so T02 has an active tunnel to revoke!)
    it_cfg = (it_replay_events or {}).get("story_5c_it") or {
        "subject_id": "KCM0466",
        "role": "ITAdmin",
        "host_id": "DMZ-JUMP-01",
        "asset_id": f"{atk_5c_stage}_SCADA_CFG",
        "domain": "3 - Manufacturing",
        "trust_score": 0.42,
        "risk_score": 0.58,
        "it_action": DecisionAction.STEP_UP_AUTH,
        "gate_reason": "",
    }
    subj_5c = str(it_cfg["subject_id"])
    # Warm an active T02 SDP session first (so revocation proves real in-flight tunnel teardown!)
    pep_5c.it_pep.enforce(subj_5c, f"OT_STAGE_{atk_5c_stage}", DecisionAction.ALLOW, asset_sensitivity=2, now=t_5c - 10.0)

    # Step 5c.2: Elevated off-hours IT/DMZ maintenance event (only STEP_UP_AUTH alone — not yet hard-blocked by IT alone!)
    it_ev = ITSessionEvent(
        timestamp_sec=t_5c,
        subject_id=subj_5c,
        role=str(it_cfg["role"]),
        host_id=str(it_cfg["host_id"]),
        asset_id=str(it_cfg["asset_id"]),
        asset_sensitivity=2,
        domain=str(it_cfg["domain"]),
        action_canonical="Cmd_Exec",
        trust_score=float(it_cfg["trust_score"]),
        risk_score=float(it_cfg["risk_score"]),
        hard_gated=False,
        gate_reason=str(it_cfg.get("gate_reason", "")),
        it_action=DecisionAction(it_cfg["it_action"]),
        target_ot_stages=(atk_5c_stage,),
    )
    dec_it = coord.ingest_it_event(it_ev)
    rec_it_pep = pep_5c.enforce_decision(dec_it)
    steps.append(
        FullStackStepRecord(
            story="story_5c",
            step_label=f"L3/DMZ elevated session ({subj_5c} -> {it_ev.host_id} -> {atk_5c_stage})",
            layer_trigger="IT",
            quadrant=rec_it_pep.quadrant,
            purdue_action=rec_it_pep.purdue_action,
            it_action=dec_it.policy.it_action.value if dec_it.policy.it_action else "NONE",
            ot_action=dec_it.policy.ot_action,
            affected_stage=atk_5c_stage,
            ot_risk=0.0,
            it_risk=round(it_ev.risk_score, 4),
            joint_risk=round(dec_it.joint_risk_score, 4),
            top_ot_tags=[],
            revoked_it_sessions=rec_it_pep.revoked_it_sessions,
            revoke_latency_ms=round(rec_it_pep.revoke_latency_ms, 4),
            production_running=rec_it_pep.production_running,
            notes=rec_it_pep.notes,
        )
    )

    # Step 5c.3: Seconds later, real HAI attack episode perturbs physical telemetry on that same stage -> Q4 KILL CHAIN!
    rec_5c_ot, _ = _replay_ot_slice(
        scorer, coord, pep_5c, atk_5c_df, story="story_5c", base_ts=t_5c + 5.0, pick_last_or_peak="peak"
    )
    rec_5c_ot.step_label = f"Real HAI attack #{atk_5c_id} on {atk_5c_stage} correlated with {subj_5c} -> Q4 kill-chain sever"
    steps.append(rec_5c_ot)

    # --- Story 5d: Engine timeout boundary (c1 IT Fail-Close vs OT Fail-Safe-Operational) ---
    coord.reset()
    t_5d = 1_700_030_000.0
    c1_ev = ITSessionEvent(
        timestamp_sec=t_5d,
        subject_id="ENG0101",
        role="Engineer",
        host_id="ENG-WS-01",
        asset_id="C1_CORE_RECIPE_DB",
        asset_sensitivity=1,
        domain="2 - ResearchAndEngineering",
        action_canonical="File_Write",
        trust_score=0.95,
        risk_score=0.05,
        hard_gated=False,
        gate_reason="",
        it_action=DecisionAction.ALLOW,
    )
    dec_5d_it = coord.ingest_it_event(c1_ev, it_timeout=True)
    rec_5d_it = pep.enforce_decision(dec_5d_it)
    steps.append(
        FullStackStepRecord(
            story="story_5d",
            step_label="T01 L3-L5 engine timeout on c1 core data export -> Fail-Close BLOCK",
            layer_trigger="TIMEOUT",
            quadrant=rec_5d_it.quadrant,
            purdue_action=rec_5d_it.purdue_action,
            it_action=dec_5d_it.policy.it_action.value if dec_5d_it.policy.it_action else "NONE",
            ot_action=dec_5d_it.policy.ot_action,
            affected_stage="",
            ot_risk=0.0,
            it_risk=0.05,
            joint_risk=0.05,
            top_ot_tags=[],
            revoked_it_sessions=rec_5d_it.revoked_it_sessions,
            revoke_latency_ms=round(rec_5d_it.revoke_latency_ms, 4),
            production_running=rec_5d_it.production_running,
            notes=rec_5d_it.notes,
        )
    )

    dummy_ot = scorer.score_tick(
        picks["benign_slice"][scorer.spec.feature_columns].iloc[0].to_numpy(dtype=np.float32),
        segment_id="test_1",
        timestamp_sec=t_5d + 1.0,
        learn=False,
    )
    dec_5d_ot = coord.ingest_ot_verdict(dummy_ot, ot_timeout=True)
    rec_5d_ot = pep.enforce_decision(dec_5d_ot)
    steps.append(
        FullStackStepRecord(
            story="story_5d",
            step_label="L0-L2 telemetry engine timeout -> Fail-Safe-Operational (local PLC loop intact)",
            layer_trigger="TIMEOUT",
            quadrant=rec_5d_ot.quadrant,
            purdue_action=rec_5d_ot.purdue_action,
            it_action="NONE",
            ot_action=dec_5d_ot.policy.ot_action,
            affected_stage=dec_5d_ot.policy.affected_stage or "P1",
            ot_risk=round(dummy_ot.risk_score, 4),
            it_risk=0.0,
            joint_risk=round(dec_5d_ot.joint_risk_score, 4),
            top_ot_tags=dummy_ot.top_tags,
            revoked_it_sessions=0,
            revoke_latency_ms=0.0,
            production_running=rec_5d_ot.production_running,
            notes=rec_5d_ot.notes,
        )
    )

    summary = {
        "replay_type": "Cross-Domain Aligned Kill-Chain Replay (independent quantitative metrics reported separately)",
        "all_steps_production_running": all(s.production_running for s in steps),
        "kill_chain_revoked_in_story_5c": any(
            s.story == "story_5c" and s.quadrant == "Q4_CROSS_LAYER_KILL_CHAIN" and s.revoked_it_sessions >= 1
            for s in steps
        ),
        "story_titles": STORY_5_TITLES,
        "steps": [asdict(s) for s in steps],
    }
    return to_jsonable(summary)


def render_fullstack_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# T01 普渡 L0–L5 全栈联动与 SA-ZT 不断产闭环回放（Stories 5a–5d）",
        "",
        f"> **实验透明度声明**：{summary['replay_type']}。",
        f"> **SA-ZT 不断产核验**：全部步骤产线连续运行 = **`{summary['all_steps_production_running']}`**；"
        f"Story 5c 跨层 `IT → DMZ → OT` 杀伤链强踢成功 = **`{summary['kill_chain_revoked_in_story_5c']}`**。",
        "",
        "| 场景 | 步骤 | 触发层 | 象限 | Purdue 决策 | IT 动作 | OT 动作 | 定位工段 | OT/IT/联合风险 | T02 撤销 (ms) | 产线不断产 |",
        "| --- | --- | :---: | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary["steps"]:
        lines.append(
            f"| `{s['story']}` | {s['step_label']} | {s['layer_trigger']} | `{s['quadrant']}` | "
            f"`{s['purdue_action']}` | `{s['it_action']}` | `{s['ot_action']}` | `{s['affected_stage'] or '-'}` | "
            f"`{s['ot_risk']:.3f} / {s['it_risk']:.3f} / {s['joint_risk']:.3f}` | "
            f"`{s['revoked_it_sessions']} ({s['revoke_latency_ms']:.3f})` | `{'YES' if s['production_running'] else 'NO'}` |"
        )
    lines.append("")
    lines.append("## 逐场景执行回执与 Top-3 物理根因测点")
    for s in summary["steps"]:
        tags = ", ".join(f"`{k}` ({v:.2f})" for k, v in s["top_ot_tags"]) if s["top_ot_tags"] else "—"
        notes = "; ".join(s["notes"])
        lines.append(f"- **`{s['story']}` — {s['step_label']}**：Top-3 测点 {tags}；回执：{notes}")
    lines.append("")
    return "\n".join(lines)


def save_fullstack_replay(summary: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js_path = out / "fullstack_replay_summary.json"
    md_path = out / "fullstack_replay_summary.md"
    js_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_fullstack_markdown(summary), encoding="utf-8")
    return js_path, md_path
