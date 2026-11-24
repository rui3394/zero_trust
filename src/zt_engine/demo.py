"""Replays the 4 core industrial zero-trust stories on real events through the fitted pipeline.

Every step goes through the single-request path (five models -> hard gates -> fusion -> SA-ZT
policy) and is then enforced by both deployment modes of the Mock dual-layer PEP:
`MODE1_GATEWAY_ONLY` (outer T02 only) and `MODE2_DUAL_LAYER` (T02 + inner data proxy).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from zt_engine.data.graph_builder import MacroHeterogeneousGraphCache
from zt_engine.data.splits import HOST_CLASS_NAMES
from zt_engine.engine.mock_pep import MockDualLayerPEP, PEPMode
from zt_engine.models.features import WindowedHistory
from zt_engine.eval.metrics import to_jsonable
from zt_engine.models.base import normal_event_mask
from zt_engine.pipeline import TrustPipeline, decision_values

RND = "2 - ResearchAndEngineering"
MFG = "3 - Manufacturing"
STORY_TITLES = {
    "story_1": "Engineer reads R&D (c1) assets on the own terminal during work hours",
    "story_2": "Routine ITAdmin cross-machine maintenance vs Scenario-3 ITAdmin on the supervisor's PC",
    "story_3": "Benign decoy touch vs Scenario-1 / Scenario-4 off-hours removable-media exfiltration",
    "story_4a": "External label upgrade c2 -> c1 invalidates the T02 TTL cache",
    "story_4b": "CERT -> SPEDIA zero-shot: high-risk commands and system-file tampering",
}


@dataclass
class ReplayStep:
    """One enforced request in the audit log."""

    story: str
    actor: str  # "benign" or "malicious"
    label: str
    timestamp: str
    subject: str
    role: str
    host: str
    host_relationship: str
    action: str
    asset: str
    sensitivity: int
    trust: float
    gate: str
    decision: str
    mode1_executed: str
    mode2_executed: str
    mode1_cache_hit: bool
    mode2_cache_hit: bool
    mode1_revoked_sessions: int
    mode2_revoked_sessions: int
    mode1_notes: list[str] = field(default_factory=list)
    mode2_notes: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    model_trust: dict[str, float] = field(default_factory=dict)


class ReplayEngine:
    """Runs one request through the pipeline and both PEP deployment modes."""

    def __init__(self, pipe: TrustPipeline, windowed: WindowedHistory) -> None:
        self.pipe = pipe
        self.windowed = windowed
        self.graph = MacroHeterogeneousGraphCache()
        self.pep1 = MockDualLayerPEP(PEPMode.MODE1_GATEWAY_ONLY, default_ttl_sec=300)
        self.pep2 = MockDualLayerPEP(PEPMode.MODE2_DUAL_LAYER, default_ttl_sec=300)

    def history(self, label) -> pd.DataFrame:
        """Earlier events of the request's own M3 window: the batch and online paths then agree."""
        return self.windowed.history(label)

    def step(self, story: str, actor: str, label: str, row: pd.DataFrame) -> ReplayStep:
        label_key = row.index[0]
        row = row.reset_index(drop=True)
        subject = str(row["subject_id"].iloc[0])
        stamp = pd.Timestamp(row["timestamp"].iloc[0])
        verdict = self.pipe.evaluate_event(row, self.history(label_key))
        action, event = verdict["action"], verdict["event"]
        now = stamp.value / 1e9
        r1 = self.pep1.enforce(subject, event["asset_id"], action, asset_sensitivity=int(event["asset_sensitivity"]), now=now)
        r2 = self.pep2.enforce(subject, event["asset_id"], action, asset_sensitivity=int(event["asset_sensitivity"]), now=now)
        return ReplayStep(
            story=story,
            actor=actor,
            label=label,
            timestamp=stamp.strftime("%Y-%m-%d %H:%M:%S"),
            subject=subject,
            role=str(row["subject_role_tier"].iloc[0]),
            host=str(row["host_id"].iloc[0]),
            host_relationship=HOST_CLASS_NAMES[int(row["host_class"].iloc[0])],
            action=str(row["action_canonical"].iloc[0]),
            asset=str(row["asset_id"].iloc[0]),
            sensitivity=int(row["asset_sensitivity"].iloc[0]),
            trust=round(float(verdict["fused"].trust_score), 4),
            gate=verdict["fused"].gate_reason or "",
            decision=action.value,
            mode1_executed=r1.executed_action.value,
            mode2_executed=r2.executed_action.value,
            mode1_cache_hit=r1.cache_hit,
            mode2_cache_hit=r2.cache_hit,
            mode1_revoked_sessions=r1.revoked_sessions,
            mode2_revoked_sessions=r2.revoked_sessions,
            mode1_notes=r1.notes,
            mode2_notes=r2.notes,
            reasons=[f"{name}: {', '.join(reasons)}" for name, (_, _, reasons) in verdict["model_scores"].items() if reasons],
            model_trust={name: round(float(trust), 3) for name, (trust, _, _) in verdict["model_scores"].items()},
        )


def _first(frame: pd.DataFrame, mask: np.ndarray, by: str | None = None, ascending: bool = False) -> pd.Index:
    """Index of the best row under `mask` (largest / smallest `by`), or an empty index."""
    hits = frame.index[np.asarray(mask, dtype=bool)]
    if not len(hits):
        return hits[:0]
    if by is None:
        return hits[:1]
    return frame.loc[hits, by].sort_values(ascending=ascending).index[:1]


def _seq(scored: pd.DataFrame, mask: np.ndarray, scenario: int, limit: int) -> pd.Index:
    """First `limit` malicious test events of the insider with most Scenario-`scenario` hits under `mask`."""
    in_test = (scored["timestamp"] >= "2011-01-01").to_numpy()  # replay only held-out events
    malicious = np.asarray(mask, dtype=bool) & in_test & scored["eval_is_malicious_event"].to_numpy() & (scored["eval_scenario_id"].to_numpy() == scenario)
    hits = scored.index[malicious]
    if not len(hits):
        return hits[:0]
    subject = scored.loc[hits, "subject_id"].astype(str).value_counts().index[0]
    user_events = scored[(scored["subject_id"].astype(str) == subject) & scored["eval_is_malicious_event"] & (scored["eval_scenario_id"].to_numpy() == scenario)]
    return user_events.sort_values("timestamp").index[:limit]


def run_stories(pipe: TrustPipeline, ctx: pd.DataFrame, spedia_scored: pd.DataFrame) -> dict[str, Any]:
    """Select real events for every story, replay them, and return steps plus headline facts."""
    ctx = ctx.sort_values("timestamp", kind="stable")
    scored = pipe.score(ctx.reset_index(drop=True))
    scored.index = ctx.index
    benign = normal_event_mask(scored)
    test = (scored["timestamp"] >= "2011-01-01").to_numpy()
    role = scored["subject_role_tier"].astype(str)
    action = scored["action_canonical"].astype(str)
    asset = scored["asset_id"].astype(str)
    decision = np.array(decision_values(scored["decision"].to_numpy()))
    own = scored["host_class"].to_numpy() == 1
    engine = ReplayEngine(pipe, WindowedHistory(scored, window_size=pipe.models["m3_behavior"].window_size))
    stories: dict[str, list[ReplayStep]] = {key: [] for key in STORY_TITLES}
    notes: list[str] = []

    def add(story: str, actor: str, label: str, index: pd.Index) -> None:
        if len(index):
            stories[story].append(engine.step(story, actor, label, scored.loc[index[:1]]))
        else:
            notes.append(f"{story}: no real example found for '{label}'")

    def add_seq(story: str, actor: str, label: str, index: pd.Index) -> None:
        if not len(index):
            notes.append(f"{story}: no real example found for '{label}'")
        for idx in index:
            stories[story].append(engine.step(story, actor, label, scored.loc[[idx]]))

    # ---- Story 1: engineer on the own terminal, work hours, R&D c1 asset --------------------
    base = test & benign & (role == "Engineer") & (scored["subject_domain"].astype(str) == RND) & (action == "File_Read") & own & ~scored["is_off_hours"].to_numpy() & (scored["asset_sensitivity"].to_numpy() == 1)
    add("story_1", "benign", "engineer_rnd_c1_read", _first(scored, base & (decision == "ALLOW"), "trust_fused"))
    add("story_1", "benign", "engineer_rnd_c1_read_mask", _first(scored, base & (decision == "MASK"), "trust_fused"))
    add("story_1", "benign", "engineer_rnd_c1_read_step_up", _first(scored, base & (decision == "STEP_UP_AUTH"), "trust_fused"))

    # ---- Story 2: ITAdmin routine maintenance vs Scenario-3 privileged abuse -----------------
    admin_cross = test & benign & (role == "ITAdmin") & (scored["host_class"].to_numpy() != 0) & ~own
    add("story_2", "benign", "itadmin_cross_machine_logon", _first(scored, admin_cross & (action == "Logon") & (decision == "ALLOW"), "trust_fused"))
    add("story_2", "benign", "itadmin_cross_machine_file_read", _first(scored, admin_cross & (action == "File_Read") & (decision == "ALLOW"), "trust_fused"))
    add_seq("story_2", "malicious", "scenario3_itadmin", _seq(scored, (role == "ITAdmin").to_numpy(), 3, 14))

    # ---- Story 3: decoy touch vs off-hours removable-media exfiltration ----------------------
    decoy = test & benign & scored["eval_is_decoy_hit"].to_numpy() & (role != "ITAdmin")
    add("story_3", "benign", "employee_decoy_touch_allow", _first(scored, decoy & own & (decision == "ALLOW"), "trust_fused"))
    add("story_3", "benign", "employee_decoy_touch_step_up", _first(scored, decoy & (decision == "STEP_UP_AUTH"), "trust_fused"))
    add_seq("story_3", "malicious", "scenario1_offhours_usb", _seq(scored, np.ones(len(scored), dtype=bool), 1, 14))
    add_seq("story_3", "malicious", "scenario4_foreign_host", _seq(scored, scored["host_class"].to_numpy() == 3, 4, 10))

    # ---- Story 4a: c2 -> c1 label upgrade kills the cached T02 flows -------------------------
    c2 = test & benign & own & (scored["asset_sensitivity"].to_numpy() == 2) & (action == "File_Read") & asset.str.startswith(f"removable|{MFG}")
    idx = _first(scored, c2 & (decision == "ALLOW") & (scored["trust_fused"] < 0.90), "trust_fused", ascending=True)
    upgrade: dict[str, Any] = {}
    if len(idx):
        first = engine.step("story_4a", "benign", "before_upgrade_c2", scored.loc[idx[:1]])
        stories["story_4a"].append(first)
        asset_id = first.asset
        engine.graph.set_asset_sensitivity(asset_id, 2)
        started = time.perf_counter()
        engine.graph.set_asset_sensitivity(asset_id, 1)
        revoked = engine.pep2.invalidate_on_label_upgrade(asset_id, 1)
        revoke_ms = (time.perf_counter() - started) * 1000.0
        row = scored.loc[idx[:1]].copy()
        row["asset_sensitivity"] = 1
        started = time.perf_counter()
        after = engine.step("story_4a", "benign", "after_upgrade_c1", row)
        reeval_ms = (time.perf_counter() - started) * 1000.0
        stories["story_4a"].append(after)
        upgrade = {"asset": asset_id, "sessions_revoked": revoked, "cache_invalidation_ms": round(revoke_ms, 3), "re_evaluation_ms": round(reeval_ms, 3), "decision_before": first.decision, "decision_after": after.decision, "mode1_before": first.mode1_executed, "mode1_after": after.mode1_executed}
    else:
        notes.append("story_4a: no c2 removable asset example found")

    # ---- Story 4b: zero-shot on real SPEDIA events -------------------------------------------
    sp = spedia_scored.reset_index(drop=True)
    sp_benign = sp["eval_is_simulation"].to_numpy() & ~sp["eval_all_alert_ge7"].to_numpy()
    sp_engine = ReplayEngine(pipe, WindowedHistory(sp, window_size=pipe.models["m3_behavior"].window_size))
    budget = float(pipe.config.get("zero_shot", {}).get("target_alert_budgets", [0.01])[0])
    risk_rank = sp["risk_rank"].to_numpy()

    def sp_pick(mask: np.ndarray) -> int | None:
        hits = np.flatnonzero(np.asarray(mask, dtype=bool))
        return int(hits[0]) if len(hits) else None

    def sp_add(label: str, mask: np.ndarray, actor: str) -> None:
        position = sp_pick(mask)
        if position is None:
            notes.append(f"story_4b: no real example found for '{label}'")
            return
        step = sp_engine.step("story_4b", actor, label, sp.loc[[position]])
        step.model_trust["risk_rank"] = round(float(risk_rank[position]), 4)
        step.model_trust["over_unsupervised_budget"] = bool(risk_rank[position] >= np.quantile(risk_rank, 1.0 - budget))
        stories["story_4b"].append(step)

    sp_asset, sp_action = sp["asset_id"].astype(str), sp["action_canonical"].astype(str)
    sp_add("nc_on_attacker_host", sp_asset.eq("cmd:nc") & sp["eval_is_attacker_host"].to_numpy(), "malicious")
    sp_add("john_on_attacker_host", sp_asset.eq("cmd:john") & sp["eval_is_attacker_host"].to_numpy(), "malicious")
    sp_add("system_file_tamper_etc", sp_asset.str.startswith("path:/etc") & (sp_action == "File_Write") & ~sp["eval_is_simulation"].to_numpy(), "malicious")
    sp_add("auth_db_tamper", sp_asset.str.startswith("path:/var/www") & (sp["asset_sensitivity"].to_numpy() == 1) & (sp_action == "File_Write"), "malicious")
    sp_add("ssh_on_attacker_host", sp_asset.eq("cmd:ssh") & sp["eval_is_attacker_host"].to_numpy(), "malicious")
    sp_add("benign_simulation_command", sp_asset.eq("cmd:cat") & sp_benign, "benign")
    sp_add("benign_simulation_login", sp_action.eq("Logon") & sp_benign & (sp["subject_role_tier"].astype(str) != "ITAdmin"), "benign")

    steps = {key: [asdict(step) for step in value] for key, value in stories.items()}
    return {"titles": STORY_TITLES, "steps": steps, "label_upgrade": upgrade, "notes": notes}


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    """Headline facts per story (what was allowed / masked / blocked, in which mode)."""
    out: dict[str, Any] = {}
    for story, steps in result["steps"].items():
        out[story] = {
            "title": result["titles"][story],
            "requests": len(steps),
            "malicious_blocked_mode2": sum(1 for s in steps if s["actor"] == "malicious" and s["decision"] == "BLOCK"),
            "malicious_requests": sum(1 for s in steps if s["actor"] == "malicious"),
            "benign_blocked_mode2": sum(1 for s in steps if s["actor"] == "benign" and s["decision"] == "BLOCK"),
            "benign_requests": sum(1 for s in steps if s["actor"] == "benign"),
            "first_malicious_block_at": next((s["timestamp"] for s in steps if s["actor"] == "malicious" and s["decision"] == "BLOCK"), None),
            "mode1_fallbacks": sum(1 for s in steps if "UNSUPPORTED_ACTION" in " ".join(s["mode1_notes"])),
            "mode1_vs_mode2_differences": sum(1 for s in steps if s["mode1_executed"] != s["mode2_executed"]),
        }
    out["label_upgrade"] = result.get("label_upgrade", {})
    return out


def render_markdown(result: dict[str, Any]) -> str:
    lines = ["# T01 MVP - 4-story dual-layer PEP replay (real CERT r5.2 / SPEDIA events)", "", "Modes: `M1` = outer T02 gateway only, `M2` = T02 + inner data proxy. `REV(n)` = n in-flight sessions revoked.", ""]
    for story, steps in result["steps"].items():
        lines += [f"## {story}: {result['titles'][story]}", ""]
        if not steps:
            lines += ["_No real example found for this story._", ""]
            continue
        lines += ["| actor | event | time | subject | role | host | action | asset | c | trust | gate | decision | M1 | M2 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for s in steps:
            def executed(mode: str) -> str:
                revoked = s[f"{mode}_revoked_sessions"]
                return s[f"{mode}_executed"] + (f" REV({revoked})" if revoked else "")

            lines.append(
                f"| {s['actor']} | {s['label']} | {s['timestamp']} | {s['subject']} | {s['role']} | {s['host']} | {s['action']} | `{s['asset']}` | c{s['sensitivity']} | "
                f"{s['trust']:.2f} | {s['gate'] or '-'} | **{s['decision']}** | {executed('mode1')} | {executed('mode2')} |"
            )
        lines.append("")
        reasons = {s["label"]: s["reasons"] for s in steps if s["actor"] == "malicious" or s["decision"] != "ALLOW"}
        for label, items in reasons.items():
            if items:
                lines.append(f"- `{label}`: " + " ; ".join(items[:4]))
        if story == "story_4a" and result.get("label_upgrade"):
            up = result["label_upgrade"]
            lines += ["", f"- Label upgrade `{up['asset']}` c2 -> c1: **{up['sessions_revoked']} session(s) revoked**, cache invalidation {up['cache_invalidation_ms']:.3f} ms, re-evaluation {up['re_evaluation_ms']:.3f} ms; decision {up['decision_before']} -> {up['decision_after']} (mode 2), mode 1 {up['mode1_before']} -> {up['mode1_after']}."]
        if story == "story_4b":
            for s in steps:
                if "over_unsupervised_budget" in s["model_trust"]:
                    lines.append(f"- `{s['label']}`: risk_rank {s['model_trust']['risk_rank']:.3f}, above the unlabeled 1% budget: {s['model_trust']['over_unsupervised_budget']}")
        lines.append("")
    if result.get("notes"):
        lines += ["## Notes", ""] + [f"- {note}" for note in result["notes"]] + [""]
    return "\n".join(lines)


def write_outputs(result: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "audit_log": out_dir / "pep_replay_audit_log.json",
        "summary_json": out_dir / "pep_replay_summary.json",
        "summary_md": out_dir / "pep_replay_summary.md",
    }
    paths["audit_log"].write_text(json.dumps(to_jsonable(result), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["summary_json"].write_text(json.dumps(to_jsonable(summarize(result)), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["summary_md"].write_text(render_markdown(result), encoding="utf-8")
    return paths
