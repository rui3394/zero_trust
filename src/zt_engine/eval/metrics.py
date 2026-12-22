"""Metrics: AUC, PR-AUC, Recall@FPR, ITAdmin/Decoy false-block rates, and zero-shot transfer."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from zt_engine.models.base import RowMaskView, insider_identity
from zt_engine.schema import CERT_SCENARIOS

DEFAULT_FPR_TARGETS: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05)


def compute_low_fpr_metrics(
    y_true: np.ndarray,
    y_risk_score: np.ndarray,
    *,
    fpr_targets: tuple[float, ...] = DEFAULT_FPR_TARGETS,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, and Recall at strict industrial FPR operating points.

    Recall@FPR uses the threshold that achieves the target FPR *on the scored data itself*
    (the usual oracle-threshold reporting convention); operating points calibrated on validation
    only are reported separately by `operating_point_metrics`.
    """
    y_true = np.asarray(y_true, dtype=bool)
    risk = np.asarray(y_risk_score, dtype=np.float64)
    if y_true.sum() == 0 or (~y_true).sum() == 0:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "positives": int(y_true.sum())}
    fpr, tpr, thresholds = roc_curve(y_true, risk)
    out = {
        "roc_auc": float(roc_auc_score(y_true, risk)),
        "pr_auc": float(average_precision_score(y_true, risk)),
        "positives": int(y_true.sum()),
        "negatives": int((~y_true).sum()),
    }
    for target in fpr_targets:
        # `thresholds[0]` is inf (no positives); keep thresholds strictly below the max score.
        ok = np.flatnonzero((fpr <= target) & np.isfinite(thresholds))
        if len(ok):
            best = ok[np.argmax(tpr[ok])]
            out[f"recall_at_fpr_{target:g}"] = float(tpr[best])
            out[f"threshold_at_fpr_{target:g}"] = float(thresholds[best])
        else:
            out[f"recall_at_fpr_{target:g}"] = 0.0
            out[f"threshold_at_fpr_{target:g}"] = float(risk.max())
    return out


def operating_point_metrics(y_true: np.ndarray, y_risk_score: np.ndarray, threshold: float) -> dict[str, float]:
    """Detection quality at a fixed (validation-calibrated) operating threshold."""
    y_true = np.asarray(y_true, dtype=bool)
    flagged = np.asarray(y_risk_score, dtype=np.float64) >= threshold
    tp = int((flagged & y_true).sum())
    fp = int((flagged & ~y_true).sum())
    return {
        "threshold": float(threshold),
        "recall": float(tp / max(y_true.sum(), 1)),
        "fpr": float(fp / max((~y_true).sum(), 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "flagged": int(flagged.sum()),
    }


def calibrate_threshold(risk_benign: np.ndarray, target_fpr: float) -> float:
    """Risk threshold whose benign (negative) exceedance rate equals `target_fpr`."""
    risk_benign = np.asarray(risk_benign, dtype=np.float64)
    if len(risk_benign) == 0:
        return 1.0
    return float(np.quantile(risk_benign, 1.0 - target_fpr))


def compute_industrial_false_block_rates(df_test: Any, predicted_block_mask: np.ndarray) -> dict[str, Any]:
    """Measure false-block rates on benign ITAdmin cross-PC logons and benign decoy file hits.

    "Benign" excludes answer-keyed malicious events and insider windows. A block is any decision
    that denies the request (`BLOCK` / `REVOKE`); `MASK` and `STEP_UP_AUTH` are not blocks.
    """
    df = df_test if isinstance(df_test, RowMaskView) else pd.DataFrame(df_test)  # a column view is no frame
    blocked = np.asarray(predicted_block_mask, dtype=bool)
    benign = np.ones(len(df), dtype=bool)
    for col in ("eval_is_malicious_event", "eval_is_insider_window"):
        if col in df:
            benign &= ~df[col].to_numpy(dtype=bool)
    role = df["subject_role_tier"].astype(str).to_numpy()
    action = df["action_canonical"].astype(str).to_numpy()
    # `host_class`: 1 = own terminal, 0 = unknown; anything else is a cross-machine access.
    cross_host = ~np.isin(df["host_class"].fillna(1).to_numpy(dtype=int), [0, 1])
    decoy = df["eval_is_decoy_hit"].to_numpy(dtype=bool) if "eval_is_decoy_hit" in df else np.zeros(len(df), dtype=bool)

    def rate(mask: np.ndarray) -> dict[str, Any]:
        return {"events": int(mask.sum()), "blocked": int((mask & blocked).sum()), "false_block_rate": float((mask & blocked).sum() / mask.sum()) if mask.sum() else float("nan")}

    return {
        "benign_itadmin_cross_host_logon": rate(benign & (role == "ITAdmin") & (action == "Logon") & cross_host),
        "benign_itadmin_all_cross_host_events": rate(benign & (role == "ITAdmin") & cross_host),
        "benign_decoy_file_hit": rate(benign & decoy),
        "benign_employee_decoy_file_hit": rate(benign & decoy & (role != "ITAdmin")),
        "benign_overall": rate(benign),
    }


def process_memory_mb() -> tuple[float, float]:
    """(resident, peak) working-set size of this process in MB.

    Windows via PSAPI; Linux resident size from `/proc/self/statm` and the peak from `ru_maxrss`;
    other POSIX systems report the peak only, which is then returned for both.
    """
    if sys.platform == "win32":  # pragma: no cover - platform specific
        import ctypes
        import ctypes.wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
            ]
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(_Counters), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        if not ok or not counters.PeakWorkingSetSize:
            raise RuntimeError("GetProcessMemoryInfo failed; peak memory is unknown")
        return counters.WorkingSetSize / (1024 * 1024), counters.PeakWorkingSetSize / (1024 * 1024)
    import os
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    try:
        with open("/proc/self/statm", "rb") as handle:
            resident_pages = int(handle.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024), peak
    except (OSError, ValueError, IndexError):
        return peak, peak


def peak_memory_mb() -> float:
    """Peak working-set size of this process in MB (Windows via PSAPI, POSIX via ru_maxrss)."""
    return process_memory_mb()[1]


def compute_pre_exfil_lead_time(df_test: pd.DataFrame, predicted_block_mask: np.ndarray) -> dict[str, Any]:
    """BTCE-aligned early-warning metrics for malicious insiders in test.

    For each insider with malicious events in `df_test`:
    * `t_start`: first malicious event timestamp
    * `t_first_exfil`: first malicious `exfil_channel_flag` / `File_Write` / `removable_exe_write`
      event timestamp (falls back to `t_end` when a scenario has no explicit write flag)
    * `t_end`: last malicious event timestamp
    * `t_first_block`: first `BLOCK` decision on any event inside the insider's malicious/window
      timeline (strictly >= `t_start` and <= `t_end`)

    The insider of an event is `insider_identity` (the answer-key owner), and the scenarios reported
    are the ones with answer-keyed events in `df_test` (r5.2: 1-4; r6.2 scenario 5 is `http`-only and
    never reaches the control plane).
    """
    blocked = np.asarray(predicted_block_mask, dtype=bool)
    mal = df_test["eval_is_malicious_event"].to_numpy(dtype=bool)
    win = df_test["eval_is_insider_window"].to_numpy(dtype=bool) if "eval_is_insider_window" in df_test else mal
    scen_arr = df_test["eval_scenario_id"].to_numpy(dtype=int)
    users = insider_identity(df_test)
    ts_sec = df_test["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64) * 1e-9
    exfil = (
        df_test["exfil_channel_flag"].fillna(False).to_numpy(dtype=bool)
        if "exfil_channel_flag" in df_test
        else np.zeros(len(df_test), dtype=bool)
    )
    if "removable_exe_write" in df_test:
        exfil = exfil | df_test["removable_exe_write"].fillna(False).to_numpy(dtype=bool)
    if "action_canonical" in df_test:
        exfil = exfil | (df_test["action_canonical"].astype(str).to_numpy() == "File_Write")

    def summarize(target_scenarios: tuple[int, ...]) -> dict[str, Any]:
        mask_s = mal & np.isin(scen_arr, target_scenarios)
        insiders = sorted(set(users[mask_s]))
        detected = 0
        pre_exfil = 0
        before_end = 0
        lead_hours: list[float] = []
        mttd_minutes: list[float] = []
        for uid in insiders:
            u_mal = mask_s & (users == uid)
            t_start = float(ts_sec[u_mal].min())
            t_end = float(ts_sec[u_mal].max())
            u_exfil = u_mal & exfil
            t_first_exfil = float(ts_sec[u_exfil].min()) if u_exfil.any() else t_end
            u_blk = (users == uid) & (mal | win) & blocked & (ts_sec >= t_start) & (ts_sec <= t_end)
            if not u_blk.any():
                continue
            detected += 1
            t_blk = float(ts_sec[u_blk].min())
            if t_blk <= t_first_exfil:
                pre_exfil += 1
            if t_blk < t_end:
                before_end += 1
            lead_hours.append((t_end - t_blk) / 3600.0)
            mttd_minutes.append((t_blk - t_start) / 60.0)
        n = len(insiders)
        return {
            "insiders_in_test": n,
            "insiders_detected": detected,
            "user_detection_rate": float(detected / n) if n else None,
            "pre_exfil_detected": pre_exfil,
            "pre_exfil_rate": float(pre_exfil / n) if n else None,
            "before_campaign_end_detected": before_end,
            "median_lead_time_before_end_hours": float(np.median(lead_hours)) if lead_hours else None,
            "median_mttd_minutes": float(np.median(mttd_minutes)) if mttd_minutes else None,
        }

    scenarios = tuple(s for s in CERT_SCENARIOS if (mal & (scen_arr == s)).any())
    return {
        "overall": summarize(scenarios),
        "by_scenario": {f"scenario_{s}": summarize((s,)) for s in scenarios},
    }


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy / pandas scalars and `nan` into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if value is None or isinstance(value, str):
        return value
    return str(value)
