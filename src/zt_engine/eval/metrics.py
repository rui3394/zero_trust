"""Metrics: AUC, PR-AUC, Recall@FPR, ITAdmin/Decoy false-block rates, and zero-shot transfer."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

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
    df = pd.DataFrame(df_test)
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


def peak_memory_mb() -> float:
    """Peak working-set size of this process in MB (Windows via PSAPI, POSIX via ru_maxrss)."""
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
        return counters.PeakWorkingSetSize / (1024 * 1024)
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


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
