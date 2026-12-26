"""Strictly causal, train-only operational cohort inference (`Role Provider` fallback).

When an enterprise provides an explicit HR/LDAP directory (e.g., CERT r4.2/r5.2/r6.2), RCAD
consumes the organizational role tier directly. When explicit directories are absent, stale, or
anonymized (e.g., LANL 2015), `OperationalCohortInferrer` infers operational cohorts strictly from
the training split with zero future leakage:

  Layer 1 (deterministic syntax, valid from t=0 including cold-start unseen accounts):
    - Built-in / system principals (SYSTEM, ANONYMOUS LOGON, LOCAL SERVICE, NETWORK SERVICE)
    - Computer / machine accounts ending with `$` (e.g., `C123$@DOM1`)
    - Interactive / regular user accounts (e.g., `U123@DOM1` or CERT employee IDs)

  Layer 2 (train-only unsupervised behavioral + bipartite SVD clustering on seen accounts,
  inspired by Hopper@USENIX'21 and Hawryluk et al.@AAAI-AICS'23):
    - Extracts 5 strictly causal per-account train statistics (host fan-out, cross-host share,
      activity volume, 24h temporal entropy, off-hours share) plus truncated SVD coordinates of
      the train-only normalized bipartite `(subject_id x host_id)` adjacency matrix.
    - Fits a GaussianMixture (or KMeans fallback on tiny cohorts) strictly on `train_df`, and
      identifies the highest-fanout / cross-host user cluster as the privileged operational cohort
      (mapped to `ITAdmin` when `map_to_role_tiers=True` so downstream `M1..M6` run unmodified).
    - Accounts unseen during training never peek at test statistics: they deterministically map
      to their Layer-1 cold-start prior cohort.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from zt_engine.schema import RoleTier

BUILTIN_PREFIXES: tuple[str, ...] = (
    "ANONYMOUS",
    "SYSTEM",
    "LOCAL SERVICE",
    "NETWORK SERVICE",
    "ADMINISTRATOR",
    "GUEST",
)

NON_PRIV_ROLE_TIERS: tuple[str, ...] = (
    RoleTier.ENGINEER.value,
    RoleTier.LINE_WORKER.value,
    RoleTier.FIELD_OPS.value,
    RoleTier.OTHER.value,
)


def classify_account_syntax(subject_id: str) -> str:
    """Layer-1 zero-leakage deterministic account syntax class (valid at t=0 for unseen users)."""
    raw = str(subject_id).strip()
    user_part = raw.split("@", 1)[0].upper()
    if not user_part or user_part == "?":
        return "builtin"
    if any(user_part.startswith(prefix) for prefix in BUILTIN_PREFIXES):
        return "builtin"
    if user_part.endswith("$"):
        return "machine"
    return "user"


def _compute_train_profiles(
    train_df: pd.DataFrame,
    *,
    subject_col: str = "subject_id",
    host_col: str = "host_id",
    hour_col: str | None = "hour_of_day",
    ts_col: str = "timestamp",
    svd_components: int = 4,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build per-account behavioral features + bipartite SVD embeddings strictly from `train_df`."""
    subj = train_df[subject_col].astype(str)
    host = train_df[host_col].astype(str)
    if hour_col and hour_col in train_df.columns:
        hours = pd.to_numeric(train_df[hour_col], errors="coerce").fillna(12).astype(int).clip(0, 23).to_numpy()
    elif ts_col in train_df.columns:
        ts = pd.to_datetime(train_df[ts_col], errors="coerce")
        hours = ts.dt.hour.fillna(12).astype(int).to_numpy()
    else:
        hours = np.full(len(train_df), 12, dtype=int)

    off_hours = ((hours < 7) | (hours >= 19)).astype(np.float64)
    work = pd.DataFrame({"s": subj.to_numpy(), "h": host.to_numpy(), "hr": hours, "off": off_hours})

    # Per-subject total events, unique host fan-out, and off-hours ratio.
    agg = work.groupby("s", sort=True).agg(
        n_events=("h", "size"),
        n_hosts=("h", "nunique"),
        off_rate=("off", "mean"),
    )

    # Cross-host share: fraction of events NOT on the account's most frequent host.
    pair_counts = work.groupby(["s", "h"], sort=False).size()
    top_host_counts = pair_counts.groupby(level=0).max()
    agg["cross_host_rate"] = 1.0 - (top_host_counts.reindex(agg.index).fillna(0.0) / agg["n_events"].clip(lower=1))

    # 24-hour temporal entropy (normalized to [0, 1] by log(24)).
    hr_counts = work.groupby(["s", "hr"], sort=False).size().unstack(fill_value=0).reindex(agg.index, fill_value=0)
    probs = hr_counts.to_numpy(dtype=np.float64)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(probs > 0, probs * np.log(probs), 0.0).sum(axis=1) / np.log(24.0)
    agg["hour_entropy"] = ent
    agg["log_events"] = np.log1p(agg["n_events"].to_numpy(dtype=np.float64))
    agg["log_hosts"] = np.log1p(agg["n_hosts"].to_numpy(dtype=np.float64))

    base_feats = agg[["log_hosts", "cross_host_rate", "log_events", "hour_entropy", "off_rate"]].to_numpy(dtype=np.float64)

    # Normalized bipartite (subject x host) truncated SVD (Hawryluk et al., AAAI-AICS 2023).
    users = agg.index.to_numpy()
    u_codes = pd.Categorical(pair_counts.index.get_level_values(0), categories=users).codes
    _, h_uniques = pd.factorize(pair_counts.index.get_level_values(1))
    h_codes = pd.Categorical(pair_counts.index.get_level_values(1), categories=h_uniques).codes
    weights = np.log1p(pair_counts.to_numpy(dtype=np.float64))
    mat = sparse.csr_matrix((weights, (u_codes, h_codes)), shape=(len(users), len(h_uniques)))

    # Symmetric degree normalization D_U^{-1/2} A D_H^{-1/2}.
    row_deg = np.asarray(mat.sum(axis=1)).ravel()
    col_deg = np.asarray(mat.sum(axis=0)).ravel()
    row_inv = np.where(row_deg > 0, 1.0 / np.sqrt(np.maximum(row_deg, 1e-12)), 0.0)
    col_inv = np.where(col_deg > 0, 1.0 / np.sqrt(np.maximum(col_deg, 1e-12)), 0.0)
    norm_mat = sparse.diags(row_inv) @ mat @ sparse.diags(col_inv)

    k = min(int(svd_components), min(norm_mat.shape) - 1)
    if k >= 1 and len(users) > k + 1:
        svd = TruncatedSVD(n_components=k, random_state=seed)
        svd_feats = svd.fit_transform(norm_mat)
        feats = np.hstack([base_feats, svd_feats])
    else:
        feats = base_feats
    return agg, np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class OperationalCohortInferrer:
    """Two-layer strictly causal Role Provider (syntax + train-only behavioral/SVD GMM)."""

    n_user_cohorts: int = 4
    svd_components: int = 4
    privileged_top_quantile: float = 0.95  # fallback fan-out threshold when GMM clusters are too broad
    privileged_min_hosts: int = 3
    min_train_events_for_priv: int = 10
    map_to_role_tiers: bool = True  # map clusters onto RoleTier labels so M1..M6 run unchanged
    seed: int = 42

    user_cohort_map: dict[str, str] = field(default_factory=dict)
    cohort_summary: dict[str, Any] = field(default_factory=dict)

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        subject_col: str = "subject_id",
        host_col: str = "host_id",
        hour_col: str | None = "hour_of_day",
        ts_col: str = "timestamp",
    ) -> OperationalCohortInferrer:
        """Fit operational cohorts strictly on `train_df` (never reads val/test or labels)."""
        self.user_cohort_map = {}
        self.cohort_summary = {}
        if train_df.empty:
            return self

        agg, feats = _compute_train_profiles(
            train_df,
            subject_col=subject_col,
            host_col=host_col,
            hour_col=hour_col,
            ts_col=ts_col,
            svd_components=self.svd_components,
            seed=self.seed,
        )
        subjects = agg.index.to_numpy(dtype=str)
        syntax = np.array([classify_account_syntax(u) for u in subjects], dtype=object)

        # Layer 1: deterministic syntax mapping for machine & builtin accounts.
        for u, syn in zip(subjects, syntax):
            if syn == "machine":
                self.user_cohort_map[u] = RoleTier.FIELD_OPS.value if self.map_to_role_tiers else "Machine"
            elif syn == "builtin":
                self.user_cohort_map[u] = RoleTier.SUP.value if self.map_to_role_tiers else "BuiltIn"

        # Layer 2: unsupervised behavioral + SVD GMM on regular interactive user accounts.
        user_idx = np.flatnonzero(syntax == "user")
        if len(user_idx) == 0:
            self._record_summary(agg, syntax)
            return self

        u_feats = feats[user_idx]
        u_names = subjects[user_idx]
        u_hosts = agg["n_hosts"].to_numpy()[user_idx]
        u_cross = agg["cross_host_rate"].to_numpy()[user_idx]
        u_events = agg["n_events"].to_numpy()[user_idx]

        # Identify high-fanout privileged cohort strictly from train host-fanout + cross-host score.
        # On CERT this aligns with ITAdmin (~2-4% of users who routinely log into many peer hosts);
        # on LANL this captures high-fanout admin/jump-host users.
        fanout_score = np.log1p(u_hosts) + 2.0 * u_cross
        q_cut = float(np.quantile(fanout_score, self.privileged_top_quantile)) if len(user_idx) >= 20 else np.inf
        priv_mask = (fanout_score >= q_cut) & (u_hosts >= self.privileged_min_hosts) & (u_events >= self.min_train_events_for_priv)

        # Cluster the remaining user accounts via standardized GMM (Hawryluk et al., AAAI-AICS'23).
        non_priv_local = np.flatnonzero(~priv_mask)
        n_clusters = min(max(1, self.n_user_cohorts - 1), max(1, len(non_priv_local) // 5))
        if len(non_priv_local) > n_clusters and n_clusters >= 2:
            scaled = StandardScaler().fit_transform(u_feats[non_priv_local])
            gmm = GaussianMixture(
                n_components=n_clusters,
                covariance_type="diag",
                reg_covar=1e-4,
                random_state=self.seed,
                n_init=2,
            )
            labels = gmm.fit_predict(scaled)
            # Order clusters deterministically by mean activity volume (largest -> smallest).
            order = np.argsort([-float(u_events[non_priv_local][labels == c].mean()) for c in range(n_clusters)])
            remap = {int(old): int(new) for new, old in enumerate(order)}
            ordered_labels = np.array([remap[int(c)] for c in labels], dtype=int)
        else:
            ordered_labels = np.zeros(len(non_priv_local), dtype=int)

        priv_label = RoleTier.IT_ADMIN.value if self.map_to_role_tiers else "User_Privileged"
        for i in np.flatnonzero(priv_mask):
            self.user_cohort_map[str(u_names[i])] = priv_label

        for local_pos, idx_in_u in enumerate(non_priv_local):
            cid = int(ordered_labels[local_pos])
            if self.map_to_role_tiers:
                label = NON_PRIV_ROLE_TIERS[min(cid, len(NON_PRIV_ROLE_TIERS) - 1)]
            else:
                label = f"User_Cohort_{cid}"
            self.user_cohort_map[str(u_names[idx_in_u])] = label

        self._record_summary(agg, syntax)
        return self

    def _record_summary(self, agg: pd.DataFrame, syntax: np.ndarray) -> None:
        counts: dict[str, int] = {}
        for u in agg.index.astype(str):
            c = self.user_cohort_map.get(u, self.cold_start_cohort(u))
            counts[c] = counts.get(c, 0) + 1
        self.cohort_summary = {
            "train_accounts": int(len(agg)),
            "syntax_counts": {k: int((syntax == k).sum()) for k in ("user", "machine", "builtin")},
            "cohort_counts": counts,
        }

    def cold_start_cohort(self, subject_id: str) -> str:
        """Deterministic Layer-1 fallback for accounts never seen during training."""
        syn = classify_account_syntax(subject_id)
        if self.map_to_role_tiers:
            if syn == "machine":
                return RoleTier.FIELD_OPS.value
            if syn == "builtin":
                return RoleTier.SUP.value
            return RoleTier.OTHER.value
        if syn == "machine":
            return "Machine"
        if syn == "builtin":
            return "BuiltIn"
        return "User_ColdStart"

    def transform_subjects(self, subjects: pd.Series | np.ndarray) -> np.ndarray:
        """Map any array/Series of subject IDs onto their causal operational cohort."""
        arr = np.asarray(subjects, dtype=str)
        # Fast unique-key factorization so 5M+ rows map in milliseconds.
        codes, uniques = pd.factorize(arr)
        mapped = np.array([self.user_cohort_map.get(str(u), self.cold_start_cohort(str(u))) for u in uniques], dtype=object)
        return mapped[codes]

    def apply_to_frame(self, df: pd.DataFrame, *, subject_col: str = "subject_id", target_col: str = "subject_role_tier") -> pd.DataFrame:
        """Return a shallow copy of `df` with `target_col` replaced by inferred operational cohorts."""
        out = df.copy()
        cohorts = self.transform_subjects(out[subject_col].astype(str))
        if isinstance(out.get(target_col), pd.Series) and isinstance(out[target_col].dtype, pd.CategoricalDtype):
            cats = sorted(set(out[target_col].cat.categories.astype(str)) | set(map(str, np.unique(cohorts))))
            out[target_col] = pd.Categorical(cohorts, categories=cats)
        else:
            out[target_col] = cohorts
        return out
