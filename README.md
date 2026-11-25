# Zero-Trust Industrial Data Security Engine (T01)

Modular codebase for the T01 AI-based Zero-Trust Industrial Data Security Engine, supporting local CPU MVP development (`CERT r5.2` 300-user stratified subset + full `SPEDIA`) and seamless scaling to Google Colab T4 GPU for full-scale (`CERT r5.2` 2,000-user) experiments.

**Start with [MVP_REPORT.md](MVP_REPORT.md)**: final metrics, the 4-story PEP replay, known weaknesses, data-boundary findings and every deviation from the brief that needs review.

## Core Design & Specification Documents

- **Research Story, Canonical 12-Field Schema & Anti-Leakage Rules**: [dataset_story_and_schema_alignment.md](dataset_story_and_schema_alignment.md)
- **Centralized V1.0 Architecture & Dual-Layer PEP Boundary**: [centralized_architecture_and_dataset_design.md](centralized_architecture_and_dataset_design.md)
- **Raw Data EDA Reports**: `datasets/cert_r52_eda.txt`, `datasets/eda_summary.txt` (raw data is not versioned)

## Configurations

- **Local CPU MVP (300 CERT users + full SPEDIA)**: [configs/mvp_local_cpu.yaml](configs/mvp_local_cpu.yaml)
- **Colab T4 GPU Full-Scale (2,000 CERT users + full SPEDIA)**: [configs/colab_t4_full.yaml](configs/colab_t4_full.yaml) — written but **not yet executed on a T4**

## Package Layout

- `src/zt_engine/schema.py`: Canonical 12-field schema, graph-derived context fields, M3 / support-model feature whitelists, enums, and forbidden cheat/leakage rules.
- `src/zt_engine/etl/`: Adapters for `CERT r5.2` & `SPEDIA` and the unified dictionary-coded ZSTD Parquet builder (`vocab_and_maps.json`, `etl_audit_report.json`).
- `src/zt_engine/data/`: Strict temporal & cold-start splitting, train-only `dedicated_owner_pc` fitting, causal host relationships on the full stream, macro heterogeneous graph cache, and causal sub-session window builder.
- `src/zt_engine/models/`: Five decoupled trust dimensions (`m1_identity` through `m5_context`) returning `ModelScore(score, confidence, reasons, model_name)`. M1/M2/M4/M5 score *columns* (one code path for batch and single requests); `m3_behavior` is the pure-PyTorch causal DualGCN + unidirectional GRU with five prediction heads and role prototypes.
- `src/zt_engine/engine/`: Explicit hard gates, validation-calibrated fusion (`TailRiskFusion`: tail laws vs. the arithmetic mean, best on val wins), `SA-ZT` consequence-aware policy engine, and dual-layer Mock PEP simulator (`MODE1_GATEWAY_ONLY` / `MODE2_DUAL_LAYER`).
- `src/zt_engine/eval/`: Low-FPR metrics (`Recall @ FPR`), `ITAdmin` / decoy false-block rates, cold-start, cross-dataset `CERT -> SPEDIA` metrics, peak-memory helper.
- `src/zt_engine/pipeline.py`: End-to-end train / calibrate-on-val / evaluate run with the ablation tables (shared by the CLI, the demo and the tests). `ZT_RESUME=1` re-runs only the stages after the main fit (debugging aid).
- `src/zt_engine/online.py`: Single-request path with an incremental per-subject M3 state and no DataFrame on the hot path.
- `src/zt_engine/transfer.py`: CERT -> SPEDIA at strict / unsupervised-target-adapted / few-shot levels, with and without M2.
- `src/zt_engine/demo.py`: Replays real events of the 4 core stories through both PEP deployment modes.

## 4-Step Workflow

Run everything from the project root. Paths inside a config are relative to the project root (`--base-dir`).

1. **Install dependencies** in a clean `.venv` (`numpy<2` is required; the global `pandas 1.5.3` / `scikit-learn 1.2.2` are kept intact):
   ```bash
   python -m venv .venv && .venv/Scripts/pip install -U setuptools wheel   # "activate/bin/pip" on POSIX
   .venv/Scripts/pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu   # CPU-only machines
   .venv/Scripts/pip install -r requirements.txt
   .venv/Scripts/pip install -e .
   ```
2. **Run unified ETL** (exports compressed ZSTD Parquets, the vocabulary and the audit JSON):
   ```bash
   .venv/Scripts/python scripts/run_etl.py --config configs/mvp_local_cpu.yaml
   ```
3. **Run anti-leakage & causality verification suite** (35 tests, ~3 min; needs step 2):
   ```bash
   .venv/Scripts/python -m pytest tests -v
   ```
4. **Train/evaluate MVP (~22 min, ~4 GB on CPU: two full fits for the purge ablation plus the online latency replay) and run the 4-scenario Dual-Layer PEP Demo**:
   ```bash
   .venv/Scripts/python scripts/train_and_eval_mvp.py --config configs/mvp_local_cpu.yaml
   .venv/Scripts/python scripts/run_mvp_demo.py --config configs/mvp_local_cpu.yaml
   ```

## Outputs (not versioned)

- `data/processed/`: `cert_r52_canonical.parquet`, `cert_r52_mvp300.parquet`, `spedia_canonical.parquet`, `vocab_and_maps.json`, `etl_audit_report.json`
- `outputs/<run>/`: `mvp_metrics.json`, `mvp_summary.md`, `pep_replay_audit_log.json`, `pep_replay_summary.{json,md}`
- `checkpoints/<run>/`: `trust_pipeline.pt` (fitted models + thresholds) and the replay context frames

## Design Rules Enforced by Tests

- M3 never reads `eval_*`, `device_alert_level` (the Wazuh/USB channel belongs to M2 alone), identity ids, or any cheat keyword; the whitelist checker matches these as substrings.
- Perturbing any step after `t` leaves the risk at step `t` unchanged (`< 1e-6`); the non-causal ablation switch is shown to leak.
- `max(train) < min(val) <= max(val) < min(test)`; `dedicated_owner_pc` is fitted on train-period, seen, non-ITAdmin, non-malicious logons only and refuses any other partition.
- Label columns live under `eval_*`; SPEDIA hosts are semantic-free `SPEDIA_Hxxx` ids whose numbering carries no attacker/simulation information.
