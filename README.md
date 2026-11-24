# Zero-Trust Industrial Data Security Engine (T01)

Modular codebase for the T01 AI-based Zero-Trust Industrial Data Security Engine, supporting local CPU MVP development (`CERT r5.2` 300-user stratified subset + full `SPEDIA`) and seamless scaling to Google Colab T4 GPU for full-scale (`CERT r5.2` 2,000-user) experiments.

## Core Design & Specification Documents

- **Research Story, Canonical 12-Field Schema & Anti-Leakage Rules**: [dataset_story_and_schema_alignment.md](dataset_story_and_schema_alignment.md)
- **Centralized V1.0 Architecture & Dual-Layer PEP Boundary**: [centralized_architecture_and_dataset_design.md](centralized_architecture_and_dataset_design.md)
- **Raw Data EDA Reports**: [datasets/cert_r52_eda.txt](datasets/cert_r52_eda.txt), [datasets/eda_summary.txt](datasets/eda_summary.txt)

## Configurations

- **Local CPU MVP (300 CERT users + full SPEDIA)**: [configs/mvp_local_cpu.yaml](configs/mvp_local_cpu.yaml)
- **Colab T4 GPU Full-Scale (2,000 CERT users + full SPEDIA)**: [configs/colab_t4_full.yaml](configs/colab_t4_full.yaml)

## Package Layout

- `src/zt_engine/schema.py`: Canonical 12-field schema, 6 graph-derived context features, enums, and forbidden cheat/leakage rules.
- `src/zt_engine/etl/`: Adapters for `CERT r5.2` & `SPEDIA` and unified compressed Parquet builder.
- `src/zt_engine/data/`: Strict temporal & cold-start splitting, train-only `dedicated_owner_pc` fitting, macro heterogeneous graph cache, and causal sub-session window builder.
- `src/zt_engine/models/`: Five decoupled trust dimensions (`m1_identity` through `m5_context`) returning `ModelScore(score, confidence, reasons, model_name)`.
- `src/zt_engine/engine/`: Hard-gate confidence fusion, `SA-ZT` consequence-aware policy engine, and dual-layer Mock PEP simulator (`MODE1_GATEWAY_ONLY` / `MODE2_DUAL_LAYER`).
- `src/zt_engine/eval/`: Low-FPR metrics (`Recall @ FPR`), `ITAdmin` / decoy false-block rate, cold-start, and cross-dataset `CERT -> SPEDIA` metrics.

## 4-Step Workflow

1. **Install dependencies** (recommended in a clean `.venv`, keeping `numpy<2.0` if reusing global packages):
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```
2. **Run unified ETL** (exports compressed ZSTD Parquet & audit JSON):
   ```bash
   python scripts/run_etl.py --config configs/mvp_local_cpu.yaml
   ```
3. **Run anti-leakage & causality verification suite**:
   ```bash
   pytest tests/test_anti_leakage.py -v
   ```
4. **Train/evaluate MVP and run the 4-scenario Dual-Layer PEP Demo**:
   ```bash
   python scripts/train_and_eval_mvp.py --config configs/mvp_local_cpu.yaml
   python scripts/run_mvp_demo.py --config configs/mvp_local_cpu.yaml
   ```
