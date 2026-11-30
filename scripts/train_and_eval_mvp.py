"""CLI entrypoint for training and evaluating the 5-model T01 MVP on local CPU or Colab T4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.pipeline import load_config, run_mvp  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate T01 five-dimension MVP.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mvp_local_cpu.yaml"),
        help="Path to YAML configuration file (paths inside are relative to --base-dir).",
    )
    parser.add_argument("--base-dir", type=Path, default=ROOT, help="Project root the config paths resolve against.")
    parser.add_argument(
        "--skip-ablation-b",
        action="store_true",
        help="Skip the secondary purge=true/false refit (Ablation B) for faster local iteration.",
    )
    parser.add_argument(
        "--eval-checkpoint",
        action="store_true",
        help="Load the existing saved trust_pipeline.pt checkpoint and re-evaluate without re-training (falls back to fit if missing).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    print(f"[train_and_eval_mvp] Config: {args.config} | device: {config['project'].get('device', 'auto')} | eval_checkpoint={args.eval_checkpoint}")
    results = run_mvp(
        args.config,
        base_dir=args.base_dir,
        skip_ablation_b=args.skip_ablation_b,
        eval_checkpoint=args.eval_checkpoint,
    )
    print(json.dumps({k: v for k, v in results.items() if k not in ("m3_feature_columns", "fusion_input_columns")}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
