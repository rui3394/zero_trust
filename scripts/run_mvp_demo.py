"""CLI entrypoint for replaying the 4 core industrial zero-trust stories through Dual-Layer PEP."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from zt_engine.demo import run_stories, summarize, write_outputs  # noqa: E402
from zt_engine.pipeline import TrustPipeline, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run T01 4-scenario Dual-Layer PEP replay demo.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mvp_local_cpu.yaml"),
        help="Path to YAML configuration file (paths inside are relative to --base-dir).",
    )
    parser.add_argument("--base-dir", type=Path, default=ROOT, help="Project root the config paths resolve against.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    ckpt_dir = args.base_dir / config["outputs"]["checkpoints_dir"]
    pipeline_path = ckpt_dir / "trust_pipeline.pt"
    if not pipeline_path.exists():
        raise SystemExit(f"{pipeline_path} is missing; run `python scripts/train_and_eval_mvp.py` first.")
    print(f"[run_mvp_demo] Config: {args.config} | pipeline: {pipeline_path}")
    pipe = TrustPipeline.load(pipeline_path)
    ctx = pd.read_parquet(ckpt_dir / "replay_context.parquet")
    spedia_scored = pd.read_parquet(ckpt_dir / "replay_spedia_scored.parquet")
    result = run_stories(pipe, ctx, spedia_scored)
    paths = write_outputs(result, args.base_dir / config["outputs"]["dir"])
    print(json.dumps(summarize(result), ensure_ascii=False, indent=2))
    print(f"[run_mvp_demo] audit log: {paths['audit_log']}")
    print(f"[run_mvp_demo] summary : {paths['summary_md']}")


if __name__ == "__main__":
    main()
