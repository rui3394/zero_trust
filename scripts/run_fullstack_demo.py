"""Run Purdue L0-L5 full-stack IT -> DMZ -> OT kill-chain & SA-ZT non-disruptive demo (Stories 5a-5d)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.ot.pipeline import OTPhysicalPipeline  # noqa: E402
from zt_engine.purdue.demo_fullstack import (  # noqa: E402
    render_fullstack_markdown,
    run_fullstack_replay,
    save_fullstack_replay,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay Purdue L0-L5 full-stack Stories 5a-5d.")
    parser.add_argument("--config", type=Path, default=Path("configs/ot_hai_local_cpu.yaml"))
    parser.add_argument("--ot-checkpoint", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ckpt = args.ot_checkpoint or (Path(cfg["outputs"]["checkpoints_dir"]) / "stagephy_pipeline.pt")
    pipe = OTPhysicalPipeline.load(ckpt, device=str(cfg["project"]["device"]))

    df = pd.read_parquet(cfg["data"]["canonical_parquet"])
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    summary = run_fullstack_replay(pipe.model, df_test)
    js_path, md_path = save_fullstack_replay(summary, cfg["outputs"]["dir"])
    print(render_fullstack_markdown(summary), flush=True)
    print(f"Saved full-stack replay -> {md_path} and {js_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
