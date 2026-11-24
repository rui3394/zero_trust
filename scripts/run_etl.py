"""CLI entrypoint for exporting unified 12-field compressed Parquets (`CERT r5.2` + `SPEDIA`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from zt_engine.etl.build_parquet import build_all_parquets  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run T01 canonical Parquet ETL pipeline.")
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
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(f"[run_etl] Config: {args.config}")
    audit = build_all_parquets(config, base_dir=args.base_dir)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
