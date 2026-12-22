"""Download the CERT r6.2 control-plane tables and answer keys.

    HF_TOKEN=<token> python scripts/download_cert_r62.py [--proxy http://127.0.0.1:7897] [--dir datasets/cert_r6.2]

Core tables come from the gated Hugging Face mirror `nguynn/cert-insider-threat-datasets`
(`cmu_kilthub/r6.2`): `logon.csv`, `device.csv`, `file.csv`, `decoy_file.csv` and the 18 monthly
`LDAP/*.csv` (1.7 GB). The answer keys come from the public mirror `jinmang2/cert_insider_threat`
(`answers/insiders.csv` and one flat file per scenario, `answers/r6.2-<n>.csv`).

Deliberately not downloaded: `http.csv` (90 GB) and `email.csv` (8 GB), which are outside the
engine's control plane (HANDOVER, section 1: Web content audit belongs to an SWG), and
`psychometric.csv`, which red line 1 forbids.

Every file is checked against the size the Hugging Face API reports and against its header line.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_REPO = "nguynn/cert-insider-threat-datasets"
CORE_PREFIX = "cmu_kilthub/r6.2"
ANSWERS_REPO = "jinmang2/cert_insider_threat"
LDAP_MONTHS = [
    "2009-12.csv",
    "2010-01.csv", "2010-02.csv", "2010-03.csv", "2010-04.csv", "2010-05.csv", "2010-06.csv",
    "2010-07.csv", "2010-08.csv", "2010-09.csv", "2010-10.csv", "2010-11.csv", "2010-12.csv",
    "2011-01.csv", "2011-02.csv", "2011-03.csv", "2011-04.csv", "2011-05.csv",
]
CORE_FILES = ["readme.txt", "license-exactdata.txt", "decoy_file.csv", *(f"LDAP/{m}" for m in LDAP_MONTHS)]
LARGE_FILES = ["device.csv", "logon.csv", "file.csv"]  # sequential, with resume
ANSWER_FILES = ["insiders.csv", "scenarios.txt", "readme.txt", "license.txt", *(f"r6.2-{n}.csv" for n in range(1, 6))]
HEADERS = {
    "logon.csv": "id,date,user,pc,activity",
    "device.csv": "id,date,user,pc,file_tree,activity",
    "file.csv": "id,date,user,pc,filename,activity,to_removable_media,from_removable_media",
    "decoy_file.csv": "decoy_filename,pc",
    "LDAP": "employee_name,user_id,email,role,projects,business_unit,functional_unit,department,team,supervisor",
}


def api_tree(repo: str, prefix: str, proxy: str | None) -> dict[str, int]:
    """`{path: size in bytes}` of every file under `prefix` (one API call per directory)."""
    out: dict[str, int] = {}

    def curl(url: str) -> bytes:
        cmd = ["curl.exe", "-sSL", "--retry", "3", "-m", "60"]
        if proxy:
            cmd += ["-x", proxy]
        return subprocess.run(cmd + [url], capture_output=True, check=True).stdout

    def walk(sub: str) -> None:
        items = json.loads(curl(f"https://huggingface.co/api/datasets/{repo}/tree/main/{sub}"))
        for item in items:
            if item["type"] == "directory":
                walk(item["path"])
            else:
                out[item["path"]] = int(item.get("size") or 0)

    walk(prefix)
    return out


def download(url: str, target: Path, *, proxy: str | None, token: str | None, expected: int | None, timeout: int, attempts: int = 12) -> None:
    """Resumable download (`curl -C -`), retried until the file is complete; then exact size check and a
    guard against HTML / gated pages. A file that already has the size the hub reports is not requested."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        size = target.stat().st_size if target.exists() else 0
        if expected is not None and size == expected:
            break
        cmd = ["curl.exe", "-sSL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-m", str(timeout), "-o", str(target), "-w", "%{http_code}"]
        if proxy:
            cmd += ["-x", proxy]
        if token:
            cmd += ["-H", f"Authorization: Bearer {token}"]
        try:
            res = subprocess.run(cmd + [url], capture_output=True, text=True)
            code = res.stdout.strip().rsplit("\n", 1)[-1]
        except OSError as exc:  # curl itself could not start
            res, code = None, str(exc)
        size = target.stat().st_size if target.exists() else 0
        if (res is None or res.returncode == 0) and code in ("200", "206", "416") and (expected is None or size == expected):
            break  # 416 = already complete
        if attempt == attempts:
            raise RuntimeError(f"{target.name}: incomplete after {attempts} attempts (rc={getattr(res, 'returncode', None)} http={code} {str(getattr(res, 'stderr', ''))[:200]})")
        print(f"  {target.name}: interrupted at {size:,} B, resuming (attempt {attempt + 1}/{attempts})", flush=True)
        time.sleep(3)
    size = target.stat().st_size if target.exists() else 0
    if not size:
        raise RuntimeError(f"{target.name}: empty file")
    if expected is not None and size != expected:
        raise RuntimeError(f"{target.name}: {size:,} bytes, the hub reports {expected:,}")
    with open(target, "rb") as handle:
        head = handle.read(256).lstrip().lower()
    if head.startswith((b"<!doctype", b"<html")) or b"access to this dataset" in head or b"unauthorized" in head[:64]:
        raise RuntimeError(f"{target.name}: HTML / gated page saved instead of data")
    print(f"  {target.relative_to(ROOT) if target.is_relative_to(ROOT) else target}: {size:,} B", flush=True)


def check_header(path: Path, prefix: str) -> None:
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        first = handle.readline().replace('"', "").strip()  # some tables quote every column name
    if not first.startswith(prefix):
        raise RuntimeError(f"unexpected header in {path}: {first[:120]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch CERT r6.2 control-plane tables + answer keys.")
    parser.add_argument("--dir", type=Path, default=ROOT / "datasets" / "cert_r6.2")
    parser.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY") or "http://127.0.0.1:7897", help="HTTP proxy for the hub (default: local 7897).")
    parser.add_argument("--skip-core", action="store_true", help="Only fetch the public answer keys.")
    args = parser.parse_args()
    proxy = args.proxy if args.proxy and args.proxy.lower() != "none" else None
    token = os.environ.get("HF_TOKEN", "").strip()
    base = args.dir

    print(f"[r6.2] answers -> {base / 'answers'} (public, proxy={proxy})", flush=True)
    sizes = api_tree(ANSWERS_REPO, "answers", proxy)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            pool.submit(
                download, f"https://huggingface.co/datasets/{ANSWERS_REPO}/resolve/main/answers/{name}",
                base / "answers" / name, proxy=proxy, token=None, expected=sizes.get(f"answers/{name}"), timeout=120,
            ): name
            for name in ANSWER_FILES
        }
        for future in as_completed(futures):
            future.result()

    if not args.skip_core:
        if not token:
            raise SystemExit("HF_TOKEN is missing: the core-table repository is gated (HTTP 401 without a token)")
        print(f"[r6.2] core tables -> {base} (gated repository, token of length {len(token)})", flush=True)
        sizes = api_tree(CORE_REPO, CORE_PREFIX, proxy)
        url = f"https://huggingface.co/datasets/{CORE_REPO}/resolve/main/{CORE_PREFIX}"
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(download, f"{url}/{rel}", base / rel, proxy=proxy, token=token, expected=sizes.get(f"{CORE_PREFIX}/{rel}"), timeout=300): rel
                for rel in CORE_FILES
            }
            for future in as_completed(futures):
                future.result()
        for name in LARGE_FILES:  # the big three one after another, each resumable
            print(f"[r6.2] {name} ({sizes.get(f'{CORE_PREFIX}/{name}', 0) / 1e6:,.0f} MB) ...", flush=True)
            download(f"{url}/{name}", base / name, proxy=proxy, token=token, expected=sizes.get(f"{CORE_PREFIX}/{name}"), timeout=3600)
        for name in ("logon.csv", "device.csv", "file.csv", "decoy_file.csv"):
            check_header(base / name, HEADERS[name])
        for month in LDAP_MONTHS:
            check_header(base / "LDAP" / month, HEADERS["LDAP"])

    total = sum(p.stat().st_size for p in base.rglob("*") if p.is_file())
    print(f"[r6.2] all files verified: {sum(1 for p in base.rglob('*') if p.is_file())} files, {total / 1e9:.2f} GB under {base}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
