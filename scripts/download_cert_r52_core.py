import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = r"d:\project\zero_trust\datasets\cert_r5.2"
BASE_URL = "https://huggingface.co/datasets/nguynn/cert-insider-threat-datasets/resolve/main/cmu_kilthub/r5.2"
PROXY = "http://127.0.0.1:7897"

LDAP_MONTHS = [
    "2009-12.csv",
    "2010-01.csv", "2010-02.csv", "2010-03.csv", "2010-04.csv",
    "2010-05.csv", "2010-06.csv", "2010-07.csv", "2010-08.csv",
    "2010-09.csv", "2010-10.csv", "2010-11.csv", "2010-12.csv",
    "2011-01.csv", "2011-02.csv", "2011-03.csv", "2011-04.csv",
    "2011-05.csv",
]

SMALL_FILES = ["readme.txt", "license.txt", "decoy_file.csv", "psychometric.csv"]
LARGE_FILES = [
    ("device.csv", 72.21 * 1024 * 1024),
    ("logon.csv", 118.16 * 1024 * 1024),
    ("file.csv", 389.0 * 1024 * 1024),
]


def download_one(rel_path: str, local_path: str, token: str, timeout: int = 600) -> tuple[str, int]:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    url = f"{BASE_URL}/{rel_path}"
    cmd = [
        "curl.exe",
        "-sSL",
        "--retry", "5",
        "--retry-delay", "3",
        "-C", "-",
        "-m", str(timeout),
        "-x", PROXY,
        "-H", f"Authorization: Bearer {token}",
        "-o", local_path,
        "-w", "%{http_code}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    http_code = res.stdout.strip()
    if res.returncode != 0 or http_code not in ("200", "206", "416"):
        err_msg = res.stderr.strip()[:200] if res.stderr else "unknown error"
        raise RuntimeError(f"Download failed for {rel_path}: rc={res.returncode}, http={http_code}, err={err_msg}")
    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
        raise RuntimeError(f"Empty or missing file after download: {local_path}")
    with open(local_path, "rb") as f:
        head = f.read(128).lstrip().lower()
    if head.startswith((b"<!doctype", b"<html", b"access to dataset")):
        raise RuntimeError(f"Invalid content (HTML/gated text) downloaded for {rel_path}")
    return rel_path, os.path.getsize(local_path)


def verify_header(path: str, expected_prefix: str) -> None:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()
    if not first_line.startswith(expected_prefix):
        raise RuntimeError(f"Unexpected header in {path}: {first_line[:100]}")


def main() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("ERROR: HF_TOKEN environment variable is missing.", file=sys.stderr)
        raise SystemExit(1)

    # 1. Small root files + 18 LDAP CSVs in parallel
    small_tasks = [(sf, os.path.join(BASE_DIR, sf)) for sf in SMALL_FILES]
    for m in LDAP_MONTHS:
        small_tasks.append((f"LDAP/{m}", os.path.join(BASE_DIR, "LDAP", m)))

    print(f"Downloading {len(small_tasks)} small/LDAP files...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(download_one, rel, loc, token, 90): rel for rel, loc in small_tasks}
        done = 0
        for fut in as_completed(futs):
            rel, sz = fut.result()
            done += 1
            if done % 6 == 0 or done == len(small_tasks):
                print(f"  Small/LDAP progress: {done}/{len(small_tasks)} (last: {rel}, {sz} B)")

    # 2. Large core CSVs sequentially with resume (-C -)
    for fname, expected_bytes in LARGE_FILES:
        loc = os.path.join(BASE_DIR, fname)
        print(f"Downloading {fname} (expected ~{expected_bytes / (1024*1024):.1f} MB)...")
        _, sz = download_one(fname, loc, token, timeout=1200)
        ratio = abs(sz - expected_bytes) / expected_bytes
        print(f"  Finished {fname}: {sz / (1024*1024):.2f} MB (diff={ratio*100:.2f}%)")
        if ratio > 0.05:
            raise RuntimeError(f"Size mismatch for {fname}: got {sz}, expected ~{expected_bytes}")

    # 3. Verify headers
    ldap_hdr = "employee_name,user_id,email,role,projects,business_unit,functional_unit,department,team,supervisor"
    for m in LDAP_MONTHS:
        verify_header(os.path.join(BASE_DIR, "LDAP", m), ldap_hdr)
    verify_header(os.path.join(BASE_DIR, "decoy_file.csv"), "decoy_filename,pc")
    verify_header(os.path.join(BASE_DIR, "device.csv"), "id,date,user,pc,file_tree,activity")
    verify_header(os.path.join(BASE_DIR, "logon.csv"), "id,date,user,pc,activity")
    verify_header(os.path.join(BASE_DIR, "file.csv"), "id,date,user,pc,filename,activity,to_removable_media,from_removable_media,content")
    print("ALL CORE CERT r5.2 FILES VERIFIED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
