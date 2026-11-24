import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = r"d:\project\zero_trust\datasets\cert_r5.2\answers"
REPO_API = "https://huggingface.co/api/datasets/jinmang2/cert_insider_threat/tree/main"
REPO_RAW = "https://huggingface.co/datasets/jinmang2/cert_insider_threat/resolve/main"
PROXY = "http://127.0.0.1:7897"

ROOT_FILES = [
    "answers/insiders.csv",
    "answers/scenarios.txt",
    "answers/readme.txt",
]
SCENARIO_DIRS = ["r5.2-1", "r5.2-2", "r5.2-3", "r5.2-4"]


def curl_get(url: str, use_proxy: bool = True) -> bytes:
    cmd = ["curl.exe", "-sL", "--retry", "3", "-m", "45"]
    if use_proxy:
        cmd.extend(["-x", PROXY])
    cmd.append(url)
    res = subprocess.run(cmd, capture_output=True, check=True)
    return res.stdout


def download_file(rel_path: str, local_path: str, use_proxy: bool = True) -> tuple[str, int]:
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    url = f"{REPO_RAW}/{rel_path}"
    content = curl_get(url, use_proxy=use_proxy)
    if not content or content.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html")):
        raise ValueError(f"Invalid or HTML response for {rel_path}")
    with open(local_path, "wb") as f:
        f.write(content)
    return rel_path, len(content)


def list_tree(sub_path: str, use_proxy: bool = True) -> list[str]:
    url = f"{REPO_API}/{sub_path}"
    raw = curl_get(url, use_proxy=use_proxy)
    items = json.loads(raw.decode("utf-8"))
    return [x["path"] for x in items if x.get("type") == "file" and x["path"].endswith(".csv")]


def main() -> None:
    tasks: list[tuple[str, str]] = []
    for rf in ROOT_FILES:
        tasks.append((rf, os.path.join(BASE_DIR, os.path.basename(rf))))

    use_proxy = True
    try:
        list_tree(f"answers/{SCENARIO_DIRS[0]}", use_proxy=True)
    except Exception as exc:
        print(f"Proxy check failed ({exc}), falling back to direct connection...")
        use_proxy = False

    for sc in SCENARIO_DIRS:
        files = list_tree(f"answers/{sc}", use_proxy=use_proxy)
        print(f"{sc}: {len(files)} csv files listed")
        for rel in files:
            tasks.append((rel, os.path.join(BASE_DIR, sc, os.path.basename(rel))))

    print(f"Total files to download: {len(tasks)}")
    failures: list[tuple[str, str]] = []
    downloaded = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        future_map = {
            pool.submit(download_file, rel, loc, use_proxy): (rel, loc)
            for rel, loc in tasks
        }
        for fut in as_completed(future_map):
            rel, _ = future_map[fut]
            try:
                _, size = fut.result()
                downloaded += 1
                if downloaded % 20 == 0 or downloaded == len(tasks):
                    print(f"Progress: {downloaded}/{len(tasks)} (last: {rel}, {size} B)")
            except Exception as exc:
                failures.append((rel, str(exc)))

    if failures:
        print("FAILURES:")
        for rel, err in failures:
            print(f"  {rel}: {err}")
        raise SystemExit(1)

    csv_count = 0
    for sc in SCENARIO_DIRS:
        sc_dir = os.path.join(BASE_DIR, sc)
        sc_files = [f for f in os.listdir(sc_dir) if f.endswith(".csv")]
        csv_count += len(sc_files)
        for fn in sc_files:
            fp = os.path.join(sc_dir, fn)
            if os.path.getsize(fp) == 0:
                raise RuntimeError(f"Empty file: {fp}")
    for rf in ROOT_FILES:
        fp = os.path.join(BASE_DIR, os.path.basename(rf))
        if not os.path.exists(fp) or os.path.getsize(fp) == 0:
            raise RuntimeError(f"Missing or empty root file: {fp}")
    print(f"Verified successfully: 3 root files + {csv_count} scenario CSV files.")


if __name__ == "__main__":
    main()
