#!/usr/bin/env python3
"""Fetch and normalize the pinned PlanetLab 20110303 workload trace."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO = "Cloudslab/cloudsim"
COMMIT = "703cf19e37c3e588e2991e58fed5b583f51b4b43"
DEFAULT_TRACE_DATE = "20110303"
TARGET_VM_COUNT = 48
EXPECTED_TICKS = 288
CADENCE_SECONDS = 300
USER_AGENT = "ForeCastVM/1.0"


def trace_prefix_for(trace_date: str) -> str:
    return f"modules/cloudsim-examples/src/main/resources/workload/planetlab/{trace_date}/"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_eligible_paths(cache_dir: Path, trace_date: str = DEFAULT_TRACE_DATE) -> list[str]:
    tree_cache = cache_dir / "tree_20110303.json"
    if tree_cache.exists():
        tree_data = json.loads(tree_cache.read_text(encoding="utf-8"))
    else:
        url = f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"
        raw = http_get_bytes(url, timeout=60)
        tree_data = json.loads(raw.decode("utf-8"))
        if tree_data.get("truncated"):
            raise RuntimeError("GitHub git tree response was truncated; cannot guarantee deterministic selection.")
        tree_cache.parent.mkdir(parents=True, exist_ok=True)
        tree_cache.write_text(json.dumps(tree_data, indent=2), encoding="utf-8")

    prefix = trace_prefix_for(trace_date)
    eligible = sorted(
        entry["path"]
        for entry in tree_data.get("tree", [])
        if entry.get("type") == "blob" and entry.get("path", "").startswith(prefix)
    )
    if len(eligible) < TARGET_VM_COUNT:
        raise RuntimeError(
            f"Expected at least {TARGET_VM_COUNT} eligible PlanetLab files, found {len(eligible)}"
        )
    return eligible


def select_deterministic_paths(eligible: list[str], count: int = TARGET_VM_COUNT) -> list[str]:
    total = len(eligible)
    selected = []
    for i in range(count):
        idx = math.floor(i * total / count)
        selected.append(eligible[idx])
    if len(set(selected)) != count:
        raise RuntimeError("Deterministic selection produced duplicate files.")
    return selected


def download_one_file(repo_path: str, raw_dir: Path) -> tuple[str, Path, str]:
    filename = repo_path.rsplit("/", 1)[-1]
    local_path = raw_dir / filename
    if local_path.exists():
        data = local_path.read_bytes()
    else:
        encoded_path = urllib.parse.quote(repo_path, safe="/")
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{encoded_path}"
        data = http_get_bytes(url, timeout=30)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(data)
    return filename, local_path, sha256_bytes(data)


def parse_trace_file(path: Path) -> list[float]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() != ""]
    if len(lines) != EXPECTED_TICKS:
        raise ValueError(f"{path.name}: expected {EXPECTED_TICKS} observations, got {len(lines)}")
    values: list[float] = []
    for tick, text in enumerate(lines):
        val = float(text)
        if not math.isfinite(val) or val < 0.0 or val > 100.0:
            raise ValueError(f"{path.name} tick {tick}: invalid CPU percentage {text!r}")
        values.append(val / 100.0)
    return values


def fetch_and_normalize(
    out_csv: Path = Path("data/planetlab.csv"),
    out_manifest: Path = Path("data/planetlab.manifest.json"),
    cache_dir: Path = Path("data/raw/planetlab_20110303"),
    trace_date: str = DEFAULT_TRACE_DATE,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    eligible = fetch_eligible_paths(cache_dir.parent, trace_date=trace_date)
    selected_paths = select_deterministic_paths(eligible, TARGET_VM_COUNT)

    downloaded: list[tuple[int, str, Path, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        future_map = {
            pool.submit(download_one_file, repo_path, cache_dir): (vm_id, repo_path)
            for vm_id, repo_path in enumerate(selected_paths)
        }
        for fut in concurrent.futures.as_completed(future_map):
            vm_id, repo_path = future_map[fut]
            filename, local_path, digest = fut.result()
            downloaded.append((vm_id, repo_path, local_path, digest))

    downloaded.sort(key=lambda item: item[0])

    # Matrix [tick][vm_id]
    per_vm_series: dict[int, list[float]] = {}
    file_records: list[dict[str, Any]] = []
    for vm_id, repo_path, local_path, digest in downloaded:
        series = parse_trace_file(local_path)
        per_vm_series[vm_id] = series
        file_records.append(
            {
                "vm_id": vm_id,
                "filename": local_path.name,
                "repo_path": repo_path,
                "sha256": digest,
                "observations": len(series),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tick", "vm_id", "cpu_fraction"])
        for tick in range(EXPECTED_TICKS):
            for vm_id in range(TARGET_VM_COUNT):
                writer.writerow([tick, vm_id, f"{per_vm_series[vm_id][tick]:.4f}".rstrip("0").rstrip(".") or "0"])

    # Clean formatting: keep up to 4 decimals cleanly (percentages / 100 have at most 2 decimals normally, e.g. 0.17)
    # Rewrite precisely with clean decimal formatting
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tick", "vm_id", "cpu_fraction"])
        for tick in range(EXPECTED_TICKS):
            for vm_id in range(TARGET_VM_COUNT):
                writer.writerow([tick, vm_id, f"{per_vm_series[vm_id][tick]:.6g}"])

    csv_sha256 = sha256_file(out_csv)
    manifest: dict[str, Any] = {
        "dataset": f"PlanetLab {trace_date}",
        "source_repo": f"https://github.com/{REPO}",
        "source_commit": COMMIT,
        "trace_prefix": trace_prefix_for(trace_date),
        "cadence_seconds": CADENCE_SECONDS,
        "total_eligible_files": len(eligible),
        "selected_vm_count": TARGET_VM_COUNT,
        "ticks_per_vm": EXPECTED_TICKS,
        "total_observations": TARGET_VM_COUNT * EXPECTED_TICKS,
        "selection_formula": "floor(i * total_files / 48) for i in 0..47",
        "normalized_csv": str(out_csv).replace("\\", "/"),
        "normalized_csv_sha256": csv_sha256,
        "files": file_records,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and normalize pinned PlanetLab workload trace.")
    parser.add_argument("--date", default=DEFAULT_TRACE_DATE, help="PlanetLab trace date directory (default: 20110303)")
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--out-manifest", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    out_csv = args.out_csv or (Path("data/planetlab.csv") if args.date == DEFAULT_TRACE_DATE else Path(f"data/planetlab_{args.date}.csv"))
    out_manifest = args.out_manifest or (Path("data/planetlab.manifest.json") if args.date == DEFAULT_TRACE_DATE else Path(f"data/planetlab_{args.date}.manifest.json"))
    cache_dir = args.cache_dir or Path(f"data/raw/planetlab_{args.date}")

    manifest = fetch_and_normalize(out_csv, out_manifest, cache_dir, trace_date=args.date)
    print(
        f"Fetched {manifest['selected_vm_count']} VMs x {manifest['ticks_per_vm']} ticks "
        f"({manifest['total_observations']} rows) -> {manifest['normalized_csv']} "
        f"[sha256={manifest['normalized_csv_sha256'][:12]}...]"
    )


if __name__ == "__main__":
    main()
