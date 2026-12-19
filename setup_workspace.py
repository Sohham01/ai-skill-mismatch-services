#!/usr/bin/env python3
"""
setup_workspace.py
------------------
Ensures the full repository directory tree exists and downloads:
  1. Open-access core literature PDFs into `corpus/pdfs/`
  2. Open GitHub AI exposure datasets into `data/raw/`

Network/HTTP errors are logged gracefully without crashing so offline dry runs
and manual PDF additions work seamlessly.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent

REQUIRED_DIRS: List[str] = [
    "corpus/pdfs",
    "data/raw",
    "data/processed",
    "src",
    "stata",
    "outputs/figures",
    "outputs/tables",
    "paper",
]

OPEN_ACCESS_PDFS: List[Tuple[str, str]] = [
    (
        "LIT-01_Acemoglu_2025.pdf",
        "https://economics.mit.edu/sites/default/files/2024-05/The%20Simple%20Macroeconomics%20of%20AI.pdf",
    ),
    (
        "LIT-02_Acemoglu_Restrepo_2022.pdf",
        "https://economics.mit.edu/sites/default/files/2022-10/Tasks%20Automation%20and%20the%20Rise%20in%20US%20Wage%20Inequality.pdf",
    ),
    (
        "LIT-04_Eloundou_2024.pdf",
        "https://arxiv.org/pdf/2303.10130.pdf",
    ),
    (
        "LIT-05_Acemoglu_Autor_2022.pdf",
        "https://shapingwork.mit.edu/wp-content/uploads/2023/10/Paper_Artificial-Intelligence-and-Jobs-Evidence-from-Online-Vacancies.pdf",
    ),
    (
        "LIT-06_Brynjolfsson_2025.pdf",
        "https://www.nber.org/system/files/working_papers/w31161/w31161.pdf",
    ),
    (
        "LIT-08_Albanesi_2023.pdf",
        "https://www.ecb.europa.eu/pub/pdf/scpwps/ecb.wp2831~fabeeb6849.en.pdf",
    ),
]

RAW_DATA_FILES: List[Tuple[str, str]] = [
    (
        "eloundou_occ_level_raw.csv",
        "https://raw.githubusercontent.com/openai/GPTs-are-GPTs/main/data/occ_level.csv",
    ),
    (
        "AIOE_DataAppendix.xlsx",
        "https://raw.githubusercontent.com/AIOE-Data/AIOE/main/AIOE_DataAppendix.xlsx",
    ),
]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def ensure_directories() -> None:
    """Create all expected workspace directories if missing."""
    for rel in REQUIRED_DIRS:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)


def download_file(
    url: str,
    dest: Path,
    expect_pdf: bool = False,
    timeout: int = 45,
) -> Dict[str, object]:
    """Download a single file with graceful failure handling."""
    if dest.exists() and dest.stat().st_size > 0:
        if not expect_pdf or dest.read_bytes()[:4] == b"%PDF":
            return {
                "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "status": "SKIPPED_EXISTS",
                "bytes": dest.stat().st_size,
                "url": url,
            }

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = getattr(resp, "status", 200)
            data = resp.read()
        if not data:
            return {
                "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "status": "FAILED_EMPTY",
                "http_status": status_code,
                "url": url,
            }
        if expect_pdf and not data[:5].startswith(b"%PDF"):
            return {
                "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "status": "FAILED_NOT_PDF",
                "http_status": status_code,
                "bytes": len(data),
                "url": url,
            }
        dest.write_bytes(data)
        return {
            "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "status": "DOWNLOADED",
            "http_status": status_code,
            "bytes": len(data),
            "url": url,
        }
    except urllib.error.HTTPError as exc:
        return {
            "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "status": f"HTTP_{exc.code}",
            "error": str(exc.reason),
            "url": url,
        }
    except urllib.error.URLError as exc:
        return {
            "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "status": "NETWORK_ERROR",
            "error": str(exc.reason),
            "url": url,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "status": "ERROR",
            "error": str(exc),
            "url": url,
        }


def main() -> int:
    ensure_directories()
    print(f"[setup_workspace] Repository root: {ROOT}")

    results: List[Dict[str, object]] = []

    print("\n--- Open-Access Literature PDFs (corpus/pdfs/) ---")
    for fname, url in OPEN_ACCESS_PDFS:
        dest = ROOT / "corpus" / "pdfs" / fname
        res = download_file(url, dest, expect_pdf=True)
        results.append(res)
        detail = (
            f"({res.get('bytes', 0):,} bytes)"
            if "bytes" in res
            else f"-- {res.get('error', '')}"
        )
        print(f"  [{res['status']}] {res['file']} {detail}")

    print("\n--- Open GitHub Exposure Datasets (data/raw/) ---")
    for fname, url in RAW_DATA_FILES:
        dest = ROOT / "data" / "raw" / fname
        res = download_file(url, dest, expect_pdf=False)
        results.append(res)
        detail = (
            f"({res.get('bytes', 0):,} bytes)"
            if "bytes" in res
            else f"-- {res.get('error', '')}"
        )
        print(f"  [{res['status']}] {res['file']} {detail}")

    manifest_path = ROOT / "corpus" / "download_manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    ok_count = sum(
        1 for r in results if str(r["status"]) in {"DOWNLOADED", "SKIPPED_EXISTS"}
    )
    print(f"\n[setup_workspace] Summary: {ok_count}/{len(results)} files ready.")
    print(f"[setup_workspace] Manifest saved to {manifest_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
