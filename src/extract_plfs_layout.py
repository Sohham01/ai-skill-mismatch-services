#!/usr/bin/env python3
"""
extract_plfs_layout.py
----------------------
CLI utility that reads MoSPI's `Data_LayoutPLFS_*.xlsx` Excel layout workbook,
auto-detects the person-level (`PERV1` / `PERFV`) worksheet and header row, and
prints a 1-indexed `(start_byte, length)` Python dictionary ready to paste into
`PLFS_LAYOUTS` in `src/01_ingest_crosswalk.py`.

Usage:
    python src/extract_plfs_layout.py path/to/Data_LayoutPLFS_2023_24.xlsx
"""

from __future__ import annotations

import argparse
import pprint
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import openpyxl

# Canonical field keys -> ordered regex patterns matching MoSPI Data_Layout descriptions
TARGET_FIELD_PATTERNS: Dict[str, List[str]] = {
    "quarter": [r"\bquarter\b", r"\bqtr\b"],
    "sector": [r"\bsector\b", r"rural.*urban"],
    "sex": [r"\bsex\b", r"\bgender\b"],
    "age": [r"\bage\b"],
    "gen_edu_code": [
        r"general\s*educ",
        r"education.*general",
        r"gen.*edu",
        r"highest.*education",
    ],
    "status_code": [
        r"principal.*status",
        r"usual\s*principal.*activity.*status",
        r"cws.*status",
        r"activity\s*status",
    ],
    "nic_5d": [
        r"nic[\s\-_]*(2008)?[\s\-_]*5",
        r"5[\s\-]*digit.*nic",
        r"industry.*nic",
        r"\bnic\b",
    ],
    "nco_3d": [
        r"nco[\s\-_]*(2015|2004)?[\s\-_]*3",
        r"3[\s\-]*digit.*nco",
        r"occupation.*nco",
        r"\bnco\b",
    ],
    "nominal_wage": [
        r"earning.*regular",
        r"regular.*wage",
        r"salary.*earning",
        r"wage.*salaried",
        r"earnings?\s*for\s*regular",
    ],
    "nss": [r"\bnss\b", r"subsample.*stratum"],
    "nsc": [r"\bnsc\b", r"combined.*stratum"],
    "mult": [r"\bmult\b", r"multiplier"],
}

SHEET_PATTERNS = [r"perv1", r"perfv", r"per_?v1", r"person", r"fv"]


def detect_person_sheet(wb: openpyxl.Workbook) -> str:
    """Locate the PERV1 / PERFV person-level layout sheet."""
    names = wb.sheetnames
    for pat in SHEET_PATTERNS:
        for name in names:
            if re.search(pat, name, re.IGNORECASE):
                return name
    return names[0]


def detect_header_row(
    rows: List[Tuple[object, ...]],
) -> Tuple[int, Dict[str, int]]:
    """
    Auto-detect the header row and map column indices for:
    item/description, field_name, start_byte, end_byte, length.
    """
    best_row = -1
    best_cols: Dict[str, int] = {}

    for r_idx, row in enumerate(rows[:40]):
        col_map: Dict[str, int] = {}
        for c_idx, cell in enumerate(row):
            if cell is None:
                continue
            txt = re.sub(r"\s+", " ", str(cell)).strip().lower()
            if not txt:
                continue
            if re.search(r"(byte.*start|start.*byte|from|start\s*pos|col.*start)", txt):
                col_map.setdefault("start", c_idx)
            elif re.search(r"(byte.*end|end.*byte|\bto\b|end\s*pos|col.*end)", txt):
                col_map.setdefault("end", c_idx)
            elif re.search(r"(length|width|size|bytes|no\.?\s*of\s*bytes)", txt):
                col_map.setdefault("length", c_idx)
            elif re.search(r"(full\s*name|description|item|variable\s*desc|particular)", txt):
                col_map.setdefault("desc", c_idx)
            elif re.search(r"(field|var|code|name)", txt):
                col_map.setdefault("name", c_idx)

        has_pos = "start" in col_map and ("length" in col_map or "end" in col_map)
        has_label = "desc" in col_map or "name" in col_map
        if has_pos and has_label:
            best_row = r_idx
            best_cols = col_map
            break

    if best_row == -1:
        raise ValueError(
            "Could not auto-detect header row with byte-position columns in worksheet."
        )
    return best_row, best_cols


def parse_byte_spec(
    row: Tuple[object, ...], cols: Dict[str, int]
) -> Optional[Tuple[int, int]]:
    """Extract 1-indexed (start_byte, length) from a layout row."""
    start_raw = row[cols["start"]] if "start" in cols and cols["start"] < len(row) else None
    if start_raw is None:
        return None
    start_str = str(start_raw).strip()

    # Handle combined range format like "102-106"
    m_range = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", start_str)
    if m_range:
        s_val, e_val = int(m_range.group(1)), int(m_range.group(2))
        return s_val, e_val - s_val + 1

    if not re.match(r"^\d+(\.0+)?$", start_str):
        return None
    start_byte = int(float(start_str))

    length: Optional[int] = None
    if "length" in cols and cols["length"] < len(row) and row[cols["length"]] is not None:
        l_str = str(row[cols["length"]]).strip()
        if re.match(r"^\d+(\.0+)?$", l_str):
            length = int(float(l_str))

    if length is None and "end" in cols and cols["end"] < len(row) and row[cols["end"]] is not None:
        e_str = str(row[cols["end"]]).strip()
        if re.match(r"^\d+(\.0+)?$", e_str):
            length = int(float(e_str)) - start_byte + 1

    if length is None or length <= 0:
        return None
    return start_byte, length


def extract_layout(xlsx_path: Path, sheet_name: Optional[str] = None) -> Dict[str, Tuple[int, int]]:
    """Parse a MoSPI Data_LayoutPLFS Excel workbook into a PLFS_LAYOUTS dictionary."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    target_sheet = sheet_name or detect_person_sheet(wb)
    ws = wb[target_sheet]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    header_idx, cols = detect_header_row(rows)
    print(f"# Detected sheet: '{target_sheet}' | Header row (1-indexed): {header_idx + 1}")
    print(f"# Column indices: {cols}")

    extracted: Dict[str, Tuple[int, int]] = {}
    for row in rows[header_idx + 1 :]:
        spec = parse_byte_spec(row, cols)
        if spec is None:
            continue
        label_parts = []
        for k in ("name", "desc"):
            if k in cols and cols[k] < len(row) and row[cols[k]] is not None:
                label_parts.append(str(row[cols[k]]).strip())
        combined_label = " ".join(label_parts)
        if not combined_label:
            continue

        for field_key, patterns in TARGET_FIELD_PATTERNS.items():
            if field_key in extracted:
                continue
            if any(re.search(pat, combined_label, re.IGNORECASE) for pat in patterns):
                extracted[field_key] = spec

    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-detect MoSPI PLFS fixed-width byte layout from Data_LayoutPLFS_*.xlsx."
    )
    parser.add_argument("xlsx_path", type=Path, help="Path to Data_LayoutPLFS_*.xlsx")
    parser.add_argument(
        "--sheet",
        type=str,
        default=None,
        help="Optional worksheet name override (defaults to auto-detected PERV1/PERFV).",
    )
    parser.add_argument(
        "--round-label",
        type=str,
        default="PLFS_ROUND",
        help="Key name for the printed PLFS_LAYOUTS dictionary entry.",
    )
    args = parser.parse_args()

    if not args.xlsx_path.exists():
        print(f"[ERROR] File not found: {args.xlsx_path}", file=sys.stderr)
        return 1

    layout = extract_layout(args.xlsx_path, sheet_name=args.sheet)
    missing = [k for k in TARGET_FIELD_PATTERNS if k not in layout]

    print(f"\nPLFS_LAYOUTS['{args.round_label}'] = {{")
    for k in TARGET_FIELD_PATTERNS:
        if k in layout:
            print(f"    '{k}': {layout[k]},")
        else:
            print(f"    # '{k}': None,  # TODO: verify manually in Excel")
    print("}")

    if missing:
        print(f"\n# [WARN] Unmatched fields ({len(missing)}): {', '.join(missing)}", file=sys.stderr)
    else:
        print("\n# [OK] All 12 canonical PLFS fields successfully matched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
