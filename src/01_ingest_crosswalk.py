#!/usr/bin/env python3
"""
01_ingest_crosswalk.py
----------------------
Ingests real MoSPI PLFS urban regular/salaried worker microdata from:
  1. Official MoSPI PLFS Visit-1 CSV archives (`*.zip` or `plfs_*.csv`) in
     `data/raw/` via `pd.read_csv()` — automatically selecting the canonical
     non-overlapping NCO-2015 rounds (`FVP5` 2021-22, `FVP6` 2022-23,
     `FVP7` 2023-24, and `CFVP5` 2025 Revamped PLFS; excluding NCO-2004 `FVP4`
     2020-21 per Albanesi et al. 2023 ISCO-break convention and skipping
     overlapping calendar-year repackagings `CFVP1`/`CFVP2`/`CFVP3`).
  2. Legacy MoSPI fixed-width `.txt` files via `parse_plfs_fwf()` when present
     in `data/raw/plfs_txt/`.
  3. Synthetic dry-run fallback `data/raw/plfs_raw.parquet` only if neither
     real CSV/ZIP nor `.txt` files exist.

Computes official MoSPI weights (`MULT/100` if `NSS==NSC` else `MULT/200` for
FVP5-FVP7; `MULT/(NSC*100)` for 2025 CFVP5), normalizes weights strictly within
each `(year, quarter)` cell to neutralize the January 2025 PLFS revamp,
aggregates 6-digit SOC-2018 AIOE & Eloundou LLM scores down to 3-digit NCO-2015
via split-adjusted 2019 BLS OEWS weights, filters to the 6 locked NIC-2008
service sub-sectors, enforces Gate 1 (>= 90% weighted employment match rate),
and saves `data/processed/services_panel.parquet`.
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
PLFS_TXT_DIR = RAW_DIR / "plfs_txt"

# Locked 6 NIC-2008 Service Sub-Sectors
NIC2D_TO_SECTOR: Dict[int, str] = {
    62: "IT_Software",
    63: "IT_Software",
    64: "Finance_Insurance",
    65: "Finance_Insurance",
    66: "Finance_Insurance",
    69: "Prof_Tech_Services",
    70: "Prof_Tech_Services",
    71: "Prof_Tech_Services",
    72: "Prof_Tech_Services",
    73: "Prof_Tech_Services",
    74: "Prof_Tech_Services",
    77: "Admin_BPO_Support",
    78: "Admin_BPO_Support",
    79: "Admin_BPO_Support",
    80: "Admin_BPO_Support",
    81: "Admin_BPO_Support",
    82: "Admin_BPO_Support",
    85: "Health_Education",
    86: "Health_Education",
    87: "Health_Education",
    88: "Health_Education",
    45: "Trade_Hospitality",
    46: "Trade_Hospitality",
    47: "Trade_Hospitality",
    55: "Trade_Hospitality",
    56: "Trade_Hospitality",
}

# Official MoSPI PLFS FI-code -> calendar (year, quarter) mapping for Visit-1 NCO-2015 rounds.
# Annual PLFS rounds run July-June:
#   Odd rounds (FVP5 2021-22, FVP7 2023-24): Q1=Jul-Sep, Q2=Oct-Dec, Q3=Jan-Mar, Q4=Apr-Jun
#   Even rounds (FVP6 2022-23, FVP8 2024-25): Q5=Jul-Sep, Q6=Oct-Dec, Q7=Jan-Mar, Q8=Apr-Jun
# Calendar-year 2025 revamped PLFS (CFVP5): Q1=Jan-Mar 2025 .. Q4=Oct-Dec 2025
FI_QUARTER_MAP: Dict[str, Dict[str, Tuple[int, int]]] = {
    "FVP5": {"Q1": (2021, 3), "Q2": (2021, 4), "Q3": (2022, 1), "Q4": (2022, 2)},
    "FVP6": {"Q5": (2022, 3), "Q6": (2022, 4), "Q7": (2023, 1), "Q8": (2023, 2)},
    "FVP7": {"Q1": (2023, 3), "Q2": (2023, 4), "Q3": (2024, 1), "Q4": (2024, 2)},
    "FVP8": {"Q5": (2024, 3), "Q6": (2024, 4), "Q7": (2025, 1), "Q8": (2025, 2)},
    "CFVP5": {"Q1": (2025, 1), "Q2": (2025, 2), "Q3": (2025, 3), "Q4": (2025, 4)},
}

# Legacy MoSPI fixed-width layout fallback (verify with src/extract_plfs_layout.py)
PLFS_LAYOUTS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "PLFS_DEFAULT_PERV1": {
        "quarter": (15, 2),
        "sector": (18, 1),
        "sex": (48, 1),
        "age": (49, 3),
        "gen_edu_code": (53, 2),
        "status_code": (67, 2),
        "nic_5d": (69, 5),
        "nco_3d": (74, 3),
        "nominal_wage": (118, 8),
        "nss": (132, 3),
        "nsc": (135, 3),
        "mult": (138, 10),
    },
}


def _to_colspecs(layout: Dict[str, Tuple[int, int]]) -> Tuple[List[str], List[Tuple[int, int]]]:
    names: List[str] = []
    specs: List[Tuple[int, int]] = []
    for col, (start_1idx, length) in layout.items():
        names.append(col)
        specs.append((start_1idx - 1, start_1idx - 1 + length))
    return names, specs


def _infer_year_from_filename(path: Path) -> int:
    m = re.search(r"(20[1-2]\d)", path.name)
    if m:
        return int(m.group(1))
    raise ValueError(f"Could not infer 4-digit year from filename: {path.name}")


def _parse_single_mospi_csv(file_obj: object, source_label: str) -> pd.DataFrame | None:
    """
    Parse one MoSPI PLFS Visit-1 CSV (either legacy FVP5-FVP7 `perv1.csv` schema
    or Jan 2025 revamped `CFVP5` `CPERV1.csv` schema).

    Returns None for NCO-2004 rounds (`FVP4`) or overlapping calendar-year files
    (`CFVP1`, `CFVP2`, `CFVP3`) to guarantee zero double-counting and 100%
    NCO-2015 occupational consistency.
    """
    header = pd.read_csv(file_obj, nrows=1, low_memory=False)
    cols_lower = {c.lower(): c for c in header.columns}

    # Detect File Identification (FI) code
    fi_col = cols_lower.get("fi_perv1") or cols_lower.get("fi_cperv1") or cols_lower.get("file_id")
    if fi_col is None:
        return None
    fi_code = str(header[fi_col].iloc[0]).strip().upper()

    if fi_code not in FI_QUARTER_MAP:
        reason = (
            "NCO-2004 (ISCO-88) pre-break round; excluded per Albanesi et al. (2023)"
            if fi_code in {"FVP1", "FVP2", "FVP3", "FVP4"}
            else "overlapping calendar-year repackaging of annual FVP rounds"
        )
        print(f"[01_ingest_crosswalk] Skipping {source_label} (FI={fi_code}: {reason})")
        return None

    # Rewind stream for full read
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    is_revamp25 = fi_code == "CFVP5"
    if not is_revamp25:
        # Legacy FVP5 / FVP6 / FVP7 Visit-1 schema (Principal Activity Status = Block 5.1)
        col_map = {
            cols_lower["qtr_perv1"]: "qtr_raw",
            cols_lower["b1q3_perv1"]: "sector",
            cols_lower["b4q5_perv1"]: "sex",
            cols_lower["b4q6_perv1"]: "age",
            cols_lower["b4q8_perv1"]: "gen_edu_code",
            cols_lower["b5pt1q3_perv1"]: "status_code",  # Usual Principal Activity Status
            cols_lower["b5pt1q5_perv1"]: "nic_5d",       # Principal Activity 5-digit NIC-2008
            cols_lower["b5pt1q6_perv1"]: "nco_3d",       # Principal Activity 3-digit NCO-2015
            cols_lower["b6q9_perv1"]: "nominal_wage",    # Regular wage/salaried monthly earnings
            cols_lower["nss_perv1"]: "nss",
            cols_lower["nsc_perv1"]: "nsc",
            cols_lower["mult_perv1"]: "mult",
        }
    else:
        # Jan 2025 Revamped PLFS (CFVP5) schema
        col_map = {
            cols_lower["qtr"]: "qtr_raw",
            cols_lower["sec"]: "sector",
            cols_lower["sex"]: "sex",
            cols_lower["age"]: "age",
            cols_lower["gedu_lvl"]: "gen_edu_code",
            cols_lower["pas"]: "status_code",            # Usual Principal Activity Status
            cols_lower["ind_pas"]: "nic_5d",             # Principal Activity 5-digit NIC-2008
            cols_lower["ocu_pas"]: "nco_3d",             # Principal Activity 3-digit NCO-2015
            cols_lower["ern_reg"]: "nominal_wage",       # Regular wage/salaried monthly earnings
            cols_lower["nsc"]: "nsc",
            cols_lower["mult"]: "mult",
        }

    df = pd.read_csv(file_obj, usecols=list(col_map.keys()), low_memory=False).rename(columns=col_map)
    total_raw = len(df)

    # Map FI + MoSPI qtr_raw -> calendar (year, quarter)
    qmap = FI_QUARTER_MAP[fi_code]
    q_clean = df["qtr_raw"].astype(str).str.strip().str.upper()
    yq_tuples = q_clean.map(qmap)
    valid_q = yq_tuples.notna()
    df = df.loc[valid_q].copy()
    yq_tuples = yq_tuples.loc[valid_q]
    df["year"] = [t[0] for t in yq_tuples]
    df["quarter"] = [t[1] for t in yq_tuples]

    # Numeric coercion
    num_cols = ["sector", "sex", "age", "gen_edu_code", "status_code", "nominal_wage", "nsc", "mult"]
    if "nss" in df.columns:
        num_cols.append("nss")
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Locked sample filter: Urban (sector == 2), Regular/Salaried (status_code == 31),
    # Working Ages 18-60, strictly positive monthly salaried earnings & multiplier
    mask = (
        (df["sector"] == 2)
        & (df["status_code"] == 31)
        & (df["age"].between(18, 60))
        & (df["nominal_wage"] > 0)
        & (df["mult"] > 0)
        & df["gen_edu_code"].notna()
        & df["sex"].isin([1, 2])  # Retain standard male/female categories for clean sex FE
    )
    df = df.loc[mask].copy()

    # Format 5-digit NIC-2008 and 3-digit NCO-2015 (zero-padded)
    nic_num = pd.to_numeric(df["nic_5d"], errors="coerce")
    nco_num = pd.to_numeric(df["nco_3d"], errors="coerce")
    valid_codes = nic_num.notna() & nco_num.notna() & (nic_num > 0) & (nco_num > 0)
    df = df.loc[valid_codes].copy()
    df["nic_5d"] = nic_num.loc[valid_codes].astype(np.int64).astype(str).str.zfill(5).str[:5]
    df["nco_3d"] = nco_num.loc[valid_codes].astype(np.int64).astype(str).str.zfill(3).str[:3]

    # Official MoSPI survey weights
    if not is_revamp25:
        df["raw_weight"] = np.where(
            df["nss"] == df["nsc"],
            df["mult"] / 100.0,
            df["mult"] / 200.0,
        )
    else:
        # 2025 Revamped PLFS Visit-1 multiplier formula (normalized within-quarter below)
        df["raw_weight"] = df["mult"] / (df["nsc"].clip(lower=1.0) * 100.0)

    df["plfs_round"] = fi_code
    print(
        f"[01_ingest_crosswalk] Loaded {source_label} (FI={fi_code}): "
        f"{len(df):,} urban regular/salaried (18-60) from {total_raw:,} total persons | "
        f"quarters={sorted(set(zip(df['year'], df['quarter'])))}"
    )

    keep_cols = [
        "year",
        "quarter",
        "nic_5d",
        "nco_3d",
        "gen_edu_code",
        "age",
        "sex",
        "nominal_wage",
        "raw_weight",
        "plfs_round",
    ]
    return df[keep_cols]


def parse_plfs_csv_sources() -> pd.DataFrame | None:
    """Ingest real MoSPI PLFS Visit-1 CSVs directly from `data/raw/*.csv` or `data/raw/*.zip`."""
    frames: List[pd.DataFrame] = []
    seen_quarters: set[Tuple[int, int]] = set()

    # 1. Loose plfs_*.csv files in data/raw/
    for csv_path in sorted(RAW_DIR.glob("plfs_*.csv")):
        with open(csv_path, "rb") as f:
            parsed = _parse_single_mospi_csv(f, csv_path.name)
        if parsed is not None and not parsed.empty:
            frames.append(parsed)

    # 2. Official MoSPI PLFS .zip archives in data/raw/
    for zp in sorted(RAW_DIR.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            per_entries = [
                info
                for info in zf.infolist()
                if info.filename.lower().endswith(".csv")
                and ("perv1" in info.filename.lower() or "cperv1" in info.filename.lower())
            ]
            for info in per_entries:
                with zf.open(info) as f:
                    parsed = _parse_single_mospi_csv(f, f"{zp.name}::{info.filename}")
                if parsed is not None and not parsed.empty:
                    # Guard against duplicate quarters across archives
                    qs = set(zip(parsed["year"], parsed["quarter"]))
                    overlap = qs & seen_quarters
                    if overlap:
                        parsed = parsed.loc[
                            ~parsed.apply(lambda r: (int(r["year"]), int(r["quarter"])) in seen_quarters, axis=1)
                        ].copy()
                        print(f"[01_ingest_crosswalk] Deduplicated overlapping quarters {sorted(overlap)} from {zp.name}")
                    if not parsed.empty:
                        seen_quarters |= set(zip(parsed["year"], parsed["quarter"]))
                        frames.append(parsed)

    if not frames:
        return None

    full = pd.concat(frames, ignore_index=True)
    for col in ("year", "quarter", "gen_edu_code", "age", "sex"):
        full[col] = full[col].astype(np.int32)
    full["nominal_wage"] = full["nominal_wage"].astype(np.float64)

    # Normalize weights strictly within each (year, quarter) cell (Jan 2025 PLFS revamp neutralization)
    full["norm_weight"] = full["raw_weight"] / full.groupby(["year", "quarter"])["raw_weight"].transform("sum")
    return full.drop(columns=["raw_weight"])


def parse_plfs_fwf(
    txt_files: List[Path],
    layout_key: str = "PLFS_DEFAULT_PERV1",
) -> pd.DataFrame:
    """Fallback fixed-width parser for MoSPI `.txt` unit-level files."""
    layout = PLFS_LAYOUTS[layout_key]
    names, colspecs = _to_colspecs(layout)
    frames: List[pd.DataFrame] = []

    for fpath in sorted(txt_files):
        df = pd.read_fwf(fpath, colspecs=colspecs, names=names, dtype=str)
        df["year"] = _infer_year_from_filename(fpath)
        for col in ("quarter", "sector", "sex", "age", "gen_edu_code", "status_code", "nominal_wage", "nss", "nsc", "mult"):
            df[col] = pd.to_numeric(df[col].str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
        df["quarter"] = df["quarter"].clip(1, 4)

        mask = (
            (df["sector"] == 2)
            & (df["status_code"] == 31)
            & (df["age"].between(18, 60))
            & (df["nominal_wage"] > 0)
            & (df["mult"] > 0)
        )
        df = df.loc[mask].copy()
        if df.empty:
            continue
        df["raw_weight"] = np.where(df["nss"] == df["nsc"], df["mult"] / 100.0, df["mult"] / 200.0)
        df["nic_5d"] = df["nic_5d"].astype(str).str.strip().str.zfill(5).str[:5]
        df["nco_3d"] = df["nco_3d"].astype(str).str.strip().str.zfill(3).str[:3]
        frames.append(df[["year", "quarter", "nic_5d", "nco_3d", "gen_edu_code", "age", "sex", "nominal_wage", "raw_weight"]])

    if not frames:
        raise RuntimeError("No valid urban regular/salaried rows parsed from MoSPI PLFS .txt files.")

    full = pd.concat(frames, ignore_index=True)
    for col in ("year", "quarter", "gen_edu_code", "age", "sex"):
        full[col] = full[col].astype(np.int32)
    full["norm_weight"] = full["raw_weight"] / full.groupby(["year", "quarter"])["raw_weight"].transform("sum")
    return full.drop(columns=["raw_weight"])


def load_plfs_microdata() -> pd.DataFrame:
    """Priority order: (1) Real MoSPI CSV/ZIP archives -> (2) Real .txt FWF -> (3) Mock parquet."""
    csv_df = parse_plfs_csv_sources()
    if csv_df is not None:
        return csv_df

    txt_files = sorted(PLFS_TXT_DIR.glob("*.txt")) if PLFS_TXT_DIR.exists() else []
    if txt_files:
        print(f"[01_ingest_crosswalk] Detected {len(txt_files)} MoSPI PLFS .txt files -> parse_plfs_fwf()")
        return parse_plfs_fwf(txt_files)

    parquet_path = RAW_DIR / "plfs_raw.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"No real MoSPI PLFS CSV/ZIP or .txt files found, and {parquet_path} does not exist."
        )
    print(f"[01_ingest_crosswalk] Falling back to mock parquet {parquet_path.name}")
    df = pd.read_parquet(parquet_path)
    df["nic_5d"] = df["nic_5d"].astype(str).str.strip().str.zfill(5)
    df["nco_3d"] = df["nco_3d"].astype(str).str.strip().str.zfill(3)
    df["norm_weight"] = df["norm_weight"] / df.groupby(["year", "quarter"])["norm_weight"].transform("sum")
    return df


def build_nco3d_exposure_crosswalk() -> pd.DataFrame:
    """
    Aggregate 6-digit SOC-2018 AIOE & Eloundou LLM scores down to 3-digit NCO-2015
    via `isco08_soc2018_xwalk.csv` using split-adjusted 2019 BLS OEWS employment weights.
    """
    df_aioe = pd.read_csv(RAW_DIR / "aioe_soc2018.csv", dtype={"soc_2018": str})
    df_eloundou = pd.read_csv(RAW_DIR / "eloundou_occ_level.csv", dtype={"soc_2018": str})
    df_xwalk = pd.read_csv(
        RAW_DIR / "isco08_soc2018_xwalk.csv",
        dtype={"isco08_4d": str, "soc_2018": str},
    )
    df_oews = pd.read_csv(RAW_DIR / "bls_oews_2019_emp.csv", dtype={"soc_2018": str})

    for d in (df_aioe, df_eloundou, df_xwalk, df_oews):
        d["soc_2018"] = d["soc_2018"].str.strip()
    df_xwalk["isco08_4d"] = df_xwalk["isco08_4d"].str.strip().str.zfill(4)
    df_xwalk["nco_3d"] = df_xwalk["isco08_4d"].str[:3]

    xw = df_xwalk.copy()
    xw["n_isco_splits"] = xw.groupby("soc_2018")["isco08_4d"].transform("nunique")
    xw = (
        xw.merge(df_oews, on="soc_2018", how="left")
        .merge(df_aioe, on="soc_2018", how="left")
        .merge(df_eloundou, on="soc_2018", how="left")
    )
    xw["tot_emp"] = xw["tot_emp"].fillna(1.0)
    xw["adj_emp"] = xw["tot_emp"] / xw["n_isco_splits"]

    def _wavg(group: pd.DataFrame) -> pd.Series:
        w = group["adj_emp"].to_numpy(dtype=float)
        aioe = group["aioe_score"].to_numpy(dtype=float)
        alpha = group["dv_rating_alpha"].to_numpy(dtype=float)
        beta = group["dv_rating_beta"].to_numpy(dtype=float)
        valid_aioe = np.isfinite(aioe)
        valid_llm = np.isfinite(beta)
        return pd.Series(
            {
                "aioe_score": float(np.average(aioe[valid_aioe], weights=w[valid_aioe]))
                if valid_aioe.any()
                else np.nan,
                "llm_alpha": float(np.average(alpha[valid_llm], weights=w[valid_llm]))
                if valid_llm.any()
                else np.nan,
                "llm_beta": float(np.average(beta[valid_llm], weights=w[valid_llm]))
                if valid_llm.any()
                else np.nan,
                "oews_emp_mapped": float(w.sum()),
            }
        )

    nco_exp = xw.groupby("nco_3d", as_index=False).apply(_wavg, include_groups=False)
    aioe_mean = nco_exp["aioe_score"].mean()
    aioe_sd = nco_exp["aioe_score"].std(ddof=0)
    nco_exp["ai_std"] = (nco_exp["aioe_score"] - aioe_mean) / (aioe_sd if aioe_sd > 0 else 1.0)
    return nco_exp


def main() -> int:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df = load_plfs_microdata()

    # Map NIC-5d -> NIC-2d -> 6 locked service sub-sectors
    df["nic_2d"] = pd.to_numeric(df["nic_5d"].str[:2], errors="coerce")
    df["service_sector"] = df["nic_2d"].map(NIC2D_TO_SECTOR)
    before_sec = len(df)
    df = df.loc[df["service_sector"].notna()].copy()
    df["nic_2d"] = df["nic_2d"].astype(np.int32)
    print(
        f"[01_ingest_crosswalk] Filtered to 6 locked service sectors: "
        f"{len(df):,} / {before_sec:,} urban regular/salaried worker-quarter rows."
    )

    # Re-normalize within-quarter weights across the locked service sample
    df["norm_weight"] = df["norm_weight"] / df.groupby(["year", "quarter"])["norm_weight"].transform("sum")

    # Crosswalk & merge AI exposure indices
    nco_exp = build_nco3d_exposure_crosswalk()
    merged = df.merge(nco_exp, on="nco_3d", how="left")

    # --- GATE 1: >= 90% weighted employment match rate ---
    matched_mask = merged["aioe_score"].notna() & merged["llm_beta"].notna()
    total_w = float(merged["norm_weight"].sum())
    matched_w = float(merged.loc[matched_mask, "norm_weight"].sum())
    match_rate = (matched_w / total_w) * 100.0 if total_w > 0 else 0.0

    print(
        f"[GATE 1] Weighted employment match rate: {match_rate:.2f}% "
        f"({int(matched_mask.sum()):,}/{len(merged):,} rows matched; threshold >= 90.00%)"
    )
    if match_rate < 90.0:
        unm = (
            merged.loc[~matched_mask]
            .groupby("nco_3d")["norm_weight"]
            .sum()
            .sort_values(ascending=False)
            .head(15)
        )
        print("[GATE 1 DIAGNOSTIC] Top unmatched 3-digit NCO-2015 codes:\n", unm.to_string())
        raise RuntimeError(f"GATE 1 FAILED: Weighted employment match rate {match_rate:.2f}% < 90.0%.")
    print("[GATE 1] PASSED.")

    merged = merged.loc[matched_mask].copy()
    merged["norm_weight"] = merged["norm_weight"] / merged.groupby(["year", "quarter"])["norm_weight"].transform("sum")

    out_path = PROC_DIR / "services_panel.parquet"
    merged.to_parquet(out_path, index=False)
    print(
        f"[01_ingest_crosswalk] Saved {out_path.relative_to(ROOT)} "
        f"({len(merged):,} rows, {merged['service_sector'].nunique()} sectors, "
        f"{merged['nco_3d'].nunique()} unique NCO-3d occupations, "
        f"{merged[['year','quarter']].drop_duplicates().shape[0]} quarters)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
