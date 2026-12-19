#!/usr/bin/env python3
"""
02_construct_mismatch_index.py
------------------------------
Constructs worker-level and industry-quarter panel datasets from
`data/processed/services_panel.parquet`:
  1. Maps MoSPI `gen_edu_code` (1-13) to formal schooling years (`edu_years`).
  2. Deflates `nominal_wage` by `cpi_urban` (base 2012=100) to `real_wage` and
     `ln_real_wage`.
  3. Computes Realized Matches Education-Occupation Mismatch (`SMI^edu`) anchored
     to pre-GenAI (2018-2021) weighted mean and std per 3-digit NCO-2015:
     `z_edu`, `over_ed`, `under_ed`, `mismatched`.
  4. Computes O*NET Cosine-Distance Skill-Shift Index (`skill_shift_o`) between
     `onet_v23_Skills.txt` and `onet_v29_Skills.txt` (`IM * LV`), aggregated to
     3-digit NCO-2015 via split-adjusted 2019 OEWS weights.
  5. Aggregates to `plfs_industry_quarter_panel` with weighted `gini_wage`,
     `log_90_10`, `log_90_50`, `log_50_10`, `smi_edu`, `skill_shift_jt`, and
     `emp_share`.
  6. Enforces Gate 2 (finite `ln_real_wage`; `emp_share` sums to 1.00 per yq).
  7. Exports both `.parquet` and Stata 14+ `.dta` (`version=118`) for both panels.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

# Official MoSPI PLFS general education code -> formal schooling years
MOSPI_EDU_YEARS: Dict[int, float] = {
    1: 0.0,   # Not literate
    2: 1.0,   # Literate without formal schooling: EGS/NFEC/AEC
    3: 2.0,   # TLC
    4: 2.0,   # Others
    5: 3.0,   # Literate: below primary
    6: 5.0,   # Primary
    7: 8.0,   # Middle
    8: 10.0,  # Secondary
    9: 10.0,  # Secondary (legacy code safeguard)
    10: 12.0, # Higher secondary
    11: 13.0, # Diploma / certificate course
    12: 15.0, # Graduate
    13: 17.0, # Postgraduate and above
}


def weighted_quantile(values: np.ndarray, quantiles: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute exact weighted empirical quantiles for 1D arrays."""
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    cum_w = np.cumsum(w)
    cum_w = (cum_w - 0.5 * w) / cum_w[-1]
    return np.interp(quantiles, cum_w, v)


def weighted_gini(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted Gini coefficient for strictly positive real wages."""
    if len(values) < 2 or float(weights.sum()) <= 0:
        return 0.0
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    w_norm = w / w.sum()
    cum_w = np.cumsum(w_norm)
    cum_vw = np.cumsum(v * w_norm)
    total_vw = cum_vw[-1]
    if total_vw <= 0:
        return 0.0
    # Trapezoidal Lorenz area: Gini = 1 - 2 * Area_under_Lorenz
    cum_w_prev = np.concatenate(([0.0], cum_w[:-1]))
    cum_vw_prev = np.concatenate(([0.0], cum_vw[:-1]))
    lorenz_area = float(np.sum(0.5 * (cum_vw + cum_vw_prev) / total_vw * (cum_w - cum_w_prev)))
    return float(np.clip(1.0 - 2.0 * lorenz_area, 0.0, 1.0))


def compute_onet_skill_shift() -> pd.DataFrame:
    """
    Compute O*NET cosine-distance skill-shift index (`skill_shift_o`) between
    `onet_v23_Skills.txt` and `onet_v29_Skills.txt` using `IM * LV` skill vectors,
    aggregated from 6-digit SOC-2018 to 3-digit NCO-2015 via split-adjusted OEWS weights.
    """
    def _load_skill_matrix(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, sep="\t", dtype={"O*NET-SOC Code": str, "Element ID": str})
        df["soc_2018"] = df["O*NET-SOC Code"].str.strip().str[:7]
        df["Data Value"] = pd.to_numeric(df["Data Value"], errors="coerce")
        piv = df.pivot_table(
            index=["soc_2018", "Element ID"],
            columns="Scale ID",
            values="Data Value",
            aggfunc="mean",
        ).reset_index()
        piv["intensity"] = piv["IM"] * piv["LV"]
        mat = piv.pivot(index="soc_2018", columns="Element ID", values="intensity").fillna(0.0)
        return mat

    mat23 = _load_skill_matrix(RAW_DIR / "onet_v23_Skills.txt")
    mat29 = _load_skill_matrix(RAW_DIR / "onet_v29_Skills.txt")

    common_socs = mat23.index.intersection(mat29.index)
    common_skills = mat23.columns.intersection(mat29.columns)
    a = mat23.loc[common_socs, common_skills].to_numpy(dtype=float)
    b = mat29.loc[common_socs, common_skills].to_numpy(dtype=float)

    dot = np.sum(a * b, axis=1)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos_sim = np.where(norms > 0, dot / norms, 1.0)
    cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0)

    df_soc_shift = pd.DataFrame({"soc_2018": common_socs, "skill_shift_soc": cos_dist})

    # Aggregate 6-digit SOC-2018 -> 3-digit NCO-2015 via split-adjusted OEWS weights
    df_xwalk = pd.read_csv(
        RAW_DIR / "isco08_soc2018_xwalk.csv",
        dtype={"isco08_4d": str, "soc_2018": str},
    )
    df_oews = pd.read_csv(RAW_DIR / "bls_oews_2019_emp.csv", dtype={"soc_2018": str})
    df_xwalk["soc_2018"] = df_xwalk["soc_2018"].str.strip()
    df_xwalk["nco_3d"] = df_xwalk["isco08_4d"].str.strip().str.zfill(4).str[:3]
    df_oews["soc_2018"] = df_oews["soc_2018"].str.strip()

    df_xwalk["n_splits"] = df_xwalk.groupby("soc_2018")["isco08_4d"].transform("nunique")
    xw = df_xwalk.merge(df_oews, on="soc_2018", how="left").merge(
        df_soc_shift, on="soc_2018", how="inner"
    )
    xw["adj_emp"] = xw["tot_emp"].fillna(1.0) / xw["n_splits"]

    nco_shift = (
        xw.groupby("nco_3d", as_index=False)
        .apply(
            lambda g: pd.Series(
                {"skill_shift_o": float(np.average(g["skill_shift_soc"], weights=g["adj_emp"]))}
            ),
            include_groups=False,
        )
    )
    return nco_shift


def sanitize_for_stata(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure clean Stata 14+ (version=118) dtypes and ASCII strings."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object:
            out[col] = out[col].astype(str).str.encode("ascii", "ignore").str.decode("ascii")
        elif pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype(np.int8)
        elif pd.api.types.is_integer_dtype(out[col]):
            out[col] = out[col].astype(np.int32)
        elif pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].astype(np.float64)
    return out


def main() -> int:
    in_path = PROC_DIR / "services_panel.parquet"
    if not in_path.exists():
        raise FileNotFoundError(f"Missing {in_path}. Run 01_ingest_crosswalk.py first.")

    df = pd.read_parquet(in_path)

    # 1. Education mapping (MoSPI gen_edu_code 1-13 -> years of schooling)
    df["edu_years"] = df["gen_edu_code"].map(MOSPI_EDU_YEARS)
    if df["edu_years"].isna().any():
        n_na = int(df["edu_years"].isna().sum())
        print(f"[WARN] Dropping {n_na} rows with unmapped gen_edu_code.")
        df = df.loc[df["edu_years"].notna()].copy()

    # 2. Deflate nominal wages by CPI-Urban (base 2012=100)
    df_cpi = pd.read_csv(RAW_DIR / "cpi_urban.csv")
    df = df.merge(df_cpi[["year", "quarter", "cpi_urban"]], on=["year", "quarter"], how="left")
    if df["cpi_urban"].isna().any():
        raise RuntimeError("Missing CPI-Urban deflator for some (year, quarter) observations.")

    df["real_wage"] = df["nominal_wage"] / (df["cpi_urban"] / 100.0)
    df = df.loc[df["real_wage"] > 0].copy()
    df["ln_real_wage"] = np.log(df["real_wage"])

    # Time & panel identifiers
    df["yq"] = (df["year"] * 10 + df["quarter"]).astype(np.int32)
    df["yq_label"] = df["year"].astype(str) + "Q" + df["quarter"].astype(str)
    # Reference quarter 0 = 2022Q4 (ChatGPT release Nov 30, 2022)
    df["event_time"] = ((df["year"] - 2022) * 4 + (df["quarter"] - 4)).astype(np.int32)
    df["post_genai"] = (df["event_time"] > 0).astype(np.int32)
    df["occ_ind"] = df["nco_3d"].astype(str) + "_" + df["service_sector"].astype(str)
    df["age_sq"] = (df["age"].astype(np.float64) ** 2)

    # 3. Realized Matches Education-Occupation Mismatch (SMI^edu)
    # Anchored strictly to pre-GenAI baseline (2018-2021 when available, else all pre-2022Q4
    # event_time <= 0 quarters) weighted mean & std per 3-digit NCO-2015
    pre_df = df.loc[df["event_time"] <= 0].copy()
    if pre_df.empty:
        raise RuntimeError("No pre-GenAI (event_time <= 0) baseline rows found for SMI^edu anchor.")

    def _pre_edu_stats(g: pd.DataFrame) -> pd.Series:
        x = g["edu_years"].to_numpy(dtype=float)
        w = g["norm_weight"].to_numpy(dtype=float)
        mu = float(np.average(x, weights=w))
        var = float(np.average((x - mu) ** 2, weights=w))
        sd = float(np.sqrt(max(var, 0.25)))  # floor SD at 0.5 yrs to prevent div-by-zero in tiny NCOs
        return pd.Series({"pre_edu_mean": mu, "pre_edu_sd": sd})

    pre_stats = pre_df.groupby("nco_3d", as_index=False).apply(_pre_edu_stats, include_groups=False)
    sec_stats = pre_df.groupby("service_sector", as_index=False).apply(_pre_edu_stats, include_groups=False).rename(
        columns={"pre_edu_mean": "sec_edu_mean", "pre_edu_sd": "sec_edu_sd"}
    )
    df = df.merge(pre_stats, on="nco_3d", how="left").merge(sec_stats, on="service_sector", how="left")
    df["pre_edu_mean"] = df["pre_edu_mean"].fillna(df["sec_edu_mean"])
    df["pre_edu_sd"] = df["pre_edu_sd"].fillna(df["sec_edu_sd"])
    df = df.drop(columns=["sec_edu_mean", "sec_edu_sd"])

    df["z_edu"] = (df["edu_years"] - df["pre_edu_mean"]) / df["pre_edu_sd"]
    df["over_ed"] = (df["z_edu"] > 1.0).astype(np.int32)
    df["under_ed"] = (df["z_edu"] < -1.0).astype(np.int32)
    df["mismatched"] = ((df["over_ed"] == 1) | (df["under_ed"] == 1)).astype(np.int32)

    # 4. O*NET Cosine-Distance Skill-Shift Index (v23 -> v29)
    nco_shift = compute_onet_skill_shift()
    df = df.merge(nco_shift, on="nco_3d", how="left")
    df["skill_shift_o"] = df["skill_shift_o"].fillna(0.0)

    # Numeric factor IDs for Stata convenience
    df["sector_id"] = pd.Categorical(df["service_sector"]).codes.astype(np.int32) + 1
    df["occ_ind_id"] = pd.Categorical(df["occ_ind"]).codes.astype(np.int32) + 1
    df["nco_3d_id"] = pd.Categorical(df["nco_3d"]).codes.astype(np.int32) + 1

    # Re-normalize within-quarter weights
    df["norm_weight"] = df["norm_weight"] / df.groupby(["year", "quarter"])["norm_weight"].transform("sum")

    # 5. Aggregate to Industry-Quarter Panel (nic_2d x year x quarter)
    def _agg_industry_quarter(g: pd.DataFrame) -> pd.Series:
        w = g["norm_weight"].to_numpy(dtype=float)
        rw = g["real_wage"].to_numpy(dtype=float)
        lnw = g["ln_real_wage"].to_numpy(dtype=float)
        q10, q50, q90 = weighted_quantile(lnw, np.array([0.10, 0.50, 0.90]), w)
        return pd.Series(
            {
                "n_workers": int(len(g)),
                "emp_weight": float(w.sum()),
                "mean_ln_wage": float(np.average(lnw, weights=w)),
                "gini_wage": weighted_gini(rw, w),
                "log_90_10": float(q90 - q10),
                "log_90_50": float(q90 - q50),
                "log_50_10": float(q50 - q10),
                "smi_edu": float(np.average(g["mismatched"].to_numpy(dtype=float), weights=w)),
                "over_ed_share": float(np.average(g["over_ed"].to_numpy(dtype=float), weights=w)),
                "under_ed_share": float(np.average(g["under_ed"].to_numpy(dtype=float), weights=w)),
                "skill_shift_jt": float(np.average(g["skill_shift_o"].to_numpy(dtype=float), weights=w)),
                "ai_std_jt": float(np.average(g["ai_std"].to_numpy(dtype=float), weights=w)),
                "llm_beta_jt": float(np.average(g["llm_beta"].to_numpy(dtype=float), weights=w)),
            }
        )

    ind_panel = (
        df.groupby(["nic_2d", "service_sector", "year", "quarter", "yq", "event_time", "post_genai"], as_index=False)
        .apply(_agg_industry_quarter, include_groups=False)
    )
    ind_panel["emp_share"] = ind_panel["emp_weight"] / ind_panel.groupby(["year", "quarter"])["emp_weight"].transform("sum")

    # --- GATE 2: Finite log real wages & emp_share sums to 1.00 per (year, quarter) ---
    finite_ok = bool(np.isfinite(df["ln_real_wage"]).all())
    share_sums = ind_panel.groupby(["year", "quarter"])["emp_share"].sum()
    max_share_dev = float(np.abs(share_sums - 1.0).max())
    shares_ok = max_share_dev < 1e-6

    print(
        f"[GATE 2] Finite ln_real_wage: {finite_ok} ({len(df):,} rows) | "
        f"Max |sum(emp_share) - 1.0| across {len(share_sums)} quarters: {max_share_dev:.2e}"
    )
    if not finite_ok or not shares_ok:
        raise RuntimeError(
            f"GATE 2 FAILED: finite_ok={finite_ok}, max_share_dev={max_share_dev:.2e}"
        )
    print("[GATE 2] PASSED.")

    # Save Parquet & Stata 14+ (.dta, version=118)
    worker_pq = PROC_DIR / "plfs_worker_panel.parquet"
    worker_dta = PROC_DIR / "plfs_worker_panel.dta"
    ind_pq = PROC_DIR / "plfs_industry_quarter_panel.parquet"
    ind_dta = PROC_DIR / "plfs_industry_quarter_panel.dta"

    df.to_parquet(worker_pq, index=False)
    sanitize_for_stata(df).to_stata(worker_dta, version=118, write_index=False)

    ind_panel.to_parquet(ind_pq, index=False)
    sanitize_for_stata(ind_panel).to_stata(ind_dta, version=118, write_index=False)

    print(
        f"[02_construct_mismatch_index] Saved worker panel ({len(df):,} rows) & "
        f"industry-quarter panel ({len(ind_panel):,} rows) in both .parquet and .dta (v118)."
    )
    print(
        f"[02_construct_mismatch_index] Summary: mean SMI^edu={df['mismatched'].mean():.4f}, "
        f"mean O*NET skill_shift_o={df['skill_shift_o'].mean():.4f}, "
        f"mean log_90_10={ind_panel['log_90_10'].mean():.4f}, mean Gini={ind_panel['gini_wage'].mean():.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
