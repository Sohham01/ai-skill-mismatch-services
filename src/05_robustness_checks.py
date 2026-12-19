#!/usr/bin/env python3
"""
05_robustness_checks.py
-----------------------
Executes 3 core robustness & heterogeneity checks grounded in the literature:
  (a) 2020Q4 Placebo Shock on the pre-2022Q4 sample (2018Q1-2022Q3) across
      `smi_edu`, `ln_emp`, and `mean_ln_wage`.
  (b) 1% Winsorized Real Wage check (Albanesi et al. 2023 convention) on both
      occupation-sector cells and worker-level microdata.
  (c) Entry-Level (ages 20-29) vs. Mid-Career (ages 30-49) Age-Cohort
      Heterogeneity (Deming & Noray 2020; Brynjolfsson, Li & Raymond 2025).

Exports:
  - `outputs/tables/tab_robustness_placebo_winsor.tex`
  - `outputs/tables/tab_robustness_age_cohorts.tex`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import pyfixest as pf

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"


def stars(pval: float) -> str:
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def build_cell_panel(df: pd.DataFrame, wage_col: str = "ln_real_wage") -> pd.DataFrame:
    """Aggregate worker microdata to (occ_ind, service_sector, year, quarter) cell panel."""
    def _agg(g: pd.DataFrame) -> pd.Series:
        w = g["norm_weight"].to_numpy(dtype=float)
        emp = float(w.sum())
        return pd.Series(
            {
                "ln_emp": float(np.log(max(emp, 1e-12))),
                "smi_edu": float(np.average(g["mismatched"].to_numpy(dtype=float), weights=w)),
                "mean_ln_wage": float(np.average(g[wage_col].to_numpy(dtype=float), weights=w)),
                "ai_std": float(g["ai_std"].iloc[0]),
            }
        )

    panel = (
        df.groupby(["occ_ind", "service_sector", "year", "quarter", "yq", "event_time", "post_genai"], as_index=False)
        .apply(_agg, include_groups=False)
    )
    panel["post_ai"] = panel["post_genai"] * panel["ai_std"]
    emp_w = (
        df.loc[df["event_time"] <= 0]
        .groupby(["occ_ind", "year", "quarter"])["norm_weight"]
        .sum()
        .groupby("occ_ind")
        .mean()
        .rename("pre_emp_weight")
    )
    panel = panel.merge(emp_w, on="occ_ind", how="left")
    panel["pre_emp_weight"] = panel["pre_emp_weight"].fillna(panel["pre_emp_weight"].mean())
    return panel


def run_placebo_and_winsor(worker_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Run (a) pre-GenAI placebo shock (2020Q4 or pre-period midpoint) and (b) 1% winsorized wage check."""
    res: Dict[str, Dict[str, float]] = {}

    # (a) Placebo Shock on pre-2022Q4 sample (event_time < 0)
    cell_base = build_cell_panel(worker_df, wage_col="ln_real_wage")
    pre_cells = cell_base.loc[cell_base["event_time"] < 0].copy()
    pre_yqs = sorted(pre_cells["yq"].unique().tolist())
    # Use 2020Q4 when quarters prior to 2020Q4 exist; otherwise split at pre-period midpoint
    if min(pre_yqs) < 20204 < max(pre_yqs):
        placebo_cutoff = 20204
    else:
        placebo_cutoff = pre_yqs[len(pre_yqs) // 2]
    print(f"  [Placebo Config] Pre-2022Q4 quarters={pre_yqs} -> placebo cutoff yq >= {placebo_cutoff}")
    pre_cells["placebo_post"] = (pre_cells["yq"] >= placebo_cutoff).astype(np.int32)
    pre_cells["placebo_ai"] = pre_cells["placebo_post"] * pre_cells["ai_std"]

    for col in ("smi_edu", "ln_emp", "mean_ln_wage"):
        fit = pf.feols(
            f"{col} ~ placebo_ai | occ_ind + service_sector:yq",
            data=pre_cells,
            weights="pre_emp_weight",
            vcov={"CRV1": "occ_ind"},
        )
        res[f"placebo_{col}"] = {
            "coef": float(fit.coef()["placebo_ai"]),
            "se": float(fit.se()["placebo_ai"]),
            "pval": float(fit.pvalue()["placebo_ai"]),
            "nobs": float(fit._N),
            "r2": float(fit._r2),
        }
        r = res[f"placebo_{col}"]
        print(
            f"  [Placebo 2020Q4 | {col}] beta = {r['coef']:.4f} "
            f"(SE = {r['se']:.4f}, p = {r['pval']:.4f}, N = {int(r['nobs'])})"
        )

    # (b) 1% / 99% Winsorized real wages within each quarter
    df_w = worker_df.copy()
    p01 = df_w.groupby(["year", "quarter"])["real_wage"].transform(lambda s: s.quantile(0.01))
    p99 = df_w.groupby(["year", "quarter"])["real_wage"].transform(lambda s: s.quantile(0.99))
    df_w["real_wage_w"] = df_w["real_wage"].clip(lower=p01, upper=p99)
    df_w["ln_real_wage_w"] = np.log(df_w["real_wage_w"])
    df_w["post_ai"] = df_w["post_genai"] * df_w["ai_std"]

    # Cell-level winsorized DiD
    cell_w = build_cell_panel(df_w, wage_col="ln_real_wage_w")
    fit_cell_w = pf.feols(
        "mean_ln_wage ~ post_ai | occ_ind + service_sector:yq",
        data=cell_w,
        weights="pre_emp_weight",
        vcov={"CRV1": "occ_ind"},
    )
    res["winsor_cell_wage"] = {
        "coef": float(fit_cell_w.coef()["post_ai"]),
        "se": float(fit_cell_w.se()["post_ai"]),
        "pval": float(fit_cell_w.pvalue()["post_ai"]),
        "nobs": float(fit_cell_w._N),
        "r2": float(fit_cell_w._r2),
    }

    # Worker-level baseline vs. winsorized DiD
    for key, dep in [("baseline_worker_wage", "ln_real_wage"), ("winsor_worker_wage", "ln_real_wage_w")]:
        fit_w = pf.feols(
            f"{dep} ~ post_ai + age + age_sq + edu_years + C(sex) | occ_ind + service_sector:yq",
            data=df_w,
            weights="norm_weight",
            vcov={"CRV1": "occ_ind"},
        )
        res[key] = {
            "coef": float(fit_w.coef()["post_ai"]),
            "se": float(fit_w.se()["post_ai"]),
            "pval": float(fit_w.pvalue()["post_ai"]),
            "nobs": float(fit_w._N),
            "r2": float(fit_w._r2),
        }
        r = res[key]
        print(
            f"  [Winsor Check | {key}] beta = {r['coef']:.4f} "
            f"(SE = {r['se']:.4f}, p = {r['pval']:.4f}, N = {int(r['nobs'])})"
        )

    res["_meta"] = {
        "placebo_cutoff": float(placebo_cutoff),
        "pre_min_yq": float(min(pre_yqs)),
        "pre_max_yq": float(max(pre_yqs)),
        "full_min_yq": float(cell_base["yq"].min()),
        "full_max_yq": float(cell_base["yq"].max()),
    }
    return res


def run_age_cohort_heterogeneity(worker_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Estimate Entry-Level (ages 20-29) vs. Mid-Career (ages 30-49) heterogeneity
    on `mismatched` (SMI^edu) and `ln_real_wage`, plus pooled triple-interaction test.
    """
    df = worker_df.copy()
    df["post_ai"] = df["post_genai"] * df["ai_std"]

    entry_df = df.loc[df["age"].between(20, 29)].copy()
    mid_df = df.loc[df["age"].between(30, 49)].copy()
    pooled_df = df.loc[df["age"].between(20, 49)].copy()
    pooled_df["is_entry"] = (pooled_df["age"].between(20, 29)).astype(np.int32)
    pooled_df["post_ai_entry"] = pooled_df["post_ai"] * pooled_df["is_entry"]
    pooled_df["post_entry"] = pooled_df["post_genai"] * pooled_df["is_entry"]
    pooled_df["ai_entry"] = pooled_df["ai_std"] * pooled_df["is_entry"]

    res: Dict[str, Dict[str, float]] = {}

    for dep in ("mismatched", "ln_real_wage"):
        for label, sub in [("entry", entry_df), ("mid", mid_df)]:
            fit = pf.feols(
                f"{dep} ~ post_ai + age + age_sq + edu_years + C(sex) | occ_ind + service_sector:yq",
                data=sub,
                weights="norm_weight",
                vcov={"CRV1": "occ_ind"},
            )
            key = f"{dep}_{label}"
            res[key] = {
                "coef": float(fit.coef()["post_ai"]),
                "se": float(fit.se()["post_ai"]),
                "pval": float(fit.pvalue()["post_ai"]),
                "nobs": float(fit._N),
                "r2": float(fit._r2),
            }
            r = res[key]
            print(
                f"  [Age Cohort | {dep} | {label}] beta = {r['coef']:.4f} "
                f"(SE = {r['se']:.4f}, p = {r['pval']:.4f}, N = {int(r['nobs'])})"
            )

        # Pooled difference-in-difference-in-differences (Entry vs Mid-Career)
        fit_ddd = pf.feols(
            f"{dep} ~ post_ai + post_ai_entry + is_entry + post_entry + ai_entry + age + age_sq + edu_years + C(sex) "
            "| occ_ind + service_sector:yq",
            data=pooled_df,
            weights="norm_weight",
            vcov={"CRV1": "occ_ind"},
        )
        res[f"{dep}_ddd"] = {
            "coef": float(fit_ddd.coef()["post_ai"]),
            "se": float(fit_ddd.se()["post_ai"]),
            "pval": float(fit_ddd.pvalue()["post_ai"]),
            "diff_coef": float(fit_ddd.coef()["post_ai_entry"]),
            "diff_se": float(fit_ddd.se()["post_ai_entry"]),
            "diff_pval": float(fit_ddd.pvalue()["post_ai_entry"]),
            "nobs": float(fit_ddd._N),
            "r2": float(fit_ddd._r2),
        }
        rd = res[f"{dep}_ddd"]
        print(
            f"  [Age DDD | {dep}] Entry - Mid diff = {rd['diff_coef']:+.4f} "
            f"(SE = {rd['diff_se']:.4f}, p = {rd['diff_pval']:.4f})"
        )

    return res


def _fmt_yq(yq_num: float) -> str:
    val = int(round(yq_num))
    return f"{val // 10 % 100:02d}Q{val % 10}"


def export_placebo_winsor_table(res: Dict[str, Dict[str, float]], out_path: Path) -> None:
    """Export Table 3 (`tab_robustness_placebo_winsor.tex`)."""
    cols = [
        "placebo_smi_edu",
        "placebo_ln_emp",
        "placebo_mean_ln_wage",
        "winsor_cell_wage",
        "baseline_worker_wage",
        "winsor_worker_wage",
    ]
    meta = res.get("_meta", {})
    p_cut = int(round(meta.get("placebo_cutoff", 20204)))
    p_cut_lbl = f"{p_cut // 10}Q{p_cut % 10}"
    pre_span = f"{_fmt_yq(meta.get('pre_min_yq', 20181))}--{_fmt_yq(meta.get('pre_max_yq', 20223))}"
    full_span = f"{_fmt_yq(meta.get('full_min_yq', 20181))}--{_fmt_yq(meta.get('full_max_yq', 20254))}"

    coef_str = " & ".join(f"{res[c]['coef']:.4f}{stars(res[c]['pval'])}" for c in cols)
    se_str = " & ".join(f"({res[c]['se']:.4f})" for c in cols)
    n_str = " & ".join(f"{int(res[c]['nobs']):,}" for c in cols)
    r2_str = " & ".join(f"{res[c]['r2']:.3f}" for c in cols)

    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        rf" & \multicolumn{{3}}{{c}}{{Panel A: {p_cut_lbl} Placebo (Pre-2022Q4 Sample)}} & \multicolumn{{3}}{{c}}{{Panel B: 1\% Winsorized Real Wages ({full_span})}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r" & (1) $\text{SMI}^{\text{edu}}$ & (2) $\ln \text{Emp}$ & (3) $\overline{\ln w}$ & (4) Cell $\overline{\ln w}^W$ & (5) Worker $\ln w$ & (6) Worker $\ln w^W$ \\",
        r"\midrule",
        r"$\text{Shock}_t \times \text{AI\_Std}_o$ & " + coef_str + r" \\",
        r" & " + se_str + r" \\",
        r"\midrule",
        rf"Sample Period & {pre_span} & {pre_span} & {pre_span} & {full_span} & {full_span} & {full_span} \\",
        r"Demographic Controls & No & No & No & No & Yes & Yes \\",
        r"Occ $\times$ Sector \& Sector $\times$ Qtr FE & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"Observations & " + n_str + r" \\",
        r"$R^2$ & " + r2_str + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_age_cohort_table(res: Dict[str, Dict[str, float]], out_path: Path) -> None:
    """Export Table 4 (`tab_robustness_age_cohorts.tex`)."""
    cols = [
        "mismatched_entry",
        "mismatched_mid",
        "mismatched_ddd",
        "ln_real_wage_entry",
        "ln_real_wage_mid",
        "ln_real_wage_ddd",
    ]

    post_c = " & ".join(f"{res[c]['coef']:.4f}{stars(res[c]['pval'])}" for c in cols)
    post_s = " & ".join(f"({res[c]['se']:.4f})" for c in cols)

    diff_c = []
    diff_s = []
    for c in cols:
        if c.endswith("_ddd"):
            diff_c.append(f"{res[c]['diff_coef']:.4f}{stars(res[c]['diff_pval'])}")
            diff_s.append(f"({res[c]['diff_se']:.4f})")
        else:
            diff_c.append("---")
            diff_s.append("")

    n_str = " & ".join(f"{int(res[c]['nobs']):,}" for c in cols)
    r2_str = " & ".join(f"{res[c]['r2']:.3f}" for c in cols)

    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Skill Mismatch Indicator ($\text{Mismatched}_{it}$)} & \multicolumn{3}{c}{Log Real Wage ($\ln w_{it}$)} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r" & (1) Entry (20--29) & (2) Mid (30--49) & (3) Pooled DDD & (4) Entry (20--29) & (5) Mid (30--49) & (6) Pooled DDD \\",
        r"\midrule",
        r"$\text{PostGenAI}_t \times \text{AI\_Std}_o$ & " + post_c + r" \\",
        r" & " + post_s + r" \\[0.3em]",
        r"$\text{PostGenAI}_t \times \text{AI\_Std}_o \times \mathbb{1}[\text{Age 20--29}]$ & " + " & ".join(diff_c) + r" \\",
        r" & " + " & ".join(diff_s) + r" \\",
        r"\midrule",
        r"Controls (Age, $\text{Age}^2$, Edu, Sex) & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"Occ $\times$ Sector FE & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"Sector $\times$ Quarter FE & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"Observations & " + n_str + r" \\",
        r"$R^2$ & " + r2_str + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    worker_df = pd.read_parquet(PROC_DIR / "plfs_worker_panel.parquet")

    print("[05_robustness_checks] Running Placebo (2020Q4) & 1% Winsorized Wage Checks...")
    pw_res = run_placebo_and_winsor(worker_df)

    print("[05_robustness_checks] Running Entry-Level (20-29) vs. Mid-Career (30-49) Age-Cohort Heterogeneity...")
    age_res = run_age_cohort_heterogeneity(worker_df)

    t3 = TAB_DIR / "tab_robustness_placebo_winsor.tex"
    t4 = TAB_DIR / "tab_robustness_age_cohorts.tex"
    export_placebo_winsor_table(pw_res, t3)
    export_age_cohort_table(age_res, t4)

    print(f"[05_robustness_checks] Exported {t3.relative_to(ROOT)} and {t4.relative_to(ROOT)}")
    metrics_path = PROC_DIR / "robustness_metrics.json"
    metrics_path.write_text(
        json.dumps({"placebo_winsor": pw_res, "age_cohorts": age_res}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
