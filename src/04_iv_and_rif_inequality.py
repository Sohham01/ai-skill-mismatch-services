#!/usr/bin/env python3
"""
04_iv_and_rif_inequality.py
---------------------------
Part A — Bartik Shift-Share IV (2SLS via `linearmodels.IV2SLS`):
  Constructs pre-GenAI (2018-2021) occupational shares `s_{oj, 2018-21}` within
  each NIC-2d service industry `j` and builds the shift-share instrument:
      Z_{jt} = (sum_o s_{oj, 2018-21} * llm_beta_o) * PostGenAI_t
  Estimates 2SLS of industry wage dispersion (`log_90_10`) on industry skill
  mismatch (`smi_edu`) with `nic_2d` and `yq` fixed effects and `nic_2d`-clustered
  standard errors. Enforces Gate 4 (First-Stage F > 10.0).

Part B — Firpo, Fortin & Lemieux (2009) Unconditional Quantile Regressions (RIF-OLS):
  Computes exact Recentered Influence Functions:
      RIF(y; q_tau) = q_tau + (tau - 1{y <= q_tau}) / f_Y(q_tau)
  using weighted empirical quantiles and weighted Gaussian KDE with Silverman's
  bandwidth rule across tau in {0.10, 0.25, 0.50, 0.75, 0.90}.
  Estimates weighted RIF-OLS with `pyfixest`:
      rif_q ~ ai_std + mismatched + ai_std:mismatched + age + age_sq + edu_years + C(sex)
              | service_sector + yq   (SEs clustered by nco_3d)
  Exports combined Table 2 (`outputs/tables/tab_rif_quantiles.tex`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pyfixest as pf
from linearmodels.iv import IV2SLS

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"

QUANTILES: List[float] = [0.10, 0.25, 0.50, 0.75, 0.90]


def stars(pval: float) -> str:
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray) -> float:
    """Compute exact weighted quantile for a 1D array."""
    sorter = np.argsort(values)
    v = values[sorter]
    w = weights[sorter]
    cum_w = np.cumsum(w)
    cum_w = (cum_w - 0.5 * w) / cum_w[-1]
    return float(np.interp(q, cum_w, v))


def weighted_gaussian_kde_at_point(values: np.ndarray, weights: np.ndarray, point: float) -> tuple[float, float]:
    """
    Weighted Gaussian kernel density estimate at `point` following
    Firpo, Fortin & Lemieux (2009, Section 3) using Silverman's rule-of-thumb bandwidth:
        b = 0.9 * min(sigma_w, IQR_w / 1.34) * N^{-1/5}
    """
    w = weights / weights.sum()
    mu = float(np.sum(w * values))
    sd = float(np.sqrt(np.sum(w * (values - mu) ** 2)))
    q25 = weighted_quantile(values, 0.25, weights)
    q75 = weighted_quantile(values, 0.75, weights)
    iqr = max(q75 - q25, 1e-6)
    n = len(values)
    bw = 0.9 * min(sd, iqr / 1.34) * (n ** (-0.2))
    bw = max(bw, 1e-4)

    z = (values - point) / bw
    kernel_vals = np.exp(-0.5 * (z ** 2)) / np.sqrt(2.0 * np.pi)
    density = float(np.sum(w * kernel_vals) / bw)
    return density, bw


def run_bartik_iv(worker_df: pd.DataFrame, ind_df: pd.DataFrame) -> Dict[str, float]:
    """
    Construct Bartik Shift-Share IV Z_{jt} = (sum_o s_{oj,2018-21} * llm_beta_o) * PostGenAI_t
    and estimate 2SLS on `log_90_10` with `nic_2d` + `yq` FE, enforcing Gate 4 (F > 10.0).
    """
    # Pre-GenAI (event_time <= 0) occupational shares s_{oj, pre} within each NIC-2d industry
    pre = worker_df.loc[worker_df["event_time"] <= 0].copy()
    occ_ind_w = (
        pre.groupby(["nic_2d", "nco_3d"], as_index=False)
        .agg(emp_oj=("norm_weight", "sum"), llm_beta=("llm_beta", "first"))
    )
    occ_ind_w["s_oj_pre"] = occ_ind_w["emp_oj"] / occ_ind_w.groupby("nic_2d")["emp_oj"].transform("sum")
    occ_ind_w["bartik_contrib"] = occ_ind_w["s_oj_pre"] * occ_ind_w["llm_beta"]
    bartik_base = occ_ind_w.groupby("nic_2d", as_index=False)["bartik_contrib"].sum().rename(
        columns={"bartik_contrib": "bartik_share_beta"}
    )

    iv_df = ind_df.merge(bartik_base, on="nic_2d", how="inner").copy()
    iv_df["z_bartik"] = iv_df["bartik_share_beta"] * iv_df["post_genai"]
    # Endogenous contemporary realized industry AI exposure shock (reflects time-varying occupational mix s_{ojt})
    iv_df["ai_shock_jt"] = iv_df["ai_std_jt"] * iv_df["post_genai"]
    iv_df["nic_2d_cat"] = iv_df["nic_2d"].astype(str)
    iv_df["yq_cat"] = iv_df["yq"].astype(str)

    # OLS benchmark (same FE & clustering)
    ols_fit = pf.feols(
        "log_90_10 ~ ai_shock_jt | nic_2d + yq",
        data=iv_df,
        vcov={"CRV1": "nic_2d"},
    )

    # 2SLS via linearmodels.IV2SLS with industry + quarter FE & industry-clustered SEs
    iv_model = IV2SLS.from_formula(
        "log_90_10 ~ 1 + C(nic_2d_cat) + C(yq_cat) + [ai_shock_jt ~ z_bartik]",
        data=iv_df,
    )
    iv_res = iv_model.fit(cov_type="clustered", clusters=iv_df["nic_2d"])

    fs_diag = iv_res.first_stage.diagnostics
    f_stat = float(fs_diag.loc["ai_shock_jt", "f.stat"])
    f_pval = float(fs_diag.loc["ai_shock_jt", "f.pval"])
    partial_r2 = float(fs_diag.loc["ai_shock_jt", "partial.rsquared"])

    # Also extract first-stage slope on z_bartik
    fs_ind = iv_res.first_stage.individual["ai_shock_jt"]
    fs_coef = float(fs_ind.params["z_bartik"])
    fs_se = float(fs_ind.std_errors["z_bartik"])
    fs_p = float(fs_ind.pvalues["z_bartik"])

    beta_iv = float(iv_res.params["ai_shock_jt"])
    se_iv = float(iv_res.std_errors["ai_shock_jt"])
    p_iv = float(iv_res.pvalues["ai_shock_jt"])

    print(
        f"[GATE 4] Bartik 2SLS First-Stage F-stat = {f_stat:.2f} "
        f"(p = {f_pval:.4g}, partial R2 = {partial_r2:.4f}; threshold > 10.0)"
    )
    print(
        f"  [First Stage] z_bartik -> ai_shock_jt: coef = {fs_coef:.4f} (SE = {fs_se:.4f}, p = {fs_p:.4g})"
    )
    print(
        f"  [Second Stage] ai_shock_jt -> log_90_10: 2SLS = {beta_iv:+.4f} (SE = {se_iv:.4f}, p = {p_iv:.4g}) | "
        f"OLS = {float(ols_fit.coef()['ai_shock_jt']):+.4f} (SE = {float(ols_fit.se()['ai_shock_jt']):.4f})"
    )

    if not np.isfinite(f_stat) or f_stat <= 10.0:
        raise RuntimeError(f"GATE 4 FAILED: First-stage F-stat {f_stat:.2f} <= 10.0.")
    print("[GATE 4] PASSED.")

    return {
        "nobs": float(iv_res.nobs),
        "n_industries": float(iv_df["nic_2d"].nunique()),
        "first_stage_f": f_stat,
        "first_stage_f_pval": f_pval,
        "partial_r2": partial_r2,
        "fs_coef": fs_coef,
        "fs_se": fs_se,
        "fs_pval": fs_p,
        "iv_coef": beta_iv,
        "iv_se": se_iv,
        "iv_pval": p_iv,
        "ols_coef": float(ols_fit.coef()["ai_shock_jt"]),
        "ols_se": float(ols_fit.se()["ai_shock_jt"]),
        "ols_pval": float(ols_fit.pvalue()["ai_shock_jt"]),
    }


def run_rif_ols(worker_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Estimate Firpo-Fortin-Lemieux (2009) RIF-OLS across quantiles 0.10..0.90:
      rif_q ~ ai_std + mismatched + ai_std:mismatched + age + age_sq + edu_years + C(sex)
              | service_sector + yq   (clustered by nco_3d, weighted by norm_weight)
    """
    y = worker_df["ln_real_wage"].to_numpy(dtype=float)
    w = worker_df["norm_weight"].to_numpy(dtype=float)

    df_rif = worker_df.copy()
    results: Dict[str, Dict[str, float]] = {}

    # Mean OLS reference column
    mean_fit = pf.feols(
        "ln_real_wage ~ ai_std + mismatched + ai_std:mismatched + age + age_sq + edu_years + C(sex) | service_sector + yq",
        data=df_rif,
        weights="norm_weight",
        vcov={"CRV1": "nco_3d"},
    )
    results["mean"] = {
        "q_val": float(np.average(y, weights=w)),
        "density": np.nan,
        "ai_coef": float(mean_fit.coef()["ai_std"]),
        "ai_se": float(mean_fit.se()["ai_std"]),
        "ai_p": float(mean_fit.pvalue()["ai_std"]),
        "mis_coef": float(mean_fit.coef()["mismatched"]),
        "mis_se": float(mean_fit.se()["mismatched"]),
        "mis_p": float(mean_fit.pvalue()["mismatched"]),
        "int_coef": float(mean_fit.coef()["ai_std:mismatched"]),
        "int_se": float(mean_fit.se()["ai_std:mismatched"]),
        "int_p": float(mean_fit.pvalue()["ai_std:mismatched"]),
        "nobs": float(mean_fit._N),
        "r2": float(mean_fit._r2),
    }

    for q in QUANTILES:
        q_val = weighted_quantile(y, q, w)
        f_q, bw = weighted_gaussian_kde_at_point(y, w, q_val)
        rif = q_val + (q - (y <= q_val).astype(float)) / f_q
        col_name = f"rif_{int(round(q * 100)):02d}"
        df_rif[col_name] = rif

        fit = pf.feols(
            f"{col_name} ~ ai_std + mismatched + ai_std:mismatched + age + age_sq + edu_years + C(sex) | service_sector + yq",
            data=df_rif,
            weights="norm_weight",
            vcov={"CRV1": "nco_3d"},
        )
        key = f"q{int(round(q * 100)):02d}"
        results[key] = {
            "q_val": q_val,
            "density": f_q,
            "bandwidth": bw,
            "ai_coef": float(fit.coef()["ai_std"]),
            "ai_se": float(fit.se()["ai_std"]),
            "ai_p": float(fit.pvalue()["ai_std"]),
            "mis_coef": float(fit.coef()["mismatched"]),
            "mis_se": float(fit.se()["mismatched"]),
            "mis_p": float(fit.pvalue()["mismatched"]),
            "int_coef": float(fit.coef()["ai_std:mismatched"]),
            "int_se": float(fit.se()["ai_std:mismatched"]),
            "int_p": float(fit.pvalue()["ai_std:mismatched"]),
            "nobs": float(fit._N),
            "r2": float(fit._r2),
        }
        r = results[key]
        print(
            f"  [RIF-OLS tau={q:.2f}] q_tau={q_val:.3f}, f(q)={f_q:.3f} | "
            f"ai_std={r['ai_coef']:.4f} ({r['ai_se']:.4f}), "
            f"mismatched={r['mis_coef']:.4f} ({r['mis_se']:.4f}), "
            f"ai*mis={r['int_coef']:.4f} ({r['int_se']:.4f})"
        )

    gap_90_50 = results["q90"]["ai_coef"] - results["q50"]["ai_coef"]
    gap_50_10 = results["q50"]["ai_coef"] - results["q10"]["ai_coef"]
    print(
        f"[04_iv_and_rif_inequality] Implied AI Exposure Distributional Spread: "
        f"90/50 = {gap_90_50:+.4f} | 50/10 = {gap_50_10:+.4f}"
    )
    return results


def export_rif_and_iv_table(
    rif_res: Dict[str, Dict[str, float]],
    iv_res: Dict[str, float],
    out_path: Path,
) -> None:
    """Export RIF-OLS (Panel A) & Bartik Shift-Share 2SLS (Panel B) booktabs tabular."""
    keys = ["q10", "q25", "q50", "q75", "q90", "mean"]

    def _row(prefix: str) -> tuple[str, str]:
        cs = [f"{rif_res[k][f'{prefix}_coef']:.4f}{stars(rif_res[k][f'{prefix}_p'])}" for k in keys]
        ss = [f"({rif_res[k][f'{prefix}_se']:.4f})" for k in keys]
        return " & ".join(cs), " & ".join(ss)

    ai_c, ai_s = _row("ai")
    mis_c, mis_s = _row("mis")
    int_c, int_s = _row("int")
    q_vals = " & ".join(f"{rif_res[k]['q_val']:.3f}" for k in keys)
    r2_vals = " & ".join(f"{rif_res[k]['r2']:.3f}" for k in keys)
    n_vals = " & ".join(f"{int(rif_res[k]['nobs']):,}" for k in keys)

    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textbf{Panel A: Unconditional Quantile Regressions (RIF-OLS, Firpo--Fortin--Lemieux 2009)}} \\",
        r"\midrule",
        r" & (1) Q10 & (2) Q25 & (3) Q50 & (4) Q75 & (5) Q90 & (6) Mean OLS \\",
        r"\midrule",
        r"$\text{AI\_Std}_o$ & " + ai_c + r" \\",
        r" & " + ai_s + r" \\[0.3em]",
        r"$\text{Mismatched}_{it}$ & " + mis_c + r" \\",
        r" & " + mis_s + r" \\[0.3em]",
        r"$\text{AI\_Std}_o \times \text{Mismatched}_{it}$ & " + int_c + r" \\",
        r" & " + int_s + r" \\",
        r"\midrule",
        r"Unconditional $\hat{q}_\tau$ / Mean ($\ln w$) & " + q_vals + r" \\",
        r"Controls (Age, $\text{Age}^2$, Edu, Sex) & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"Service Sector \& Quarter FE & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"Observations & " + n_vals + r" \\",
        r"$R^2$ & " + r2_vals + r" \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textbf{Panel B: Industry-Quarter Bartik Shift-Share IV (Dep.\ Var.: $\log P_{90}/P_{10}$ Wage Gap)}} \\",
        r"\midrule",
        r" & \multicolumn{2}{c}{OLS Benchmark} & \multicolumn{2}{c}{First Stage ($\text{AI\_Shock}_{jt}$)} & \multicolumn{2}{c}{2SLS ($\log P_{90}/P_{10}$)} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        (
            r"Realized $\text{AI\_Shock}_{jt}$ (Instrumented by $Z_{jt}$) & "
            + rf"\multicolumn{{2}}{{c}}{{{iv_res['ols_coef']:.4f}{stars(iv_res['ols_pval'])}}} & "
            + r"\multicolumn{2}{c}{---} & "
            + rf"\multicolumn{{2}}{{c}}{{{iv_res['iv_coef']:.4f}{stars(iv_res['iv_pval'])}}} \\"
        ),
        (
            r" & "
            + rf"\multicolumn{{2}}{{c}}{{({iv_res['ols_se']:.4f})}} & "
            + r"\multicolumn{2}{c}{} & "
            + rf"\multicolumn{{2}}{{c}}{{({iv_res['iv_se']:.4f})}} \\[0.25em]"
        ),
        (
            r"Bartik IV ($Z_{jt} = \sum_o s_{oj,\text{pre}}\beta_o \cdot \text{Post}_t$) & "
            + r"\multicolumn{2}{c}{---} & "
            + rf"\multicolumn{{2}}{{c}}{{{iv_res['fs_coef']:.4f}{stars(iv_res['fs_pval'])}}} & "
            + r"\multicolumn{2}{c}{---} \\"
        ),
        (
            r" & "
            + r"\multicolumn{2}{c}{} & "
            + rf"\multicolumn{{2}}{{c}}{{({iv_res['fs_se']:.4f})}} & "
            + r"\multicolumn{2}{c}{} \\"
        ),
        r"\midrule",
        (
            r"First-Stage $F$-Statistic (Gate 4 $> 10$) & "
            + r"\multicolumn{2}{c}{---} & "
            + rf"\multicolumn{{2}}{{c}}{{{iv_res['first_stage_f']:.2f}}} & "
            + rf"\multicolumn{{2}}{{c}}{{Partial $R^2 = {iv_res['partial_r2']:.3f}$}} \\"
        ),
        (
            r"Industry-Quarter Cells / NIC-2d Clusters & "
            + rf"\multicolumn{{6}}{{c}}{{$N = {int(iv_res['nobs']):,}$ cells across {int(iv_res['n_industries'])} NIC-2d service industries (NIC-2d \& Quarter FE)}} \\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    worker_df = pd.read_parquet(PROC_DIR / "plfs_worker_panel.parquet")
    ind_df = pd.read_parquet(PROC_DIR / "plfs_industry_quarter_panel.parquet")

    print("[04_iv_and_rif_inequality] Running Part A: Bartik Shift-Share 2SLS...")
    iv_res = run_bartik_iv(worker_df, ind_df)

    print("[04_iv_and_rif_inequality] Running Part B: Firpo-Fortin-Lemieux (2009) RIF-OLS...")
    rif_res = run_rif_ols(worker_df)

    tab_path = TAB_DIR / "tab_rif_quantiles.tex"
    export_rif_and_iv_table(rif_res, iv_res, tab_path)
    print(f"[04_iv_and_rif_inequality] Exported {tab_path.relative_to(ROOT)}")

    metrics_path = PROC_DIR / "gate4_iv_rif_metrics.json"
    metrics_path.write_text(
        json.dumps({"bartik_iv": iv_res, "rif_ols": rif_res}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
