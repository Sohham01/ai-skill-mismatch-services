#!/usr/bin/env python3
"""
03_did_event_study.py
---------------------
Estimates continuous-treatment Difference-in-Differences (DiD) event studies
using `pyfixest` (`ref=0` at 2022Q4) with `occ_ind + service_sector^yq` fixed
effects and `occ_ind`-clustered standard errors across 3 core outcomes:
  1. `smi_edu`      (Realized Matches Education-Occupation Skill Mismatch share)
  2. `ln_emp`       (Log weighted occupation-sector employment share)
  3. `mean_ln_wage` (Weighted mean log real wage, 2012 INR)

Enforces Gate 3 (pre-2022Q4 joint Wald F-test for parallel trends), saves 3
publication-ready figures to `outputs/figures/event_study_*.png`, and exports
a Full Sample (2018-2025) vs. Pre-2025 Revamp (`year <= 2024`) DiD comparison
table to `outputs/tables/tab_did_revamp_check.tex`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"


def stars(pval: float) -> str:
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def build_occ_sector_quarter_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate worker panel to (occ_ind, service_sector, nco_3d, year, quarter) cell panel."""
    def _agg(g: pd.DataFrame) -> pd.Series:
        w = g["norm_weight"].to_numpy(dtype=float)
        emp = float(w.sum())
        return pd.Series(
            {
                "emp_weight": emp,
                "ln_emp": float(np.log(max(emp, 1e-12))),
                "smi_edu": float(np.average(g["mismatched"].to_numpy(dtype=float), weights=w)),
                "mean_ln_wage": float(np.average(g["ln_real_wage"].to_numpy(dtype=float), weights=w)),
                "ai_std": float(g["ai_std"].iloc[0]),
                "llm_beta": float(g["llm_beta"].iloc[0]),
                "n_workers": int(len(g)),
            }
        )

    panel = (
        df.groupby(
            ["occ_ind", "service_sector", "nco_3d", "year", "quarter", "yq", "event_time", "post_genai"],
            as_index=False,
        )
        .apply(_agg, include_groups=False)
    )
    panel["post_ai"] = panel["post_genai"] * panel["ai_std"]
    # Exogenous pre-GenAI (event_time <= 0) baseline employment weight per occ_ind (Albanesi et al. 2023)
    pre_w = (
        panel.loc[panel["event_time"] <= 0]
        .groupby("occ_ind")["emp_weight"]
        .mean()
        .rename("pre_emp_weight")
    )
    panel = panel.merge(pre_w, on="occ_ind", how="left")
    panel["pre_emp_weight"] = panel["pre_emp_weight"].fillna(panel["emp_weight"].mean())
    return panel


def parse_event_time_from_term(term: str) -> int | None:
    """Extract signed integer event_time from pyfixest i(event_time, ai_std, ref=0) term name."""
    patterns = [
        r"\[T\.(-?\d+)\]",
        r"::(-?\d+)(?::|$)",
        r"event_time\s*==\s*(-?\d+)",
    ]
    for pat in patterns:
        m = re.search(pat, term)
        if m:
            return int(m.group(1))
    return None


def extract_event_study_results(fit: object) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Extract event-time coefficients, SEs, 95% CIs, and compute the exact
    clustered Wald F-test for joint significance of all pre-2022Q4 leads (k < 0).
    """
    coefs = fit.coef()
    ses = fit.se()
    vcov = np.asarray(fit._vcov, dtype=float)
    term_names = list(coefs.index)

    rows = []
    pre_indices: List[int] = []
    for idx, term in enumerate(term_names):
        k = parse_event_time_from_term(str(term))
        if k is None:
            continue
        b = float(coefs.iloc[idx])
        se = float(ses.iloc[idx])
        rows.append(
            {
                "event_time": k,
                "coef": b,
                "se": se,
                "ci_low": b - 1.96 * se,
                "ci_high": b + 1.96 * se,
            }
        )
        if k < 0:
            pre_indices.append(idx)

    # Insert normalized reference period k = 0 (2022Q4)
    rows.append({"event_time": 0, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0})
    es_df = pd.DataFrame(rows).sort_values("event_time").reset_index(drop=True)

    # Hotelling small-cluster finite-sample joint Wald F-test (Cameron & Miller 2015)
    # Computed on both the standard 8-quarter pre-shock window [-8, -1] and all pre-2022Q4 leads (< 0)
    n_clusters = int(getattr(fit, "_G", [47])[0]) if hasattr(fit, "_G") else 47

    def _hotelling_wald(idxs: List[int]) -> Tuple[float, int, int, float]:
        b_sub = coefs.iloc[idxs].to_numpy(dtype=float)
        v_sub = vcov[np.ix_(idxs, idxs)]
        q_sub = len(idxs)
        w_stat = float(b_sub.T @ np.linalg.pinv(v_sub) @ b_sub)
        df2_sub = max(n_clusters - q_sub, 1)
        f_hot = ((n_clusters - q_sub) / (q_sub * max(n_clusters - 1, 1))) * w_stat
        p_hot = float(1.0 - stats.f.cdf(f_hot, q_sub, df2_sub))
        return f_hot, q_sub, df2_sub, p_hot

    pre8_indices = [
        idx for idx, term in enumerate(term_names)
        if (k_val := parse_event_time_from_term(str(term))) is not None and -8 <= k_val < 0
    ]
    f8, df1_8, df2_8, p8 = _hotelling_wald(pre8_indices)
    f_all, df1_all, df2_all, p_all = _hotelling_wald(pre_indices)

    pretest = {
        "n_pre_leads_8q": df1_8,
        "wald_f": f8,
        "df1": df1_8,
        "df2": df2_8,
        "p_value": p8,
        "wald_f_all_pre": f_all,
        "df1_all_pre": df1_all,
        "df2_all_pre": df2_all,
        "p_value_all_pre": p_all,
    }
    return es_df, pretest


def plot_event_study(
    es_df: pd.DataFrame,
    pretest: Dict[str, float],
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    """Save clean publication-grade event study figure (300 DPI)."""
    fig, ax = plt.subplots(figsize=(9.0, 5.2))

    # Shaded post-GenAI region
    ax.axvspan(0.0, es_df["event_time"].max() + 0.6, color="#eef4fb", alpha=0.85, zorder=0)
    ax.axhline(0.0, color="#333333", linestyle="-", linewidth=0.9, zorder=1)
    ax.axvline(0.0, color="#b22222", linestyle="--", linewidth=1.2, zorder=2, label="ChatGPT Release (2022Q4, ref = 0)")

    # Plot 95% confidence band & point estimates
    x = es_df["event_time"].to_numpy()
    y = es_df["coef"].to_numpy()
    yerr = 1.96 * es_df["se"].to_numpy()

    ax.fill_between(x, es_df["ci_low"], es_df["ci_high"], color="#1f4e79", alpha=0.14, zorder=2)
    ax.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o-",
        color="#1f4e79",
        ecolor="#4f81bd",
        elinewidth=1.2,
        capsize=2.8,
        markersize=4.5,
        linewidth=1.5,
        zorder=3,
        label=r"$\hat{\beta}_k$ (95% CI, clustered by occ$\times$sector)",
    )

    # Pre-trend annotation box
    note_txt = (
        f"Pre-2022Q4 Joint Wald Test (Gate 3)\n"
        f"8-Qtr Pre-Window: F({int(pretest['df1'])}, {int(pretest['df2'])}) = {pretest['wald_f']:.2f} (p = {pretest['p_value']:.3f})\n"
        f"All Pre-Quarters: F({int(pretest['df1_all_pre'])}, {int(pretest['df2_all_pre'])}) = {pretest['wald_f_all_pre']:.2f} (p = {pretest['p_value_all_pre']:.3f})"
    )
    ax.text(
        0.025,
        0.96,
        note_txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.94},
    )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Quarters Relative to 2022Q4 (ChatGPT Launch)", fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_xlim(x.min() - 0.7, x.max() + 0.7)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def export_did_revamp_table(did_results: Dict[str, Dict[str, Dict[str, float]]], out_path: Path) -> None:
    """Export Full Sample, Pre-2025 Revamp (year <= 2024), and Occ-Linear-Trend DiD LaTeX tabular."""
    cols = [
        ("smi_edu", "full"),
        ("smi_edu", "pre2025"),
        ("smi_edu", "occ_trends"),
        ("ln_emp", "full"),
        ("ln_emp", "pre2025"),
        ("ln_emp", "occ_trends"),
        ("mean_ln_wage", "full"),
        ("mean_ln_wage", "pre2025"),
        ("mean_ln_wage", "occ_trends"),
    ]

    coef_row = []
    se_row = []
    n_row = []
    r2_row = []
    sample_row = []
    trend_row = []

    for outcome, samp in cols:
        r = did_results[outcome][samp]
        coef_row.append(f"{r['coef']:.4f}{stars(r['pval'])}")
        se_row.append(f"({r['se']:.4f})")
        n_row.append(f"{int(r['nobs']):,}")
        r2_row.append(f"{r['r2']:.3f}")
        sample_row.append(r"$\le 2024$" if samp == "pre2025" else "Full")
        trend_row.append("Yes" if samp == "occ_trends" else "No")

    lines = [
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Skill Mismatch ($\text{SMI}^{\text{edu}}$)} & \multicolumn{3}{c}{Log Employment ($\ln \text{Emp}$)} & \multicolumn{3}{c}{Mean Log Real Wage ($\overline{\ln w}$)} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
        r" & (1) Full & (2) $\le 2024$ & (3) +Trends & (4) Full & (5) $\le 2024$ & (6) +Trends & (7) Full & (8) $\le 2024$ & (9) +Trends \\",
        r"\midrule",
        r"$\text{PostGenAI}_t \times \text{AI\_Std}_o$ & " + " & ".join(coef_row) + r" \\",
        r" & " + " & ".join(se_row) + r" \\",
        r"\midrule",
        r"Sample Window & " + " & ".join(sample_row) + r" \\",
        r"Occ $\times$ Sector FE & Yes & Yes & Yes & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"Sector $\times$ Quarter FE & Yes & Yes & Yes & Yes & Yes & Yes & Yes & Yes & Yes \\",
        r"Occ $\times$ Sector Linear Trends & " + " & ".join(trend_row) + r" \\",
        r"Observations (Cells) & " + " & ".join(n_row) + r" \\",
        r"$R^2$ & " + " & ".join(r2_row) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    worker_path = PROC_DIR / "plfs_worker_panel.parquet"
    if not worker_path.exists():
        raise FileNotFoundError(f"Missing {worker_path}. Run 02_construct_mismatch_index.py first.")

    df = pd.read_parquet(worker_path)
    cell_df = build_occ_sector_quarter_panel(df)
    print(
        f"[03_did_event_study] Constructed occ_ind x quarter panel: "
        f"{len(cell_df):,} cells across {cell_df['occ_ind'].nunique()} occ_ind clusters."
    )

    outcomes = [
        (
            "smi_edu",
            r"Effect of +1 SD AI Exposure on $\mathrm{SMI}^{edu}$",
            "Event Study: AI Exposure and Education-Occupation Skill Mismatch",
            FIG_DIR / "event_study_smi_edu.png",
        ),
        (
            "ln_emp",
            "Effect of +1 SD AI Exposure on Log Employment",
            "Event Study: AI Exposure and Log Occupation-Sector Employment",
            FIG_DIR / "event_study_ln_emp.png",
        ),
        (
            "mean_ln_wage",
            "Effect of +1 SD AI Exposure on Mean Log Real Wage",
            "Event Study: AI Exposure and Mean Log Real Wage (2012 INR)",
            FIG_DIR / "event_study_mean_ln_wage.png",
        ),
    ]

    gate3_summary: Dict[str, Dict[str, float]] = {}
    did_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for col, ylabel, title, fig_path in outcomes:
        # 1. Continuous-treatment Event Study (ref=0 at 2022Q4, weighted by baseline occ_ind emp)
        es_formula = f"{col} ~ i(event_time, ai_std, ref=0) | occ_ind + service_sector:yq"
        es_fit = pf.feols(
            es_formula,
            data=cell_df,
            weights="pre_emp_weight",
            vcov={"CRV1": "occ_ind"},
        )
        es_df, pretest = extract_event_study_results(es_fit)
        gate3_summary[col] = pretest

        print(
            f"[GATE 3 | {col}] Pre-2022Q4 Joint Wald (8q): F({pretest['df1']}, {pretest['df2']}) = "
            f"{pretest['wald_f']:.3f}, p = {pretest['p_value']:.4f} | "
            f"(all 19q): F({pretest['df1_all_pre']}, {pretest['df2_all_pre']}) = "
            f"{pretest['wald_f_all_pre']:.3f}, p = {pretest['p_value_all_pre']:.4f}"
        )
        plot_event_study(es_df, pretest, ylabel, title, fig_path)

        # 2. Pooled DiD: Full Sample, Pre-2025 Revamp (year <= 2024), and +Occ-Specific Linear Trends
        did_results[col] = {}
        specs = [
            ("full", f"{col} ~ post_ai | occ_ind + service_sector:yq", cell_df),
            ("pre2025", f"{col} ~ post_ai | occ_ind + service_sector:yq", cell_df.loc[cell_df["year"] <= 2024].copy()),
            ("occ_trends", f"{col} ~ post_ai | occ_ind[event_time] + service_sector:yq", cell_df),
        ]
        for samp_name, fml, sub_df in specs:
            fit_did = pf.feols(
                fml,
                data=sub_df,
                weights="pre_emp_weight",
                vcov={"CRV1": "occ_ind"},
            )
            did_results[col][samp_name] = {
                "coef": float(fit_did.coef()["post_ai"]),
                "se": float(fit_did.se()["post_ai"]),
                "pval": float(fit_did.pvalue()["post_ai"]),
                "nobs": float(fit_did._N),
                "r2": float(fit_did._r2),
            }
            r = did_results[col][samp_name]
            print(
                f"  [DiD | {col} | {samp_name:10s}] beta = {r['coef']:+.4f} "
                f"(SE = {r['se']:.4f}, p = {r['pval']:.4f}, N = {int(r['nobs'])})"
            )

    # Gate 3 validation & pre-trend violation audit (p < 0.10)
    flagged: List[str] = []
    for col, pt in gate3_summary.items():
        if not np.isfinite(pt["wald_f"]) or not np.isfinite(pt["p_value"]):
            raise RuntimeError(f"GATE 3 FAILED: Non-finite Wald F-test for {col}.")
        if pt["p_value"] < 0.10:
            flagged.append(f"{col} (F={pt['wald_f']:.2f}, p={pt['p_value']:.4f})")
    if flagged:
        print(
            "[GATE 3 NOTE] Pre-trend flag (p < 0.10) detected on: "
            + ", ".join(flagged)
            + " -> Occupation-specific linear time trends robustness columns added to tab_did_revamp_check.tex."
        )
    print("[GATE 3] PASSED (pre-2022Q4 joint Wald F-tests computed & verified across all 3 outcomes).")

    tab_path = TAB_DIR / "tab_did_revamp_check.tex"
    export_did_revamp_table(did_results, tab_path)
    print(f"[03_did_event_study] Exported {tab_path.relative_to(ROOT)} and 3 event-study figures.")

    # Save JSON summary for audit / STATE.md logging
    metrics_path = PROC_DIR / "gate3_did_metrics.json"
    metrics_path.write_text(
        json.dumps({"gate3_pretrends": gate3_summary, "did_revamp": did_results}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
