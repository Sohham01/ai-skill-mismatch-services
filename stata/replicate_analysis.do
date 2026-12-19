* ==============================================================================
* replicate_analysis.do
* ==============================================================================
* Independent Stata 17/18 replication script for:
*   "Skill Mismatch and AI-Driven Labour Market Transformation in Indian
*    Urban Services (MoSPI PLFS, 2018Q1-2025Q4)"
*
* Required SSC packages:
*   ssc install reghdfe, replace
*   ssc install ftools, replace
*   ssc install rif, replace          // provides rifhdreg (Rios-Avila 2020)
*   ssc install estout, replace       // optional for LaTeX export
*
* Usage (from repository root or stata/ directory):
*   cd "D:\ai-skill-mismatch-services\stata"
*   do replicate_analysis.do
* ==============================================================================

version 17.0
clear all
set more off
capture log close
log using "replicate_analysis.log", replace text

* ------------------------------------------------------------------------------
* 1. Load Worker-Quarter Microdata Panel
* ------------------------------------------------------------------------------
use "../data/processed/plfs_worker_panel.dta", clear

describe
summarize ln_real_wage mismatched ai_std llm_beta age edu_years norm_weight

* Ensure numeric group identifiers exist for reghdfe / rifhdreg
capture confirm variable occ_ind_id
if _rc != 0 {
    encode occ_ind, gen(occ_ind_id)
}
capture confirm variable sector_id
if _rc != 0 {
    encode service_sector, gen(sector_id)
}
capture confirm variable nco_3d_id
if _rc != 0 {
    encode nco_3d, gen(nco_3d_id)
}

* Continuous treatment interaction: Post-2022Q4 GenAI x Standardized AI Exposure
gen double post_ai = post_genai * ai_std
label variable post_ai "Post-2022Q4 GenAI x AI_Std"
label variable mismatched "Education-Occupation Mismatch Indicator (SMI^edu)"
label variable ln_real_wage "Log Real Wage (2012 INR)"

* ------------------------------------------------------------------------------
* 2. Continuous-Treatment DiD Regressions (reghdfe)
*    Absorbing occ_ind & service_sector#yq, clustered by occ_ind
*    Full Sample (2018-2025) vs. Pre-2025 PLFS Revamp (year <= 2024)
* ------------------------------------------------------------------------------
display _newline "=== SECTION 2A: Worker-Level DiD (Full Sample vs. Pre-2025 Revamp) ==="

eststo clear

* (1) Skill Mismatch — Full Sample (2018-2025)
eststo did_smi_full: reghdfe mismatched post_ai age age_sq edu_years i.sex ///
    [pw=norm_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)

* (2) Skill Mismatch — Pre-2025 PLFS Revamp (year <= 2024)
eststo did_smi_pre25: reghdfe mismatched post_ai age age_sq edu_years i.sex ///
    if year <= 2024 [pw=norm_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)

* (3) Log Real Wage — Full Sample (2018-2025)
eststo did_w_full: reghdfe ln_real_wage post_ai age age_sq edu_years i.sex ///
    [pw=norm_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)

* (4) Log Real Wage — Pre-2025 PLFS Revamp (year <= 2024)
eststo did_w_pre25: reghdfe ln_real_wage post_ai age age_sq edu_years i.sex ///
    if year <= 2024 [pw=norm_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)

* Cell-level collapse matching Python 03_did_event_study.py
preserve
    collapse (mean) smi_edu=mismatched mean_ln_wage=ln_real_wage ai_std=ai_std ///
        (rawsum) emp_weight=norm_weight [pw=norm_weight], ///
        by(occ_ind_id sector_id year quarter yq event_time post_genai)
    gen double ln_emp = ln(emp_weight)
    gen double post_ai = post_genai * ai_std
    gen double _pre_w = emp_weight if event_time <= 0
    bysort occ_ind_id: egen double pre_emp_weight = mean(_pre_w)
    drop _pre_w

    display _newline "=== SECTION 2B: Occ x Sector Cell-Level DiD (Matches 03_did_event_study.py) ==="
    eststo cell_smi_full:  reghdfe smi_edu      post_ai                [aw=pre_emp_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)
    eststo cell_smi_pre25: reghdfe smi_edu      post_ai if year <= 2024 [aw=pre_emp_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)
    eststo cell_smi_trnd:  reghdfe smi_edu      post_ai                [aw=pre_emp_weight], absorb(occ_ind_id##c.event_time sector_id#yq) vce(cluster occ_ind_id)
    eststo cell_emp_full:  reghdfe ln_emp       post_ai                [aw=pre_emp_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)
    eststo cell_emp_pre25: reghdfe ln_emp       post_ai if year <= 2024 [aw=pre_emp_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)
    eststo cell_emp_trnd:  reghdfe ln_emp       post_ai                [aw=pre_emp_weight], absorb(occ_ind_id##c.event_time sector_id#yq) vce(cluster occ_ind_id)
    eststo cell_w_full:    reghdfe mean_ln_wage post_ai                [aw=pre_emp_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)
    eststo cell_w_pre25:   reghdfe mean_ln_wage post_ai if year <= 2024 [aw=pre_emp_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)
    eststo cell_w_trnd:    reghdfe mean_ln_wage post_ai                [aw=pre_emp_weight], absorb(occ_ind_id##c.event_time sector_id#yq) vce(cluster occ_ind_id)

    capture which esttab
    if _rc == 0 {
        esttab cell_smi_full cell_smi_pre25 cell_emp_full cell_emp_pre25 cell_w_full cell_w_pre25, ///
            keep(post_ai) se star(* 0.10 ** 0.05 *** 0.01) b(4) se(4) ///
            title("Stata Cell-Level DiD Replication: Full vs. Pre-2025 Revamp")
    }
restore

* ------------------------------------------------------------------------------
* 3. Unconditional Quantile Regressions — Firpo, Fortin & Lemieux (2009)
*    rifhdreg across quantiles 10, 25, 50, 75, 90 with c.ai_std##i.mismatched
* ------------------------------------------------------------------------------
display _newline "=== SECTION 3: RIF-OLS Unconditional Quantile Regressions (rifhdreg) ==="

eststo clear
foreach q in 10 25 50 75 90 {
    display _newline "--- Estimating RIF-OLS at Quantile Q`q' ---"
    eststo rif_q`q': rifhdreg ln_real_wage c.ai_std##i.mismatched ///
        age age_sq edu_years i.sex [pw=norm_weight], ///
        rif(q(`q')) abs(sector_id yq) vce(cluster nco_3d_id)
}

capture which esttab
if _rc == 0 {
    esttab rif_q10 rif_q25 rif_q50 rif_q75 rif_q90, ///
        keep(ai_std 1.mismatched 1.mismatched#c.ai_std) ///
        se star(* 0.10 ** 0.05 *** 0.01) b(4) se(4) ///
        title("Stata RIF-OLS Replication (Firpo-Fortin-Lemieux 2009)")
}

* ------------------------------------------------------------------------------
* 4. Age-Cohort Heterogeneity Replication (Entry 20-29 vs. Mid-Career 30-49)
* ------------------------------------------------------------------------------
display _newline "=== SECTION 4: Age-Cohort Heterogeneity (Deming & Noray 2020) ==="

reghdfe mismatched post_ai age age_sq edu_years i.sex ///
    if inrange(age, 20, 29) [pw=norm_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)

reghdfe mismatched post_ai age age_sq edu_years i.sex ///
    if inrange(age, 30, 49) [pw=norm_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)

reghdfe ln_real_wage post_ai age age_sq edu_years i.sex ///
    if inrange(age, 20, 29) [pw=norm_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)

reghdfe ln_real_wage post_ai age age_sq edu_years i.sex ///
    if inrange(age, 30, 49) [pw=norm_weight], absorb(occ_ind_id sector_id#yq) vce(cluster occ_ind_id)

display _newline "=== REPLICATION COMPLETE ==="
log close
