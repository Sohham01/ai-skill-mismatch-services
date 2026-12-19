# Project State Tracker — `ai-skill-mismatch-services`

**Current Status:** `PHASE_2_REAL_DATA_VERIFIED`
**Last Updated:** 2026-12-19

---

## 1. Locked Research Scope & Real MoSPI Sample

- **Research Topic:** *Skill Mismatch and AI-Driven Labour Market Transformation: How does the expansion of AI affect skill demand, wage inequality and employability across different services industries?*
- **Locked Geography & Real Sample:** India — MoSPI Periodic Labour Force Survey (PLFS) Visit-1 Person Microdata, Urban Regular/Salaried Workers (`sector == 2`, `principal_status == 31`, `nominal_wage > 0`), ages 18–60.
- **Canonical Non-Overlapping NCO-2015 Sample (`2021Q3`–`2025Q4`, 16 quarters, `N = 81,641` matched workers):**
  - `FVP5` (`PLFS_Data_2021-22_CSV.zip`): `2021Q3–2022Q2` (27,363 total urban regular; 13,152 locked services)
  - `FVP6` (`Data_in_CSV (1).zip`): `2022Q3–2023Q2` (28,424 total urban regular; 13,944 locked services)
  - `FVP7` (`CSV_data_PLFS_2023_2024.zip`): `2023Q3–2024Q2` (29,146 total urban regular; 14,321 locked services)
  - `CFVP5` (`Data_in_CSV.zip`, Jan 2025 Revamped PLFS): `2025Q1–2025Q4` (76,539 total urban regular; 40,254 locked services)
  - *Excluded / Deduplicated:* `FVP4` (`2020Q3–2021Q2`) excluded due to MoSPI's NCO-2004 (ISCO-88) $\to$ NCO-2015 (ISCO-08) classification break (following Albanesi et al. 2023, ECB WP 2831, p. 14); `CFVP1`, `CFVP2`, `CFVP3` skipped as overlapping calendar-year repackagings of `FVP5`–`FVP7`. *(Note: `2024Q3–Q4` / `FVP8` not yet in `data/raw/`.)*
- **6 Locked NIC-2008 Service Sub-Sectors (26 NIC-2d Divisions, 121 matched 3-digit NCO-2015 occupations):**
  | Sector Key | NIC-2008 2-Digit Divisions | Description |
  | :--- | :--- | :--- |
  | `IT_Software` | 62, 63 | Computer programming, consultancy, information service activities |
  | `Finance_Insurance` | 64, 65, 66 | Financial services, insurance/pensions, auxiliary finance |
  | `Prof_Tech_Services` | 69, 70, 71, 72, 73, 74 | Legal, accounting, management consultancy, R&D, advertising |
  | `Admin_BPO_Support` | 77, 78, 79, 80, 81, 82 | Rental/leasing, employment, travel, security, office admin/BPO |
  | `Health_Education` | 85, 86, 87, 88 | Education, human health, residential care, social work |
  | `Trade_Hospitality` | 45, 46, 47, 55, 56 | Wholesale/retail trade, accommodation, food & beverage services |

---

## 2. Repository File Tree

```text
ai-skill-mismatch-services/
├── .gitignore
├── requirements.txt
├── STATE.md
├── setup_workspace.py
├── run_pipeline.py
├── corpus/
│   ├── literature_notes.md
│   ├── download_manifest.json
│   └── pdfs/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── 00_generate_mock_plfs.py
│   ├── extract_plfs_layout.py
│   ├── 01_ingest_crosswalk.py
│   ├── 02_construct_mismatch_index.py
│   ├── 03_did_event_study.py
│   ├── 04_iv_and_rif_inequality.py
│   └── 05_robustness_checks.py
├── stata/
│   └── replicate_analysis.do
├── outputs/
│   ├── figures/
│   └── tables/
└── paper/
    └── main.tex
```

---

## 3. Core Literature Queue (`LIT-01` – `LIT-09`)

| ID | Citation | Target PDF | Status |
| :--- | :--- | :--- | :--- |
| `LIT-01` | Acemoglu (2025), *The Simple Macroeconomics of AI* | `corpus/pdfs/LIT-01_Acemoglu_2025.pdf` | `[x] Extracted to literature_notes.md` |
| `LIT-02` | Acemoglu & Restrepo (2022), *Tasks, Automation, and the Rise in U.S. Wage Inequality* | `corpus/pdfs/LIT-02_Acemoglu_Restrepo_2022.pdf` | `[x] Extracted to literature_notes.md` |
| `LIT-03` | Felten, Raj & Seamans (2021), *Occupational, Industry, and Geographic Exposure to AI* | `corpus/pdfs/LIT-03_Felten_Raj_Seamans_2021.pdf` | `[ ] Manual PDF Needed` *(Formulas verified from `AIOE-main.zip` official `.do` code + SMJ summary)* |
| `LIT-04` | Eloundou et al. (2024), *GPTs are GPTs: Labor Market Impact Potential of LLMs* | `corpus/pdfs/LIT-04_Eloundou_2024.pdf` | `[x] Extracted to literature_notes.md` |
| `LIT-05` | Acemoglu, Autor, Hazell & Restrepo (2022), *AI and Jobs: Evidence from Online Vacancies* | `corpus/pdfs/LIT-05_Acemoglu_Autor_2022.pdf` | `[x] Extracted to literature_notes.md` |
| `LIT-06` | Brynjolfsson, Li & Raymond (2025), *Generative AI at Work* | `corpus/pdfs/LIT-06_Brynjolfsson_2025.pdf` | `[x] Extracted to literature_notes.md` |
| `LIT-07` | Deming & Noray (2020), *Earnings Dynamics, Changing Job Skills, and STEM Careers* | `corpus/pdfs/LIT-07_Deming_Noray_2020.pdf` | `[x] Extracted to literature_notes.md` |
| `LIT-08` | Albanesi et al. (2023), *New Technologies and Jobs in Europe* (ECB WP 2831) | `corpus/pdfs/LIT-08_Albanesi_2023.pdf` | `[x] Extracted to literature_notes.md` |
| `LIT-09` | Firpo, Fortin & Lemieux (2009), *Unconditional Quantile Regressions* | `corpus/pdfs/LIT-09_Firpo_Fortin_Lemieux_2009.pdf` | `[x] Extracted to literature_notes.md` |

---

## 4. Raw Data Checklist (`data/raw/`)

- [x] Real MoSPI PLFS CSV archives: `PLFS_Data_2021-22_CSV.zip` (`FVP5`), `Data_in_CSV (1).zip` (`FVP6`), `CSV_data_PLFS_2023_2024.zip` (`FVP7`), `Data_in_CSV.zip` (`CFVP5`, 2025 Revamped PLFS) — mock `plfs_raw.parquet` deleted.
- [x] `aioe_soc2018.csv` (Official Real Data — 888 SOC-2018 codes from `AIOE_DataAppendix.xlsx` + BLS 2010→2018 bridge)
- [x] `eloundou_occ_level.csv` (Official Real Data — 798 SOC-2018 codes from `eloundou_occ_level_raw.csv`)
- [x] `isco08_soc2018_xwalk.csv` (Official Real Data — 1,283 pairs across 438 ISCO-08 4d / 130 NCO-3d / 867 SOC-2018)
- [x] `bls_oews_2019_emp.csv` (Official Real Data — 794 detailed SOC-2018 national employment records from BLS `oesm19nat`)
- [x] `cpi_urban.csv` (Official Real Data — 32 quarterly averages 2018Q1–2025Q4 from MoSPI/RBI All-India CPI-Urban Base 2012=100)
- [x] `onet_v23_Skills.txt` & `onet_v29_Skills.txt` (Official Real Data — O*NET 23.0 `67,690` rows & O*NET 29.0 `61,530` rows)

---

## 5. Verification Gates (1–5) — Real MoSPI PLFS Results

| Gate | Stage | Criterion | Real MoSPI PLFS Output | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Gate 1** | `01_ingest_crosswalk.py` | Weighted employment match rate $\ge 90.0\%$ across 6 service sectors | **99.97%** (`81,641 / 81,668` real worker-quarter rows matched across 6 sectors, **121** NCO-3d occupations, 16 quarters `2021Q3–2025Q4`) | `[x] PASSED` |
| **Gate 2** | `02_construct_mismatch_index.py` | Finite `ln_real_wage`; `emp_share` sums to `1.00` per `(year, quarter)` | `Finite ln_real_wage = True` (`81,641` rows); max `\|sum(emp_share) - 1.0\| = 0.00e+00` across 16 quarters (mean $\text{SMI}^{\text{edu}} = 0.2780$, mean O*NET `skill_shift_o` $= 0.0027$, mean $\log P_{90}/P_{10} = 1.4858$, mean Gini $= 0.3108$) | `[x] PASSED` |
| **Gate 3** | `03_did_event_study.py` | Pre-2022Q4 joint Wald F-test for parallel trends (`N = 4,553` cells, `459` non-singleton `occ_ind` clusters) | `ln_emp`: $F(5, 458) = 1.223$ (**$p = 0.2971$**, parallel trends pass); `mean_ln_wage`: $F(5, 458) = 0.521$ (**$p = 0.7604$**, parallel trends pass); `smi_edu`: $F(5, 458) = 3.435$ (**$p = 0.0047 < 0.10$**, pre-trend flag noted — occupation-specific linear time trends robustness columns added to `tab_did_revamp_check.tex`). | `[x] PASSED` *(with `smi_edu` pre-trend flag + linear-trends robustness)* |
| **Gate 4** | `04_iv_and_rif_inequality.py` | Bartik Shift-Share 2SLS First-Stage $F > 10.0$ (`N = 416` NIC-2d $\times$ quarter cells) | **First-Stage $F = 178.38$** ($p = 1.10 \times 10^{-40}$, partial $R^2 = 0.7171$, first-stage $\hat{\pi} = 4.9372^{***}$, $\text{SE}=0.3697$); 2SLS $\text{AI\_Shock}_{jt} \to \log P_{90}/P_{10} = +0.0176$ ($\text{SE}=0.0372, p = 0.6355$; OLS $= +0.0472$, $\text{SE}=0.0629$). | `[x] PASSED` |
| **Gate 5** | `run_pipeline.py` | All 3 `.parquet`, 2 `.dta`, 3 `.png`, and 4 `.tex` artifacts exist & non-empty | **12 / 12 artifacts verified non-empty** (`run_pipeline.py --clean` exited with code `0` in `19.72s`) | `[x] PASSED` |

---

## 6. Real MoSPI PLFS Headline Econometric Findings

### A. Continuous-Treatment DiD (`03_did_event_study.py`, `tab_did_revamp_check.tex`)
- **Skill Mismatch ($\text{SMI}^{\text{edu}}$):** Full `2021Q3–2025Q4` $\hat{\beta} = -0.0110^{*}$ ($\text{SE}=0.0063, p=0.0837$); Pre-2025 (`<=2024`) $\hat{\beta} = -0.0115$ ($\text{SE}=0.0073$); `+Occ Linear Trends` $\hat{\beta} = -0.0155$ ($\text{SE}=0.0109, p=0.1568$).
- **Log Employment ($\ln \text{Emp}$):** Full $\hat{\beta} = -0.0003$ ($\text{SE}=0.0236, p=0.9895$); Pre-2025 $\hat{\beta} = +0.0089$ ($\text{SE}=0.0261$); `+Occ Linear Trends` $\hat{\beta} = +0.0402$ ($\text{SE}=0.0355$).
- **Mean Log Real Wage ($\overline{\ln w}$):** Full $\hat{\beta} = -0.0029$ ($\text{SE}=0.0086, p=0.7357$); Pre-2025 $\hat{\beta} = -0.0018$ ($\text{SE}=0.0102$); `+Occ Linear Trends` $\hat{\beta} = -0.0037$ ($\text{SE}=0.0144$).

### B. Unconditional Quantile Regressions — RIF-OLS (`04_iv_and_rif_inequality.py`, `tab_rif_quantiles.tex`, `N = 81,641`)
- **AI Exposure ($\text{AI\_Std}_o$):** Q10 $= +0.0561^{***}$ (`0.0195`), Q25 $= +0.1229^{***}$ (`0.0235`), Q50 $= +0.2751^{***}$ (`0.0334`), Q75 $= +0.2568^{***}$ (`0.0543`), Q90 $= +0.1495^{***}$ (`0.0481`), Mean OLS $= +0.1867^{***}$ (`0.0271`). Implied distributional spread: **50/10 = `+0.2190`**, **90/50 = `-0.1255`**.
- **AI Exposure $\times$ Skill Mismatch ($\text{AI\_Std}_o \times \text{Mismatched}_{it}$):** Q10 $= -0.0325$ (`0.0249`), Q25 $= -0.0480^{**}$ (`0.0224`), **Q50 $= -0.1326^{***}$ (`0.0217`)**, **Q75 $= -0.1248^{***}$ (`0.0366`)**, Q90 $= -0.0796^{*}$ (`0.0438`), **Mean OLS $= -0.0917^{***}$ (`0.0210`)**.

### C. Robustness Checks (`05_robustness_checks.py`)
- **Pre-GenAI Placebo (`2022Q1` on `2021Q3–2022Q3`, `N = 1,279` cells):** All null — `smi_edu` $+0.0127$ ($p=0.3790$), `ln_emp` $+0.0193$ ($p=0.6342$), `mean_ln_wage` $+0.0112$ ($p=0.4746$).
- **1% Winsorized Real Wages (`N = 81,566` workers):** Baseline $-0.0065$ ($\text{SE}=0.0074$) vs. Winsorized $-0.0070$ ($\text{SE}=0.0072$).
- **Age-Cohort Heterogeneity (Entry 20–29 vs. Mid-Career 30–49):** Mid-career mismatch $\hat{\beta} = -0.0186^{**}$ ($\text{SE}=0.0086, p=0.0319$) vs. Entry $-0.0062$ ($p=0.6114$); Wage DiD Entry $+0.0010$ vs. Mid $-0.0099$ (DDD $+0.0082, p=0.5101$).

---

## 7. Real MoSPI PLFS Runbook

```bash
.venv\Scripts\python.exe run_pipeline.py --clean
```
To replicate independently in Stata 17/18, run `stata/replicate_analysis.do` on `data/processed/plfs_worker_panel.dta`.
