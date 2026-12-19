# Core Literature Notes & Econometric Mapping (`LIT-01` – `LIT-09`)

> **Project:** `ai-skill-mismatch-services` — *Skill Mismatch and AI-Driven Labour Market Transformation in Indian Urban Service Industries (MoSPI PLFS, 2018Q1–2025Q4)*  
> **Verification Status:** 8/9 primary PDFs extracted directly from `corpus/pdfs/`; `LIT-03` verified from official Felten–Raj–Seamans replication code (`corpus/pdfs/AIOE-main.zip` -> `AIOE, AIIE, and AIGE Construction.do`) and published SMJ (2021) formulas (`LIT-03` PDF marked `[ ] Manual PDF Needed` in `STATE.md`).

---

## 1. `LIT-01`: Acemoglu (2025) — *The Simple Macroeconomics of AI*
- **Source File:** `corpus/pdfs/LIT-01_Acemoglu_2025.pdf` (MIT Working Paper / *Economic Policy*, 2025)
- **Core Theoretical Architecture (Task-Based CES Production Function):**
  - Final output aggregates a continuum of tasks $z \in [0, N]$ via CES with elasticity of substitution $\sigma \ge 0$ (calibrated $\sigma \approx 0.5 < 1$, tasks are gross complements, following Humlum 2023 and Acemoglu & Restrepo 2022):
    $$Y = B(N) \left( \int_0^N y(z)^{\frac{\sigma - 1}{\sigma}} \, dz \right)^{\frac{\sigma}{\sigma - 1}} \tag{Eq. 1}$$
  - Task production function (perfect substitutes within task $z$):
    $$y(z) = A_L \gamma_L(z) l(z) + A_K \gamma_K(z) k(z), \quad z \in [0, N]$$
  - Competitive cost-minimization threshold $I$: capital performs tasks $z \le I$, labor performs $z > I$, where labor is used iff $\frac{w}{A_L \gamma_L(z)} < \frac{R(z)}{A_K \gamma_K(z)}$ with $R(z) = R(K)\rho(z)$.
- **Automation vs. Complementarity Channels & Wage Equations:**
  - **Extensive-margin automation ($\uparrow I$):**
    $$\frac{d \ln w}{dI} = \underbrace{\frac{1}{\sigma} \frac{d \ln Y}{dI}}_{\text{Productivity effect }(>0)} - \underbrace{\frac{1}{\sigma} \frac{\gamma_L(I)^{\sigma-1}}{\int_I^N \gamma_L(z)^{\sigma-1} dz}}_{\text{Displacement effect }(<0)}$$
    Automation raises productivity but displaces labor; when $R(K)$ is upward-sloping, displacement can dominate and depress wages and the labor share.
  - **Task complementarities ($\uparrow \gamma_L(z)$ or $\uparrow A_L$ for $z > I$):** Direct wage impact absent output expansion is $\frac{\sigma - 1}{\sigma} < 0$ when $\sigma < 1$, reducing the labor share unless offset by output expansion or new labor-intensive tasks ($\uparrow N$).
  - **New labor-intensive tasks ($\uparrow N$):**
    $$\frac{d \ln w}{dN} = \frac{1}{\sigma}\frac{d\ln Y}{dN} + \frac{1}{\sigma}\frac{\gamma_L(N)^{\sigma-1}}{\int_I^N \gamma_L(z)^{\sigma-1} dz} + \frac{\sigma-1}{\sigma}\frac{B'(N)}{B(N)} > 0 \tag{Eq. 17}$$
- **Hulten's Theorem (TFP, GDP & Easy vs. Hard Tasks):**
  $$d \ln \text{TFP} = \left. d \ln Y \right|_K = \int_0^N \chi(z)\pi_L(z)\,dz \tag{Eq. 12}$$
  $$d \ln Y = d \ln \text{TFP} + s_K \, d \ln K \tag{Eq. 13}$$
  Accounting for fraction $\mu_E$ of "easy-to-learn" tasks (cost savings $\bar{\pi}_E$) vs. "hard-to-learn" tasks ($\bar{\pi}_H \approx \frac{1}{4}\bar{\pi}_E$):
  $$d \ln \text{TFP} = \left[\mu_E \bar{\pi}_E + (1 - \mu_E)\bar{\pi}_H\right] \times \text{GDP share of impacted tasks}$$
- **Benchmark Elasticities & Calibrated Figures:**
  - Task elasticity of substitution: $\sigma = 0.5$.
  - Wage-bill-weighted share of U.S. tasks exposed (from Eloundou et al. $\beta$): $19.9\%$.
  - Share of exposed tasks profitably automatable within 10 years (Svanberg et al.): $23\%$ ($\Rightarrow 4.6\%$ of all tasks).
  - Average labor cost savings: $27\%$ (Noy & Zhang 2023 + Brynjolfsson et al. 2023) $\Rightarrow 15.4\%$ total cost savings.
  - **10-year TFP upper bound:** $\le 0.71\%$ baseline ($\approx 0.07\%/\text{yr}$); $\le 0.55\%$ (GDP $\le 0.90\%$) after adjusting for hard tasks ($\mu_E \le 0.74$).
- **Mapping to Our Pipeline & Manuscript:** Motivates the theoretical section in `paper/main.tex` distinguishing displacement vs. complementarity in Indian services (e.g., `Admin_BPO_Support` vs. `IT_Software` and `Prof_Tech_Services`).

---

## 2. `LIT-02`: Acemoglu & Restrepo (2022) — *Tasks, Automation, and the Rise in U.S. Wage Inequality*
- **Source File:** `corpus/pdfs/LIT-02_Acemoglu_Restrepo_2022.pdf` (*Econometrica*, Vol. 90, No. 5, pp. 1973–2016)
- **Core Task-Displacement Formula:**
  - Multi-industry CES task aggregator with task substitution elasticity $\lambda \ge 0$ (calibrated $\lambda = 0.5$, cost savings $\pi_i = 30\%$, $\sigma_i = 1$).
  - Automation-driven task displacement experienced by demographic/worker group $g$ in industry $i$ (Eq. 16):
    $$d \ln \Gamma_{gi}^{\text{auto}} = \frac{\omega_{gi}^R}{\omega_i^R} \cdot \frac{-d \ln s_i^{L,\text{auto}}}{1 + (\lambda - 1) s_i^L \pi_i} \tag{Eq. 16}$$
  - Aggregate direct task displacement for worker group $g$ across industries $i \in \mathcal{I}$ (Eq. 17):
    $$\text{Task Displacement}_g^{\text{direct}} = \sum_{i \in \mathcal{I}} \omega_g^i \cdot \frac{\omega_{gi}^R}{\omega_i^R} \cdot \frac{-d \ln s_i^{L,\text{auto}}}{1 + (\lambda - 1) s_i^L \pi_i} \tag{Eq. 17}$$
    where $\omega_g^i$ is industry $i$'s share of group $g$'s wage bill, $\omega_{gi}^R / \omega_i^R$ is group $g$'s share of routine-task wage bill in industry $i$, and $-d \ln s_i^{L,\text{auto}}$ is the automation-driven percent decline in industry $i$'s labor share (net of factor-price adjustments $s_i^K(1-\sigma_i)(d\ln w_i - d\ln R_i)$).
- **IV / Identification Strategy:**
  - Shift-share (Bartik) structure interacting pre-period (1980) group-industry routine specialization shares $\omega_g^i (\omega_{gi}^R / \omega_i^R)$ with industry-level automation shifters projected from adoption of industrial robots, dedicated machinery, and specialized software (which explain $45\%$ of observed industry labor share declines from 1987–2016).
  - Controls for industry demand shifters, SBTC (education $\times$ gender trends), markups/concentration, deunionization, and Chinese import competition.
- **Benchmark Findings:**
  - Direct task displacement accounts for **$50\%$–$70\%$** of changes in the U.S. wage structure across 500 demographic groups (1980–2016), compared to $\approx 10\%$ for standard SBTC.
- **Mapping to Our Pipeline:** Directly grounds our Bartik Shift-Share IV in `src/04_iv_and_rif_inequality.py`:
  $$Z_{jt} = \left(\sum_o s_{oj, 2018\text{--}21} \cdot \text{llm\_beta}_o\right) \times \mathbb{1}[t \ge \text{2022Q4}]$$
  using pre-GenAI occupational shares $s_{oj, 2018\text{--}21}$ inside each Indian service sub-sector $j$ interacted with exogenous U.S. task-level LLM exposure.

---

## 3. `LIT-03`: Felten, Raj & Seamans (2021) — *Occupational, Industry, and Geographic Exposure to Artificial Intelligence*
- **Source Status:** `[ ] Manual PDF Needed` in `STATE.md` (SMJ 2021 paywalled); **exact formulas extracted directly from official replication script** `AIOE-main/Input/AIOE, AIIE, and AIGE Construction.do` (inside `corpus/pdfs/AIOE-main.zip`) and `data/raw/AIOE_DataAppendix.xlsx`.
- **Exact AIOE Construction Formula (Official Code Lines 24–109):**
  1. **Application–Ability Mapping:** 10 AI applications ($i = 1, \dots, 10$, EFF progress / binary weights $x_i$) mapped via mTurk relatedness matrix $R_{ij}$ to 52 O*NET occupational abilities ($j = 1, \dots, 52$).
  2. **Ability-level exposure:** $A_j = \sum_{i=1}^{10} x_i R_{ij}$.
  3. **O*NET Occupation–Ability Weighting:** Importance (`IM`, 1–5) and Level (`LV`, 0–7) scaled to $[0, 1]$:
     $$I_{kj} = \frac{\text{IM}_{kj}}{5}, \quad L_{kj} = \frac{\text{LV}_{kj}}{7}, \quad w_{kj} = L_{kj} \times I_{kj}$$
  4. **Raw & Standardized AIOE:**
     $$\text{AIOE}_k^{\text{raw}} = \frac{\sum_{j=1}^{52} w_{kj} A_j}{\sum_{j=1}^{52} w_{kj}}$$
     Collapsed from 8-digit O*NET-SOC to 6-digit BLS SOC (`substr(onetsoccode, 1, 7)`) via simple mean across O*NET sub-codes, then standardized to mean $0$, SD $1$: $\text{AIOE}_k = \text{std}(\text{AIOE}_k^{\text{raw}})$.
- **Exact AIOE-to-AIIE Aggregation Weights & SOC-to-Industry Rules (Official Code Lines 115–173):**
  - Uses BLS OEWS 4-digit NAICS occupation-by-industry table keeping only `o_group == "detailed"` (6-digit SOC).
  - Drops unmatched SOC codes, computes industry employment shares $\omega_{k,n} = \frac{\text{tot\_emp}_{k,n}}{\sum_{k'} \text{tot\_emp}_{k',n}}$, and aggregates:
    $$\text{AIIE}_n^{\text{raw}} = \sum_{k \in n} \omega_{k,n} \cdot \text{AIOE}_k, \qquad \text{AIIE}_n = \text{std}(\text{AIIE}_n^{\text{raw}})$$
- **Mapping to Our Pipeline:** Grounding for `src/01_ingest_crosswalk.py` (split-adjusted 2019 BLS OEWS employment weighting from 6-digit SOC-2018 to 3-digit NCO-2015/ISCO-08) and `data/raw/AIOE_DataAppendix.xlsx`.

---

## 4. `LIT-04`: Eloundou, Manning, Mishkin & Rock (2024) — *GPTs are GPTs: Labor Market Impact Potential of LLMs*
- **Source File:** `corpus/pdfs/LIT-04_Eloundou_2024.pdf` (arXiv:2303.10130 / *Science*, 2024) & `data/raw/eloundou_occ_level_raw.csv`
- **Exposure Rubric Definitions (50% Time-Reduction Threshold at Constant Quality):**
  - **$E_0$ (No Exposure):** Minimal or no time reduction from LLMs or LLM-powered software.
  - **$E_1$ (Direct LLM Exposure):** Access to an LLM alone (e.g., ChatGPT / Playground API) cuts task completion time by $\ge 50\%$ at equivalent quality.
  - **$E_2$ (LLM + Complementary Software/Tooling):** Direct LLM alone cannot cut time by $50\%$, but additional software/tooling built atop an LLM (or multimodal/image integration) achieves $\ge 50\%$ time reduction.
  - Core O*NET tasks receive **twice the weight** of supplemental tasks when aggregating tasks/DWAs to 6-digit SOC occupations (weights sum to 1).
- **Formal Occupational Exposure Indices (Table 2, p. 8):**
  $$\alpha_o = E_{1,o} \quad \text{(Direct LLM exposure)}$$
  $$\beta_o = E_{1,o} + 0.5 \cdot E_{2,o} \quad \text{(Preferred: Direct LLM + half-weight LLM-powered software)}$$
  $$\zeta_o = E_{1,o} + E_{2,o} \quad \text{(Upper bound: Direct LLM + full-weight LLM-powered software)}$$
- **Benchmark Figures & Validation:**
  - $\approx 80\%$ of U.S. workforce has $\ge 10\%$ of tasks exposed; $\approx 19\%$ has $\ge 50\%$ of tasks exposed ($\beta$); $\approx 15\%$ of all U.S. tasks exposed under $\alpha$ rising to $47\%$–$56\%$ under $\zeta$.
  - Human vs. GPT-4 (Rubric 1) Pearson correlations: $r = 0.223$ ($\alpha$), $r = 0.591$ ($\beta$), $r = 0.654$ ($\zeta$).
  - Higher-wage occupations and programming/writing-intensive roles exhibit higher $\beta$; science & critical-thinking roles negatively correlated with exposure.
- **Mapping to Our Pipeline:** `dv_rating_beta` ($\beta_o$) is our primary GenAI treatment intensity (`llm_beta`) in `src/01_ingest_crosswalk.py`, `src/03_did_event_study.py`, and Bartik IV in `src/04_iv_and_rif_inequality.py`, cross-checked against AIOE (`ai_std`).

---

## 5. `LIT-05`: Acemoglu, Autor, Hazell & Restrepo (2022) — *Artificial Intelligence and Jobs: Evidence from Online Vacancies*
- **Source File:** `corpus/pdfs/LIT-05_Acemoglu_Autor_2022.pdf` (*Journal of Labor Economics*, Vol. 40, No. S1, pp. S293–S340)
- **Theoretical Labor-Demand Elasticity (Proposition 2, Eq. 5, p. 9):**
  $$d \ln \ell_e = \left[-1 + (\varepsilon_e r_e - 1)\pi_e\right] \cdot \text{Exposure to AI}_e$$
  where $-1$ is task displacement, $\varepsilon_e > 1$ is establishment demand elasticity, $r_e > 0$ is pass-through, and $\pi_e \ge 0$ is AI cost reduction.
- **Skill-Change / Skill-Replacement Metrics (p. 26):**
  $$\text{Negative Skill Change}_{e, t_2, t_1} = -\sum_{s=1}^S \min\left(\frac{\text{skill}_{e, t_2}^s}{\text{vacancies}_{e, t_2}} - \frac{\text{skill}_{e, t_1}^s}{\text{vacancies}_{e, t_1}},\; 0\right)$$
  $$\text{Positive Skill Change}_{e, t_2, t_1} = \sum_{s=1}^S \max\left(\frac{\text{skill}_{e, t_2}^s}{\text{vacancies}_{e, t_2}} - \frac{\text{skill}_{e, t_1}^s}{\text{vacancies}_{e, t_1}},\; 0\right)$$
- **Establishment & Occupation Regression Specs & Benchmarks:**
  - Long-difference regressions of $\Delta \text{asinh}(\text{non-AI vacancies})$ and positive/negative skill change (2010–2018) on baseline (2010–12) establishment AI exposure (Felten et al., Webb, SML) with industry/firm/state controls (excluding AI-producing NAICS 51 & 54).
  - **Benchmarks (Felten et al. measure):** $+1$ SD baseline AI exposure $\Rightarrow$ $+15\%$ AI vacancy posting (Table 1); $+0.54$ to $+1.00$ negative skill change (Table 3); $-13.80$ ($\text{SE}=4.22$) points in $\Delta\text{asinh}$ non-AI hiring (Table 5); aggregate occupation/industry employment & wage effects were small/undetectable pre-GenAI (2010–2018).
- **Mapping to Our Pipeline:** Motivates testing whether post-2022Q4 Generative AI triggers detectable occupation-sector skill churn (`skill_shift_o`, `smi_edu`) and employment/wage shifts in Indian services (`src/02_construct_mismatch_index.py`, `src/03_did_event_study.py`).

---

## 6. `LIT-06`: Brynjolfsson, Li & Raymond (2025) — *Generative AI at Work*
- **Source File:** `corpus/pdfs/LIT-06_Brynjolfsson_2025.pdf` (*Quarterly Journal of Economics*, Vol. 140, No. 2, pp. 889–942)
- **Empirical Design:**
  - Staggered rollout of a GPT-3–based conversational assistant across $5,172$ customer-support agents ($3{,}006{,}395$ chats, $133$ teams, Fortune 500 enterprise software firm + subcontractors, including international BPO agents).
  - Sun & Abraham (2021) interaction-weighted event-study estimator with agent, year-month, location, and tenure-month fixed effects; SEs clustered at agent level.
- **Within-Occupation Novice vs. Expert Productivity Compression Findings:**
  - **Average productivity gain:** $+15\%$ increase in resolutions per hour (RPH; $-8.5\%$ average handle time, $+15\%$ chats/hour multitasking, $+1.3$ pp resolution rate).
  - **Heterogeneity / Compression:** Less-experienced and bottom-quintile workers gain **$\sim 30\%$** in RPH (2-month-tenure treated agents match $>6$-month untreated agents), whereas top-quintile / most-experienced agents see minimal speed gains and slight quality declines.
  - **Tacit knowledge diffusion:** AI codifies tacit best practices of top performers and improves English fluency disproportionately among international support agents.
- **Mapping to Our Pipeline:** Directly frames our distributional hypotheses in `src/04_iv_and_rif_inequality.py` (50/10 compression vs. 90/50 divergence in RIF-OLS across $\tau \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$) and our entry-level (20–29) vs. mid-career (30–49) heterogeneity check in `src/05_robustness_checks.py`, particularly relevant to India's `Admin_BPO_Support` and `IT_Software` workforce.

---

## 7. `LIT-07`: Deming & Noray (2020) — *Earnings Dynamics, Changing Job Skills, and STEM Careers*
- **Source File:** `corpus/pdfs/LIT-07_Deming_Noray_2020.pdf` (*Quarterly Journal of Economics*, Vol. 135, No. 4, pp. 1965–2005)
- **Skill-Change / Skill-Obsolescence Index Formula (Eq. 1, p. 1976):**
  $$\text{SkillChange}_o = \sum_{s=1}^S \left| \left(\frac{\text{Skill}_o^s}{\text{JobAds}_o}\right)_{2019} - \left(\frac{\text{Skill}_o^s}{\text{JobAds}_o}\right)_{2007} \right| \tag{Eq. 1}$$
  - Vacancy-weighted mean $= 3.01$ ($\text{SD} = 1.03$ at 6-digit SOC; $0.93$ at 3-digit SOC). Highest in Computer occupations (SOC 151: $4.795$), Advertising/Marketing (112: $4.043$), Engineers (172: $3.772$), Financial Specialists (132: $3.751$); lowest in Food/Hospitality & personal services ($1.37$–$1.95$).
- **Age-Cohort Earnings Flattening & Obsolescence Model (Eqs. 2–3, pp. 1983–1984):**
  $$Y_{j^*, t} = w_{j^*} \underbrace{\left(H_{j^*} + (t - 1)a\right)}_{\text{On-the-job Learning}} \cdot \underbrace{(1 - \Delta_{j^*})^{t-1}}_{\text{Skill Obsolescence}} \tag{Eq. 2}$$
  $$\frac{\partial}{\partial (\Delta_1 / \Delta_2)} \left[\frac{w_1(H_1+a)(1-\Delta_1)}{w_2(H_2+a)(1-\Delta_2)}\right] = -\frac{w_1(H_1+a)}{w_2(H_2+a)} < 0 \tag{Eq. 3}$$
  - **Key prediction:** Rapid skill turnover ($\Delta_j$) depreciates vintage human capital, flattening the age-earnings profile and causing faster exit of mid-career/older workers from tech-intensive careers (entry-level premium highest at age 24, declining steeply by age 40).
- **Mapping to Our Pipeline:** Grounds our O*NET v23$\to$v29 cosine-distance skill-shift index (`skill_shift_o`) in `src/02_construct_mismatch_index.py` and directly motivates the Entry-Level (20–29) vs. Mid-Career (30–49) age-cohort heterogeneity test in `src/05_robustness_checks.py`.

---

## 8. `LIT-08`: Albanesi, Dias da Silva, Jimeno, Lamo & Wabitsch (2023) — *New Technologies and Jobs in Europe*
- **Source File:** `corpus/pdfs/LIT-08_Albanesi_2023.pdf` (ECB Working Paper Series No. 2831)
- **Cross-Country Occupation–Sector Regression Specification (Eq. 8, p. 18):**
  $$y_{so, c} = \alpha_c + \alpha_s + \beta_c X_{so, c} + \varepsilon_{so, c} \tag{Eq. 8}$$
  - Unit of observation: 3-digit ISCO-08 occupation $\times$ NACE sector cell ($so$) in country $c$ (16 European countries, 2011–2019), weighted by cells' average labor supply, SEs clustered by country.
  - $y_{so,c}$: (i) midpoint-normalized percentage change in employment share (winsorized at 1% / 99%), or (ii) change in within-country wage distribution centile.
  - Fixed effects: country ($\alpha_c$), sector ($\alpha_s$), and robustness with $\alpha_c \times \alpha_s$ plus Webb software/robot controls.
- **ISCO-08 Crosswalk Handling (pp. 13–14):**
  - Bridges U.S. SOC exposure indices (Felten et al. AIOE, Webb AI/Software) to 3-digit ISCO-08 codes; standardizes raw scores at 3-digit ISCO into employment-weighted percentiles (and $[0,1]$ normalized AIOE). Notes ISCO-88 $\to$ ISCO-08 structural break in 2011.
- **Benchmark Elasticities (Tables 3–4, pp. 20–21):**
  - **Employment share (Felten et al. AI):** $+0.174^{***}$ ($\text{SE}=0.044$) overall; $+0.219^{***}$ for younger workers; $+0.266^{***}$ for high-educated; insignificant/negative ($-0.088$) for low-educated. (Webb AI: $+0.104^{***}$, $\text{SE}=0.035$).
  - **Relative wage centile (Felten et al. AI):** $-0.013^{*}$ ($\text{SE}=0.007$) overall (modest/muted wage effects in rigid European collective-bargaining markets).
- **Mapping to Our Pipeline:** Directly informs our SOC-2018 $\to$ ISCO-08 $\to$ 3-digit NCO-2015 crosswalk in `src/01_ingest_crosswalk.py`, our 1% winsorization robustness check in `src/05_robustness_checks.py`, and our `occ_ind + service_sector^yq` fixed-effects design in `src/03_did_event_study.py`.

---

## 9. `LIT-09`: Firpo, Fortin & Lemieux (2009) — *Unconditional Quantile Regressions*
- **Source File:** `corpus/pdfs/LIT-09_Firpo_Fortin_Lemieux_2009.pdf` (*Econometrica*, Vol. 77, No. 3, pp. 953–973)
- **Exact Recentered Influence Function (RIF) Formula (Section 2.2, p. 958):**
  For the $\tau$-th unconditional quantile $q_\tau = \inf_q \{q : F_Y(q) \ge \tau\}$:
  $$\text{IF}(y;\, q_\tau, F_Y) = \frac{\tau - \mathbb{1}\{y \le q_\tau\}}{f_Y(q_\tau)}$$
  $$\text{RIF}(y;\, q_\tau, F_Y) = q_\tau + \frac{\tau - \mathbb{1}\{y \le q_\tau\}}{f_Y(q_\tau)} = c_{1,\tau}\,\mathbb{1}\{y > q_\tau\} + c_{2,\tau}$$
  where $c_{1,\tau} = \frac{1}{f_Y(q_\tau)}$ and $c_{2,\tau} = q_\tau - c_{1,\tau}(1 - \tau)$, satisfying $\mathbb{E}[\text{RIF}(Y; q_\tau)] = q_\tau$.
- **Unconditional Quantile Partial Effect (UQPE, Eq. 5–6, p. 958):**
  $$\alpha(\tau) = \int \frac{d\,\mathbb{E}[\text{RIF}(Y; q_\tau) \mid X = x]}{dx}\,dF_X(x) = \frac{1}{f_Y(q_\tau)} \int \frac{d\,\Pr[Y > q_\tau \mid X = x]}{dx}\,dF_X(x)$$
- **Gaussian KDE & Bandwidth Convention (Section 3, p. 961):**
  $$\hat{f}_Y(\hat{q}_\tau) = \frac{1}{N \cdot b} \sum_{i=1}^N K_Y\!\left(\frac{Y_i - \hat{q}_\tau}{b}\right)$$
  Standard empirical implementation uses the Gaussian kernel $K_Y(z) = \frac{1}{\sqrt{2\pi}}e^{-z^2/2}$ with Silverman's rule-of-thumb bandwidth:
  $$b = 0.9 \cdot \min\!\left(\hat{\sigma}_Y,\; \frac{\text{IQR}_Y}{1.34}\right) N^{-1/5}$$
  (with survey weights $w_i$ entering both the weighted quantile $\hat{q}_\tau$, weighted $\hat{\sigma}_Y, \text{IQR}_Y$, and weighted KDE $\hat{f}_Y(\hat{q}_\tau) = \frac{\sum_i w_i K_Y((Y_i - \hat{q}_\tau)/b)}{b \sum_i w_i}$).
- **RIF-OLS Estimator:** Regress $\widehat{\text{RIF}}(Y_i; \hat{q}_\tau)$ on covariates $X_i$ and fixed effects via weighted OLS; directly comparable to Stata's `rifhdreg` (Rios-Avila 2020).
- **Mapping to Our Pipeline:** Implemented verbatim in `src/04_iv_and_rif_inequality.py` across $\tau \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$ with weighted Gaussian KDE (Silverman bandwidth), `service_sector + yq` FE, and `nco_3d` clustered SEs, replicated in `stata/replicate_analysis.do` via `rifhdreg`.
