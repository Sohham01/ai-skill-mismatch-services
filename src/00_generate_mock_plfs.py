#!/usr/bin/env python3
"""
00_generate_mock_plfs.py
------------------------
Generates a realistic synthetic dry-run dataset in `data/raw/` mimicking Indian
MoSPI PLFS urban regular/salaried service workers (ages 18-60, 2018Q1-2025Q4)
across all 6 locked NIC-2008 service sub-sectors and 18 representative 3-digit
NCO-2015 / ISCO-08 / SOC-2018 occupations.

Outputs written to `data/raw/`:
  - aioe_soc2018.csv            (soc_2018, aioe_score)
  - eloundou_occ_level.csv      (soc_2018, dv_rating_alpha, dv_rating_beta)
  - isco08_soc2018_xwalk.csv    (isco08_4d, soc_2018)
  - bls_oews_2019_emp.csv       (soc_2018, tot_emp)
  - cpi_urban.csv               (year, quarter, cpi_urban; base 2012=100)
  - onet_v23_Skills.txt         (tab-separated O*NET 23.0 35 skills IM & LV)
  - onet_v29_Skills.txt         (tab-separated O*NET 29.0 35 skills IM & LV)
  - plfs_raw.parquet            (synthetic worker-quarter microdata)

Data Generating Process (DGP) guarantees:
  1. Strict parallel trends prior to 2022Q4 (event_time < 0) across AI exposure.
  2. Post-2022Q4 Generative AI shock proportional to occupational LLM exposure
     (`dv_rating_beta` / `aioe_score`), producing rising skill mismatch,
     skill rotation in O*NET v23 -> v29, heterogeneous employment shifts,
     distributional wage divergence (50/10 compression vs. 90/50 widening),
     and entry-level (20-29) vs. mid-career (30-49) heterogeneity.
  3. Within-quarter normalized survey weights (`norm_weight` sums to 1.0).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

SEED = 20250401

# 6 locked NIC-2008 service sub-sectors and their valid 2-digit divisions
SECTOR_NIC2D: Dict[str, List[int]] = {
    "IT_Software": [62, 63],
    "Finance_Insurance": [64, 65, 66],
    "Prof_Tech_Services": [69, 70, 71, 72, 73, 74],
    "Admin_BPO_Support": [77, 78, 79, 80, 81, 82],
    "Health_Education": [85, 86, 87, 88],
    "Trade_Hospitality": [45, 46, 47, 55, 56],
}

# 18 representative 3-digit NCO-2015 / ISCO-08 occupations across the 6 sectors
# Tuple: (nco_3d, isco08_4d_list, soc_entries, primary_sector, secondary_sectors,
#         base_edu_mean, base_edu_sd, base_ln_wage, emp_weight_base)
# Each soc_entry: (soc_2018, aioe_score, alpha, beta, oews_emp)
OCCUPATION_CATALOG: List[Dict[str, object]] = [
    # --- IT_Software ---
    {
        "nco_3d": "251",
        "title": "Software and Applications Developers",
        "isco08_4d": ["2512", "2514"],
        "socs": [
            ("15-1252", 1.38, 0.52, 0.84, 1469200),
            ("15-1251", 1.29, 0.48, 0.80, 213900),
        ],
        "primary_sector": "IT_Software",
        "secondary_sectors": ["Finance_Insurance", "Prof_Tech_Services", "Admin_BPO_Support"],
        "edu_mean": 15.6,
        "edu_sd": 1.15,
        "base_ln_wage": 10.75,
        "rel_size": 1.35,
    },
    {
        "nco_3d": "252",
        "title": "Database and Network Professionals",
        "isco08_4d": ["2521", "2523"],
        "socs": [
            ("15-1245", 1.18, 0.42, 0.74, 132500),
            ("15-1244", 0.96, 0.34, 0.65, 347800),
        ],
        "primary_sector": "IT_Software",
        "secondary_sectors": ["Finance_Insurance", "Admin_BPO_Support"],
        "edu_mean": 15.2,
        "edu_sd": 1.25,
        "base_ln_wage": 10.55,
        "rel_size": 0.95,
    },
    {
        "nco_3d": "351",
        "title": "ICT Operations and User Support Technicians",
        "isco08_4d": ["3511", "3512"],
        "socs": [
            ("15-1232", 0.58, 0.28, 0.56, 654300),
            ("15-1231", 0.62, 0.30, 0.58, 198400),
        ],
        "primary_sector": "IT_Software",
        "secondary_sectors": ["Admin_BPO_Support", "Trade_Hospitality"],
        "edu_mean": 13.6,
        "edu_sd": 1.45,
        "base_ln_wage": 10.05,
        "rel_size": 1.00,
    },
    # --- Finance_Insurance ---
    {
        "nco_3d": "241",
        "title": "Finance Professionals and Analysts",
        "isco08_4d": ["2411", "2413"],
        "socs": [
            ("13-2011", 1.44, 0.46, 0.79, 1280700),
            ("13-2051", 1.48, 0.44, 0.76, 305200),
        ],
        "primary_sector": "Finance_Insurance",
        "secondary_sectors": ["Prof_Tech_Services", "IT_Software"],
        "edu_mean": 15.8,
        "edu_sd": 1.10,
        "base_ln_wage": 10.65,
        "rel_size": 1.20,
    },
    {
        "nco_3d": "331",
        "title": "Financial and Mathematical Associate Professionals",
        "isco08_4d": ["3312", "3313"],
        "socs": [
            ("13-2072", 1.12, 0.36, 0.68, 316800),
            ("43-3031", 1.05, 0.40, 0.72, 1516500),
        ],
        "primary_sector": "Finance_Insurance",
        "secondary_sectors": ["Admin_BPO_Support", "Trade_Hospitality"],
        "edu_mean": 14.3,
        "edu_sd": 1.35,
        "base_ln_wage": 10.20,
        "rel_size": 1.05,
    },
    {
        "nco_3d": "421",
        "title": "Tellers, Money Collectors and Related Clerks",
        "isco08_4d": ["4211", "4214"],
        "socs": [
            ("43-3071", 0.35, 0.22, 0.46, 444900),
            ("43-3011", 0.48, 0.26, 0.52, 241800),
        ],
        "primary_sector": "Finance_Insurance",
        "secondary_sectors": ["Trade_Hospitality", "Admin_BPO_Support"],
        "edu_mean": 13.0,
        "edu_sd": 1.50,
        "base_ln_wage": 9.85,
        "rel_size": 0.90,
    },
    # --- Prof_Tech_Services ---
    {
        "nco_3d": "242",
        "title": "Management and Organization Analysts",
        "isco08_4d": ["2421", "2422"],
        "socs": [
            ("13-1111", 1.34, 0.42, 0.74, 718700),
            ("13-1161", 1.30, 0.45, 0.77, 681900),
        ],
        "primary_sector": "Prof_Tech_Services",
        "secondary_sectors": ["Finance_Insurance", "IT_Software"],
        "edu_mean": 16.0,
        "edu_sd": 1.10,
        "base_ln_wage": 10.70,
        "rel_size": 1.10,
    },
    {
        "nco_3d": "261",
        "title": "Legal Professionals",
        "isco08_4d": ["2611", "2619"],
        "socs": [
            ("23-1011", 1.40, 0.44, 0.75, 657500),
            ("23-2011", 1.24, 0.46, 0.78, 325700),
        ],
        "primary_sector": "Prof_Tech_Services",
        "secondary_sectors": ["Finance_Insurance"],
        "edu_mean": 16.4,
        "edu_sd": 0.95,
        "base_ln_wage": 10.60,
        "rel_size": 0.85,
    },
    {
        "nco_3d": "214",
        "title": "Engineering and Technical Consultants",
        "isco08_4d": ["2141", "2142"],
        "socs": [
            ("17-2112", 0.78, 0.24, 0.48, 293900),
            ("17-2051", 0.64, 0.20, 0.42, 310600),
        ],
        "primary_sector": "Prof_Tech_Services",
        "secondary_sectors": ["IT_Software", "Admin_BPO_Support"],
        "edu_mean": 15.3,
        "edu_sd": 1.15,
        "base_ln_wage": 10.45,
        "rel_size": 0.95,
    },
    # --- Admin_BPO_Support ---
    {
        "nco_3d": "422",
        "title": "Client Information and BPO Contact Clerks",
        "isco08_4d": ["4222", "4225"],
        "socs": [
            ("43-4051", 0.88, 0.44, 0.76, 2918200),
            ("43-4171", 0.62, 0.32, 0.60, 1028500),
        ],
        "primary_sector": "Admin_BPO_Support",
        "secondary_sectors": ["IT_Software", "Finance_Insurance", "Trade_Hospitality"],
        "edu_mean": 13.8,
        "edu_sd": 1.45,
        "base_ln_wage": 9.80,
        "rel_size": 1.45,
    },
    {
        "nco_3d": "411",
        "title": "General Office and Data-Entry Clerks",
        "isco08_4d": ["4110", "4132"],
        "socs": [
            ("43-9061", 0.82, 0.38, 0.70, 2962100),
            ("43-9021", 0.92, 0.46, 0.80, 165900),
        ],
        "primary_sector": "Admin_BPO_Support",
        "secondary_sectors": ["Finance_Insurance", "Prof_Tech_Services", "Health_Education"],
        "edu_mean": 13.2,
        "edu_sd": 1.50,
        "base_ln_wage": 9.68,
        "rel_size": 1.30,
    },
    {
        "nco_3d": "541",
        "title": "Protective and Facility Security Workers",
        "isco08_4d": ["5414"],
        "socs": [
            ("33-9032", -0.88, 0.04, 0.10, 1118100),
        ],
        "primary_sector": "Admin_BPO_Support",
        "secondary_sectors": ["Trade_Hospitality", "Health_Education"],
        "edu_mean": 9.6,
        "edu_sd": 1.85,
        "base_ln_wage": 9.28,
        "rel_size": 1.05,
    },
    # --- Health_Education ---
    {
        "nco_3d": "231",
        "title": "University and Higher Education Teachers",
        "isco08_4d": ["2310"],
        "socs": [
            ("25-1011", 0.94, 0.34, 0.62, 102400),
            ("25-1021", 1.02, 0.36, 0.64, 41200),
        ],
        "primary_sector": "Health_Education",
        "secondary_sectors": ["Prof_Tech_Services"],
        "edu_mean": 16.6,
        "edu_sd": 0.85,
        "base_ln_wage": 10.48,
        "rel_size": 0.90,
    },
    {
        "nco_3d": "233",
        "title": "Secondary and Primary School Teachers",
        "isco08_4d": ["2330", "2341"],
        "socs": [
            ("25-2031", 0.42, 0.18, 0.38, 1050800),
            ("25-2021", 0.30, 0.14, 0.32, 1423100),
        ],
        "primary_sector": "Health_Education",
        "secondary_sectors": [],
        "edu_mean": 15.1,
        "edu_sd": 1.15,
        "base_ln_wage": 10.02,
        "rel_size": 1.35,
    },
    {
        "nco_3d": "222",
        "title": "Nursing and Allied Health Professionals",
        "isco08_4d": ["2221", "3221"],
        "socs": [
            ("29-1141", -0.34, 0.08, 0.22, 2982280),
            ("29-2061", -0.52, 0.06, 0.18, 697510),
        ],
        "primary_sector": "Health_Education",
        "secondary_sectors": [],
        "edu_mean": 13.8,
        "edu_sd": 1.35,
        "base_ln_wage": 9.95,
        "rel_size": 1.25,
    },
    # --- Trade_Hospitality ---
    {
        "nco_3d": "522",
        "title": "Shop Salespersons and Retail Associates",
        "isco08_4d": ["5223", "5221"],
        "socs": [
            ("41-2031", -0.42, 0.10, 0.24, 4307600),
            ("41-1011", -0.18, 0.14, 0.30, 1179800),
        ],
        "primary_sector": "Trade_Hospitality",
        "secondary_sectors": ["Admin_BPO_Support"],
        "edu_mean": 11.2,
        "edu_sd": 1.95,
        "base_ln_wage": 9.48,
        "rel_size": 1.50,
    },
    {
        "nco_3d": "512",
        "title": "Cooks and Kitchen Staff",
        "isco08_4d": ["5120"],
        "socs": [
            ("35-2014", -1.24, 0.02, 0.06, 1398900),
        ],
        "primary_sector": "Trade_Hospitality",
        "secondary_sectors": ["Health_Education"],
        "edu_mean": 8.8,
        "edu_sd": 2.05,
        "base_ln_wage": 9.24,
        "rel_size": 1.15,
    },
    {
        "nco_3d": "513",
        "title": "Waiters, Bartenders and Hospitality Attendants",
        "isco08_4d": ["5131", "5132"],
        "socs": [
            ("35-3031", -1.16, 0.02, 0.08, 2582400),
            ("35-3011", -1.10, 0.02, 0.08, 639700),
        ],
        "primary_sector": "Trade_Hospitality",
        "secondary_sectors": [],
        "edu_mean": 9.4,
        "edu_sd": 1.95,
        "base_ln_wage": 9.20,
        "rel_size": 1.15,
    },
]

# 35 standard O*NET Skills (2.A & 2.B taxonomy)
ONET_SKILLS: List[Tuple[str, str]] = [
    ("2.A.1.a", "Reading Comprehension"),
    ("2.A.1.b", "Active Listening"),
    ("2.A.1.c", "Writing"),
    ("2.A.1.d", "Speaking"),
    ("2.A.1.e", "Mathematics"),
    ("2.A.1.f", "Science"),
    ("2.A.2.a", "Critical Thinking"),
    ("2.A.2.b", "Active Learning"),
    ("2.A.2.c", "Learning Strategies"),
    ("2.A.2.d", "Monitoring"),
    ("2.B.1.a", "Social Perceptiveness"),
    ("2.B.1.b", "Coordination"),
    ("2.B.1.c", "Persuasion"),
    ("2.B.1.d", "Negotiation"),
    ("2.B.1.e", "Instructing"),
    ("2.B.1.f", "Service Orientation"),
    ("2.B.2.i", "Complex Problem Solving"),
    ("2.B.3.a", "Operations Analysis"),
    ("2.B.3.b", "Technology Design"),
    ("2.B.3.c", "Equipment Selection"),
    ("2.B.3.d", "Installation"),
    ("2.B.3.e", "Programming"),
    ("2.B.3.g", "Operations Monitoring"),
    ("2.B.3.h", "Operation and Control"),
    ("2.B.3.j", "Equipment Maintenance"),
    ("2.B.3.k", "Troubleshooting"),
    ("2.B.3.l", "Repairing"),
    ("2.B.3.m", "Quality Control Analysis"),
    ("2.B.4.e", "Judgment and Decision Making"),
    ("2.B.4.g", "Systems Analysis"),
    ("2.B.4.h", "Systems Evaluation"),
    ("2.B.5.a", "Time Management"),
    ("2.B.5.b", "Management of Financial Resources"),
    ("2.B.5.c", "Management of Material Resources"),
    ("2.B.5.d", "Management of Personnel Resources"),
]

# MoSPI PLFS general education codes -> formal schooling years
EDU_CODE_TO_YEARS: Dict[int, float] = {
    1: 0.0,
    2: 1.0,
    3: 2.0,
    4: 2.0,
    5: 3.0,
    6: 5.0,
    7: 8.0,
    8: 10.0,
    10: 12.0,
    11: 13.0,
    12: 15.0,
    13: 17.0,
}
VALID_EDU_CODES = np.array(sorted(EDU_CODE_TO_YEARS.keys()), dtype=int)
VALID_EDU_YEARS = np.array([EDU_CODE_TO_YEARS[c] for c in VALID_EDU_CODES], dtype=float)


def years_to_edu_code(years_arr: np.ndarray) -> np.ndarray:
    """Snap continuous schooling years to nearest valid MoSPI gen_edu_code."""
    idx = np.abs(years_arr[:, None] - VALID_EDU_YEARS[None, :]).argmin(axis=1)
    return VALID_EDU_CODES[idx]


def generate_auxiliary_tables(rng: np.random.Generator) -> pd.DataFrame:
    """Write AIOE, Eloundou, crosswalk, OEWS, CPI-Urban, and O*NET v23/v29 files."""
    aioe_rows = []
    eloundou_rows = []
    xwalk_rows = []
    oews_rows = []

    for occ in OCCUPATION_CATALOG:
        iscos: List[str] = occ["isco08_4d"]  # type: ignore[assignment]
        socs: List[Tuple[str, float, float, float, int]] = occ["socs"]  # type: ignore[assignment]
        for soc, aioe, alpha, beta, emp in socs:
            aioe_rows.append({"soc_2018": soc, "aioe_score": round(aioe, 4)})
            eloundou_rows.append(
                {
                    "soc_2018": soc,
                    "dv_rating_alpha": round(alpha, 4),
                    "dv_rating_beta": round(beta, 4),
                }
            )
            oews_rows.append({"soc_2018": soc, "tot_emp": int(emp)})
            for isco in iscos:
                xwalk_rows.append({"isco08_4d": isco, "soc_2018": soc})

    df_aioe = pd.DataFrame(aioe_rows).drop_duplicates("soc_2018")
    df_eloundou = pd.DataFrame(eloundou_rows).drop_duplicates("soc_2018")
    df_xwalk = pd.DataFrame(xwalk_rows).drop_duplicates()
    df_oews = pd.DataFrame(oews_rows).drop_duplicates("soc_2018")

    df_aioe.to_csv(RAW_DIR / "aioe_soc2018.csv", index=False)
    df_eloundou.to_csv(RAW_DIR / "eloundou_occ_level.csv", index=False)
    df_xwalk.to_csv(RAW_DIR / "isco08_soc2018_xwalk.csv", index=False)
    df_oews.to_csv(RAW_DIR / "bls_oews_2019_emp.csv", index=False)

    # --- CPI-Urban quarterly deflator (base 2012=100, realistic India urban path 2018-2025) ---
    cpi_rows = []
    cpi_val = 136.5  # ~2018Q1 India CPI-Urban
    for year in range(2018, 2026):
        for q in range(1, 5):
            # Mild seasonal + ~5.1% annualized inflation
            q_growth = 0.0125 + 0.0025 * np.sin(2 * np.pi * q / 4.0)
            if year == 2020 and q in (2, 3):
                q_growth += 0.004
            if year == 2022 and q in (2, 3):
                q_growth += 0.005
            cpi_val *= 1.0 + q_growth
            cpi_rows.append(
                {"year": year, "quarter": q, "cpi_urban": round(cpi_val, 2)}
            )
    df_cpi = pd.DataFrame(cpi_rows)
    df_cpi.to_csv(RAW_DIR / "cpi_urban.csv", index=False)

    # --- O*NET v23 and v29 Skills (35 skills, IM & LV) ---
    # Post-AI skill rotation proportional to dv_rating_beta
    v23_rows = []
    v29_rows = []
    # AI-complementary / rising skills vs. routine declining skills
    rising_ids = {
        "2.A.2.a", "2.A.2.b", "2.B.2.i", "2.B.3.a", "2.B.3.b",
        "2.B.3.e", "2.B.4.e", "2.B.4.g", "2.B.4.h", "2.B.1.a",
    }
    declining_ids = {
        "2.A.1.c", "2.A.1.a", "2.A.2.d", "2.B.3.g", "2.B.5.a",
    }

    beta_lookup = dict(zip(df_eloundou["soc_2018"], df_eloundou["dv_rating_beta"]))
    for soc, beta in beta_lookup.items():
        onet_soc = f"{soc}.00"
        base_vec = rng.uniform(1.8, 3.8, size=len(ONET_SKILLS))
        for idx, (eid, ename) in enumerate(ONET_SKILLS):
            im23 = float(np.clip(base_vec[idx] + (0.6 if eid in rising_ids else 0.0) * beta, 1.0, 5.0))
            lv23 = float(np.clip(im23 * 1.25 + rng.normal(0.0, 0.25), 0.5, 7.0))

            # Skill rotation from v23 -> v29 scales strongly with beta
            shift = 0.0
            if eid in rising_ids:
                shift = 1.45 * beta
            elif eid in declining_ids:
                shift = -1.20 * beta
            else:
                shift = rng.normal(0.0, 0.15 * beta + 0.03)

            im29 = float(np.clip(im23 + 0.55 * shift, 1.0, 5.0))
            lv29 = float(np.clip(lv23 + 0.95 * shift, 0.5, 7.0))

            v23_rows.append(
                {
                    "O*NET-SOC Code": onet_soc,
                    "Element ID": eid,
                    "Element Name": ename,
                    "Scale ID": "IM",
                    "Data Value": round(im23, 2),
                }
            )
            v23_rows.append(
                {
                    "O*NET-SOC Code": onet_soc,
                    "Element ID": eid,
                    "Element Name": ename,
                    "Scale ID": "LV",
                    "Data Value": round(lv23, 2),
                }
            )
            v29_rows.append(
                {
                    "O*NET-SOC Code": onet_soc,
                    "Element ID": eid,
                    "Element Name": ename,
                    "Scale ID": "IM",
                    "Data Value": round(im29, 2),
                }
            )
            v29_rows.append(
                {
                    "O*NET-SOC Code": onet_soc,
                    "Element ID": eid,
                    "Element Name": ename,
                    "Scale ID": "LV",
                    "Data Value": round(lv29, 2),
                }
            )

    pd.DataFrame(v23_rows).to_csv(RAW_DIR / "onet_v23_Skills.txt", sep="\t", index=False)
    pd.DataFrame(v29_rows).to_csv(RAW_DIR / "onet_v29_Skills.txt", sep="\t", index=False)
    return df_cpi


def generate_mock_plfs_microdata(rng: np.random.Generator, df_cpi: pd.DataFrame) -> pd.DataFrame:
    """
    Generate synthetic PLFS urban regular/salaried worker panel (2018Q1-2025Q4).

    Constructs occupation-level standardized AI exposure so the DGP embeds:
      - Exact zero differential pre-2022Q4 trends by AI exposure (parallel trends).
      - Post-2022Q4 GenAI shock on skill mismatch, employment, and wages.
      - Distinct NIC-2d occupational mixes so industry Bartik IV has strong first stage.
      - Realistic within-occupation wage distribution for RIF-OLS (50/10 compression
        + 90/50 widening for high-AI exposure + mismatch penalty).
      - Entry-level (20-29) vs. mid-career (30-49) cohort differential.
    """
    cpi_map = {
        (int(r.year), int(r.quarter)): float(r.cpi_urban)
        for r in df_cpi.itertuples(index=False)
    }

    # Compute occupation-level AIOE and beta to align DGP with script 01 aggregation
    occ_meta = []
    for occ in OCCUPATION_CATALOG:
        socs = occ["socs"]  # type: ignore[assignment]
        emps = np.array([s[4] for s in socs], dtype=float)
        aioe_o = float(np.average([s[1] for s in socs], weights=emps))
        beta_o = float(np.average([s[3] for s in socs], weights=emps))
        occ_meta.append({**occ, "aioe_o": aioe_o, "beta_o": beta_o})

    aioe_vals = np.array([m["aioe_o"] for m in occ_meta])
    aioe_mean, aioe_sd = float(aioe_vals.mean()), float(aioe_vals.std(ddof=0))
    for m in occ_meta:
        m["ai_std_o"] = (m["aioe_o"] - aioe_mean) / aioe_sd

    # Assign a stable occupation mix to each of the 26 NIC-2d divisions so that
    # cross-industry occupational shares vary realistically (powering Bartik IV)
    sector_occ_pool: Dict[str, List[Tuple[Dict[str, object], float]]] = {
        sec: [] for sec in SECTOR_NIC2D
    }
    for m in occ_meta:
        sector_occ_pool[m["primary_sector"]].append((m, 1.00 * float(m["rel_size"])))
        for sec2 in m["secondary_sectors"]:
            sector_occ_pool[sec2].append((m, 0.30 * float(m["rel_size"])))

    # Deterministic NIC-2d specific tilts around sector baseline
    nic2d_occ_weights: Dict[int, Tuple[str, List[Dict[str, object]], np.ndarray]] = {}
    for sec, nic_list in SECTOR_NIC2D.items():
        pool = sector_occ_pool[sec]
        occs_in_sec = [p[0] for p in pool]
        base_w = np.array([p[1] for p in pool], dtype=float)
        ai_vec = np.array([float(o["beta_o"]) for o in occs_in_sec])
        for idx_n, nic2 in enumerate(nic_list):
            # Vary AI-intensity share smoothly across NIC-2d divisions within each sector
            tilt = np.linspace(-0.7, 0.7, len(nic_list))[idx_n] if len(nic_list) > 1 else 0.0
            w = base_w * np.exp(tilt * (ai_vec - ai_vec.mean()) * 2.2)
            w = w / w.sum()
            nic2d_occ_weights[nic2] = (sec, occs_in_sec, w)

    # Sector-specific macro time shocks (absorbed by service_sector^yq FE)
    sector_macro_drift: Dict[str, float] = {
        "IT_Software": 0.0085,
        "Finance_Insurance": 0.0065,
        "Prof_Tech_Services": 0.0060,
        "Admin_BPO_Support": 0.0040,
        "Health_Education": 0.0045,
        "Trade_Hospitality": 0.0035,
    }

    # Build worker-quarter records across 32 quarters (2018Q1 - 2025Q4)
    # 120 workers per NIC-2d per quarter -> 26 * 32 * 120 = 99,840 rows
    workers_per_nic_q = 120
    chunks: List[pd.DataFrame] = []

    for year in range(2018, 2026):
        for quarter in range(1, 5):
            t_idx = (year - 2018) * 4 + (quarter - 1)  # 0..31
            event_time = (year - 2022) * 4 + (quarter - 4)  # -19..+12 (0 at 2022Q4)
            post = 1.0 if event_time > 0 else 0.0
            # Dynamic ramp post-2022Q4 (ChatGPT adoption ramps over 2023Q1-2025Q4)
            ramp = min(1.0, event_time / 8.0) if event_time > 0 else 0.0
            cpi = cpi_map[(year, quarter)]

            q_rows = []
            for nic2, (sec, occs_in_sec, base_probs) in nic2d_occ_weights.items():
                # Post-2022Q4 employment reallocation across occupations within sector
                # Routine / high-AI exposed jobs contract moderately relative to less exposed
                ai_arr = np.array([float(o["ai_std_o"]) for o in occs_in_sec])
                beta_arr = np.array([float(o["beta_o"]) for o in occs_in_sec])

                # Smooth post-shock shift in occupation employment weights (strictly zero pre-shock!)
                emp_shift = np.exp(post * (-0.095 * (0.45 + 0.55 * ramp) * ai_arr))
                probs = base_probs * emp_shift
                probs = probs / probs.sum()

                occ_choices = rng.choice(len(occs_in_sec), size=workers_per_nic_q, p=probs)

                # Allocate worker attributes vectorized per chosen occupation
                nco_3d = np.array([occs_in_sec[i]["nco_3d"] for i in occ_choices])
                ai_std = np.array([float(occs_in_sec[i]["ai_std_o"]) for i in occ_choices])
                beta_o = np.array([float(occs_in_sec[i]["beta_o"]) for i in occ_choices])
                edu_mu = np.array([float(occs_in_sec[i]["edu_mean"]) for i in occ_choices])
                edu_sd = np.array([float(occs_in_sec[i]["edu_sd"]) for i in occ_choices])
                base_w = np.array([float(occs_in_sec[i]["base_ln_wage"]) for i in occ_choices])

                # Demographics: ages 18-60, sex (1=Male, 2=Female)
                age = rng.integers(18, 61, size=workers_per_nic_q)
                sex = rng.choice([1, 2], size=workers_per_nic_q, p=[0.74, 0.26])
                entry_cohort = ((age >= 20) & (age <= 29)).astype(float)
                mid_cohort = ((age >= 30) & (age <= 49)).astype(float)

                # Education years: pre-2022Q4 stationary around occupation mean (zero pre-trend);
                # post-2022Q4 GenAI induces credential/skill mismatch (larger spread & upward
                # credentialing / displacement into mismatched tiers proportional to beta_o & ai_std)
                pre_noise = rng.normal(0.0, 1.0, size=workers_per_nic_q)
                # Increase dispersion and shift in post-GenAI proportional to AI exposure
                # Entry-level workers experience sharper mismatch disruption
                sd_mult = 1.0 + post * (0.48 + 0.38 * ramp) * np.maximum(0.0, beta_o) * (
                    1.0 + 0.30 * entry_cohort - 0.15 * mid_cohort
                )
                mean_shift = post * (0.34 + 0.36 * ramp) * np.maximum(0.0, ai_std + 0.6) * (
                    0.75 + 0.45 * entry_cohort
                )
                raw_edu_yrs = edu_mu + mean_shift + pre_noise * edu_sd * sd_mult
                gen_edu_code = years_to_edu_code(raw_edu_yrs)
                realized_edu_yrs = np.array([EDU_CODE_TO_YEARS[c] for c in gen_edu_code])

                # Indicator for education mismatch relative to pre-shock occupation norm
                z_pre_approx = (realized_edu_yrs - edu_mu) / np.maximum(edu_sd, 0.75)
                is_mismatched = (np.abs(z_pre_approx) > 1.0).astype(float)

                # Real log wage DGP:
                # - Sector-specific time trend (absorbed by service_sector^yq FE)
                # - Mincer returns to education & experience + gender gap
                # - Post-2022Q4 GenAI wage effect:
                #     * Mean effect: moderate positive complementarity for matched high-AI workers
                #       minus penalty for mismatched workers
                #     * Distributional shape (Brynjolfsson et al. 2025 + Acemoglu 2025):
                #       upper tail widens (+90/50) while lower tail compresses mildly (50/10)
                #     * Age heterogeneity (Deming & Noray 2020): mid-career faces steeper obsolescence
                #       flattening relative to entry-level AI-native workers in high-AI roles
                u_skill = rng.normal(0.0, 1.0, size=workers_per_nic_q)
                upper_tail = np.maximum(0.0, u_skill - 0.65)
                lower_tail = np.maximum(0.0, -0.65 - u_skill)

                macro_trend = sector_macro_drift[sec] * t_idx
                # Mild 2020Q2 COVID dip across all sectors
                covid_dip = -0.06 if (year == 2020 and quarter == 2) else 0.0
                # 2025 PLFS revamp base-weight scale change (neutralized by norm_weight!)
                revamp_weight_scale = 1.45 if year >= 2025 else 1.0

                ln_real_wage = (
                    base_w
                    + macro_trend
                    + covid_dip
                    + 0.052 * (realized_edu_yrs - edu_mu)
                    + 0.028 * (age - 30.0)
                    - 0.00038 * ((age - 30.0) ** 2)
                    - 0.14 * (sex == 2).astype(float)
                    # Post-GenAI mean + mismatch + distributional effects (zero before 2022Q4!)
                    + post * (0.042 + 0.048 * ramp) * ai_std
                    - 0.055 * is_mismatched
                    - post * 0.055 * np.maximum(0.0, ai_std + 0.5) * is_mismatched
                    # Distributional widening at top (90/50) & novice boost at bottom (50/10)
                    + post * (0.22 + 0.16 * ramp) * np.maximum(0.0, beta_o) * upper_tail
                    + post * 0.055 * np.maximum(0.0, beta_o) * lower_tail
                    # Entry vs mid-career obsolescence differential (Deming & Noray 2020)
                    + post * 0.032 * ai_std * entry_cohort
                    - post * 0.026 * ai_std * mid_cohort
                    # Idiosyncratic wage dispersion (increases with mismatch & AI exposure)
                    + (0.28 + 0.07 * is_mismatched + 0.15 * post * beta_o) * u_skill
                )

                # Convert real wage (2012 INR) to nominal INR via CPI-Urban
                nominal_wage = np.exp(ln_real_wage) * (cpi / 100.0)

                # Construct 5-digit NIC code under nic2
                sub_digits = rng.integers(101, 105, size=workers_per_nic_q)
                nic_5d = [f"{nic2:02d}{d:03d}" for d in sub_digits]

                # Sampling weights: reflect post-shock employment adjustment + revamp scale
                occ_emp_mult = np.exp(post * (-0.085 * (0.45 + 0.55 * ramp) * ai_std))
                raw_w = (
                    revamp_weight_scale
                    * occ_emp_mult
                    * rng.lognormal(mean=0.0, sigma=0.22, size=workers_per_nic_q)
                )

                q_rows.append(
                    pd.DataFrame(
                        {
                            "year": np.full(workers_per_nic_q, year, dtype=np.int32),
                            "quarter": np.full(workers_per_nic_q, quarter, dtype=np.int32),
                            "nic_5d": nic_5d,
                            "nco_3d": nco_3d,
                            "gen_edu_code": gen_edu_code.astype(np.int32),
                            "age": age.astype(np.int32),
                            "sex": sex.astype(np.int32),
                            "nominal_wage": np.round(nominal_wage, 2),
                            "raw_weight": raw_w,
                        }
                    )
                )

            df_q = pd.concat(q_rows, ignore_index=True)
            # Normalize weights strictly within each (year, quarter) cell
            df_q["norm_weight"] = df_q["raw_weight"] / df_q["raw_weight"].sum()
            df_q = df_q.drop(columns=["raw_weight"])
            chunks.append(df_q)

    df_all = pd.concat(chunks, ignore_index=True)
    df_all.to_parquet(RAW_DIR / "plfs_raw.parquet", index=False)
    return df_all


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("[00_generate_mock_plfs] Generating auxiliary exposure, crosswalk, CPI, and O*NET files...")
    df_cpi = generate_auxiliary_tables(rng)

    print("[00_generate_mock_plfs] Generating synthetic PLFS urban service worker microdata (2018Q1-2025Q4)...")
    df_plfs = generate_mock_plfs_microdata(rng, df_cpi)

    q_weight_check = df_plfs.groupby(["year", "quarter"])["norm_weight"].sum()
    max_dev = float(np.abs(q_weight_check - 1.0).max())
    print(
        f"[00_generate_mock_plfs] Done. Rows: {len(df_plfs):,} | "
        f"Quarters: {len(q_weight_check)} | Unique NCO-3d: {df_plfs['nco_3d'].nunique()} | "
        f"Max within-quarter weight dev: {max_dev:.2e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
