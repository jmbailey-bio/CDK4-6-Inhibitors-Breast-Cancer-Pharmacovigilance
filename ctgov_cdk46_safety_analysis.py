#!/usr/bin/env python3
"""Pillar 1: Live ClinicalTrials.gov API v2 Pivotal Phase 3 CDK4/6 Inhibitor Safety Synthesis.

Synthesizes posted adverseEventsModule data across all 10 pivotal Phase 3 randomized
controlled trials of FDA-approved CDK4/6 inhibitors (ribociclib, palbociclib, abemaciclib)
in hormone receptor-positive/HER2-negative (HR+/HER2-) early and metastatic breast cancer:

  - Ribociclib (Metastatic, k=3):
      MONALEESA-2 (NCT01958021), MONALEESA-3 (NCT02422615), MONALEESA-7 (NCT02278120)
  - Palbociclib (Metastatic k=2 + Adjuvant EBC k=2):
      PALOMA-2 (NCT01740427), PALOMA-3 (NCT01942135),
      PALLAS (NCT02513394), PENELOPE-B (NCT01864746)
  - Abemaciclib (Metastatic k=2 + Adjuvant EBC k=1):
      MONARCH-2 (NCT02107703), MONARCH-3 (NCT02246621), monarchE (NCT03155997)

Also programmatically audits non-posted late-2026 registry anchors:
  - NATALEE (NCT03701334, hasResults=False)
  - MegaMOST (NCT04116541, hasResults=False)

Methodological safeguards:
  1. Strict randomized On-treatment arm extraction: excludes post-treatment survival
     follow-up and crossover groups in MONALEESA-2, MONALEESA-3 (where EG002 is Placebo
     On-treatment while EG001 is Ribociclib Post-treatment follow-up), and MONALEESA-7.
  2. Automatic MedDRA vocabulary version audit & deduplication if multiple MedDRA versions
     appear in seriousEvents.
  3. Exact denominator alignment (seriousNumAtRisk for SAEs, otherNumAtRisk for other AEs,
     deathsNumAtRisk for mortality) with explicit mortality_scope classification
     (on_treatment_only vs full_posted_followup).
  4. Prespecified clinical SAE baskets matched strictly to MedDRA Preferred Terms
     (never SOC rollups, protecting against PENELOPE-B's 35 seriousEvents rows
     comprising 18 SOC rollups and 17 itemized Preferred Terms at frequencyThreshold=1),
     reporting exact [LB-UB] overlap bounds: LB = max(PT events), UB = min(N_arm, sum(PT events)).
  5. Within-molecule and setting-stratified Yusuf-Peto (both UB and LB), Mantel-Haenszel
     (exact RBG variance, no continuity correction), and DerSimonian-Laird random-effects
     pooled odds ratios, plus Cochran Q_between heterogeneity interaction tests and BH-FDR.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "ctgov"
USER_AGENT = "jmbailey-bio-open-science/1.0"

TRIAL_SPECS: list[dict[str, Any]] = [
    {
        "trial_name": "MONALEESA-2",
        "nct_id": "NCT01958021",
        "drug": "Ribociclib",
        "setting": "metastatic",
        "endocrine_backbone": "Letrozole (NSAI)",
        "blinding": "Double-Blind",
        "allocation_ratio": "1:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": ["EG002", "EG003", "EG004", "EG005"],
        "mortality_scope": "on_treatment_only",
        "followup_death_groups": {"exp": "EG003", "ctrl": "EG004"},
        "period_note": "Randomized On-treatment only; crossover (EG002/EG005) and post-treatment survival FU (EG003/EG004) excluded",
    },
    {
        "trial_name": "MONALEESA-3",
        "nct_id": "NCT02422615",
        "drug": "Ribociclib",
        "setting": "metastatic",
        "endocrine_backbone": "Fulvestrant",
        "blinding": "Double-Blind",
        "allocation_ratio": "2:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG002",
        "excluded_group_ids": ["EG001", "EG003", "EG004", "EG005"],
        "mortality_scope": "on_treatment_only",
        "followup_death_groups": {"exp": "EG001", "ctrl": "EG003"},
        "period_note": "Randomized On-treatment only (EG000 vs EG002); post-treatment FU (EG001/EG003) and crossover (EG004/EG005) excluded",
    },
    {
        "trial_name": "MONALEESA-7",
        "nct_id": "NCT02278120",
        "drug": "Ribociclib",
        "setting": "metastatic",
        "endocrine_backbone": "NSAI or Tamoxifen + Goserelin",
        "blinding": "Double-Blind",
        "allocation_ratio": "1:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": ["EG002", "EG003", "EG004", "EG005"],
        "mortality_scope": "on_treatment_only",
        "followup_death_groups": {"exp": "EG003", "ctrl": "EG004"},
        "period_note": "Randomized On-treatment only; crossover (EG002/EG005) and post-treatment survival FU (EG003/EG004) excluded",
    },
    {
        "trial_name": "PALOMA-2",
        "nct_id": "NCT01740427",
        "drug": "Palbociclib",
        "setting": "metastatic",
        "endocrine_backbone": "Letrozole (NSAI)",
        "blinding": "Double-Blind",
        "allocation_ratio": "2:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": [],
        "mortality_scope": "on_treatment_28d",
        "followup_death_groups": {},
        "period_note": "Randomized treatment through 28 days post-last dose",
    },
    {
        "trial_name": "PALOMA-3",
        "nct_id": "NCT01942135",
        "drug": "Palbociclib",
        "setting": "metastatic",
        "endocrine_backbone": "Fulvestrant",
        "blinding": "Double-Blind",
        "allocation_ratio": "2:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": [],
        "mortality_scope": "full_posted_followup",
        "followup_death_groups": {},
        "period_note": "AEs/SAEs through 28 days post-last dose; all-cause mortality reflects full survival follow-up (ITT N=347 vs 174)",
    },
    {
        "trial_name": "PALLAS",
        "nct_id": "NCT02513394",
        "drug": "Palbociclib",
        "setting": "adjuvant_ebc",
        "endocrine_backbone": "Physician-choice Adjuvant ET",
        "blinding": "Open-Label",
        "allocation_ratio": "1:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": [],
        "mortality_scope": "full_posted_followup",
        "followup_death_groups": {},
        "period_note": "As-treated adjuvant EBC safety cohort (up to 4 yr follow-up)",
    },
    {
        "trial_name": "PENELOPE-B",
        "nct_id": "NCT01864746",
        "drug": "Palbociclib",
        "setting": "adjuvant_ebc",
        "endocrine_backbone": "Physician-choice Adjuvant ET",
        "blinding": "Double-Blind",
        "allocation_ratio": "1:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": [],
        "mortality_scope": "full_posted_followup",
        "followup_death_groups": {},
        "period_note": "Adjuvant EBC high-risk residual disease; CT.gov seriousEvents has 35 rows: 18 SOC rollups (excluded by exact PT matching) and 17 itemized PTs (frequencyThreshold=1, all recorded SAEs); residual undercount reflects unitemized SOC-level mass (e.g., Infections SOC 19/25 vs itemized infection PTs summing to 16/13)",
    },
    {
        "trial_name": "MONARCH-2",
        "nct_id": "NCT02107703",
        "drug": "Abemaciclib",
        "setting": "metastatic",
        "endocrine_backbone": "Fulvestrant",
        "blinding": "Double-Blind",
        "allocation_ratio": "2:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": [],
        "mortality_scope": "full_posted_followup",
        "followup_death_groups": {},
        "period_note": "Safety set (N=441 vs 223); all-cause mortality reflects full survival follow-up up to 7.6 yr (ITT N=446 vs 223)",
    },
    {
        "trial_name": "MONARCH-3",
        "nct_id": "NCT02246621",
        "drug": "Abemaciclib",
        "setting": "metastatic",
        "endocrine_backbone": "NSAI (Anastrozole/Letrozole)",
        "blinding": "Double-Blind",
        "allocation_ratio": "2:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": [],
        "mortality_scope": "full_posted_followup",
        "followup_death_groups": {},
        "period_note": "Safety set (N=327 vs 161); all-cause mortality up to 32 mo (ITT N=328 vs 165)",
    },
    {
        "trial_name": "monarchE",
        "nct_id": "NCT03155997",
        "drug": "Abemaciclib",
        "setting": "adjuvant_ebc",
        "endocrine_backbone": "Physician-choice Adjuvant ET",
        "blinding": "Open-Label",
        "allocation_ratio": "1:1",
        "design_role": "pivotal_rct",
        "exp_group_id": "EG000",
        "ctrl_group_id": "EG001",
        "excluded_group_ids": [],
        "mortality_scope": "full_posted_followup",
        "followup_death_groups": {},
        "period_note": "Adjuvant EBC high-risk cohort (150 mg BID x 2 yr; baseline to 32 mo posted module)",
    },
    {
        "trial_name": "NATALEE",
        "nct_id": "NCT03701334",
        "drug": "Ribociclib",
        "setting": "adjuvant_ebc",
        "endocrine_backbone": "NSAI (Letrozole/Anastrozole)",
        "blinding": "Open-Label",
        "allocation_ratio": "1:1",
        "design_role": "unposted_anchor",
        "exp_group_id": "",
        "ctrl_group_id": "",
        "excluded_group_ids": [],
        "mortality_scope": "not_posted",
        "followup_death_groups": {},
        "period_note": "No CT.gov results posted (hasResults=False); anchored via PMID:38507751, PMID:39442617, PMID:43057383",
    },
    {
        "trial_name": "MegaMOST",
        "nct_id": "NCT04116541",
        "drug": "Ribociclib + Siremadlin",
        "setting": "advanced_solid_tumors",
        "endocrine_backbone": "MDM2 antagonist combination (Phase 2 platform)",
        "blinding": "Open-Label",
        "allocation_ratio": "Single-Arm Cohort",
        "design_role": "unposted_anchor",
        "exp_group_id": "",
        "ctrl_group_id": "",
        "excluded_group_ids": [],
        "mortality_scope": "not_posted",
        "followup_death_groups": {},
        "period_note": "No CT.gov results posted (hasResults=False); anchored via PMID:43135302",
    },
]

# Prespecified clinical SAE baskets (case-insensitive exact MedDRA Preferred Term sets; zero SOC rollups)
SAE_BASKETS: dict[str, set[str]] = {
    "febrile_neutropenia_neutropenia_sae": {
        "febrile neutropenia",
        "neutropenia",
        "neutrophil count decreased",
        "agranulocytosis",
        "neutropenic sepsis",
    },
    "qtc_arrhythmia_cardiac_sae": {
        "electrocardiogram qt prolonged",
        "torsade de pointes",
        "syncope",
        "ventricular tachycardia",
        "ventricular fibrillation",
        "ventricular arrhythmia",
        "cardiac arrest",
        "sudden death",
        "arrhythmia",
        "tachyarrhythmia",
    },
    "hepatobiliary_dili_sae": {
        "alanine aminotransferase increased",
        "aspartate aminotransferase increased",
        "drug-induced liver injury",
        "hepatotoxicity",
        "hepatitis",
        "hepatitis acute",
        "hepatitis toxic",
        "autoimmune hepatitis",
        "hepatic failure",
        "acute hepatic failure",
        "hyperbilirubinaemia",
        "hyperbilirubinemia",
        "blood bilirubin increased",
        "transaminases increased",
        "hypertransaminasaemia",
        "hepatic enzyme increased",
        "hepatic cytolysis",
        "hepatic function abnormal",
        "liver injury",
        "liver disorder",
        "liver function test abnormal",
        "liver function test increased",
        "jaundice",
    },
    "ild_pneumonitis_sae": {
        "pneumonitis",
        "interstitial lung disease",
        "pulmonary fibrosis",
        "organising pneumonia",
        "organizing pneumonia",
        "acute respiratory distress syndrome",
    },
    "vte_pe_dvt_sae": {
        "pulmonary embolism",
        "deep vein thrombosis",
        "venous thrombosis",
        "embolism",
        "thrombosis",
        "jugular vein thrombosis",
        "subclavian vein thrombosis",
        "portal vein thrombosis",
        "axillary vein thrombosis",
        "pelvic venous thrombosis",
        "cerebral venous thrombosis",
        "superior sagittal sinus thrombosis",
        "thrombophlebitis",
    },
    "diarrhea_gi_dehydration_aki_sae": {
        "diarrhoea",
        "diarrhea",
        "dehydration",
        "acute kidney injury",
        "renal failure",
        "renal impairment",
        "prerenal failure",
        "colitis",
    },
    "serious_infection_pneumonia_sepsis_sae": {
        "pneumonia",
        "pneumonia bacterial",
        "pneumonia aspiration",
        "pneumonia influenzal",
        "pneumonia streptococcal",
        "atypical pneumonia",
        "sepsis",
        "septic shock",
        "urosepsis",
        "escherichia sepsis",
        "listeria sepsis",
        "erysipelothrix sepsis",
        "bacteraemia",
        "bacteremia",
        "staphylococcal bacteraemia",
        "salmonella bacteraemia",
        "urinary tract infection",
        "cellulitis",
        "breast cellulitis",
        "lower respiratory tract infection",
        "lower respiratory tract infection bacterial",
        "covid-19 pneumonia",
    },
    "scar_cutaneous_sae": {
        "stevens-johnson syndrome",
        "toxic epidermal necrolysis",
        "erythema multiforme",
        "drug reaction with eosinophilia and systemic symptoms",
        "acute generalised exanthematous pustulosis",
        "acute generalized exanthematous pustulosis",
    },
}

UNIQUE_ENDPOINTS = ["any_sae", "any_other_ae", "all_cause_mortality"]
ALL_ENDPOINTS = UNIQUE_ENDPOINTS + list(SAE_BASKETS.keys())


def fetch_ctgov_study(nct_id: str) -> dict[str, Any]:
    url = f"https://clinicaltrials.gov/api/v2/studies/{nct_id}"
    if os.environ.get("BIO_API_CACHE_DIR"):
        try:
            import bio_api_cache  # type: ignore

            return bio_api_cache.fetch_json(url, service="clinicaltrials")
        except ImportError:
            pass

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfile = CACHE_DIR / f"{nct_id}_{hashlib.sha256(url.encode()).hexdigest()[:12]}.json"
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))

    time.sleep(0.25)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    cfile.write_text(json.dumps(data), encoding="utf-8")
    return data


def parse_meddra_version(vocab: str) -> tuple[int, int]:
    m = re.search(r"(\d+)\.(\d+)", vocab or "")
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return (0, 0)


def deduplicate_meddra_events(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], str, int]:
    """Keep strictly the newest MedDRA vocabulary version if multiple versions coexist."""
    vocabs = sorted({str(e.get("sourceVocabulary", "") or "").strip() for e in events if e.get("sourceVocabulary")})
    if len(vocabs) <= 1:
        return events, vocabs, (vocabs[0] if vocabs else ""), 0
    latest = max(vocabs, key=parse_meddra_version)
    retained = [e for e in events if str(e.get("sourceVocabulary", "") or "").strip() == latest]
    dropped = len(events) - len(retained)
    return retained, vocabs, latest, dropped


def peto_pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Yusuf-Peto one-step fixed-effect meta-analysis."""
    o_minus_e_list: list[float] = []
    v_list: list[float] = []
    tot_a = tot_n1 = tot_c = tot_n0 = 0
    k_total = len(rows)

    for r in rows:
        a, n1, c, n0 = int(r["a"]), int(r["n1"]), int(r["c"]), int(r["n0"])
        tot_a += a
        tot_n1 += n1
        tot_c += c
        tot_n0 += n0
        n = n1 + n0
        m1 = a + c
        m0 = n - m1
        if n <= 1 or m1 == 0 or m0 == 0 or n1 == 0 or n0 == 0:
            continue
        e_i = (n1 * m1) / n
        v_i = (n1 * n0 * m1 * m0) / ((n ** 2) * (n - 1))
        if v_i > 0:
            o_minus_e_list.append(a - e_i)
            v_list.append(v_i)

    k_inf = len(v_list)
    if k_inf == 0 or sum(v_list) <= 0:
        return {
            "k_total": k_total,
            "k_informative": 0,
            "exp_events": tot_a,
            "exp_n": tot_n1,
            "ctrl_events": tot_c,
            "ctrl_n": tot_n0,
            "peto_or": float("nan"),
            "peto_ci_lo": float("nan"),
            "peto_ci_hi": float("nan"),
            "peto_log_or": float("nan"),
            "peto_se": float("nan"),
            "peto_p": float("nan"),
            "peto_q": float("nan"),
            "peto_i2_pct": float("nan"),
        }

    sum_oe = sum(o_minus_e_list)
    sum_v = sum(v_list)
    log_or = sum_oe / sum_v
    se = 1.0 / math.sqrt(sum_v)
    z = log_or / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    or_est = math.exp(log_or)
    ci_lo = math.exp(log_or - 1.959963984540054 * se)
    ci_hi = math.exp(log_or + 1.959963984540054 * se)

    if k_inf >= 2:
        q_val = sum(((oe - v * log_or) ** 2) / v for oe, v in zip(o_minus_e_list, v_list))
        df = k_inf - 1
        i2 = max(0.0, (q_val - df) / q_val) * 100.0 if q_val > 0 else 0.0
    else:
        q_val = float("nan")
        i2 = float("nan")

    return {
        "k_total": k_total,
        "k_informative": k_inf,
        "exp_events": tot_a,
        "exp_n": tot_n1,
        "ctrl_events": tot_c,
        "ctrl_n": tot_n0,
        "peto_or": or_est,
        "peto_ci_lo": ci_lo,
        "peto_ci_hi": ci_hi,
        "peto_log_or": log_or,
        "peto_se": se,
        "peto_p": p_val,
        "peto_q": q_val,
        "peto_i2_pct": i2,
    }


def mh_pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mantel-Haenszel pooled OR with exact Robins-Breslow-Greenland variance (no continuity correction)."""
    num = 0.0
    den = 0.0
    p_r = q_s = p_s_plus_q_r = 0.0

    for r in rows:
        a, n1, c, n0 = int(r["a"]), int(r["n1"]), int(r["c"]), int(r["n0"])
        b = n1 - a
        d = n0 - c
        n = a + b + c + d
        if n <= 0 or (a + c == 0) or (b + d == 0):
            continue
        ri = (a * d) / n
        si = (b * c) / n
        pi = (a + d) / n
        qi = (b + c) / n
        num += ri
        den += si
        p_r += pi * ri
        q_s += qi * si
        p_s_plus_q_r += pi * si + qi * ri

    if num <= 0 or den <= 0:
        return {"mh_or": float("nan"), "mh_ci_lo": float("nan"), "mh_ci_hi": float("nan"), "mh_log_or": float("nan"), "mh_se": float("nan")}

    or_mh = num / den
    var_ln = (p_r / (2.0 * num * num)) + (p_s_plus_q_r / (2.0 * num * den)) + (q_s / (2.0 * den * den))
    se_ln = math.sqrt(max(var_ln, 0.0))
    log_or = math.log(or_mh)
    return {
        "mh_or": or_mh,
        "mh_ci_lo": math.exp(log_or - 1.959963984540054 * se_ln),
        "mh_ci_hi": math.exp(log_or + 1.959963984540054 * se_ln),
        "mh_log_or": log_or,
        "mh_se": se_ln,
    }


def dl_pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """DerSimonian-Laird random-effects log-OR (0.5 CC on single-zero strata; double-zero excluded)."""
    ys: list[float] = []
    vs: list[float] = []
    for r in rows:
        a, n1, c, n0 = int(r["a"]), int(r["n1"]), int(r["c"]), int(r["n0"])
        b = n1 - a
        d = n0 - c
        if (a == 0 and c == 0) or (b == 0 and d == 0):
            continue
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        if 0.0 in (aa, bb, cc, dd):
            aa += 0.5
            bb += 0.5
            cc += 0.5
            dd += 0.5
        ys.append(math.log((aa * dd) / (bb * cc)))
        vs.append(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)

    k = len(ys)
    if k == 0:
        return {"dl_or": float("nan"), "dl_ci_lo": float("nan"), "dl_ci_hi": float("nan"), "dl_tau2": float("nan")}
    ws = [1.0 / v for v in vs]
    sum_w = sum(ws)
    mu_fe = sum(w * y for w, y in zip(ws, ys)) / sum_w
    if k == 1:
        se = math.sqrt(vs[0])
        return {
            "dl_or": math.exp(mu_fe),
            "dl_ci_lo": math.exp(mu_fe - 1.959963984540054 * se),
            "dl_ci_hi": math.exp(mu_fe + 1.959963984540054 * se),
            "dl_tau2": 0.0,
        }
    q = sum(w * ((y - mu_fe) ** 2) for w, y in zip(ws, ys))
    c_denom = sum_w - sum(w * w for w in ws) / sum_w
    tau2 = max(0.0, (q - (k - 1)) / c_denom) if c_denom > 0 else 0.0
    w_re = [1.0 / (v + tau2) for v in vs]
    sum_wre = sum(w_re)
    mu_re = sum(w * y for w, y in zip(w_re, ys)) / sum_wre
    se_re = math.sqrt(1.0 / sum_wre)
    return {
        "dl_or": math.exp(mu_re),
        "dl_ci_lo": math.exp(mu_re - 1.959963984540054 * se_re),
        "dl_ci_hi": math.exp(mu_re + 1.959963984540054 * se_re),
        "dl_tau2": tau2,
    }


def bh_fdr(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted q-values preserving NaN slots."""
    valid_idx = [i for i, p in enumerate(p_values) if not math.isnan(p)]
    out = [float("nan")] * len(p_values)
    m = len(valid_idx)
    if m == 0:
        return out
    ordered = sorted(valid_idx, key=lambda i: p_values[i])
    q_running = 1.0
    for rank_rev, idx in enumerate(reversed(ordered)):
        rank = m - rank_rev
        q_val = min(q_running, p_values[idx] * m / rank)
        q_running = q_val
        out[idx] = min(1.0, q_val)
    return out


def cochran_q_between(estimates: list[tuple[str, float, float]]) -> tuple[float, int, float]:
    """Cochran Q_between test across independent subgroup log-OR estimates [(name, log_or, se), ...]."""
    valid = [(nm, y, se) for nm, y, se in estimates if not (math.isnan(y) or math.isnan(se) or se <= 0)]
    if len(valid) < 2:
        return float("nan"), 0, float("nan")
    ws = [1.0 / (se * se) for _, _, se in valid]
    ys = [y for _, y, _ in valid]
    sum_w = sum(ws)
    mu = sum(w * y for w, y in zip(ws, ys)) / sum_w
    q_between = sum(w * ((y - mu) ** 2) for w, y in zip(ws, ys))
    df = len(valid) - 1
    p_val = float(stats.chi2.sf(q_between, df))
    return q_between, df, p_val


def main() -> None:
    metadata_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    for spec in TRIAL_SPECS:
        data = fetch_ctgov_study(spec["nct_id"])
        has_results = bool(data.get("hasResults", False))
        ps = data.get("protocolSection", {})
        status_mod = ps.get("statusModule", {})
        sponsor = ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", "")
        last_update = status_mod.get("lastUpdatePostDateStruct", {}).get("date", "")
        overall_status = status_mod.get("overallStatus", "")

        if not has_results or spec["design_role"] != "pivotal_rct":
            metadata_rows.append(
                {
                    "trial_name": spec["trial_name"],
                    "nct_id": spec["nct_id"],
                    "drug": spec["drug"],
                    "setting": spec["setting"],
                    "endocrine_backbone": spec["endocrine_backbone"],
                    "blinding": spec["blinding"],
                    "allocation_ratio": spec["allocation_ratio"],
                    "design_role": spec["design_role"],
                    "lead_sponsor": sponsor,
                    "overall_status": overall_status,
                    "ctgov_last_update_post_date": last_update,
                    "has_results": has_results,
                    "exp_group_id": "",
                    "exp_group_title": "",
                    "ctrl_group_id": "",
                    "ctrl_group_title": "",
                    "excluded_group_ids": "",
                    "excluded_group_titles": "",
                    "exp_n_sae": 0,
                    "ctrl_n_sae": 0,
                    "total_n_sae": 0,
                    "exp_n_other": 0,
                    "ctrl_n_other": 0,
                    "exp_n_deaths": 0,
                    "ctrl_n_deaths": 0,
                    "exp_deaths_primary": 0,
                    "ctrl_deaths_primary": 0,
                    "mortality_scope": spec["mortality_scope"],
                    "exp_fu_deaths_excluded": "",
                    "ctrl_fu_deaths_excluded": "",
                    "meddra_versions_raw": "",
                    "meddra_version_retained": "",
                    "raw_sae_rows": 0,
                    "superseded_sae_rows_dropped": 0,
                    "ae_timeframe": "",
                    "period_note": spec["period_note"],
                }
            )
            continue

        ae_mod = data.get("resultsSection", {}).get("adverseEventsModule", {})
        groups = {g["id"]: g for g in ae_mod.get("eventGroups", [])}
        exp_g = groups[spec["exp_group_id"]]
        ctrl_g = groups[spec["ctrl_group_id"]]
        excl_ids = spec["excluded_group_ids"]
        excl_titles = [f"{gid}:{groups[gid].get('title', '')}" for gid in excl_ids if gid in groups]

        # Audit post-treatment follow-up deaths separately if split out (MONALEESA-2/3/7)
        fu_exp_str = ""
        fu_ctrl_str = ""
        fu_map = spec.get("followup_death_groups", {})
        if fu_map:
            ge = groups.get(fu_map["exp"], {})
            gc = groups.get(fu_map["ctrl"], {})
            fu_exp_str = f"{ge.get('deathsNumAffected', '')}/{ge.get('deathsNumAtRisk', '')}"
            fu_ctrl_str = f"{gc.get('deathsNumAffected', '')}/{gc.get('deathsNumAtRisk', '')}"

        raw_sevs = ae_mod.get("seriousEvents", [])
        dedup_sevs, raw_vocabs, retained_vocab, dropped_rows = deduplicate_meddra_events(raw_sevs)

        exp_n_sae = int(exp_g.get("seriousNumAtRisk", 0))
        ctrl_n_sae = int(ctrl_g.get("seriousNumAtRisk", 0))
        exp_n_other = int(exp_g.get("otherNumAtRisk", 0))
        ctrl_n_other = int(ctrl_g.get("otherNumAtRisk", 0))
        exp_n_deaths = int(exp_g.get("deathsNumAtRisk", 0))
        ctrl_n_deaths = int(ctrl_g.get("deathsNumAtRisk", 0))

        metadata_rows.append(
            {
                "trial_name": spec["trial_name"],
                "nct_id": spec["nct_id"],
                "drug": spec["drug"],
                "setting": spec["setting"],
                "endocrine_backbone": spec["endocrine_backbone"],
                "blinding": spec["blinding"],
                "allocation_ratio": spec["allocation_ratio"],
                "design_role": spec["design_role"],
                "lead_sponsor": sponsor,
                "overall_status": overall_status,
                "ctgov_last_update_post_date": last_update,
                "has_results": has_results,
                "exp_group_id": spec["exp_group_id"],
                "exp_group_title": exp_g.get("title", ""),
                "ctrl_group_id": spec["ctrl_group_id"],
                "ctrl_group_title": ctrl_g.get("title", ""),
                "excluded_group_ids": ";".join(excl_ids),
                "excluded_group_titles": " | ".join(excl_titles),
                "exp_n_sae": exp_n_sae,
                "ctrl_n_sae": ctrl_n_sae,
                "total_n_sae": exp_n_sae + ctrl_n_sae,
                "exp_n_other": exp_n_other,
                "ctrl_n_other": ctrl_n_other,
                "exp_n_deaths": exp_n_deaths,
                "ctrl_n_deaths": ctrl_n_deaths,
                "exp_deaths_primary": int(exp_g.get("deathsNumAffected", 0)),
                "ctrl_deaths_primary": int(ctrl_g.get("deathsNumAffected", 0)),
                "mortality_scope": spec["mortality_scope"],
                "exp_fu_deaths_excluded": fu_exp_str,
                "ctrl_fu_deaths_excluded": fu_ctrl_str,
                "meddra_versions_raw": ";".join(raw_vocabs),
                "meddra_version_retained": retained_vocab,
                "raw_sae_rows": len(raw_sevs),
                "superseded_sae_rows_dropped": dropped_rows,
                "ae_timeframe": str(ae_mod.get("timeFrame", "")).replace("\n", " ").strip(),
                "period_note": spec["period_note"],
            }
        )

        # Unique-subject endpoints
        unique_defs = [
            ("any_sae", int(exp_g.get("seriousNumAffected", 0)), exp_n_sae, int(ctrl_g.get("seriousNumAffected", 0)), ctrl_n_sae),
            ("any_other_ae", int(exp_g.get("otherNumAffected", 0)), exp_n_other, int(ctrl_g.get("otherNumAffected", 0)), ctrl_n_other),
            ("all_cause_mortality", int(exp_g.get("deathsNumAffected", 0)), exp_n_deaths, int(ctrl_g.get("deathsNumAffected", 0)), ctrl_n_deaths),
        ]
        for ep, a, n1, c, n0 in unique_defs:
            event_rows.append(
                {
                    "trial_name": spec["trial_name"],
                    "nct_id": spec["nct_id"],
                    "drug": spec["drug"],
                    "setting": spec["setting"],
                    "endpoint": ep,
                    "endpoint_type": "unique_subject",
                    "mortality_scope": spec["mortality_scope"] if ep == "all_cause_mortality" else "safety_set",
                    "exp_n": n1,
                    "ctrl_n": n0,
                    "exp_events_ub": a,
                    "exp_events_lb": a,
                    "ctrl_events_ub": c,
                    "ctrl_events_lb": c,
                    "exp_pct_ub": round(100.0 * a / n1, 3) if n1 else float("nan"),
                    "ctrl_pct_ub": round(100.0 * c / n0, 3) if n0 else float("nan"),
                    "matched_pt_count": 0,
                    "matched_pts_detail": "",
                }
            )

        # Prespecified clinical SAE baskets with exact [LB-UB] overlap bounds
        for basket, pt_set in SAE_BASKETS.items():
            exp_vals: list[int] = []
            ctrl_vals: list[int] = []
            matched_details: list[str] = []
            for ev in dedup_sevs:
                term_raw = (ev.get("term") or "").strip()
                if term_raw.lower() in pt_set:
                    st_map = {s["groupId"]: int(s.get("numAffected", 0) or 0) for s in ev.get("stats", [])}
                    ea = st_map.get(spec["exp_group_id"], 0)
                    ec = st_map.get(spec["ctrl_group_id"], 0)
                    if ea > 0 or ec > 0:
                        exp_vals.append(ea)
                        ctrl_vals.append(ec)
                        matched_details.append(f"{term_raw}({ea}/{ec})")
            exp_ub = min(exp_n_sae, sum(exp_vals))
            exp_lb = max(exp_vals) if exp_vals else 0
            ctrl_ub = min(ctrl_n_sae, sum(ctrl_vals))
            ctrl_lb = max(ctrl_vals) if ctrl_vals else 0
            event_rows.append(
                {
                    "trial_name": spec["trial_name"],
                    "nct_id": spec["nct_id"],
                    "drug": spec["drug"],
                    "setting": spec["setting"],
                    "endpoint": basket,
                    "endpoint_type": "sae_pt_basket",
                    "mortality_scope": "safety_set",
                    "exp_n": exp_n_sae,
                    "ctrl_n": ctrl_n_sae,
                    "exp_events_ub": exp_ub,
                    "exp_events_lb": exp_lb,
                    "ctrl_events_ub": ctrl_ub,
                    "ctrl_events_lb": ctrl_lb,
                    "exp_pct_ub": round(100.0 * exp_ub / exp_n_sae, 3) if exp_n_sae else float("nan"),
                    "ctrl_pct_ub": round(100.0 * ctrl_ub / ctrl_n_sae, 3) if ctrl_n_sae else float("nan"),
                    "matched_pt_count": len(matched_details),
                    "matched_pts_detail": "; ".join(sorted(matched_details)),
                }
            )

    meta_df = pd.DataFrame(metadata_rows)
    ev_df = pd.DataFrame(event_rows)

    # Pooling definitions (strictly within-molecule + setting-stratified + all-CDK4/6i)
    strata_defs: list[tuple[str, str, Any]] = [
        ("all_cdk46_all_settings", "All CDK4/6i (All 10 RCTs)", lambda d: d),
        ("ribociclib_metastatic", "Ribociclib (Metastatic, k=3)", lambda d: d[d["drug"] == "Ribociclib"]),
        ("palbociclib_all", "Palbociclib (All, k=4)", lambda d: d[d["drug"] == "Palbociclib"]),
        ("palbociclib_metastatic", "Palbociclib (Metastatic, k=2)", lambda d: d[(d["drug"] == "Palbociclib") & (d["setting"] == "metastatic")]),
        ("palbociclib_adjuvant_ebc", "Palbociclib (Adjuvant EBC, k=2)", lambda d: d[(d["drug"] == "Palbociclib") & (d["setting"] == "adjuvant_ebc")]),
        ("abemaciclib_all", "Abemaciclib (All, k=3)", lambda d: d[d["drug"] == "Abemaciclib"]),
        ("abemaciclib_metastatic", "Abemaciclib (Metastatic, k=2)", lambda d: d[(d["drug"] == "Abemaciclib") & (d["setting"] == "metastatic")]),
        ("abemaciclib_adjuvant_ebc", "Abemaciclib (Adjuvant EBC, k=1)", lambda d: d[(d["drug"] == "Abemaciclib") & (d["setting"] == "adjuvant_ebc")]),
        ("metastatic_all_cdk46", "Metastatic Breast Cancer (All 3 CDK4/6i, k=7)", lambda d: d[d["setting"] == "metastatic"]),
        ("adjuvant_ebc_all_cdk46", "Adjuvant EBC (Palbociclib + Abemaciclib, k=3)", lambda d: d[d["setting"] == "adjuvant_ebc"]),
    ]

    pooled_rows: list[dict[str, Any]] = []
    pooled_lookup: dict[tuple[str, str], dict[str, Any]] = {}

    for stratum_id, stratum_label, filter_fn in strata_defs:
        sub_all = filter_fn(ev_df)
        for ep in ALL_ENDPOINTS:
            sub = sub_all[sub_all["endpoint"] == ep]
            ub_inputs = [{"a": r.exp_events_ub, "n1": r.exp_n, "c": r.ctrl_events_ub, "n0": r.ctrl_n} for r in sub.itertuples()]
            lb_inputs = [{"a": r.exp_events_lb, "n1": r.exp_n, "c": r.ctrl_events_lb, "n0": r.ctrl_n} for r in sub.itertuples()]

            p_ub = peto_pool(ub_inputs)
            p_lb = peto_pool(lb_inputs)
            m_ub = mh_pool(ub_inputs)
            d_ub = dl_pool(ub_inputs)

            row = {
                "analysis_type": "pooled_meta",
                "stratum_id": stratum_id,
                "stratum_label": stratum_label,
                "endpoint": ep,
                "k_trials": p_ub["k_total"],
                "k_informative": p_ub["k_informative"],
                "exp_events_ub": p_ub["exp_events"],
                "exp_events_lb": p_lb["exp_events"],
                "exp_n": p_ub["exp_n"],
                "ctrl_events_ub": p_ub["ctrl_events"],
                "ctrl_events_lb": p_lb["ctrl_events"],
                "ctrl_n": p_ub["ctrl_n"],
                "exp_pct_ub": round(100.0 * p_ub["exp_events"] / p_ub["exp_n"], 3) if p_ub["exp_n"] else float("nan"),
                "ctrl_pct_ub": round(100.0 * p_ub["ctrl_events"] / p_ub["ctrl_n"], 3) if p_ub["ctrl_n"] else float("nan"),
                "peto_or_ub": p_ub["peto_or"],
                "peto_ci_lo_ub": p_ub["peto_ci_lo"],
                "peto_ci_hi_ub": p_ub["peto_ci_hi"],
                "peto_log_or_ub": p_ub["peto_log_or"],
                "peto_se_ub": p_ub["peto_se"],
                "peto_p_ub": p_ub["peto_p"],
                "peto_q_bh_ub": float("nan"),
                "peto_q_het_ub": p_ub["peto_q"],
                "peto_i2_pct_ub": p_ub["peto_i2_pct"],
                "peto_or_lb": p_lb["peto_or"],
                "peto_ci_lo_lb": p_lb["peto_ci_lo"],
                "peto_ci_hi_lb": p_lb["peto_ci_hi"],
                "peto_p_lb": p_lb["peto_p"],
                "mh_or_ub": m_ub["mh_or"],
                "mh_ci_lo_ub": m_ub["mh_ci_lo"],
                "mh_ci_hi_ub": m_ub["mh_ci_hi"],
                "mh_log_or_ub": m_ub["mh_log_or"],
                "mh_se_ub": m_ub["mh_se"],
                "dl_or_ub": d_ub["dl_or"],
                "dl_ci_lo_ub": d_ub["dl_ci_lo"],
                "dl_ci_hi_ub": d_ub["dl_ci_hi"],
                "dl_tau2_ub": d_ub["dl_tau2"],
                "q_between_peto": float("nan"),
                "q_between_df": 0,
                "q_between_p_peto": float("nan"),
                "q_between_q_bh": float("nan"),
                "q_between_mh": float("nan"),
                "q_between_p_mh": float("nan"),
            }
            pooled_rows.append(row)
            pooled_lookup[(stratum_id, ep)] = row

    # BH-FDR across all estimable pooled Peto tests
    p_list = [r["peto_p_ub"] for r in pooled_rows]
    q_list = bh_fdr(p_list)
    for r, qv in zip(pooled_rows, q_list):
        r["peto_q_bh_ub"] = qv

    # Cochran Q_between heterogeneity interaction tests
    interaction_defs: list[tuple[str, str, list[str]]] = [
        (
            "q_between_molecules_all_settings",
            "Across Molecules (Ribociclib k=3 vs Palbociclib k=4 vs Abemaciclib k=3)",
            ["ribociclib_metastatic", "palbociclib_all", "abemaciclib_all"],
        ),
        (
            "q_between_molecules_metastatic_only",
            "Across Molecules (Metastatic Only: Ribociclib k=3 vs Palbociclib k=2 vs Abemaciclib k=2)",
            ["ribociclib_metastatic", "palbociclib_metastatic", "abemaciclib_metastatic"],
        ),
        (
            "q_between_metastatic_vs_adjuvant_all",
            "Metastatic (k=7) vs Adjuvant EBC (k=3)",
            ["metastatic_all_cdk46", "adjuvant_ebc_all_cdk46"],
        ),
        (
            "q_between_metastatic_vs_adjuvant_palbociclib",
            "Palbociclib: Metastatic (PALOMA-2/3) vs Adjuvant EBC (PALLAS/PENELOPE-B)",
            ["palbociclib_metastatic", "palbociclib_adjuvant_ebc"],
        ),
        (
            "q_between_metastatic_vs_adjuvant_abemaciclib",
            "Abemaciclib: Metastatic (MONARCH-2/3) vs Adjuvant EBC (monarchE)",
            ["abemaciclib_metastatic", "abemaciclib_adjuvant_ebc"],
        ),
    ]

    inter_rows: list[dict[str, Any]] = []
    for inter_id, inter_label, sub_ids in interaction_defs:
        for ep in ALL_ENDPOINTS:
            peto_ests = [(sid, pooled_lookup[(sid, ep)]["peto_log_or_ub"], pooled_lookup[(sid, ep)]["peto_se_ub"]) for sid in sub_ids]
            mh_ests = [(sid, pooled_lookup[(sid, ep)]["mh_log_or_ub"], pooled_lookup[(sid, ep)]["mh_se_ub"]) for sid in sub_ids]
            qp, dfp, pp = cochran_q_between(peto_ests)
            qm, _, pm = cochran_q_between(mh_ests)
            inter_rows.append(
                {
                    "analysis_type": "subgroup_interaction",
                    "stratum_id": inter_id,
                    "stratum_label": inter_label,
                    "endpoint": ep,
                    "k_trials": sum(pooled_lookup[(sid, ep)]["k_trials"] for sid in sub_ids),
                    "k_informative": sum(pooled_lookup[(sid, ep)]["k_informative"] for sid in sub_ids),
                    "exp_events_ub": sum(pooled_lookup[(sid, ep)]["exp_events_ub"] for sid in sub_ids),
                    "exp_events_lb": sum(pooled_lookup[(sid, ep)]["exp_events_lb"] for sid in sub_ids),
                    "exp_n": sum(pooled_lookup[(sid, ep)]["exp_n"] for sid in sub_ids),
                    "ctrl_events_ub": sum(pooled_lookup[(sid, ep)]["ctrl_events_ub"] for sid in sub_ids),
                    "ctrl_events_lb": sum(pooled_lookup[(sid, ep)]["ctrl_events_lb"] for sid in sub_ids),
                    "ctrl_n": sum(pooled_lookup[(sid, ep)]["ctrl_n"] for sid in sub_ids),
                    "exp_pct_ub": float("nan"),
                    "ctrl_pct_ub": float("nan"),
                    "peto_or_ub": float("nan"),
                    "peto_ci_lo_ub": float("nan"),
                    "peto_ci_hi_ub": float("nan"),
                    "peto_log_or_ub": float("nan"),
                    "peto_se_ub": float("nan"),
                    "peto_p_ub": float("nan"),
                    "peto_q_bh_ub": float("nan"),
                    "peto_q_het_ub": float("nan"),
                    "peto_i2_pct_ub": float("nan"),
                    "peto_or_lb": float("nan"),
                    "peto_ci_lo_lb": float("nan"),
                    "peto_ci_hi_lb": float("nan"),
                    "peto_p_lb": float("nan"),
                    "mh_or_ub": float("nan"),
                    "mh_ci_lo_ub": float("nan"),
                    "mh_ci_hi_ub": float("nan"),
                    "mh_log_or_ub": float("nan"),
                    "mh_se_ub": float("nan"),
                    "dl_or_ub": float("nan"),
                    "dl_ci_lo_ub": float("nan"),
                    "dl_ci_hi_ub": float("nan"),
                    "dl_tau2_ub": float("nan"),
                    "q_between_peto": qp,
                    "q_between_df": dfp,
                    "q_between_p_peto": pp,
                    "q_between_q_bh": float("nan"),
                    "q_between_mh": qm,
                    "q_between_p_mh": pm,
                }
            )

    iq_list = bh_fdr([r["q_between_p_peto"] for r in inter_rows])
    for r, qv in zip(inter_rows, iq_list):
        r["q_between_q_bh"] = qv

    summary_df = pd.DataFrame(pooled_rows + inter_rows)

    meta_df.to_csv(ROOT / "ctgov_cdk46_trial_metadata.csv", index=False)
    ev_df.to_csv(ROOT / "ctgov_cdk46_sae_events.csv", index=False)
    summary_df.to_csv(ROOT / "ctgov_cdk46_meta_summary.csv", index=False)

    # Print clean summary for verification
    pivotal = meta_df[meta_df["design_role"] == "pivotal_rct"]
    print(f"[Pillar 1] Synthesized {len(pivotal)} pivotal Phase 3 RCTs (N_safety={pivotal['total_n_sae'].sum():,}) + {len(meta_df) - len(pivotal)} unposted anchors")
    print(f"  Metastatic (k=7): N={pivotal[pivotal['setting']=='metastatic']['total_n_sae'].sum():,}")
    print(f"  Adjuvant EBC (k=3): N={pivotal[pivotal['setting']=='adjuvant_ebc']['total_n_sae'].sum():,}")
    print("\n=== KEY POOLED PETO RESULTS (within-molecule & setting) ===")
    show_strata = ["ribociclib_metastatic", "palbociclib_all", "palbociclib_metastatic", "palbociclib_adjuvant_ebc", "abemaciclib_all", "abemaciclib_metastatic", "abemaciclib_adjuvant_ebc"]
    for ep in ALL_ENDPOINTS:
        print(f"\n--- {ep} ---")
        sub = summary_df[(summary_df["analysis_type"] == "pooled_meta") & (summary_df["endpoint"] == ep) & (summary_df["stratum_id"].isin(show_strata))]
        for r in sub.itertuples():
            print(
                f"  {r.stratum_id:26s} | exp={r.exp_events_lb}-{r.exp_events_ub}/{r.exp_n} vs ctrl={r.ctrl_events_lb}-{r.ctrl_events_ub}/{r.ctrl_n} "
                f"| Peto_UB={r.peto_or_ub:.2f} ({r.peto_ci_lo_ub:.2f}-{r.peto_ci_hi_ub:.2f}) p={r.peto_p_ub:.3g} q={r.peto_q_bh_ub:.3g} "
                f"| LB={r.peto_or_lb:.2f} | MH={r.mh_or_ub:.2f}"
            )
    print("\n=== SIGNIFICANT Q_BETWEEN INTERACTIONS (p < 0.05) ===")
    sig_int = summary_df[(summary_df["analysis_type"] == "subgroup_interaction") & (summary_df["q_between_p_peto"] < 0.05)]
    for r in sig_int.itertuples():
        print(f"  {r.stratum_id:45s} | {r.endpoint:36s} | Q={r.q_between_peto:.2f} (df={r.q_between_df}) p={r.q_between_p_peto:.3g} q={r.q_between_q_bh:.3g} | MH_p={r.q_between_p_mh:.3g}")


if __name__ == "__main__":
    main()
