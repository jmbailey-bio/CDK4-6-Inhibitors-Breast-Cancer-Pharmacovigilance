#!/usr/bin/env python3
"""Pillar 2: Breast-Cancer-Stratified OpenFDA FAERS Surveillance of CDK4/6 Inhibitors.

Executes a comprehensive, live-verified pharmacovigilance analysis comparing ribociclib,
palbociclib, and abemaciclib against breast-cancer targeted/endocrine comparators
(everolimus, alpelisib, fulvestrant, letrozole, tamoxifen, and a CDK4/6i-free endocrine-containing
regimen comparator) inside OpenFDA FAERS under BOTH `all_reports` and `serious:1` strata:

  1. Cohort capture & reporter-mix audit (`faers_cdk46_cohort_counts.csv`):
     - Union (`openfda.generic_name` + brand/medicinalproduct) vs generic-only capture
     - Breast-cancer indication restriction vs global FAERS
     - Serious-report share (`serious:1`), Consumer (`qualification:5`) vs HCP (`1/2/3`) mix
  2. Breast-cancer-restricted disproportionality across 14 prespecified MedDRA endpoints
     (including `acute_kidney_injury` vs `aki_true_excl_creatinine` testing the abemaciclib
     MATE1/2-K tubular creatinine artifact, `qtc_specific_pt` single-PT sensitivity, and
     `ocular_vision_disorders` directly auditing PMID:43052412).
  3. Strictly disjoint breast-cancer head-to-head contrasts (`AND NOT` comparator exclusion):
     - Ribociclib vs Palbociclib, Ribociclib vs Abemaciclib, Abemaciclib vs Palbociclib
     - Each CDK4/6i vs CDK4/6i-free endocrine-containing regimen comparator (`Endocrine_Mono_No_CDK46`)
     - Abemaciclib vs Everolimus (ILD/pneumonitis positive control benchmark)
  4. Global vs Breast-Cancer-Restricted sensitivity for all 3 CDK4/6i to quantify indication
     confounding.
  5. Annual temporal reporting velocity (2018-partial 2026 plus matched Jan-Sep 2024 vs 2025
     vs 2026 growth capturing post-NATALEE and post-monarchE uptake).

Strict OpenFDA error semantics via `openfda_client.py`:
  - Returns 0 ONLY for validated OpenFDA NOT_FOUND ("No matches found") responses.
  - Raises RuntimeError on any real API error, malformed payload, or 2x2 cell invariant violation.
"""

from __future__ import annotations

import math
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd

from openfda_client import (
    exact_fisher_with_log10p,
    extract_validated_openfda_total,
    fetch_openfda_json,
    haldane_or_ci95,
)

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "openfda"
API_BASE = "https://api.fda.gov/drug/event.json"

# Breast cancer indication stratum (case-insensitive tokenized MedDRA indication phrases)
BC_STRATUM = (
    '(patient.drug.drugindication:"BREAST CANCER" '
    'OR patient.drug.drugindication:"BREAST CARCINOMA" '
    'OR patient.drug.drugindication:"BREAST NEOPLASM" '
    'OR patient.drug.drugindication:"MAMMARY CARCINOMA")'
)

# Generic-only vs Union (generic + brand/medicinalproduct) queries
DRUG_DEFS: dict[str, dict[str, str]] = {
    "Ribociclib": {
        "generic_only": 'patient.drug.openfda.generic_name:"RIBOCICLIB"',
        "union": '(patient.drug.openfda.generic_name:"RIBOCICLIB" OR patient.drug.medicinalproduct:"KISQALI" OR patient.drug.medicinalproduct:"RIBOCICLIB")',
        "role": "cdk46_inhibitor",
    },
    "Palbociclib": {
        "generic_only": 'patient.drug.openfda.generic_name:"PALBOCICLIB"',
        "union": '(patient.drug.openfda.generic_name:"PALBOCICLIB" OR patient.drug.medicinalproduct:"IBRANCE" OR patient.drug.medicinalproduct:"PALBOCICLIB")',
        "role": "cdk46_inhibitor",
    },
    "Abemaciclib": {
        "generic_only": 'patient.drug.openfda.generic_name:"ABEMACICLIB"',
        "union": '(patient.drug.openfda.generic_name:"ABEMACICLIB" OR patient.drug.medicinalproduct:"VERZENIO" OR patient.drug.medicinalproduct:"VERZENIOS" OR patient.drug.medicinalproduct:"ABEMACICLIB")',
        "role": "cdk46_inhibitor",
    },
    "Everolimus": {
        "generic_only": 'patient.drug.openfda.generic_name:"EVEROLIMUS"',
        "union": '(patient.drug.openfda.generic_name:"EVEROLIMUS" OR patient.drug.medicinalproduct:"AFINITOR" OR patient.drug.medicinalproduct:"EVEROLIMUS")',
        "role": "targeted_comparator",
    },
    "Alpelisib": {
        "generic_only": 'patient.drug.openfda.generic_name:"ALPELISIB"',
        "union": '(patient.drug.openfda.generic_name:"ALPELISIB" OR patient.drug.medicinalproduct:"PIQRAY" OR patient.drug.medicinalproduct:"ALPELISIB")',
        "role": "targeted_comparator",
    },
    "Fulvestrant": {
        "generic_only": 'patient.drug.openfda.generic_name:"FULVESTRANT"',
        "union": '(patient.drug.openfda.generic_name:"FULVESTRANT" OR patient.drug.medicinalproduct:"FASLODEX" OR patient.drug.medicinalproduct:"FULVESTRANT")',
        "role": "endocrine_comparator",
    },
    "Letrozole": {
        "generic_only": 'patient.drug.openfda.generic_name:"LETROZOLE"',
        "union": '(patient.drug.openfda.generic_name:"LETROZOLE" OR patient.drug.medicinalproduct:"FEMARA" OR patient.drug.medicinalproduct:"LETROZOLE")',
        "role": "endocrine_comparator",
    },
    "Tamoxifen": {
        "generic_only": 'patient.drug.openfda.generic_name:"TAMOXIFEN"',
        "union": '(patient.drug.openfda.generic_name:"TAMOXIFEN" OR patient.drug.medicinalproduct:"NOLVADEX" OR patient.drug.medicinalproduct:"TAMOXIFEN")',
        "role": "endocrine_comparator",
    },
}

ANY_CDK46_QUERY = (
    '(patient.drug.openfda.generic_name:"RIBOCICLIB" OR patient.drug.medicinalproduct:"KISQALI" OR patient.drug.medicinalproduct:"RIBOCICLIB" '
    'OR patient.drug.openfda.generic_name:"PALBOCICLIB" OR patient.drug.medicinalproduct:"IBRANCE" OR patient.drug.medicinalproduct:"PALBOCICLIB" '
    'OR patient.drug.openfda.generic_name:"ABEMACICLIB" OR patient.drug.medicinalproduct:"VERZENIO" OR patient.drug.medicinalproduct:"VERZENIOS" OR patient.drug.medicinalproduct:"ABEMACICLIB")'
)

ENDOCRINE_MONO_NO_CDK46_QUERY = (
    '((patient.drug.openfda.generic_name:"FULVESTRANT" OR patient.drug.medicinalproduct:"FASLODEX" OR patient.drug.medicinalproduct:"FULVESTRANT" '
    'OR patient.drug.openfda.generic_name:"LETROZOLE" OR patient.drug.medicinalproduct:"FEMARA" OR patient.drug.medicinalproduct:"LETROZOLE" '
    'OR patient.drug.openfda.generic_name:"ANASTROZOLE" OR patient.drug.medicinalproduct:"ARIMIDEX" OR patient.drug.medicinalproduct:"ANASTROZOLE" '
    'OR patient.drug.openfda.generic_name:"EXEMESTANE" OR patient.drug.medicinalproduct:"AROMASIN" OR patient.drug.medicinalproduct:"EXEMESTANE" '
    'OR patient.drug.openfda.generic_name:"TAMOXIFEN" OR patient.drug.medicinalproduct:"NOLVADEX" OR patient.drug.medicinalproduct:"TAMOXIFEN") '
    f'AND NOT {ANY_CDK46_QUERY})'
)

# 14 Prespecified MedDRA Endpoints
ENDPOINT_PTS: dict[str, list[str] | str] = {
    "qtc_prolongation_tdp": [
        "ELECTROCARDIOGRAM QT PROLONGED",
        "TORSADE DE POINTES",
        "LONG QT SYNDROME",
        "VENTRICULAR TACHYCARDIA",
        "VENTRICULAR FIBRILLATION",
        "VENTRICULAR ARRHYTHMIA",
        "CARDIAC ARREST",
    ],
    "qtc_specific_pt": [
        "ELECTROCARDIOGRAM QT PROLONGED",
    ],
    "hepatotoxicity_dili": [
        "DRUG-INDUCED LIVER INJURY",
        "HEPATOTOXICITY",
        "HEPATIC FAILURE",
        "ACUTE HEPATIC FAILURE",
        "HEPATITIS",
        "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED",
        "TRANSAMINASES INCREASED",
        "HEPATIC ENZYME INCREASED",
        "LIVER INJURY",
        "HYPERBILIRUBINAEMIA",
        "JAUNDICE",
    ],
    "ild_pneumonitis": [
        "INTERSTITIAL LUNG DISEASE",
        "PNEUMONITIS",
        "PULMONARY FIBROSIS",
        "ORGANISING PNEUMONIA",
        "LUNG INFILTRATION",
        "ACUTE RESPIRATORY DISTRESS SYNDROME",
    ],
    "vte_pe_dvt": [
        "PULMONARY EMBOLISM",
        "DEEP VEIN THROMBOSIS",
        "VENOUS THROMBOSIS",
        "THROMBOSIS",
        "EMBOLISM",
        "PORTAL VEIN THROMBOSIS",
        "JUGULAR VEIN THROMBOSIS",
    ],
    "neutropenia_febrile": [
        "NEUTROPENIA",
        "FEBRILE NEUTROPENIA",
        "NEUTROPHIL COUNT DECREASED",
        "AGRANULOCYTOSIS",
        "NEUTROPENIC SEPSIS",
    ],
    "diarrhea_gi_toxicity": [
        "DIARRHOEA",
        "COLITIS",
        "DEHYDRATION",
        "GASTROINTESTINAL TOXICITY",
    ],
    "acute_kidney_injury": [
        "ACUTE KIDNEY INJURY",
        "RENAL FAILURE",
        "RENAL IMPAIRMENT",
        "BLOOD CREATININE INCREASED",
    ],
    "aki_true_excl_creatinine": [
        "ACUTE KIDNEY INJURY",
        "RENAL FAILURE",
        "RENAL IMPAIRMENT",
        "RENAL INJURY",
    ],
    "scar_sjs_ten_dress": [
        "STEVENS-JOHNSON SYNDROME",
        "TOXIC EPIDERMAL NECROLYSIS",
        "ERYTHEMA MULTIFORME",
        "DRUG REACTION WITH EOSINOPHILIA AND SYSTEMIC SYMPTOMS",
        "ACUTE GENERALISED EXANTHEMATOUS PUSTULOSIS",
    ],
    "pneumonia_sepsis": [
        "PNEUMONIA",
        "SEPSIS",
        "SEPTIC SHOCK",
        "LOWER RESPIRATORY TRACT INFECTION",
    ],
    "thrombocytopenia_anemia": [
        "THROMBOCYTOPENIA",
        "PLATELET COUNT DECREASED",
        "ANAEMIA",
        "PANCYTOPENIA",
    ],
    "ocular_vision_disorders": [
        "VISION BLURRED",
        "VISUAL IMPAIRMENT",
        "DRY EYE",
        "LACRIMATION INCREASED",
        "CATARACT",
        "MACULAR OEDEMA",
    ],
    "fatal_outcome": "seriousnessdeath:1",
}

_COUNT_MEMO: dict[str, int] = {}
_LAST_UPDATED: str = ""


def build_endpoint_clause(ep: str) -> str:
    spec = ENDPOINT_PTS[ep]
    if isinstance(spec, str):
        return f"({spec})"
    inner = " OR ".join(f'patient.reaction.reactionmeddrapt.exact:"{pt}"' for pt in spec)
    return f"({inner})"


def openfda_count(search_q: str, context: str = "") -> int:
    """Strictly validated OpenFDA total count (NOT_FOUND -> 0; real errors raise RuntimeError)."""
    global _LAST_UPDATED
    if search_q in _COUNT_MEMO:
        return _COUNT_MEMO[search_q]
    params = {"limit": 1}
    if search_q:
        params["search"] = search_q
    url = f"{API_BASE}?{urllib.parse.urlencode(params)}"
    payload = fetch_openfda_json(url, cache_dir=CACHE_DIR)
    total, upd = extract_validated_openfda_total(payload, context=context or search_q[:80])
    if upd and not _LAST_UPDATED:
        _LAST_UPDATED = upd
    _COUNT_MEMO[search_q] = total
    return total


def fetch_max_receivedate() -> str:
    url = f"{API_BASE}?{urllib.parse.urlencode({'search': 'receivedate:[20250101 TO 20271231]', 'sort': 'receivedate:desc', 'limit': 1})}"
    payload = fetch_openfda_json(url, cache_dir=CACHE_DIR)
    results = payload.get("results") or []
    if not results:
        raise RuntimeError("Failed to determine OpenFDA FAERS max receivedate")
    return str(results[0].get("receivedate", ""))


def compute_2x2_metrics(a: int, n_exp: int, c: int, n_comp: int, label: str) -> dict[str, Any]:
    """Compute ROR, Woolf 95% CI, PRR, Norén IC/IC025, and exact Fisher test with log10p."""
    b = n_exp - a
    d = n_comp - c
    if min(a, b, c, d) < 0:
        raise RuntimeError(f"Invalid negative 2x2 cell in {label}: a={a}, b={b}, c={c}, d={d} (n_exp={n_exp}, n_comp={n_comp})")
    if n_exp <= 0 or n_comp <= 0:
        raise RuntimeError(f"Zero cohort denominator in {label}: n_exp={n_exp}, n_comp={n_comp}")

    ror, ror_lo, ror_hi = haldane_or_ci95(a, b, c, d)
    # PRR with Haldane 0.5 CC only when zero in a or c
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if aa == 0.0 or cc == 0.0:
        aa += 0.5
        bb += 0.5
        cc += 0.5
        dd += 0.5
    prr = (aa / (aa + bb)) / (cc / (cc + dd))

    # Norén BCPNN Information Component (2013 closed-form)
    n_tot = float(a + b + c + d)
    expected = ((a + b) * (a + c)) / n_tot if n_tot > 0 else 0.0
    ic = math.log2((a + 0.5) / (expected + 0.5))
    ic025 = ic - 3.3 * ((a + 0.5) ** -0.5) - 2.0 * ((a + 0.5) ** -1.5)

    p_val, neg_log10_p, p_disp = exact_fisher_with_log10p(a, b, c, d)
    return {
        "a_drug_event": a,
        "b_drug_no_event": b,
        "c_comp_event": c,
        "d_comp_no_event": d,
        "drug_n": n_exp,
        "comp_n": n_comp,
        "drug_pct": round(100.0 * a / n_exp, 4),
        "comp_pct": round(100.0 * c / n_comp, 4),
        "ror": ror,
        "ror_ci_lo": ror_lo,
        "ror_ci_hi": ror_hi,
        "prr": prr,
        "ic": ic,
        "ic025": ic025,
        "fisher_p": p_val,
        "neg_log10_p": neg_log10_p,
        "p_display": p_disp,
    }


def apply_logscale_bh_fdr(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Exact log-scale Benjamini-Hochberg FDR preventing subnormal/0.0 underflow below 1e-308."""
    df = df.copy()
    df["neg_log10_q"] = float("nan")
    df["q_bh"] = float("nan")
    df["q_display"] = ""
    df["is_signal"] = False

    for _, idxs in df.groupby(group_cols, sort=False).groups.items():
        idx_list = list(idxs)
        m = len(idx_list)
        if m == 0:
            continue
        # Sort by neg_log10_p descending (smallest p first -> rank 1..m)
        ordered = sorted(idx_list, key=lambda i: float(df.at[i, "neg_log10_p"]), reverse=True)
        raw_nlq = [float(df.at[i, "neg_log10_p"]) - math.log10(m / rank) for rank, i in enumerate(ordered, 1)]
        adj_nlq = [0.0] * m
        running_max = -1e9
        for k in range(m - 1, -1, -1):
            running_max = max(running_max, raw_nlq[k])
            adj_nlq[k] = max(0.0, running_max)
        for i, nlq in zip(ordered, adj_nlq):
            df.at[i, "neg_log10_q"] = nlq
            if nlq >= 308.0:
                df.at[i, "q_bh"] = float("nan")
                df.at[i, "q_display"] = "<1e-308"
            else:
                qv = 10.0 ** (-nlq)
                df.at[i, "q_bh"] = qv
                df.at[i, "q_display"] = f"{qv:.6g}"
            sig = (
                int(df.at[i, "a_drug_event"]) >= 3
                and float(df.at[i, "ror_ci_lo"]) > 1.0
                and float(df.at[i, "ic025"]) > 0.0
                and nlq >= -math.log10(0.05)
            )
            df.at[i, "is_signal"] = bool(sig)
    return df


def main() -> None:
    max_recv = fetch_max_receivedate()
    global_all = openfda_count("", "global_all")
    global_ser = openfda_count("serious:1", "global_ser")
    bc_all = openfda_count(BC_STRATUM, "bc_all")
    bc_ser = openfda_count(f"{BC_STRATUM} AND serious:1", "bc_ser")
    print(f"[Pillar 2] OpenFDA FAERS meta.last_updated={_LAST_UPDATED}, max_receivedate={max_recv}")
    print(f"  Global FAERS: all={global_all:,}, serious={global_ser:,} ({100*global_ser/global_all:.1f}%)")
    print(f"  Breast Cancer Stratum: all={bc_all:,}, serious={bc_ser:,} ({100*bc_ser/bc_all:.1f}%)")

    # 1. Cohort counts, Union vs Generic-Only capture, Serious share, Consumer vs HCP reporter mix
    cohort_rows: list[dict[str, Any]] = []
    bc_counts: dict[tuple[str, str], int] = {}
    glob_counts: dict[tuple[str, str], int] = {}

    for drug, spec in DRUG_DEFS.items():
        q_gen = spec["generic_only"]
        q_uni = spec["union"]
        n_gen_glob = openfda_count(q_gen, f"{drug}_gen_glob")
        n_uni_glob = openfda_count(q_uni, f"{drug}_uni_glob")
        n_uni_glob_ser = openfda_count(f"({q_uni}) AND serious:1", f"{drug}_uni_glob_ser")

        n_gen_bc = openfda_count(f"({q_gen}) AND {BC_STRATUM}", f"{drug}_gen_bc")
        n_uni_bc = openfda_count(f"({q_uni}) AND {BC_STRATUM}", f"{drug}_uni_bc")
        n_uni_bc_ser = openfda_count(f"({q_uni}) AND {BC_STRATUM} AND serious:1", f"{drug}_uni_bc_ser")

        # Reporter qualification inside Breast Cancer (all_reports & serious:1)
        n_bc_cons = openfda_count(f"({q_uni}) AND {BC_STRATUM} AND primarysource.qualification:5", f"{drug}_bc_cons")
        n_bc_hcp = openfda_count(f"({q_uni}) AND {BC_STRATUM} AND primarysource.qualification:(1 OR 2 OR 3)", f"{drug}_bc_hcp")
        n_bc_ser_cons = openfda_count(f"({q_uni}) AND {BC_STRATUM} AND serious:1 AND primarysource.qualification:5", f"{drug}_bcs_cons")
        n_bc_ser_hcp = openfda_count(f"({q_uni}) AND {BC_STRATUM} AND serious:1 AND primarysource.qualification:(1 OR 2 OR 3)", f"{drug}_bcs_hcp")

        bc_counts[(drug, "all_reports")] = n_uni_bc
        bc_counts[(drug, "serious_only")] = n_uni_bc_ser
        glob_counts[(drug, "all_reports")] = n_uni_glob
        glob_counts[(drug, "serious_only")] = n_uni_glob_ser

        cohort_rows.append(
            {
                "drug": drug,
                "role": spec["role"],
                "openfda_last_updated": _LAST_UPDATED,
                "max_receivedate": max_recv,
                "global_generic_only_n": n_gen_glob,
                "global_union_n": n_uni_glob,
                "global_union_gain_n": n_uni_glob - n_gen_glob,
                "global_union_gain_pct": round(100.0 * (n_uni_glob - n_gen_glob) / max(n_gen_glob, 1), 2),
                "global_union_serious_n": n_uni_glob_ser,
                "global_serious_share_pct": round(100.0 * n_uni_glob_ser / max(n_uni_glob, 1), 2),
                "bc_generic_only_n": n_gen_bc,
                "bc_union_n": n_uni_bc,
                "bc_union_gain_n": n_uni_bc - n_gen_bc,
                "bc_union_gain_pct": round(100.0 * (n_uni_bc - n_gen_bc) / max(n_gen_bc, 1), 2),
                "bc_union_serious_n": n_uni_bc_ser,
                "bc_serious_share_pct": round(100.0 * n_uni_bc_ser / max(n_uni_bc, 1), 2),
                "bc_consumer_n": n_bc_cons,
                "bc_consumer_pct": round(100.0 * n_bc_cons / max(n_uni_bc, 1), 2),
                "bc_hcp_n": n_bc_hcp,
                "bc_hcp_pct": round(100.0 * n_bc_hcp / max(n_uni_bc, 1), 2),
                "bc_serious_consumer_n": n_bc_ser_cons,
                "bc_serious_consumer_pct": round(100.0 * n_bc_ser_cons / max(n_uni_bc_ser, 1), 2),
                "bc_serious_hcp_n": n_bc_ser_hcp,
                "bc_serious_hcp_pct": round(100.0 * n_bc_ser_hcp / max(n_uni_bc_ser, 1), 2),
            }
        )

    # Also log Endocrine_Monotherapy_No_CDK46 & Breast_Cancer_Background reference rows in cohort_counts
    em_bc_all = openfda_count(f"{ENDOCRINE_MONO_NO_CDK46_QUERY} AND {BC_STRATUM}", "em_bc_all")
    em_bc_ser = openfda_count(f"{ENDOCRINE_MONO_NO_CDK46_QUERY} AND {BC_STRATUM} AND serious:1", "em_bc_ser")
    em_bc_cons = openfda_count(f"{ENDOCRINE_MONO_NO_CDK46_QUERY} AND {BC_STRATUM} AND primarysource.qualification:5", "em_bc_cons")
    em_bc_hcp = openfda_count(f"{ENDOCRINE_MONO_NO_CDK46_QUERY} AND {BC_STRATUM} AND primarysource.qualification:(1 OR 2 OR 3)", "em_bc_hcp")
    em_bcs_cons = openfda_count(f"{ENDOCRINE_MONO_NO_CDK46_QUERY} AND {BC_STRATUM} AND serious:1 AND primarysource.qualification:5", "em_bcs_cons")
    em_bcs_hcp = openfda_count(f"{ENDOCRINE_MONO_NO_CDK46_QUERY} AND {BC_STRATUM} AND serious:1 AND primarysource.qualification:(1 OR 2 OR 3)", "em_bcs_hcp")
    bc_counts[("Endocrine_Mono_No_CDK46", "all_reports")] = em_bc_all
    bc_counts[("Endocrine_Mono_No_CDK46", "serious_only")] = em_bc_ser

    bc_cons = openfda_count(f"{BC_STRATUM} AND primarysource.qualification:5", "bc_cons")
    bc_hcp = openfda_count(f"{BC_STRATUM} AND primarysource.qualification:(1 OR 2 OR 3)", "bc_hcp")
    bcs_cons = openfda_count(f"{BC_STRATUM} AND serious:1 AND primarysource.qualification:5", "bcs_cons")
    bcs_hcp = openfda_count(f"{BC_STRATUM} AND serious:1 AND primarysource.qualification:(1 OR 2 OR 3)", "bcs_hcp")

    cohort_rows.append(
        {
            "drug": "Endocrine_Mono_No_CDK46",
            "role": "endocrine_baseline_disjoint",
            "openfda_last_updated": _LAST_UPDATED,
            "max_receivedate": max_recv,
            "global_generic_only_n": 0,
            "global_union_n": 0,
            "global_union_gain_n": 0,
            "global_union_gain_pct": 0.0,
            "global_union_serious_n": 0,
            "global_serious_share_pct": 0.0,
            "bc_generic_only_n": 0,
            "bc_union_n": em_bc_all,
            "bc_union_gain_n": 0,
            "bc_union_gain_pct": 0.0,
            "bc_union_serious_n": em_bc_ser,
            "bc_serious_share_pct": round(100.0 * em_bc_ser / max(em_bc_all, 1), 2),
            "bc_consumer_n": em_bc_cons,
            "bc_consumer_pct": round(100.0 * em_bc_cons / max(em_bc_all, 1), 2),
            "bc_hcp_n": em_bc_hcp,
            "bc_hcp_pct": round(100.0 * em_bc_hcp / max(em_bc_all, 1), 2),
            "bc_serious_consumer_n": em_bcs_cons,
            "bc_serious_consumer_pct": round(100.0 * em_bcs_cons / max(em_bc_ser, 1), 2),
            "bc_serious_hcp_n": em_bcs_hcp,
            "bc_serious_hcp_pct": round(100.0 * em_bcs_hcp / max(em_bc_ser, 1), 2),
        }
    )
    cohort_rows.append(
        {
            "drug": "Breast_Cancer_All_FAERS",
            "role": "indication_stratum_total",
            "openfda_last_updated": _LAST_UPDATED,
            "max_receivedate": max_recv,
            "global_generic_only_n": global_all,
            "global_union_n": global_all,
            "global_union_gain_n": 0,
            "global_union_gain_pct": 0.0,
            "global_union_serious_n": global_ser,
            "global_serious_share_pct": round(100.0 * global_ser / max(global_all, 1), 2),
            "bc_generic_only_n": bc_all,
            "bc_union_n": bc_all,
            "bc_union_gain_n": 0,
            "bc_union_gain_pct": 0.0,
            "bc_union_serious_n": bc_ser,
            "bc_serious_share_pct": round(100.0 * bc_ser / max(bc_all, 1), 2),
            "bc_consumer_n": bc_cons,
            "bc_consumer_pct": round(100.0 * bc_cons / max(bc_all, 1), 2),
            "bc_hcp_n": bc_hcp,
            "bc_hcp_pct": round(100.0 * bc_hcp / max(bc_all, 1), 2),
            "bc_serious_consumer_n": bcs_cons,
            "bc_serious_consumer_pct": round(100.0 * bcs_cons / max(bc_ser, 1), 2),
            "bc_serious_hcp_n": bcs_hcp,
            "bc_serious_hcp_pct": round(100.0 * bcs_hcp / max(bc_ser, 1), 2),
        }
    )

    cohort_df = pd.DataFrame(cohort_rows)
    cohort_df.to_csv(ROOT / "faers_cdk46_cohort_counts.csv", index=False)
    print("\n=== COHORT CAPTURE & SERIOUS/REPORTER MIX AUDIT ===")
    for r in cohort_df.itertuples():
        print(
            f"  {r.drug:24s} | BC_N={r.bc_union_n:7,d} | Ser={r.bc_serious_share_pct:5.1f}% | "
            f"Cons={r.bc_consumer_pct:5.1f}% | HCP={r.bc_hcp_pct:5.1f}% | UnionGainGlob=+{r.global_union_gain_n:,d}"
        )

    # 2. Disproportionality: (a) Breast-Cancer Rest-of-BC background, (b) Global FAERS sensitivity, (c) Disjoint H2H
    results_rows: list[dict[str, Any]] = []
    drug_ep_bc_cache: dict[tuple[str, str, str], int] = {}

    for ser_label, ser_clause in [("all_reports", ""), ("serious_only", " AND serious:1")]:
        n_bc_tot = bc_all if ser_label == "all_reports" else bc_ser
        n_glob_tot = global_all if ser_label == "all_reports" else global_ser

        # Precompute BC background & Endocrine-Mono-No-CDK46 event counts for all 14 endpoints
        bc_bg_ev: dict[str, int] = {}
        em_bc_ev: dict[str, int] = {}
        glob_bg_ev: dict[str, int] = {}

        for ep in ENDPOINT_PTS:
            ep_q = build_endpoint_clause(ep)
            bc_bg_ev[ep] = openfda_count(f"{BC_STRATUM} AND {ep_q}{ser_clause}", f"bc_bg_{ep}_{ser_label}")
            em_bc_ev[ep] = openfda_count(f"{ENDOCRINE_MONO_NO_CDK46_QUERY} AND {BC_STRATUM} AND {ep_q}{ser_clause}", f"em_bc_{ep}_{ser_label}")
            glob_bg_ev[ep] = openfda_count(f"{ep_q}{ser_clause}", f"glob_bg_{ep}_{ser_label}")

        # 2a. Breast-Cancer-Restricted Background (Drug vs Rest-of-Breast-Cancer) for all 8 drugs
        for drug, spec in DRUG_DEFS.items():
            q_uni = spec["union"]
            n_d_bc = bc_counts[(drug, ser_label)]
            n_rest_bc = n_bc_tot - n_d_bc
            for ep in ENDPOINT_PTS:
                ep_q = build_endpoint_clause(ep)
                a_bc = openfda_count(f"({q_uni}) AND {BC_STRATUM} AND {ep_q}{ser_clause}", f"{drug}_bc_{ep}_{ser_label}")
                drug_ep_bc_cache[(drug, ep, ser_label)] = a_bc
                c_rest = bc_bg_ev[ep] - a_bc
                m = compute_2x2_metrics(a_bc, n_d_bc, c_rest, n_rest_bc, f"{drug}_vs_RestBC_{ep}_{ser_label}")
                results_rows.append(
                    {
                        "analysis_family": "bc_vs_rest_of_bc",
                        "seriousness_stratum": ser_label,
                        "drug": drug,
                        "comparator": "Rest_of_Breast_Cancer",
                        "endpoint": ep,
                        **m,
                    }
                )

        # 2b. Global FAERS Sensitivity for the 3 CDK4/6 inhibitors
        for drug in ("Ribociclib", "Palbociclib", "Abemaciclib"):
            q_uni = DRUG_DEFS[drug]["union"]
            n_d_glob = glob_counts[(drug, ser_label)]
            n_rest_glob = n_glob_tot - n_d_glob
            for ep in ENDPOINT_PTS:
                ep_q = build_endpoint_clause(ep)
                a_glob = openfda_count(f"({q_uni}) AND {ep_q}{ser_clause}", f"{drug}_glob_{ep}_{ser_label}")
                c_rest_glob = glob_bg_ev[ep] - a_glob
                m = compute_2x2_metrics(a_glob, n_d_glob, c_rest_glob, n_rest_glob, f"{drug}_vs_RestGlob_{ep}_{ser_label}")
                results_rows.append(
                    {
                        "analysis_family": "global_vs_rest_of_faers_sensitivity",
                        "seriousness_stratum": ser_label,
                        "drug": drug,
                        "comparator": "Rest_of_Global_FAERS",
                        "endpoint": ep,
                        **m,
                    }
                )

        # 2c. Strictly Disjoint Head-to-Head Contrasts inside Breast Cancer
        # (i) Each CDK4/6i vs Endocrine_Mono_No_CDK46 (already mutually exclusive by construction!)
        n_em = bc_counts[("Endocrine_Mono_No_CDK46", ser_label)]
        for drug in ("Ribociclib", "Palbociclib", "Abemaciclib"):
            n_d = bc_counts[(drug, ser_label)]
            for ep in ENDPOINT_PTS:
                a_d = drug_ep_bc_cache[(drug, ep, ser_label)]
                c_em = em_bc_ev[ep]
                m = compute_2x2_metrics(a_d, n_d, c_em, n_em, f"{drug}_vs_EndoMono_{ep}_{ser_label}")
                results_rows.append(
                    {
                        "analysis_family": "h2h_disjoint_bc",
                        "seriousness_stratum": ser_label,
                        "drug": drug,
                        "comparator": "Endocrine_Mono_No_CDK46",
                        "endpoint": ep,
                        **m,
                    }
                )

        # (ii) Pairwise Disjoint Drug A (NOT Drug B) vs Drug B (NOT Drug A)
        disjoint_pairs = [
            ("Ribociclib", "Palbociclib"),
            ("Ribociclib", "Abemaciclib"),
            ("Abemaciclib", "Palbociclib"),
            ("Abemaciclib", "Everolimus"),
        ]
        for drug_a, drug_b in disjoint_pairs:
            qa = DRUG_DEFS[drug_a]["union"]
            qb = DRUG_DEFS[drug_b]["union"]
            q_a_only = f"({qa} AND NOT {qb}) AND {BC_STRATUM}{ser_clause}"
            q_b_only = f"({qb} AND NOT {qa}) AND {BC_STRATUM}{ser_clause}"
            n_a_only = openfda_count(q_a_only, f"h2h_{drug_a}_not_{drug_b}_{ser_label}")
            n_b_only = openfda_count(q_b_only, f"h2h_{drug_b}_not_{drug_a}_{ser_label}")
            for ep in ENDPOINT_PTS:
                ep_q = build_endpoint_clause(ep)
                a_only = openfda_count(f"({qa} AND NOT {qb}) AND {BC_STRATUM} AND {ep_q}{ser_clause}", f"h2h_{drug_a}_not_{drug_b}_{ep}_{ser_label}")
                b_only = openfda_count(f"({qb} AND NOT {qa}) AND {BC_STRATUM} AND {ep_q}{ser_clause}", f"h2h_{drug_b}_not_{drug_a}_{ep}_{ser_label}")
                m = compute_2x2_metrics(a_only, n_a_only, b_only, n_b_only, f"{drug_a}_vs_{drug_b}_{ep}_{ser_label}")
                results_rows.append(
                    {
                        "analysis_family": "h2h_disjoint_bc",
                        "seriousness_stratum": ser_label,
                        "drug": drug_a,
                        "comparator": drug_b,
                        "endpoint": ep,
                        **m,
                    }
                )

    res_df = pd.DataFrame(results_rows)
    res_df = apply_logscale_bh_fdr(res_df, ["analysis_family", "seriousness_stratum"])
    res_df["openfda_last_updated"] = _LAST_UPDATED
    res_df["max_receivedate"] = max_recv
    res_df.to_csv(ROOT / "faers_cdk46_disproportionality_results.csv", index=False)

    # 3. Annual Temporal Velocity (2018-2026 + Matched Jan-Sep 2024 vs 2025 vs 2026)
    temp_rows: list[dict[str, Any]] = []
    time_windows: list[tuple[str, str, str, str]] = [
        (str(yr), "annual", f"{yr}0101", f"{yr}1231") for yr in range(2018, 2027)
    ] + [
        ("2024_JanSep", "matched_jansep", "20240101", "20240930"),
        ("2025_JanSep", "matched_jansep", "20250101", "20250930"),
        ("2026_JanSep", "matched_jansep", "20260101", "20260930"),
    ]
    temp_cohorts: list[tuple[str, str]] = [
        ("Ribociclib", f"({DRUG_DEFS['Ribociclib']['union']}) AND {BC_STRATUM}"),
        ("Palbociclib", f"({DRUG_DEFS['Palbociclib']['union']}) AND {BC_STRATUM}"),
        ("Abemaciclib", f"({DRUG_DEFS['Abemaciclib']['union']}) AND {BC_STRATUM}"),
        ("Breast_Cancer_All", BC_STRATUM),
    ]
    for cname, cquery in temp_cohorts:
        for wlabel, wtype, d0, d1 in time_windows:
            n_all = openfda_count(f"({cquery}) AND receivedate:[{d0} TO {d1}]", f"temp_{cname}_{wlabel}_all")
            n_ser = openfda_count(f"({cquery}) AND serious:1 AND receivedate:[{d0} TO {d1}]", f"temp_{cname}_{wlabel}_ser")
            temp_rows.append(
                {
                    "cohort": cname,
                    "window_label": wlabel,
                    "window_type": wtype,
                    "date_start": d0,
                    "date_end": d1,
                    "all_reports_n": n_all,
                    "serious_only_n": n_ser,
                    "serious_share_pct": round(100.0 * n_ser / max(n_all, 1), 2) if n_all > 0 else float("nan"),
                    "openfda_last_updated": _LAST_UPDATED,
                    "max_receivedate": max_recv,
                }
            )

    temp_df = pd.DataFrame(temp_rows)
    # Compute BC share (%) for each CDK4/6i within each window
    bc_all_map = temp_df[temp_df["cohort"] == "Breast_Cancer_All"].set_index("window_label")["all_reports_n"].to_dict()
    bc_ser_map = temp_df[temp_df["cohort"] == "Breast_Cancer_All"].set_index("window_label")["serious_only_n"].to_dict()
    temp_df["share_of_bc_all_pct"] = [
        round(100.0 * r.all_reports_n / max(bc_all_map.get(r.window_label, 1), 1), 3) for r in temp_df.itertuples()
    ]
    temp_df["share_of_bc_serious_pct"] = [
        round(100.0 * r.serious_only_n / max(bc_ser_map.get(r.window_label, 1), 1), 3) for r in temp_df.itertuples()
    ]
    temp_df.to_csv(ROOT / "faers_cdk46_temporal_velocity.csv", index=False)

    print(f"\n[Pillar 2] Completed {len(res_df)} disproportionality contrasts & {len(temp_df)} temporal velocity rows.")
    print("\n=== KEY BC SERIOUS:1 SIGNALS (3 CDK4/6i vs Rest of Breast Cancer) ===")
    sub = res_df[
        (res_df["analysis_family"] == "bc_vs_rest_of_bc")
        & (res_df["seriousness_stratum"] == "serious_only")
        & (res_df["drug"].isin(["Ribociclib", "Palbociclib", "Abemaciclib"]))
    ]
    for ep in ENDPOINT_PTS:
        parts = []
        for d in ("Ribociclib", "Palbociclib", "Abemaciclib"):
            r = sub[(sub["drug"] == d) & (sub["endpoint"] == ep)].iloc[0]
            star = "*" if r["is_signal"] else " "
            parts.append(f"{d[:4]}:{r['ror']:5.2f}({r['a_drug_event']:4d}){star}")
        print(f"  {ep:26s} | " + "  |  ".join(parts))

    print("\n=== KEY DISJOINT H2H (BC SERIOUS:1) ===")
    h2h = res_df[(res_df["analysis_family"] == "h2h_disjoint_bc") & (res_df["seriousness_stratum"] == "serious_only")]
    for pair in [("Ribociclib", "Palbociclib"), ("Ribociclib", "Abemaciclib"), ("Abemaciclib", "Palbociclib"), ("Abemaciclib", "Everolimus")]:
        print(f"--- {pair[0]} vs {pair[1]} ---")
        psub = h2h[(h2h["drug"] == pair[0]) & (h2h["comparator"] == pair[1])]
        for r in psub.itertuples():
            if r.endpoint in ("qtc_prolongation_tdp", "qtc_specific_pt", "hepatotoxicity_dili", "ild_pneumonitis", "vte_pe_dvt", "neutropenia_febrile", "diarrhea_gi_toxicity", "acute_kidney_injury", "aki_true_excl_creatinine", "scar_sjs_ten_dress", "ocular_vision_disorders", "fatal_outcome"):
                print(f"  {r.endpoint:25s} | a={r.a_drug_event:5d} c={r.c_comp_event:5d} | ROR={r.ror:5.2f} ({r.ror_ci_lo:4.2f}-{r.ror_ci_hi:5.2f}) | q={r.q_display}")

    print("\n=== MATCHED JAN-SEP TEMPORAL VELOCITY (2024 vs 2025 vs 2026) ===")
    m_df = temp_df[temp_df["window_type"] == "matched_jansep"]
    for c in ("Ribociclib", "Palbociclib", "Abemaciclib", "Breast_Cancer_All"):
        cs = m_df[m_df["cohort"] == c].set_index("window_label")
        a24, a25, a26 = cs.loc["2024_JanSep", "all_reports_n"], cs.loc["2025_JanSep", "all_reports_n"], cs.loc["2026_JanSep", "all_reports_n"]
        s24, s25, s26 = cs.loc["2024_JanSep", "serious_only_n"], cs.loc["2025_JanSep", "serious_only_n"], cs.loc["2026_JanSep", "serious_only_n"]
        print(f"  {c:18s} | All: 2024={a24:5d} -> 2025={a25:5d} -> 2026={a26:5d} ({100*(a26-a24)/max(a24,1):+6.1f}%) | Ser: 2024={s24:5d} -> 2025={s25:5d} -> 2026={s26:5d} ({100*(s26-s24)/max(s24,1):+6.1f}%)")


if __name__ == "__main__":
    main()
