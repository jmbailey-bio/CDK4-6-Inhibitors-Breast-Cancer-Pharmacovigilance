#!/usr/bin/env python3
"""Pillar 3: Exact Two-Sided Fisher Co-Medication & DDI Forensics for CDK4/6 Inhibitors.

Executes strictly disjoint within-drug breast-cancer FAERS contrasts (`CDK4/6i + Co-Med`
vs `CDK4/6i WITHOUT Co-Med`) under BOTH `all_reports` and `serious:1` strata across all
three CDK4/6 inhibitors (ribociclib, palbociclib, abemaciclib) covering the three
primary mechanistic pharmacological drug-drug interaction classes:

  1. Tamoxifen co-reporting (directly auditing the FDA Kisqali tamoxifen QTc avoidance warning)
  2. Strong/Moderate CYP3A4 inhibitors (ketoconazole, itraconazole, voriconazole, posaconazole,
     clarithromycin, erythromycin, ritonavir, nirmatrelvir, diltiazem, verapamil, amiodarone, fluconazole)
  3. High-Risk QT-prolonging co-medications excluding Tamoxifen (ondansetron, ciprofloxacin,
     levofloxacin, moxifloxacin, escitalopram, citalopram, amiodarone, haloperidol, sotalol,
     fluconazole, azithromycin) on both composite QTc/TdP/arrhythmia and single-PT ECG QT prolonged.

Strict OpenFDA error semantics via `openfda_client.py`:
  - Returns 0 ONLY for validated OpenFDA NOT_FOUND ("No matches found") payloads.
  - Raises RuntimeError on API errors, malformed responses, or 2x2 cell invariant violations.
"""

from __future__ import annotations

import math
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd

from faers_cdk46_analysis import (
    BC_STRATUM,
    DRUG_DEFS,
    ENDPOINT_PTS,
    apply_logscale_bh_fdr,
    build_endpoint_clause,
    compute_2x2_metrics,
)
from openfda_client import extract_validated_openfda_total, fetch_openfda_json

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "openfda"
API_BASE = "https://api.fda.gov/drug/event.json"

_MEMO: dict[str, int] = {}
_LAST_UPDATED: str = ""


def drug_list_query(names: list[str]) -> str:
    clauses = [
        f'(patient.drug.openfda.generic_name:"{nm}" OR patient.drug.medicinalproduct:"{nm}")'
        for nm in names
    ]
    return "(" + " OR ".join(clauses) + ")"


# Prespecified Co-Medication Exposures
TAMOXIFEN_Q = DRUG_DEFS["Tamoxifen"]["union"]
CYP3A4_INH_Q = drug_list_query([
    "KETOCONAZOLE",
    "ITRACONAZOLE",
    "VORICONAZOLE",
    "POSACONAZOLE",
    "CLARITHROMYCIN",
    "ERYTHROMYCIN",
    "RITONAVIR",
    "NIRMATRELVIR",
    "DILTIAZEM",
    "VERAPAMIL",
    "AMIODARONE",
    "FLUCONAZOLE",
])
QT_COMED_Q = drug_list_query([
    "ONDANSETRON",
    "CIPROFLOXACIN",
    "LEVOFLOXACIN",
    "MOXIFLOXACIN",
    "ESCITALOPRAM",
    "CITALOPRAM",
    "AMIODARONE",
    "HALOPERIDOL",
    "SOTALOL",
    "FLUCONAZOLE",
    "AZITHROMYCIN",
])

COMED_CONTRASTS: list[dict[str, Any]] = [
    {
        "ddi_module": "tamoxifen_co_reporting",
        "module_role": "primary_ddi",
        "exposure_label": "Tamoxifen Co-Reported",
        "comparator_label": "No Tamoxifen",
        "query": TAMOXIFEN_Q,
        "endpoints": ["qtc_prolongation_tdp", "qtc_specific_pt", "vte_pe_dvt", "hepatotoxicity_dili", "fatal_outcome"],
    },
    {
        "ddi_module": "cyp3a4_inhibitors",
        "module_role": "primary_ddi",
        "exposure_label": "Strong/Moderate CYP3A4 Inhibitor",
        "comparator_label": "No Listed CYP3A4 Inhibitor",
        "query": CYP3A4_INH_Q,
        "endpoints": ["qtc_prolongation_tdp", "hepatotoxicity_dili", "neutropenia_febrile", "ild_pneumonitis", "diarrhea_gi_toxicity", "fatal_outcome"],
    },
    {
        "ddi_module": "qt_prolonging_comed_excl_tamoxifen",
        "module_role": "primary_ddi",
        "exposure_label": "High-Risk QT Co-Med (Excl. Tamoxifen)",
        "comparator_label": "No Listed QT Co-Med",
        "query": QT_COMED_Q,
        "endpoints": ["qtc_prolongation_tdp", "qtc_specific_pt"],
    },
]


def openfda_count(search_q: str, context: str = "") -> int:
    """Strictly validated OpenFDA total count (NOT_FOUND -> 0; real API errors raise RuntimeError)."""
    global _LAST_UPDATED
    if search_q in _MEMO:
        return _MEMO[search_q]
    url = f"{API_BASE}?{urllib.parse.urlencode({'search': search_q, 'limit': 1})}"
    payload = fetch_openfda_json(url, cache_dir=CACHE_DIR)
    total, upd = extract_validated_openfda_total(payload, context=context or search_q[:80])
    if upd and not _LAST_UPDATED:
        _LAST_UPDATED = upd
    _MEMO[search_q] = total
    return total


def main() -> None:
    rows: list[dict[str, Any]] = []
    cdk46_drugs = ("Ribociclib", "Palbociclib", "Abemaciclib")

    # Sanity-verify set-subtraction exactness vs explicit AND NOT on one live query
    ribo_q = DRUG_DEFS["Ribociclib"]["union"]
    n_ribo_tot = openfda_count(f"({ribo_q}) AND {BC_STRATUM}", "sanity_ribo_tot")
    n_ribo_tam = openfda_count(f"({ribo_q}) AND {TAMOXIFEN_Q} AND {BC_STRATUM}", "sanity_ribo_tam")
    n_ribo_notam = openfda_count(f"({ribo_q}) AND NOT {TAMOXIFEN_Q} AND {BC_STRATUM}", "sanity_ribo_notam")
    if n_ribo_tam + n_ribo_notam != n_ribo_tot:
        raise RuntimeError(
            f"Disjoint partition mismatch for Ribociclib+/-Tamoxifen: {n_ribo_tam} + {n_ribo_notam} != {n_ribo_tot}"
        )
    print(f"[Pillar 3] Exact partition verified: Ribociclib BC ({n_ribo_tot:,}) = Tamoxifen ({n_ribo_tam:,}) + No-Tamoxifen ({n_ribo_notam:,})")

    for ser_label, ser_clause in [("all_reports", ""), ("serious_only", " AND serious:1")]:
        for drug in cdk46_drugs:
            dq = DRUG_DEFS[drug]["union"]
            n_drug = openfda_count(f"({dq}) AND {BC_STRATUM}{ser_clause}", f"{drug}_base_{ser_label}")

            # Cache base endpoint counts for this drug + stratum
            base_ep_counts: dict[str, int] = {}
            all_needed_eps = sorted({ep for mod in COMED_CONTRASTS for ep in mod["endpoints"]})
            for ep in all_needed_eps:
                ep_q = build_endpoint_clause(ep)
                base_ep_counts[ep] = openfda_count(f"({dq}) AND {BC_STRATUM} AND {ep_q}{ser_clause}", f"{drug}_base_{ep}_{ser_label}")

            # 1-3, 5-6: Co-medication presence vs absence (exact disjoint complement)
            for mod in COMED_CONTRASTS:
                cq = mod["query"]
                n_co = openfda_count(f"({dq}) AND {cq} AND {BC_STRATUM}{ser_clause}", f"{drug}_{mod['ddi_module']}_n_{ser_label}")
                n_no = n_drug - n_co
                if n_co < 0 or n_no <= 0:
                    raise RuntimeError(f"Invalid DDI cohort partition for {drug}/{mod['ddi_module']}: n_co={n_co}, n_no={n_no}")

                for ep in mod["endpoints"]:
                    ep_q = build_endpoint_clause(ep)
                    a_co = openfda_count(
                        f"({dq}) AND {cq} AND {BC_STRATUM} AND {ep_q}{ser_clause}",
                        f"{drug}_{mod['ddi_module']}_{ep}_{ser_label}",
                    )
                    c_no = base_ep_counts[ep] - a_co
                    if c_no < 0:
                        raise RuntimeError(f"Subset violation in {drug}/{mod['ddi_module']}/{ep}: a_co={a_co} > base={base_ep_counts[ep]}")

                    if n_co == 0:
                        # Explicit zero-exposure guard
                        continue
                    m = compute_2x2_metrics(a_co, n_co, c_no, n_no, f"{drug}_{mod['ddi_module']}_{ep}_{ser_label}")
                    rows.append(
                        {
                            "ddi_module": mod["ddi_module"],
                            "module_role": mod["module_role"],
                            "seriousness_stratum": ser_label,
                            "drug": drug,
                            "exposure_label": mod["exposure_label"],
                            "comparator_label": mod["comparator_label"],
                            "endpoint": ep,
                            **m,
                        }
                    )

    df = pd.DataFrame(rows)
    df = apply_logscale_bh_fdr(df, ["seriousness_stratum"])
    df["openfda_last_updated"] = _LAST_UPDATED
    df.to_csv(ROOT / "faers_cdk46_ddi_results.csv", index=False)

    print(f"\n[Pillar 3] Completed {len(df)} DDI/co-medication contrasts.")
    print("\n=== KEY DDI RESULTS (BC SERIOUS:1) ===")
    ser_df = df[df["seriousness_stratum"] == "serious_only"]
    for mod in [
        "tamoxifen_co_reporting",
        "cyp3a4_inhibitors",
        "qt_prolonging_comed_excl_tamoxifen",
    ]:
        print(f"\n--- {mod} ---")
        sub = ser_df[ser_df["ddi_module"] == mod]
        for r in sub.itertuples():
            sig = "*" if r.is_signal else " "
            print(
                f"  {r.drug:11s} | {r.endpoint:24s} | exp={r.a_drug_event:4d}/{r.drug_n:5d} vs ctrl={r.c_comp_event:4d}/{r.comp_n:5d} "
                f"| ROR={r.ror:5.2f} ({r.ror_ci_lo:4.2f}-{r.ror_ci_hi:5.2f}) | q={r.q_display} {sig}"
            )


if __name__ == "__main__":
    main()
