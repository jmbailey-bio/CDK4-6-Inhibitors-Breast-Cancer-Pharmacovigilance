#!/usr/bin/env python3
"""Pillar 4: Dynamically Parsed Live 2025-2026 OpenFDA USPI Regulatory Disclosure Audit.

100% dynamic section-scoped text/regex parsing across live OpenFDA `drug/label.json`
Structured Product Labeling (SPL) records with ZERO brand-specific conditional overrides
or hardcoded safety assertions.

Audits the latest originator FDA United States Prescribing Information (USPI) for:
  - KISQALI (ribociclib — Novartis NDA 209092)
  - KISQALI FEMARA CO-PACK (ribociclib + letrozole — Novartis co-packaged SPL)
  - IBRANCE (palbociclib — Pfizer NDA 207103 / 212436)
  - VERZENIO (abemaciclib — Eli Lilly NDA 208716)
  - Reference breast cancer comparators: AFINITOR (everolimus), PIQRAY (alpelisib),
    FASLODEX (fulvestrant), FEMARA (letrozole)

Output:
  - fda_label_audit_cdk46.csv
"""

from __future__ import annotations

import re
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd

from openfda_client import fetch_openfda_json, is_validated_openfda_not_found

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "openfda_labels"
LABEL_BASE = "https://api.fda.gov/drug/label.json"

PRODUCT_QUERIES: list[dict[str, str]] = [
    {
        "product_id": "kisqali",
        "brand_query": "KISQALI",
        "exclude_phrase": "FEMARA",
        "display_name": "Kisqali (ribociclib)",
        "generic": "Ribociclib",
        "role": "cdk46_inhibitor",
    },
    {
        "product_id": "kisqali_femara_copack",
        "brand_query": "KISQALI FEMARA CO-PACK",
        "exclude_phrase": "",
        "display_name": "Kisqali Femara Co-Pack (ribociclib + letrozole)",
        "generic": "Ribociclib / Letrozole",
        "role": "cdk46_inhibitor_copack",
    },
    {
        "product_id": "ibrance",
        "brand_query": "IBRANCE",
        "exclude_phrase": "",
        "display_name": "Ibrance (palbociclib)",
        "generic": "Palbociclib",
        "role": "cdk46_inhibitor",
    },
    {
        "product_id": "verzenio",
        "brand_query": "VERZENIO",
        "exclude_phrase": "",
        "display_name": "Verzenio (abemaciclib)",
        "generic": "Abemaciclib",
        "role": "cdk46_inhibitor",
    },
    {
        "product_id": "afinitor",
        "brand_query": "AFINITOR",
        "exclude_phrase": "",
        "display_name": "Afinitor (everolimus)",
        "generic": "Everolimus",
        "role": "targeted_comparator",
    },
    {
        "product_id": "piqray",
        "brand_query": "PIQRAY",
        "exclude_phrase": "",
        "display_name": "Piqray (alpelisib)",
        "generic": "Alpelisib",
        "role": "targeted_comparator",
    },
    {
        "product_id": "faslodex",
        "brand_query": "FASLODEX",
        "exclude_phrase": "",
        "display_name": "Faslodex (fulvestrant)",
        "generic": "Fulvestrant",
        "role": "endocrine_comparator",
    },
    {
        "product_id": "femara",
        "brand_query": "FEMARA",
        "exclude_phrase": "KISQALI",
        "display_name": "Femara (letrozole)",
        "generic": "Letrozole",
        "role": "endocrine_comparator",
    },
]


def _join_field(rec: dict[str, Any], *keys: str) -> str:
    parts: list[str] = []
    for k in keys:
        val = rec.get(k)
        if isinstance(val, list):
            parts.extend(str(x) for x in val)
        elif isinstance(val, str):
            parts.append(val)
    return "\n".join(parts)


def fetch_latest_originator_label(brand_query: str, exclude_phrase: str = "") -> tuple[dict[str, Any] | None, str, str]:
    """Query OpenFDA drug/label.json by openfda.brand_name, falling back to spl_product_data_elements."""
    target_up = brand_query.upper()
    excl_up = exclude_phrase.upper()

    for query_mode, search in [
        ("openfda.brand_name", f'openfda.brand_name:"{brand_query}"'),
        ("spl_product_data_elements", f'spl_product_data_elements:"{brand_query}"'),
    ]:
        url = f"{LABEL_BASE}?{urllib.parse.urlencode({'search': search, 'limit': 100})}"
        payload = fetch_openfda_json(url, cache_dir=CACHE_DIR)
        if "error" in payload:
            if is_validated_openfda_not_found(payload["error"]):
                continue
            raise RuntimeError(f"OpenFDA drug/label API error for {brand_query}: {payload['error']}")
        if payload.get("_openfda_not_found"):
            continue

        last_upd = str(payload.get("meta", {}).get("last_updated", ""))
        candidates: list[tuple[Any, ...]] = []
        for rec in payload.get("results", []):
            ofda = rec.get("openfda", {})
            brands = [str(b).upper().strip() for b in ofda.get("brand_name", [])]
            spl_head = _join_field(rec, "spl_product_data_elements")[:250].upper()
            ind_head = _join_field(rec, "indications_and_usage")[:250].upper()

            if query_mode == "openfda.brand_name":
                if not any(target_up in b for b in brands):
                    continue
                if excl_up and any(excl_up in b for b in brands):
                    continue
                exact_match = any(b == target_up for b in brands)
            else:
                if target_up not in spl_head and target_up not in ind_head:
                    continue
                if excl_up and (excl_up in spl_head or excl_up in ind_head):
                    continue
                exact_match = target_up in spl_head

            apps = [str(a).upper() for a in ofda.get("application_number", [])]
            is_nda = any(a.startswith("NDA") for a in apps)
            has_wp = bool(rec.get("warnings_and_cautions") or rec.get("warnings"))
            eff = str(rec.get("effective_time", "00000000"))
            ver = int(str(rec.get("version", "0"))) if str(rec.get("version", "0")).isdigit() else 0
            candidates.append((exact_match, is_nda, has_wp, eff, ver, rec))

        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]), reverse=True)
            return candidates[0][5], last_upd, query_mode

    return None, "", "not_found"


def classify_domain_tier(
    boxed_txt: str,
    wp_txt: str,
    ddi_txt: str,
    ar_txt: str,
    cp_txt: str,
    full_txt: str,
    pattern: re.Pattern[str],
    include_ddi_at_tier2: bool = False,
) -> tuple[str, int]:
    """Uniform hierarchical tier classifier across USPI sections (3=Boxed, 2=W&P[/DDI], 1=AR/ClinPharm/Other, 0=None)."""
    if boxed_txt and pattern.search(boxed_txt):
        return "Boxed Warning", 3
    if wp_txt and pattern.search(wp_txt):
        return "Warnings & Precautions", 2
    if include_ddi_at_tier2 and ddi_txt and pattern.search(ddi_txt):
        return "Drug Interactions", 2
    if ar_txt and pattern.search(ar_txt):
        return "Adverse Reactions", 1
    if ddi_txt and pattern.search(ddi_txt):
        return "Drug Interactions Only", 1
    if cp_txt and pattern.search(cp_txt):
        return "Clinical Pharmacology", 1
    if full_txt and pattern.search(full_txt):
        return "Other Section Only", 1
    return "Not Mentioned", 0


def extract_snippet(text: str, pattern: re.Pattern[str], max_len: int = 175) -> str:
    m = pattern.search(text)
    if not m:
        return ""
    start = max(0, m.start() - 35)
    end = min(len(text), m.end() + 125)
    snip = re.sub(r"\s+", " ", text[start:end]).strip()
    return snip[:max_len]


def main() -> None:
    print("[Pillar 4] Auditing live OpenFDA drug/label.json USPIs dynamically...")

    # Uniform domain regexes applied identically to every product (zero brand-specific conditionals)
    re_qtc = re.compile(
        r"(?<!not\s)(?<!did not\s)(?:QT(?:c|cF)?\s+interval\s+prolongation|prolongs?\s+(?:the\s+)?QT(?:c|cF)?|prolonged\s+QT(?:c|cF)?(?:\s+interval)?|QT\s+prolongation|torsade(?:s)?\s+de\s+pointes)",
        re.I,
    )
    re_ecg_mon = re.compile(
        r"(?:assess|obtain|perform|monitor|repeat).{0,80}(?:ECG|electrocardiogram)|(?:ECG|electrocardiogram).{0,80}(?:prior\s+to|day\s+14|cycle\s+\d|baseline|monitor)",
        re.I,
    )
    re_tamox_qt = re.compile(
        r"(?:QT\s+prolongation.{0,80}tamoxifen|tamoxifen.{0,100}QT|not\s+indicated\s+for\s+concomitant\s+use\s+with\s+tamoxifen|avoid.{0,60}concomitant\s+use.{0,40}tamoxifen)",
        re.I,
    )
    re_hepatobiliary = re.compile(
        r"hepatobiliary\s+toxicity|hepatotoxicity|drug[- ]induced\s+liver\s+injury|liver\s+(?:injury|failure|toxicity)|severe\s+(?:increases?\s+in\s+)?transaminase|alanine\s+aminotransferase|aspartate\s+aminotransferase|(?:aspartate|alanine)\s+transaminase|ALT\s+and\s+AST|hepatic\s+function\s+test",
        re.I,
    )
    re_lft_mon = re.compile(
        r"(?:perform|monitor|check|assess).{0,60}(?:liver\s+function\s+tests?|\bLFTs?\b|transaminases?|ALT.{0,20}AST)",
        re.I,
    )
    re_ild = re.compile(r"interstitial\s+lung\s+disease|\bILD\b|pneumonitis", re.I)
    re_ild_fatal = re.compile(
        r"(?:severe,?\s+life[- ]threatening,?\s+or\s+fatal.{0,70}(?:ILD|interstitial\s+lung\s+disease|pneumonitis)"
        r"|(?:ILD|interstitial\s+lung\s+disease|pneumonitis).{0,120}\bfatal\b"
        r"|\bfatal\b.{0,120}(?:ILD|interstitial\s+lung\s+disease|pneumonitis))",
        re.I,
    )
    re_vte = re.compile(r"venous\s+thromboembol|pulmonary\s+embolism|deep\s+vein\s+thrombosis|\bVTE\b", re.I)
    re_scar = re.compile(
        r"severe\s+cutaneous\s+adverse\s+reaction|\bSCARs?\b|Stevens[- ]Johnson\s+syndrome|\bSJS\b|toxic\s+epidermal\s+necrolysis|\bTEN\b|drug\s+reaction\s+with\s+eosinophilia|\bDRESS\b|erythema\s+multiforme",
        re.I,
    )
    re_neutro = re.compile(r"neutropenia|febrile\s+neutropenia|neutrophil\s+count(?:s)?\s+decreased", re.I)
    re_cbc_mon = re.compile(
        r"(?:complete\s+blood\s+count|\bCBC\b).{0,110}(?:prior\s+to|every\s+2\s+weeks|first\s+2\s+cycles|beginning\s+of\s+each|monitor)",
        re.I,
    )
    re_diarrhea = re.compile(r"\bdiarrhea\b|\bdiarrhoea\b", re.I)
    re_antidiarrheal = re.compile(r"antidiarrheal|loperamide", re.I)
    re_creatinine_aki = re.compile(
        r"acute\s+kidney\s+injury|renal\s+(?:failure|impairment|toxicity)|serum\s+creatinine|blood\s+creatinine|\bcreatinine\s+increased\b|\bincreased\s+(?:serum\s+|blood\s+)?creatinine\b",
        re.I,
    )
    re_true_aki = re.compile(
        r"acute\s+kidney\s+injury|(?:acute\s+)?renal\s+failure",
        re.I,
    )
    re_mate_transporter = re.compile(
        r"creatinine.{0,160}(?:renal\s+tubular\s+secretion|MATE1|MATE2[- ]K|OCT2|without\s+(?:affecting|changing)\s+(?:renal\s+function|glomerular|GFR))"
        r"|(?:renal\s+tubular\s+secretion|MATE1|MATE2[- ]K|OCT2).{0,160}creatinine",
        re.I | re.S,
    )
    re_oct2_mate_inhibit = re.compile(r"\b(?:OCT2|MATE1|MATE2[- ]?K)\b", re.I)
    re_cyp3a4_strong = re.compile(r"strong\s+CYP3A4?\s+inhibitor", re.I)
    re_cyp3a4_dose_red = re.compile(
        r"(?:strong\s+CYP3A4?\s+inhibitor.{0,260}reduc(?:e|ing)\s+(?:the\s+)?(?:\w+\s+)?(?:dose|dosage)"
        r"|reduc(?:e|ing)\s+(?:the\s+)?(?:\w+\s+)?(?:dose|dosage).{0,180}strong\s+CYP3A4?\s+inhibitor)",
        re.I | re.S,
    )
    re_ebc_adjuvant = re.compile(
        r"adjuvant\s+treatment\s+of\s+[^.]{0,240}early\s+breast\s+cancer|early\s+breast\s+cancer[^.]{0,140}adjuvant",
        re.I | re.S,
    )
    re_dose_mg = re.compile(r"recommended\s+(?:starting\s+)?dos(?:e|age).{0,180}?\b\d+(?:\.\d+)?\s*mg\b", re.I | re.S)
    re_dose_of_drug = re.compile(r"recommended\s+(?:starting\s+)?dos(?:e|age)\s+of\s+(?:the\s+)?([A-Za-z]+)", re.I)

    rows: list[dict[str, Any]] = []
    for pq in PRODUCT_QUERIES:
        rec, last_upd, query_mode = fetch_latest_originator_label(pq["brand_query"], pq["exclude_phrase"])
        if rec is None:
            raise RuntimeError(f"Failed to retrieve live OpenFDA USPI record for {pq['brand_query']}")

        ofda = rec.get("openfda", {})
        apps = ";".join(str(x) for x in ofda.get("application_number", []))
        mfrs = ";".join(str(x) for x in ofda.get("manufacturer_name", []))
        eff_raw = str(rec.get("effective_time", ""))
        eff_iso = f"{eff_raw[:4]}-{eff_raw[4:6]}-{eff_raw[6:8]}" if len(eff_raw) == 8 else eff_raw

        boxed = _join_field(rec, "boxed_warning")
        wp = _join_field(rec, "warnings_and_cautions", "warnings")
        ddi = _join_field(rec, "drug_interactions")
        ar = _join_field(rec, "adverse_reactions")
        cp = _join_field(rec, "clinical_pharmacology")
        dosage = _join_field(rec, "dosage_and_administration")
        ind = _join_field(rec, "indications_and_usage")
        contra = _join_field(rec, "contraindications")
        full_txt = "\n".join([boxed, wp, contra, ddi, ar, cp, dosage, ind])

        qtc_tier, qtc_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_qtc)
        tamox_tier, tamox_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_tamox_qt, include_ddi_at_tier2=True)
        hep_tier, hep_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_hepatobiliary)
        ild_tier, ild_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_ild)
        vte_tier, vte_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_vte)
        scar_tier, scar_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_scar)
        neutro_tier, neutro_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_neutro)
        diarr_tier, diarr_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_diarrhea)
        aki_tier, aki_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_creatinine_aki)
        true_aki_tier, true_aki_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_true_aki)
        cyp_tier, cyp_score = classify_domain_tier(boxed, wp, ddi, ar, cp, full_txt, re_cyp3a4_strong, include_ddi_at_tier2=True)

        has_ecg_mon = bool(re_ecg_mon.search(wp + "\n" + dosage))
        has_lft_mon = bool(re_lft_mon.search(wp + "\n" + dosage))
        has_ild_fatal = bool(re_ild_fatal.search(boxed + "\n" + wp))
        has_cbc_mon = bool(re_cbc_mon.search(wp + "\n" + dosage))
        has_antidiarrheal = bool(re_antidiarrheal.search(wp + "\n" + dosage))
        has_mate_note = bool(re_mate_transporter.search(full_txt))
        has_oct2_mate_cp = bool(re_oct2_mate_inhibit.search(cp))
        has_cyp_dose_red = bool(re_cyp3a4_dose_red.search(ddi + "\n" + dosage + "\n" + wp))
        has_ebc_ind = bool(re_ebc_adjuvant.search(ind))

        # Product-scoped dosage sentence extractor: requires product's own generic or brand name
        # and rejects combination-partner clauses ("recommended dose of <partner>").
        own_tokens = [t.strip() for t in re.split(r"[/,]", pq["generic"]) if t.strip()]
        own_tokens.append(pq["brand_query"].split()[0])
        own_name_re = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in own_tokens) + r")\b", re.I)
        dose_matches: list[str] = []
        for sent in re.split(r"(?<!\d)\.(?!\d)\s+|\n+", dosage):
            s_clean = re.sub(r"\s+", " ", sent).strip()
            if not re_dose_mg.search(s_clean) or not own_name_re.search(s_clean):
                continue
            pm = re_dose_of_drug.search(s_clean)
            if pm and not own_name_re.search(pm.group(1)):
                continue
            dose_matches.append(s_clean)
            if len(dose_matches) >= 2:
                break
        dose_summary = " | ".join(dose_matches)[:240]

        rows.append(
            {
                "product_id": pq["product_id"],
                "display_name": pq["display_name"],
                "generic": pq["generic"],
                "role": pq["role"],
                "query_mode": query_mode,
                "openfda_last_updated": last_upd,
                "spl_set_id": str(rec.get("set_id", "")),
                "spl_version": str(rec.get("version", "")),
                "effective_time": eff_iso,
                "application_number": apps,
                "manufacturer_name": mfrs,
                "has_boxed_warning": bool(boxed.strip()),
                "ebc_adjuvant_approved": has_ebc_ind,
                "qtc_tier": qtc_tier,
                "qtc_score": qtc_score,
                "ecg_monitoring_specified": has_ecg_mon,
                "tamoxifen_avoidance_tier": tamox_tier,
                "tamoxifen_avoidance_score": tamox_score,
                "hepatobiliary_tier": hep_tier,
                "hepatobiliary_score": hep_score,
                "lft_monitoring_specified": has_lft_mon,
                "ild_pneumonitis_tier": ild_tier,
                "ild_pneumonitis_score": ild_score,
                "ild_fatal_cases_disclosed_wp": has_ild_fatal,
                "vte_tier": vte_tier,
                "vte_score": vte_score,
                "scar_tier": scar_tier,
                "scar_score": scar_score,
                "neutropenia_tier": neutro_tier,
                "neutropenia_score": neutro_score,
                "cbc_monitoring_specified": has_cbc_mon,
                "diarrhea_tier": diarr_tier,
                "diarrhea_score": diarr_score,
                "antidiarrheal_guidance_wp": has_antidiarrheal,
                "creatinine_aki_tier": aki_tier,
                "creatinine_aki_score": aki_score,
                "true_aki_tier": true_aki_tier,
                "true_aki_score": true_aki_score,
                "mate_transporter_creatinine_note": has_mate_note,
                "oct2_mate_transporter_cp_mention": has_oct2_mate_cp,
                "strong_cyp3a4_tier": cyp_tier,
                "strong_cyp3a4_score": cyp_score,
                "cyp3a4_dose_reduction_specified": has_cyp_dose_red,
                "dosage_excerpt": dose_summary,
                "qtc_excerpt": extract_snippet(wp + "\n" + ddi, re_qtc),
                "tamoxifen_excerpt": extract_snippet(wp + "\n" + ddi, re_tamox_qt),
                "mate_excerpt": extract_snippet(full_txt, re_mate_transporter),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "fda_label_audit_cdk46.csv", index=False)

    print(f"[Pillar 4] Audited {len(df)} live FDA USPI labels -> fda_label_audit_cdk46.csv")
    for r in df.itertuples():
        print(
            f"  {r.display_name:44s} | eff={r.effective_time} | EBC={str(r.ebc_adjuvant_approved):5s} | "
            f"QTc={r.qtc_score}(ECG={int(r.ecg_monitoring_specified)},Tam={r.tamoxifen_avoidance_score}) | "
            f"Hep={r.hepatobiliary_score}(LFT={int(r.lft_monitoring_specified)}) | "
            f"ILD={r.ild_pneumonitis_score}(Fat={int(r.ild_fatal_cases_disclosed_wp)}) | "
            f"VTE={r.vte_score} | SCAR={r.scar_score} | Neu={r.neutropenia_score} | "
            f"Dia={r.diarrhea_score}(Antid={int(r.antidiarrheal_guidance_wp)}) | "
            f"Cr/AKI={r.creatinine_aki_score}(TrueAKI={r.true_aki_score},MATE={int(r.mate_transporter_creatinine_note)},OCT2_CP={int(r.oct2_mate_transporter_cp_mention)}) | "
            f"CYP3A={r.strong_cyp3a4_score}(Red={int(r.cyp3a4_dose_reduction_specified)})"
        )


if __name__ == "__main__":
    main()
