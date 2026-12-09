# Comparative Pharmacovigilance and FDA Label Alignment of CDK4/6 Inhibitors in Early and Metastatic Breast Cancer

Not yet passed internal AI review.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24931604.svg)](https://doi.org/10.5281/zenodo.24931604)

**Author:** Jacob M. Bailey (Independent Researcher, ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**Contact:** `jacob.michael.bailey@gmail.com`  
**Zenodo DOI:** [10.5281/zenodo.24931604](https://doi.org/10.5281/zenodo.24931604)  
**Preprint:** [`CDK4_6_Inhibitors_Breast_Cancer_Pharmacovigilance_Preprint.pdf`](CDK4_6_Inhibitors_Breast_Cancer_Pharmacovigilance_Preprint.pdf) | [`CDK4_6_Inhibitors_Breast_Cancer_Pharmacovigilance_Preprint.md`](CDK4_6_Inhibitors_Breast_Cancer_Pharmacovigilance_Preprint.md)

## Overview

This repository contains the complete, reproducible Python scripts, eight tracked empirical CSV datasets, 300-DPI publication figures, and typeset preprint for a four-pillar comparative pharmacovigilance and regulatory alignment study of FDA-approved CDK4/6 inhibitors (ribociclib, palbociclib, abemaciclib) across early and metastatic HR+/HER2− breast cancer, contextualized alongside late-2026 studies including the **PALLAS** QoL-vs-CTCAE analysis (PMID:43126076), **PALLAS** neutropenia biomarker study (PMID:42986066), **NATALEE** overall survival commentary (PMID:43057383), **MegaMOST** ribociclib-plus-siremadlin platform trial (PMID:43135302), and global breast-cancer ocular pharmacovigilance surveillance (PMID:43052412):

1. **Pillar 1 — Pivotal ClinicalTrials.gov API v2 Safety Registry Synthesis (`ctgov_cdk46_safety_analysis.py`):** Within-molecule and setting-stratified synthesis of all 10 pivotal Phase 3 CDK4/6i RCTs with posted adverse event modules (*N* = 16,973 analyzed SAE safety participants across MONALEESA-2/3/7, PALOMA-2/3, PALLAS, PENELOPE-B, MONARCH-2/3, and monarchE; excluding post-treatment survival follow-up and crossover arms in MONALEESA-2/3/7, restricting PENELOPE-B strictly to its 17 itemized MedDRA Preferred Terms [`frequencyThreshold = 1`] rather than 18 SOC rollups, auditing unposted NATALEE and MegaMOST anchors, and computing both upper-bound [UB] and maximum-overlap lower-bound [LB] Yusuf–Peto, Mantel–Haenszel, and DerSimonian–Laird pooled ORs with Cochran *Q*<sub>between</sub> interaction tests and BH-FDR).
2. **Pillar 2 — Breast-Cancer-Stratified OpenFDA FAERS Surveillance (`faers_cdk46_analysis.py`):** Surveillance across 328,235 breast-cancer FAERS reports (255,569 `serious:1`, OpenFDA snapshot `2026-10-28`, max `receivedate` `2026-09-30`) evaluating all three CDK4/6i, five breast-cancer comparators (everolimus, alpelisib, fulvestrant, letrozole, tamoxifen), and a disjoint CDK4/6i-free endocrine-containing regimen comparator (*N* = 55,217; 45,235 `serious:1`, excluding CDK4/6i while retaining non-CDK4/6i targeted endocrine combinations) across 14 prespecified MedDRA endpoints, seven strictly disjoint head-to-head pairs, global-vs-breast-cancer sensitivity, union generic-plus-brand capture auditing, Consumer-vs-HCP reporter qualification mix, and 2018–2026 annual plus matched Jan–Sep reporting velocity under both `all_reports` and `serious:1`.
3. **Pillar 3 — Co-Medication & DDI Forensics (`faers_cdk46_ddi_forensics.py`):** Exact two-sided Fisher forensics across 78 strictly disjoint within-drug breast-cancer contrasts (`all_reports` and `serious:1`) spanning tamoxifen co-reporting, strong/moderate CYP3A4 inhibitors, and non-tamoxifen high-risk QT-prolonging co-medications.
4. **Pillar 4 — Live 2026 FDA USPI Regulatory Disclosure Audit (`fda_label_audit_cdk46.py`):** Dynamic section-scoped SPL parsing (`limit=100`, zero brand-specific conditional overrides, OpenFDA `drug/label.json` snapshot `2026-12-04`) across Kisqali, Kisqali Femara Co-Pack, Ibrance, Verzenio, Afinitor, Piqray, Faslodex, and Femara, distinguishing benign OCT2/MATE1/2-K creatinine wording from true clinical AKI warnings.

## Key Empirical Highlights

- **Molecule-Specific Organ-Risk Architecture & Regulatory Asymmetries:** Across 10 pivotal RCTs (*N* = 16,973) and 255,569 `serious:1` breast-cancer FAERS reports, ribociclib led in QTc prolongation (RCT UB QTc/arrhythmia/syncope SAE composite OR 2.75—comprising 7 Syncope, 4 ECG QT prolonged, and 5 other arrhythmia/cardiac-arrest/sudden-death PT events; LB OR 1.45, *p* = 0.546; *q*<sub>BH</sub> = 0.0436; FAERS single-PT ROR 26.37; 72.64 vs abemaciclib), hepatotoxicity (ROR 3.18; 4.67 vs palbociclib), neutropenia (ROR 2.61), and ocular/vision disorders (ROR 2.22; 2.05 vs abemaciclib, replicating and extending PMID:43052412 with `serious:1` restriction, 2025–2026 data, and disjoint head-to-head contrasts). Abemaciclib led in diarrhea/GI/AKI (RCT OR 4.15; FAERS diarrhea ROR 3.88), ILD/pneumonitis (RCT OR 6.05; FAERS ROR 2.48; 4.38 vs palbociclib), VTE/PE/DVT (RCT OR 3.63; FAERS ROR 2.45), and post-marketing SCAR (0/16,973 trial SAEs vs 49 serious FAERS cases; ROR 1.84 vs Rest-of-BC, *q*<sub>BH</sub> = 1.64 × 10⁻⁴; 4.41 vs palbociclib, *q*<sub>BH</sub> = 4.07 × 10⁻¹¹)—yet SCAR is omitted entirely from Verzenio's September 2026 FDA USPI while Kisqali carries a dedicated Warnings & Precautions SCAR section. None of the three CDK4/6i carries a Warnings & Precautions warning for true clinical AKI (Verzenio Section 5.7 addresses solely benign OCT2/MATE1/2-K creatinine elevation without affecting glomerular function; Kisqali lists 8%–65% creatinine increased in Section 6 and OCT2/MATE1 inhibition in Section 12.3).
- **Serious-Share Dilution & Non-Nested MATE1/2-K Renal Deconvolution:** Because abemaciclib reporting is consumer-dominated (57.87% consumer, 54.65% `serious:1`) relative to ribociclib (60.90% HCP, 90.87% `serious:1`), restricting to `serious:1` newly unmasked seven diluted signals without losing any (including abemaciclib SCAR 1.27 → 1.84 and palbociclib VTE 1.04 → 1.44). Comparing the creatinine-inclusive composite (*n* = 639, ROR 3.07) against the non-nested creatinine-excluded clinical AKI basket (*n* = 476, ROR 2.81, *q*<sub>BH</sub> = 1.14 × 10⁻⁷⁵; disjoint vs palbociclib ROR 2.38 vs 2.24) showed persistent clinical AKI disproportionality for abemaciclib and ribociclib (ROR 2.53 vs 2.11).
- **DDI Forensics & Post-2024 (Post-NATALEE Era) Velocity:** Non-tamoxifen QT-prolonging co-medications amplified ribociclib single-PT QTc reporting 3.50-fold (*q*<sub>BH</sub> = 2.19 × 10⁻¹³); CYP3A4 inhibitors co-occurred strongly with ILD/pneumonitis in abemaciclib (ROR 4.32, *q*<sub>BH</sub> = 6.73 × 10⁻⁵) and palbociclib (ROR 2.17, *q*<sub>BH</sub> = 0.0407)—reflecting both CYP3A4 exposure amplification and protopathic antimicrobial/amiodarone confounding—while tamoxifen co-reporting yielded null ribociclib QTc (ROR 0.99) and strong inverse fatal-outcome channeling (ribociclib ROR 0.19, palbociclib ROR 0.24). Following ribociclib's 2023→2024 dip (3,658 → 2,617 serious reports, 16.84% → 12.70% share, −28.5%), matched Jan–Sep 2024 → 2026 windows documented post-2024 breast-cancer reporting expansion across combined metastatic and adjuvant settings (+33.3% all / +34.7% serious, reaching 17.38% of serious BC FAERS reports) alongside abemaciclib growth (+36.2% all / +11.2% serious) and palbociclib contraction (−46.7% all / −32.4% serious).

## Repository Structure

| File | Description |
|---|---|
| `ctgov_cdk46_safety_analysis.py` | Pillar 1 ClinicalTrials.gov API v2 parser & within-molecule/setting meta-analysis |
| `ctgov_cdk46_trial_metadata.csv` | Trial provenance, group-selection audit, mortality scopes, and NATALEE/MegaMOST anchors |
| `ctgov_cdk46_sae_events.csv` | Per-trial exact unique-subject and `[LB–UB]` MedDRA PT-level SAE basket counts |
| `ctgov_cdk46_meta_summary.csv` | Pooled Peto (UB + LB), BH-FDR, Mantel–Haenszel, DerSimonian–Laird, and Cochran *Q*<sub>between</sub> tables |
| `openfda_client.py` | Portable OpenFDA client with strict integer validation and exact log-hypergeometric Fisher −log10(*p*) |
| `faers_cdk46_analysis.py` | Pillar 2 breast-cancer-stratified FAERS disproportionality, disjoint H2H, global sensitivity, and velocity pipeline |
| `faers_cdk46_cohort_counts.csv` | Union vs `generic_name` capture audit (incl. Tamoxifen +329.7%/+373.2%) and Consumer-vs-HCP reporter mix |
| `faers_cdk46_disproportionality_results.csv` | Complete 504-row disproportionality matrix (`all_reports` + `serious:1`, BC vs Rest, Global, Disjoint H2H) |
| `faers_cdk46_temporal_velocity.csv` | Annual (2018–partial Jan–Sep 2026) and matched 9-month (Jan–Sep 2024 vs 2025 vs 2026) reporting velocity |
| `faers_cdk46_ddi_forensics.py` | Pillar 3 exact two-sided Fisher co-medication DDI forensics |
| `faers_cdk46_ddi_results.csv` | Complete 78-row disjoint within-drug DDI matrix (`all_reports` + `serious:1`) |
| `fda_label_audit_cdk46.py` | Pillar 4 dynamic OpenFDA USPI SPL regulatory disclosure parser |
| `fda_label_audit_cdk46.csv` | Live 2026 FDA USPI safety matrix across 8 breast-cancer originator labels |
| `make_figures.py` | 100% CSV-driven 300-DPI figure builder (`figures/fig1`–`fig4`) |
| `build_pdf.py` & `preprint_pdf_css.py` | Academic preprint Markdown-to-PDF typesetter (headless Chrome) |
| `CDK4_6_Inhibitors_Breast_Cancer_Pharmacovigilance_Preprint.md/.pdf` | Complete manuscript and typeset preprint |

## Reproducibility

All scripts are self-contained and portable across macOS and Linux using Python 3.11+ (`uv` recommended):

```bash
uv run --with scipy --with pandas python ctgov_cdk46_safety_analysis.py
uv run --with scipy --with pandas python faers_cdk46_analysis.py
uv run --with scipy --with pandas python faers_cdk46_ddi_forensics.py
uv run --with scipy --with pandas python fda_label_audit_cdk46.py
uv run --with scipy --with pandas --with matplotlib python make_figures.py
uv run --with markdown --with pymupdf python build_pdf.py
```

## Study Scope & License

This repository provides retrospective computational epidemiological and regulatory analysis for a scientific audience and does not constitute medical advice or prescribing guidance. Released under the [MIT License](LICENSE).
