#!/usr/bin/env python3
"""Generate 4 300-DPI Publication Figures (100% CSV-Driven, Zero Hardcoded Data Arrays).

Reads ONLY tracked root CSV outputs from Pillars 1-4:
  - ctgov_cdk46_trial_metadata.csv
  - ctgov_cdk46_meta_summary.csv
  - faers_cdk46_cohort_counts.csv
  - faers_cdk46_disproportionality_results.csv
  - faers_cdk46_temporal_velocity.csv
  - faers_cdk46_ddi_results.csv
  - fda_label_audit_cdk46.csv

Outputs in figures/:
  - figures/fig1_ctgov_cdk46_safety_forest.png
  - figures/fig2_faers_cdk46_disproportionality_heatmap.png
  - figures/fig3_h2h_ddi_and_aki_forensics.png
  - figures/fig4_fda_uspi_and_capture_audit.png
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.ticker import NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.9,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 8.9,
        "legend.fontsize": 8.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    }
)

UNICODE_MINUS = "\u2212"
EN_DASH = "\u2013"

DRUG_COLORS = {
    "Ribociclib": "#b91c1c",   # deep crimson
    "Palbociclib": "#1d4ed8",  # royal blue
    "Abemaciclib": "#0f766e",  # deep teal
    "Everolimus": "#7c3aed",   # violet
    "Alpelisib": "#c2410c",    # burnt orange
    "Fulvestrant": "#475569",  # slate
    "Letrozole": "#64748b",
    "Tamoxifen": "#9333ea",
}


def fmt_p(p_val: float, p_disp: str = "") -> str:
    if p_disp and ("<" in str(p_disp)):
        return str(p_disp).replace("-", UNICODE_MINUS)
    if pd.isna(p_val):
        return "N/A"
    if p_val == 0.0:
        return f"<1e{UNICODE_MINUS}308"
    if p_val < 0.001:
        s = f"{p_val:.1e}".replace("e-0", "e-").replace("-", UNICODE_MINUS)
        return s
    if p_val < 0.06:
        return f"{p_val:.3f}"
    return f"{p_val:.2f}"


def fmt_pct1(val: float) -> str:
    """Standard half-up 1-decimal percentage formatting (e.g., 54.65 -> 54.7%)."""
    return f"{math.floor(val * 10.0 + 0.5000001) / 10.0:.1f}%"


def fmt_q_from_row(row: pd.Series) -> str:
    qdisp = str(row.get("q_display", "") or "").strip()
    if qdisp.startswith("<"):
        return qdisp.replace("-", UNICODE_MINUS)
    qv = row.get("q_bh", np.nan)
    if pd.notna(qv):
        return fmt_p(float(qv))
    if qdisp:
        try:
            return fmt_p(float(qdisp))
        except ValueError:
            return qdisp
    return "N/A"


def fmt_or_ci(est: float, lo: float, hi: float) -> str:
    if any(pd.isna(x) for x in (est, lo, hi)):
        return "Not est."
    if est >= 100 or hi >= 1000:
        return f"{est:.1f} ({lo:.1f}{EN_DASH}{hi:.0f})"
    if est >= 10 or hi >= 100:
        return f"{est:.2f} ({lo:.2f}{EN_DASH}{hi:.1f})"
    return f"{est:.2f} ({lo:.2f}{EN_DASH}{hi:.2f})"


def style_log_xaxis(ax: plt.Axes, xmin: float, xmax: float, xticks: list[float]) -> None:
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{x:g}" for x in xticks])


def plot_clipped_ci_point(
    ax: plt.Axes,
    y: float,
    est: float,
    lo: float,
    hi: float,
    xmin: float,
    xmax: float,
    color: str,
    marker: str = "D",
    markersize: float = 5.6,
    mfc: str | None = None,
    lw: float = 1.5,
    zorder: int = 4,
) -> None:
    """Plot point + 95% CI on log-x axis with inward-trimmed clipped stems and crisp outward arrowheads."""
    if any(pd.isna(v) or v <= 0 for v in (est, lo, hi)):
        return
    lo_clipped = lo < xmin
    hi_clipped = hi > xmax
    lo_c = xmin * 1.04 if lo_clipped else lo
    hi_c = xmax * 0.96 if hi_clipped else hi
    if lo_c < hi_c:
        ax.plot([lo_c, hi_c], [y, y], color=color, lw=lw, zorder=zorder - 1, solid_capstyle="butt", clip_on=True)

    if lo_clipped:
        ax.annotate(
            "",
            xy=(xmin * 1.005, y),
            xytext=(xmin * 1.24, y),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=10.5, shrinkA=0, shrinkB=0),
            zorder=zorder,
            annotation_clip=True,
        )
    if hi_clipped:
        ax.annotate(
            "",
            xy=(xmax * 0.995, y),
            xytext=(xmax / 1.24, y),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=10.5, shrinkA=0, shrinkB=0),
            zorder=zorder,
            annotation_clip=True,
        )

    if xmin <= est <= xmax:
        ax.plot(
            est,
            y,
            marker=marker,
            color=color,
            markerfacecolor=color if mfc is None else mfc,
            markeredgewidth=1.2,
            markersize=markersize,
            zorder=zorder + 1,
            clip_on=True,
        )
    elif est > xmax:
        ax.plot(xmax * 0.93, y, marker=">", color=color, markersize=markersize, zorder=zorder + 1, clip_on=True)
    elif est < xmin:
        ax.plot(xmin * 1.07, y, marker="<", color=color, markersize=markersize, zorder=zorder + 1, clip_on=True)


# ==============================================================================
# FIGURE 1: Pillar 1 Pivotal Phase 3 CT.gov Safety Forest & Setting Heterogeneity
# Portrait-friendly vertical stack (Panel A over Panel B) -> crisp 6-7 pt print!
# ==============================================================================
def make_fig1() -> None:
    df = pd.read_csv(ROOT / "ctgov_cdk46_meta_summary.csv")
    df_meta = pd.read_csv(ROOT / "ctgov_cdk46_trial_metadata.csv")
    rcts = df_meta[df_meta["design_role"] == "pivotal_rct"]
    n_rcts = len(rcts)
    n_total = int(rcts["total_n_sae"].sum())
    n_met = int(rcts[rcts["setting"] == "metastatic"]["total_n_sae"].sum())
    n_adj = int(rcts[rcts["setting"] == "adjuvant_ebc"]["total_n_sae"].sum())

    pooled = df[df["analysis_type"] == "pooled_meta"].set_index(["stratum_id", "endpoint"])
    inter = df[df["analysis_type"] == "subgroup_interaction"].set_index(["stratum_id", "endpoint"])

    baskets_a = [
        ("febrile_neutropenia_neutropenia_sae", "Febrile Neutropenia / Neutropenia"),
        ("qtc_arrhythmia_cardiac_sae", "QTc / Arrhythmia / Syncope Composite"),
        ("hepatobiliary_dili_sae", "Hepatobiliary / DILI"),
        ("ild_pneumonitis_sae", "ILD / Pneumonitis"),
        ("vte_pe_dvt_sae", "VTE / PE / DVT"),
        ("diarrhea_gi_dehydration_aki_sae", "Diarrhea / GI / Dehydration / AKI"),
    ]
    mol_strata = [
        ("ribociclib_metastatic", "Ribociclib (Met., k=3)", DRUG_COLORS["Ribociclib"]),
        ("palbociclib_all", "Palbociclib (All, k=4)", DRUG_COLORS["Palbociclib"]),
        ("abemaciclib_all", "Abemaciclib (All, k=3)", DRUG_COLORS["Abemaciclib"]),
    ]

    endpoints_b = [
        ("any_sae", "Any SAE (Unique Subjects)"),
        ("febrile_neutropenia_neutropenia_sae", "Febrile Neutropenia / Neutr."),
        ("qtc_arrhythmia_cardiac_sae", "QTc / Arrhythmia / Syncope"),
        ("hepatobiliary_dili_sae", "Hepatobiliary / DILI"),
        ("ild_pneumonitis_sae", "ILD / Pneumonitis"),
        ("vte_pe_dvt_sae", "VTE / PE / DVT"),
        ("diarrhea_gi_dehydration_aki_sae", "Diarrhea / GI / AKI"),
        ("serious_infection_pneumonia_sepsis_sae", "Serious Infections / Sepsis"),
        ("all_cause_mortality", "All-Cause Mortality†"),
    ]
    setting_strata = [
        ("metastatic_all_cdk46", "Metastatic (k=7)", "#1e3a8a"),
        ("adjuvant_ebc_all_cdk46", "Adjuvant EBC (k=3)", "#d97706"),
    ]

    fig = plt.figure(figsize=(10.6, 12.6))
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[0.95, 1.08], hspace=0.22,
        left=0.195, right=0.982, top=0.878, bottom=0.045,
    )

    # ---- Panel A: Within-Molecule Forest ----
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.94, 1.38], wspace=0.028)
    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_at = fig.add_subplot(gs_a[0, 1])

    xmin_a, xmax_a = 0.22, 45.0
    xticks_a = [0.25, 0.5, 1, 2, 5, 15, 40]
    style_log_xaxis(ax_a, xmin_a, xmax_a, xticks_a)
    ax_a.axvline(1.0, color="#6b7280", ls="--", lw=1.0, zorder=1)
    ax_a.grid(axis="x", color="#e5e7eb", lw=0.65, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    rows_a: list[tuple[str, str, str, str, float]] = []
    group_headers_a: list[tuple[float, str]] = []
    y_cur = 0.0
    for b_idx, (ep, ep_lbl) in enumerate(baskets_a):
        group_headers_a.append((y_cur, ep_lbl))
        y_cur -= 1.02
        for sid, mlbl, col in mol_strata:
            rows_a.append((ep, sid, mlbl, col, y_cur))
            y_cur -= 0.96
        if b_idx < len(baskets_a) - 1:
            y_cur -= 0.36

    y_min_a = y_cur - 0.15
    y_max_a = 1.45
    ax_a.set_ylim(y_min_a, y_max_a)
    ax_at.set_ylim(y_min_a, y_max_a)
    ax_at.set_xlim(0, 1)
    ax_at.axis("off")

    ax_at.text(0.005, y_max_a - 0.12, "Exp [LB–UB] vs Ctrl", fontsize=9.0, fontweight="bold", color="#1f2937", va="top")
    ax_at.text(0.455, y_max_a - 0.12, "UB Peto OR (95% CI)", fontsize=9.0, fontweight="bold", color="#1f2937", va="top")
    ax_at.text(0.790, y_max_a - 0.12, r"LB OR | $q_{\mathrm{BH}}$", fontsize=9.0, fontweight="bold", color="#1f2937", va="top")

    for gy, glbl in group_headers_a:
        ax_a.axhspan(gy - 0.43, gy + 0.45, color="#f1f5f9", zorder=0)
        ax_at.axhspan(gy - 0.43, gy + 0.45, color="#f1f5f9", zorder=0)
        ax_a.text(xmin_a * 1.06, gy, glbl, fontsize=9.2, fontweight="bold", color="#0f172a", va="center", ha="left", zorder=5, clip_on=False)

    yticks_a, yticklabels_a = [], []
    for ep, sid, mlbl, col, y in rows_a:
        r = pooled.loc[(sid, ep)]
        yticks_a.append(y)
        yticklabels_a.append(mlbl)
        or_ub, lo_ub, hi_ub = float(r["peto_or_ub"]), float(r["peto_ci_lo_ub"]), float(r["peto_ci_hi_ub"])
        or_lb = float(r["peto_or_lb"])
        q_ub = float(r["peto_q_bh_ub"])
        sig = pd.notna(q_ub) and q_ub < 0.05

        plot_clipped_ci_point(
            ax_a, y, or_ub, lo_ub, hi_ub, xmin_a, xmax_a,
            color=col, marker="D", markersize=5.6, mfc=col if sig else "white", lw=1.5, zorder=4
        )
        if pd.notna(or_lb) and xmin_a <= or_lb <= xmax_a:
            ax_a.plot(or_lb, y, marker="|", markersize=8.0, color="#0f172a", markeredgewidth=1.7, zorder=6)

        e_lb, e_ub, c_lb, c_ub = int(r["exp_events_lb"]), int(r["exp_events_ub"]), int(r["ctrl_events_lb"]), int(r["ctrl_events_ub"])
        exp_str = f"{e_lb}{EN_DASH}{e_ub}" if e_lb != e_ub else f"{e_ub}"
        ctrl_str = f"{c_lb}{EN_DASH}{c_ub}" if c_lb != c_ub else f"{c_ub}"
        cnt_txt = f"{exp_str}/{int(r['exp_n']):,} vs {ctrl_str}/{int(r['ctrl_n']):,}"
        or_txt = fmt_or_ci(or_ub, lo_ub, hi_ub)
        lb_q_txt = f"{or_lb:.2f} | {fmt_p(q_ub)}" if pd.notna(or_lb) else f"N/A | {fmt_p(q_ub)}"
        fw = "bold" if sig else "normal"
        tc = "#0f172a" if sig else "#4b5563"
        ax_at.text(0.005, y, cnt_txt, fontsize=8.5, color=tc, va="center", fontweight=fw)
        ax_at.text(0.455, y, or_txt, fontsize=8.6, color=tc, va="center", fontweight=fw)
        ax_at.text(0.790, y, lb_q_txt, fontsize=8.4, color=col if sig else "#6b7280", va="center", fontweight=fw)

    ax_a.set_yticks(yticks_a)
    ax_a.set_yticklabels(yticklabels_a, fontsize=8.9)
    ax_a.tick_params(axis="x", labelsize=8.9)
    ax_a.set_xlabel("Pooled Yusuf–Peto Odds Ratio (log scale; >1 favors CDK4/6i excess)", fontsize=9.3)
    ax_a.set_title("A. Within-Molecule Pooled Phase 3 SAE Risk (UB ◆ & LB |)", loc="left", pad=8, fontsize=11.0, color="#1e3a8a")

    # ---- Panel B: Metastatic vs Adjuvant EBC Setting Heterogeneity ----
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.94, 1.38], wspace=0.028)
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_bt = fig.add_subplot(gs_b[0, 1])

    xmin_b, xmax_b = 0.40, 28.0
    xticks_b = [0.5, 1, 2, 4, 8, 20]
    style_log_xaxis(ax_b, xmin_b, xmax_b, xticks_b)
    ax_b.axvline(1.0, color="#6b7280", ls="--", lw=1.0, zorder=1)
    ax_b.grid(axis="x", color="#e5e7eb", lw=0.65, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    y_cur = 0.0
    rows_b: list[tuple[str, str, str, str, float]] = []
    headers_b: list[tuple[float, str, str]] = []
    for e_idx, (ep, ep_lbl) in enumerate(endpoints_b):
        headers_b.append((y_cur, ep, ep_lbl))
        y_cur -= 1.00
        for sid, slbl, col in setting_strata:
            rows_b.append((ep, sid, slbl, col, y_cur))
            y_cur -= 0.94
        if e_idx < len(endpoints_b) - 1:
            y_cur -= 0.34

    y_min_b = y_cur - 0.15
    y_max_b = 1.55
    ax_b.set_ylim(y_min_b, y_max_b)
    ax_bt.set_ylim(y_min_b, y_max_b)
    ax_bt.set_xlim(0, 1)
    ax_bt.axis("off")

    ax_bt.text(0.005, y_max_b - 0.12, "Exp vs Ctrl (UB)", fontsize=9.0, fontweight="bold", color="#1f2937", va="top")
    ax_bt.text(0.375, y_max_b - 0.12, "UB Peto OR (95% CI)", fontsize=9.0, fontweight="bold", color="#1f2937", va="top")
    ax_bt.text(0.730, y_max_b - 0.12, r"LB OR / $q_{\mathrm{BH}}$ | $Q_{\mathrm{bet}}$ ($p$)", fontsize=8.8, fontweight="bold", color="#1f2937", va="top")

    for gy, ep, ep_lbl in headers_b:
        ir = inter.loc[("q_between_metastatic_vs_adjuvant_all", ep)]
        qp = float(ir["q_between_peto"])
        pp = float(ir["q_between_p_peto"])
        is_het = pd.notna(pp) and pp < 0.05
        bg_c = "#fef3c7" if is_het else "#f1f5f9"
        ax_b.axhspan(gy - 0.42, gy + 0.44, color=bg_c, zorder=0)
        ax_bt.axhspan(gy - 0.42, gy + 0.44, color=bg_c, zorder=0)
        ax_b.text(xmin_b * 1.05, gy, ep_lbl, fontsize=9.1, fontweight="bold", color="#92400e" if is_het else "#0f172a", va="center", ha="left", zorder=5, clip_on=False)
        q_str = f"Q={qp:.2f}, p={fmt_p(pp)}" if pd.notna(qp) else "N/A"
        ax_bt.text(0.730, gy, q_str + (" *" if is_het else ""), fontsize=8.6, fontweight="bold" if is_het else "normal", color="#b45309" if is_het else "#475569", va="center")

    yticks_b, yticklabels_b = [], []
    for ep, sid, slbl, col, y in rows_b:
        r = pooled.loc[(sid, ep)]
        yticks_b.append(y)
        yticklabels_b.append(slbl)
        or_ub, lo_ub, hi_ub = float(r["peto_or_ub"]), float(r["peto_ci_lo_ub"]), float(r["peto_ci_hi_ub"])
        or_lb = float(r["peto_or_lb"])
        q_ub = float(r["peto_q_bh_ub"])
        sig = pd.notna(q_ub) and q_ub < 0.05

        plot_clipped_ci_point(
            ax_b, y, or_ub, lo_ub, hi_ub, xmin_b, xmax_b,
            color=col, marker="s" if "adjuvant" in sid else "D", markersize=5.4, mfc=col if sig else "white", lw=1.5, zorder=4
        )
        if pd.notna(or_lb) and ep not in ("any_sae", "all_cause_mortality") and xmin_b <= or_lb <= xmax_b:
            ax_b.plot(or_lb, y, marker="|", markersize=7.8, color="#0f172a", markeredgewidth=1.6, zorder=6)

        cnt_txt = f"{int(r['exp_events_ub'])}/{int(r['exp_n']):,} vs {int(r['ctrl_events_ub'])}/{int(r['ctrl_n']):,}"
        or_txt = fmt_or_ci(or_ub, lo_ub, hi_ub)
        lb_txt = f"LB {or_lb:.2f}" if ep not in ("any_sae", "all_cause_mortality") else f"q={fmt_p(q_ub)}"
        fw = "bold" if sig else "normal"
        tc = "#0f172a" if sig else "#4b5563"
        ax_bt.text(0.005, y, cnt_txt, fontsize=8.6, color=tc, va="center", fontweight=fw)
        ax_bt.text(0.375, y, or_txt, fontsize=8.7, color=tc, va="center", fontweight=fw)
        ax_bt.text(0.730, y, lb_txt, fontsize=8.5, color=col if sig else "#6b7280", va="center", fontweight=fw)

    ax_b.set_yticks(yticks_b)
    ax_b.set_yticklabels(yticklabels_b, fontsize=8.9)
    ax_b.tick_params(axis="x", labelsize=8.9)
    ax_b.set_xlabel("Pooled Yusuf–Peto Odds Ratio (log scale)", fontsize=9.3)
    ax_b.set_title(f"B. Metastatic (N={n_met:,}) vs Adjuvant EBC (N={n_adj:,}) Setting Heterogeneity", loc="left", pad=8, fontsize=11.0, color="#1e3a8a")

    handles = [
        plt.Line2D([0], [0], marker="D", color=DRUG_COLORS["Ribociclib"], lw=1.5, markersize=5.8, label="Ribociclib (Met., k=3)"),
        plt.Line2D([0], [0], marker="D", color=DRUG_COLORS["Palbociclib"], lw=1.5, markersize=5.8, label="Palbociclib (All, k=4)"),
        plt.Line2D([0], [0], marker="D", color=DRUG_COLORS["Abemaciclib"], lw=1.5, markersize=5.8, label="Abemaciclib (All, k=3)"),
        plt.Line2D([0], [0], marker="D", color="#1e3a8a", lw=1.5, markersize=5.8, label="Metastatic All CDK4/6i (k=7)"),
        plt.Line2D([0], [0], marker="s", color="#d97706", lw=1.5, markersize=5.8, label="Adjuvant EBC (k=3)"),
        plt.Line2D([0], [0], marker="D", color="#374151", mfc="white", lw=0, markersize=5.6, label=r"Open symbol: $q_{\mathrm{BH}} \geq 0.05$"),
        plt.Line2D([0], [0], marker="|", color="#0f172a", lw=0, markersize=8.2, markeredgewidth=1.8, label="Tick (|): Lower-Bound (LB) OR"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.948), ncol=4,
        frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.4, columnspacing=1.1, handletextpad=0.5,
    )

    fig.suptitle(
        f"Pillar 1: Pivotal Phase 3 ClinicalTrials.gov Safety Synthesis ({n_rcts} RCTs, N = {n_total:,})",
        fontsize=13.0, fontweight="bold", color="#0f172a", y=0.978,
    )

    out = FIG_DIR / "fig1_ctgov_cdk46_safety_forest.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[make_figures] Saved {out.name}")


# ==============================================================================
# FIGURE 2: Pillar 2 BC serious:1 Heatmap, Dilution Shift & Temporal Velocity
# Compact 12.6 x 9.6 canvas with crisp 8.6-9.8 pt fonts & WCAG luminance contrast
# ==============================================================================
def make_fig2() -> None:
    df_res = pd.read_csv(ROOT / "faers_cdk46_disproportionality_results.csv")
    df_coh = pd.read_csv(ROOT / "faers_cdk46_cohort_counts.csv").set_index("drug")
    df_tmp = pd.read_csv(ROOT / "faers_cdk46_temporal_velocity.csv")

    bc_all_n = int(df_coh.loc["Breast_Cancer_All_FAERS", "bc_union_n"])
    bc_ser_n = int(df_coh.loc["Breast_Cancer_All_FAERS", "bc_union_serious_n"])
    snap_date = str(df_coh.loc["Breast_Cancer_All_FAERS", "openfda_last_updated"])
    ri_ser_pct = float(df_coh.loc["Ribociclib", "bc_serious_share_pct"])

    drugs_order = ["Ribociclib", "Palbociclib", "Abemaciclib", "Everolimus", "Alpelisib", "Fulvestrant", "Letrozole", "Tamoxifen"]
    ep_order = [
        ("qtc_specific_pt", "QTc Single-PT"),
        ("qtc_prolongation_tdp", "QTc / TdP Composite"),
        ("hepatotoxicity_dili", "Hepatotoxicity / DILI"),
        ("ild_pneumonitis", "ILD / Pneumonitis"),
        ("vte_pe_dvt", "VTE / PE / DVT"),
        ("neutropenia_febrile", "Neutropenia / FN"),
        ("diarrhea_gi_toxicity", "Diarrhea / GI Toxicity"),
        ("acute_kidney_injury", "AKI (incl. Creatinine)"),
        ("aki_true_excl_creatinine", "True AKI (excl. Cr)"),
        ("scar_sjs_ten_dress", "SCAR (SJS/TEN/DRESS)"),
        ("pneumonia_sepsis", "Pneumonia / Sepsis"),
        ("thrombocytopenia_anemia", "Thrombocytopenia / An."),
        ("ocular_vision_disorders", "Ocular / Vision"),
        ("fatal_outcome", "Fatal Outcome"),
    ]

    ser_bc = df_res[(df_res["analysis_family"] == "bc_vs_rest_of_bc") & (df_res["seriousness_stratum"] == "serious_only")].set_index(["drug", "endpoint"])
    all_bc = df_res[(df_res["analysis_family"] == "bc_vs_rest_of_bc") & (df_res["seriousness_stratum"] == "all_reports")].set_index(["drug", "endpoint"])

    fig = plt.figure(figsize=(11.4, 8.9))
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.34, 0.92], hspace=0.33,
        left=0.145, right=0.980, top=0.915, bottom=0.062,
    )

    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.38, 0.06, 0.90], wspace=0.44)
    ax_hm = fig.add_subplot(top_gs[0, 0])
    ax_cb_holder = fig.add_subplot(top_gs[0, 1])
    ax_cb_holder.axis("off")
    ax_dil = fig.add_subplot(top_gs[0, 2])

    # ---- Panel A: Heatmap with WCAG Relative Luminance Contrast ----
    mat = np.zeros((len(ep_order), len(drugs_order)))
    sig_mat = np.zeros((len(ep_order), len(drugs_order)), dtype=bool)
    ror_mat = np.zeros((len(ep_order), len(drugs_order)))
    for i, (ep, _) in enumerate(ep_order):
        for j, d in enumerate(drugs_order):
            r = ser_bc.loc[(d, ep)]
            ror_v = float(r["ror"])
            ror_mat[i, j] = ror_v
            mat[i, j] = math.log2(max(ror_v, 1e-4))
            sig_mat[i, j] = bool(r["is_signal"])

    norm = TwoSlopeNorm(vmin=-2.2, vcenter=0.0, vmax=2.6)
    cmap_hm = plt.get_cmap("RdBu_r")
    im = ax_hm.imshow(mat, cmap=cmap_hm, norm=norm, aspect="auto")

    for i in range(len(ep_order)):
        for j in range(len(drugs_order)):
            rv = ror_mat[i, j]
            lv = mat[i, j]
            is_s = sig_mat[i, j]
            txt = f"{rv:.1f}" if rv >= 10.0 else f"{rv:.2f}"
            if is_s:
                txt += "*"
            r_c, g_c, b_c, _ = cmap_hm(norm(lv))
            lum = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c
            text_col = "white" if lum < 0.42 else "#111827"
            ax_hm.text(
                j, i, txt, ha="center", va="center", fontsize=8.3,
                fontweight="bold" if is_s else "normal", color=text_col,
            )

    ax_hm.axvline(2.5, color="#0f172a", lw=2.0)
    ax_hm.set_xticks(range(len(drugs_order)))
    short_map = {
        "Ribociclib": "Ribo", "Palbociclib": "Palbo", "Abemaciclib": "Abema",
        "Everolimus": "Everol", "Alpelisib": "Alpel", "Fulvestrant": "Fulv",
        "Letrozole": "Letroz", "Tamoxifen": "Tamox",
    }
    x_lbls = [f"{short_map[d]}\n({int(df_coh.loc[d, 'bc_union_serious_n']):,})" for d in drugs_order]
    ax_hm.set_xticklabels(x_lbls, fontsize=8.3, rotation=0)
    ax_hm.set_yticks(range(len(ep_order)))
    ax_hm.set_yticklabels([lbl for _, lbl in ep_order], fontsize=8.6)
    ax_hm.set_title("A. BC serious:1 Disproportionality (ROR vs Rest-of-BC; * = Signal)", loc="left", pad=8, fontsize=10.4, color="#1e3a8a")

    pos_hm = ax_hm.get_position()
    cax = fig.add_axes([pos_hm.x1 + 0.008, pos_hm.y0 + 0.015, 0.012, pos_hm.height - 0.03])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("log₂(ROR)", fontsize=8.5, labelpad=3)
    cbar.set_ticks([-2, -1, 0, 1, 2])
    cbar.set_ticklabels([f"{UNICODE_MINUS}2", f"{UNICODE_MINUS}1", "0", "+1", "+2"])
    cbar.ax.tick_params(labelsize=8.0)

    # ---- Panel B: Serious-Share Dilution Shift (all_reports -> serious:1; 100% CSV-driven) ----
    ri_tag = f"{ri_ser_pct:.1f}% Ser."
    shift_items = [
        ("Abemaciclib", "scar_sjs_ten_dress", "Abema: SCAR (Unmasked)"),
        ("Abemaciclib", "ild_pneumonitis", "Abema: ILD / Pneumonitis"),
        ("Abemaciclib", "vte_pe_dvt", "Abema: VTE / PE / DVT"),
        ("Abemaciclib", "hepatotoxicity_dili", "Abema: Hepatotox. / DILI"),
        ("Abemaciclib", "aki_true_excl_creatinine", "Abema: True AKI (excl. Cr)"),
        ("Abemaciclib", "pneumonia_sepsis", "Abema: Pneumonia (Unm.)"),
        ("Palbociclib", "vte_pe_dvt", "Palbo: VTE / PE (Unmasked)"),
        ("Palbociclib", "acute_kidney_injury", "Palbo: AKI (Unmasked)"),
        ("Palbociclib", "pneumonia_sepsis", "Palbo: Pneumonia (Unm.)"),
        ("Palbociclib", "neutropenia_febrile", "Palbo: Neutropenia / FN"),
        ("Ribociclib", "qtc_prolongation_tdp", f"Ribo: QTc / TdP ({ri_tag})"),
        ("Ribociclib", "hepatotoxicity_dili", f"Ribo: DILI ({ri_tag})"),
        ("Ribociclib", "vte_pe_dvt", f"Ribo: VTE / PE ({ri_tag})"),
        ("Ribociclib", "fatal_outcome", f"Ribo: Fatal Outc. ({ri_tag})"),
    ]
    y_pos = np.arange(len(shift_items))[::-1]
    style_log_xaxis(ax_dil, 0.72, 16.5, [0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0])
    ax_dil.axvline(1.0, color="#6b7280", ls="--", lw=1.0, zorder=1)
    ax_dil.grid(axis="x", color="#e5e7eb", lw=0.65, zorder=0)
    ax_dil.spines["top"].set_visible(False)
    ax_dil.spines["right"].set_visible(False)
    ax_dil.set_ylim(-0.7, len(shift_items) - 0.25)

    for idx, (drug, ep, lbl) in enumerate(shift_items):
        y = y_pos[idx]
        r_all = all_bc.loc[(drug, ep)]
        r_ser = ser_bc.loc[(drug, ep)]
        v_all, v_ser = float(r_all["ror"]), float(r_ser["ror"])
        s_all, s_ser = bool(r_all["is_signal"]), bool(r_ser["is_signal"])
        col = DRUG_COLORS[drug]
        if (not s_all) and s_ser:
            ax_dil.axhspan(y - 0.42, y + 0.42, color="#fef9c3", zorder=0)

        ax_dil.annotate(
            "", xy=(v_ser, y), xytext=(v_all, y),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.7, mutation_scale=10.5, shrinkA=3, shrinkB=3),
            zorder=3,
        )
        ax_dil.plot(v_all, y, "o", color=col, markerfacecolor="white", markeredgewidth=1.3, markersize=5.2, zorder=4)
        ax_dil.plot(v_ser, y, "D", color=col, markerfacecolor=col if s_ser else "white", markeredgewidth=1.3, markersize=5.2, zorder=5)

        right_x = max(v_all, v_ser) * 1.09
        if right_x > 8.0:
            ax_dil.text(min(v_all, v_ser) * 0.92, y, f"{v_all:.2f}→{v_ser:.2f}", ha="right", va="center", fontsize=8.0, color="#1f2937", fontweight="bold" if (not s_all and s_ser) else "normal")
        else:
            ax_dil.text(right_x, y, f"{v_all:.2f}→{v_ser:.2f}", ha="left", va="center", fontsize=8.0, color="#1f2937", fontweight="bold" if (not s_all and s_ser) else "normal")

    ax_dil.set_yticks(y_pos)
    ax_dil.set_yticklabels([x[2] for x in shift_items], fontsize=8.2)
    ax_dil.tick_params(axis="x", labelsize=8.4)
    ax_dil.set_xlabel("ROR Shift: ○ all_reports → ◆ serious:1", fontsize=8.8)
    ax_dil.set_title("B. Dilution Shift (Yellow = Unmasked)", loc="left", pad=8, fontsize=10.2, color="#1e3a8a")

    # Bottom row: Panel C + Panel D
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.34, 0.92], wspace=0.22)
    ax_tr = fig.add_subplot(bot_gs[0, 0])
    ax_ms = fig.add_subplot(bot_gs[0, 1])

    # ---- Panel C: 2018-2026 Annual Trajectory ----
    ann = df_tmp[df_tmp["window_type"] == "annual"].copy()
    ann["year"] = ann["window_label"].astype(int)
    years = sorted(ann["year"].unique())

    ax_tr.axvspan(2025.55, 2026.45, color="#f1f5f9", zorder=0)
    ax_tr.text(2026.0, 28.0, "2026*\nJan–Sep", ha="center", va="top", fontsize=8.0, color="#475569", style="italic")

    ax_tr.axvline(2021.78, color="#0f766e", ls=":", lw=1.35, zorder=1)
    ax_tr.text(2021.86, 25.0, "monarchE EBC\nFDA (Oct 2021)", ha="left", va="top", fontsize=7.8, color="#0f766e", fontweight="bold")
    ax_tr.axvline(2024.71, color="#b91c1c", ls=":", lw=1.35, zorder=1)
    ax_tr.text(2024.62, 20.6, "NATALEE EBC\nFDA (Sep 2024)", ha="right", va="top", fontsize=7.8, color="#b91c1c", fontweight="bold")

    for drug, mk in [("Ribociclib", "D"), ("Palbociclib", "o"), ("Abemaciclib", "s")]:
        sub = ann[ann["cohort"] == drug].sort_values("year")
        col = DRUG_COLORS[drug]
        ax_tr.plot(sub["year"], sub["share_of_bc_serious_pct"], marker=mk, lw=2.3, markersize=5.6, color=col, label=f"{drug}", zorder=4)
        last_r = sub.iloc[-1]
        y_off = -1.6 if drug == "Palbociclib" else (1.5 if drug == "Abemaciclib" else 0.0)
        ax_tr.text(
            2026.15, float(last_r["share_of_bc_serious_pct"]) + y_off,
            f"{drug[:4]}: {float(last_r['share_of_bc_serious_pct']):.1f}%",
            fontsize=8.3, fontweight="bold", color=col, va="center",
        )

    ax_tr.set_xlim(2017.7, 2027.45)
    ax_tr.set_ylim(0, 29.5)
    ax_tr.set_xticks(years)
    ax_tr.set_xticklabels([str(y) + ("*" if y == 2026 else "") for y in years], fontsize=8.6)
    ax_tr.tick_params(axis="y", labelsize=8.6)
    ax_tr.set_ylabel("Serious BC FAERS Share (%)", fontsize=9.0)
    ax_tr.set_xlabel("FAERS Receipt Year (*2026 covers Jan 1 – Sep 30, 2026)", fontsize=8.9)
    ax_tr.grid(True, color="#e5e7eb", lw=0.65)
    ax_tr.spines["top"].set_visible(False)
    ax_tr.spines["right"].set_visible(False)
    ax_tr.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.3)
    ax_tr.set_title("C. Annual Serious BC Share (2018–2026): Dip & Rebound", loc="left", pad=8, fontsize=10.2, color="#1e3a8a")

    # ---- Panel D: Matched Jan-Sep 2024 vs 2025 vs 2026 ----
    m_df = df_tmp[df_tmp["window_type"] == "matched_jansep"].copy()
    cdks = ["Ribociclib", "Abemaciclib", "Palbociclib"]
    wins = ["2024_JanSep", "2025_JanSep", "2026_JanSep"]
    win_alphas = [0.42, 0.70, 1.0]

    x = np.arange(len(cdks))
    bw = 0.25
    for wi, (w, alp) in enumerate(zip(wins, win_alphas)):
        sub = m_df[m_df["window_label"] == w].set_index("cohort")
        vals_all = [int(sub.loc[d, "all_reports_n"]) for d in cdks]
        vals_ser = [int(sub.loc[d, "serious_only_n"]) for d in cdks]
        for di, d in enumerate(cdks):
            xpos = x[di] + (wi - 1) * bw
            col = DRUG_COLORS[d]
            ax_ms.bar(xpos, vals_all[di], width=bw * 0.88, color=col, alpha=0.20 + 0.12 * wi, edgecolor=col, lw=0.85, hatch="//", zorder=2)
            ax_ms.bar(xpos, vals_ser[di], width=bw * 0.88, color=col, alpha=alp, edgecolor="#111827", lw=0.65, zorder=3)
            ax_ms.text(xpos, vals_all[di] + 65, f"{vals_all[di]:,}", ha="center", va="bottom", fontsize=7.6, color="#374151")

    for di, d in enumerate(cdks):
        sub_d = m_df[m_df["cohort"] == d].set_index("window_label")
        a24, a26 = int(sub_d.loc["2024_JanSep", "all_reports_n"]), int(sub_d.loc["2026_JanSep", "all_reports_n"])
        s24, s26 = int(sub_d.loc["2024_JanSep", "serious_only_n"]), int(sub_d.loc["2026_JanSep", "serious_only_n"])
        da = 100.0 * (a26 - a24) / max(a24, 1)
        ds = 100.0 * (s26 - s24) / max(s24, 1)
        top_y = max(int(sub_d.loc[w, "all_reports_n"]) for w in wins) + 380
        badge = f"All: {da:+.1f}%\nSer: {ds:+.1f}%".replace("-", UNICODE_MINUS)
        ax_ms.text(
            x[di], top_y, badge, ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            color=DRUG_COLORS[d],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor=DRUG_COLORS[d], lw=1.0),
        )

    ax_ms.set_xticks(x)
    ax_ms.set_xticklabels(cdks, fontsize=9.0, fontweight="bold")
    ax_ms.tick_params(axis="y", labelsize=8.6)
    ax_ms.set_ylim(0, 4250)
    ax_ms.set_ylabel("Matched Jan–Sep BC Reports (N)", fontsize=9.0)
    ax_ms.set_xlabel("Matched 9-Month Bars: 2024 | 2025 | 2026", fontsize=8.8)
    ax_ms.grid(axis="y", color="#e5e7eb", lw=0.65)
    ax_ms.spines["top"].set_visible(False)
    ax_ms.spines["right"].set_visible(False)
    leg_c2 = [
        mpatches.Patch(facecolor="#475569", edgecolor="#111827", alpha=0.95, label="Solid: serious:1"),
        mpatches.Patch(facecolor="#cbd5e1", edgecolor="#475569", hatch="//", label="Hatched: non-serious"),
    ]
    ax_ms.legend(handles=leg_c2, loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax_ms.set_title("D. Matched Jan–Sep Velocity (2024 → 2026)", loc="left", pad=8, fontsize=10.2, color="#1e3a8a")

    fig.suptitle(
        f"Pillar 2: Breast-Cancer-Stratified OpenFDA FAERS Surveillance (N = {bc_all_n:,} All / {bc_ser_n:,} serious:1; {snap_date})",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=0.974,
    )

    out = FIG_DIR / "fig2_faers_cdk46_disproportionality_heatmap.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[make_figures] Saved {out.name}")


# ==============================================================================
# FIGURE 3: Strictly Disjoint Head-to-Head CDK4/6i & Pillar 3 DDI Forensics
# Portrait-friendly vertical stack (Panel A over Panel B) + shared top legend
# ==============================================================================
def make_fig3() -> None:
    df_res = pd.read_csv(ROOT / "faers_cdk46_disproportionality_results.csv")
    df_ddi = pd.read_csv(ROOT / "faers_cdk46_ddi_results.csv")

    h2h = df_res[(df_res["analysis_family"] == "h2h_disjoint_bc") & (df_res["seriousness_stratum"] == "serious_only")].set_index(["drug", "comparator", "endpoint"])
    ddi = df_ddi[df_ddi["seriousness_stratum"] == "serious_only"].set_index(["ddi_module", "drug", "endpoint"])

    fig = plt.figure(figsize=(10.6, 12.8))
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.22, 1.00], hspace=0.20,
        left=0.225, right=0.982, top=0.885, bottom=0.044,
    )

    # ---- Panel A: Disjoint Head-to-Head Forest ----
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.95, 1.32], wspace=0.025)
    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_at = fig.add_subplot(gs_a[0, 1])
    ax_at.set_zorder(1)
    ax_at.patch.set_alpha(0.0)
    ax_a.set_zorder(2)

    h2h_sections = [
        (
            "Ribociclib", "Palbociclib", "#b91c1c",
            [
                ("qtc_specific_pt", "QTc Single-PT (ECG QT Prol.)"),
                ("hepatotoxicity_dili", "Hepatotoxicity / DILI"),
                ("acute_kidney_injury", "AKI (incl. Blood Creatinine)"),
                ("aki_true_excl_creatinine", "True AKI (excl. Creatinine)"),
                ("scar_sjs_ten_dress", "SCAR (SJS / TEN / DRESS)"),
                ("ild_pneumonitis", "ILD / Pneumonitis"),
                ("ocular_vision_disorders", "Ocular / Vision Disorders"),
                ("vte_pe_dvt", "VTE / PE / DVT"),
            ],
        ),
        (
            "Ribociclib", "Abemaciclib", "#7c3aed",
            [
                ("qtc_specific_pt", "QTc Single-PT (ECG QT Prol.)"),
                ("neutropenia_febrile", "Neutropenia / Febrile Neutr."),
                ("ocular_vision_disorders", "Ocular / Vision Disorders"),
                ("hepatotoxicity_dili", "Hepatotoxicity / DILI"),
                ("aki_true_excl_creatinine", "True AKI (excl. Creatinine)"),
                ("vte_pe_dvt", "VTE / PE / DVT"),
                ("scar_sjs_ten_dress", "SCAR (SJS / TEN / DRESS)"),
                ("ild_pneumonitis", "ILD / Pneumonitis"),
                ("diarrhea_gi_toxicity", "Diarrhea / GI Toxicity"),
            ],
        ),
        (
            "Abemaciclib", "Palbociclib", "#0f766e",
            [
                ("scar_sjs_ten_dress", "SCAR (SJS / TEN / DRESS)"),
                ("ild_pneumonitis", "ILD / Pneumonitis"),
                ("diarrhea_gi_toxicity", "Diarrhea / GI Toxicity"),
                ("hepatotoxicity_dili", "Hepatotoxicity / DILI"),
                ("acute_kidney_injury", "AKI (incl. Blood Creatinine)"),
                ("aki_true_excl_creatinine", "True AKI (excl. Creatinine)"),
                ("vte_pe_dvt", "VTE / PE / DVT"),
                ("neutropenia_febrile", "Neutropenia / Febrile Neutr."),
            ],
        ),
    ]

    xmin_a, xmax_a = 0.16, 85.0
    xticks_a = [0.2, 0.5, 1, 2, 5, 15, 50]
    style_log_xaxis(ax_a, xmin_a, xmax_a, xticks_a)
    ax_a.axvline(1.0, color="#6b7280", ls="--", lw=1.0, zorder=1)
    ax_a.grid(axis="x", color="#e5e7eb", lw=0.65, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    y_cur = 0.0
    rows_a = []
    sec_hdrs_a = []
    for s_idx, (da, db, scol, eps) in enumerate(h2h_sections):
        sample_r = h2h.loc[(da, db, eps[0][0])]
        hdr = f"{s_idx+1}. {da} vs {db} (N={int(sample_r['drug_n']):,} vs {int(sample_r['comp_n']):,})"
        sec_hdrs_a.append((y_cur, hdr, scol))
        y_cur -= 1.00
        for ep, lbl in eps:
            rows_a.append((da, db, ep, lbl, scol, y_cur))
            y_cur -= 0.90
        if s_idx < len(h2h_sections) - 1:
            y_cur -= 0.34

    y_min_a, y_max_a = y_cur - 0.15, 1.55
    ax_a.set_ylim(y_min_a, y_max_a)
    ax_at.set_ylim(y_min_a, y_max_a)
    ax_at.set_xlim(0, 1)
    ax_at.axis("off")

    ax_at.text(0.01, y_max_a - 0.10, "a vs c", fontsize=8.9, fontweight="bold", color="#1f2937", va="top")
    ax_at.text(0.30, y_max_a - 0.10, "Disjoint ROR (95% CI)", fontsize=8.9, fontweight="bold", color="#1f2937", va="top")
    ax_at.text(0.79, y_max_a - 0.10, r"$q_{\mathrm{BH}}$", fontsize=9.1, fontweight="bold", color="#1f2937", va="top")

    for gy, hdr, scol in sec_hdrs_a:
        ax_a.axhspan(gy - 0.42, gy + 0.44, color="#f1f5f9", zorder=0)
        ax_at.axhspan(gy - 0.42, gy + 0.44, color="#f1f5f9", zorder=0)
        ax_a.text(xmin_a * 1.05, gy, hdr, fontsize=9.0, fontweight="bold", color=scol, va="center", ha="left", zorder=5, clip_on=False)

    yticks_a, ylabs_a = [], []
    for da, db, ep, lbl, scol, y in rows_a:
        r = h2h.loc[(da, db, ep)]
        yticks_a.append(y)
        ylabs_a.append(lbl)
        ror, lo, hi = float(r["ror"]), float(r["ror_ci_lo"]), float(r["ror_ci_hi"])
        q_str = fmt_q_from_row(r)
        is_aki = ep in ("acute_kidney_injury", "aki_true_excl_creatinine")
        if is_aki:
            ax_a.axhspan(y - 0.40, y + 0.40, color="#fef9c3", alpha=0.72, zorder=0)
            ax_at.axhspan(y - 0.40, y + 0.40, color="#fef9c3", alpha=0.72, zorder=0)
        is_pos = bool(r["is_signal"])
        is_inv = (hi < 1.0) and (float(r["neg_log10_q"]) >= -math.log10(0.05))
        plot_clipped_ci_point(
            ax_a, y, ror, lo, hi, xmin_a, xmax_a,
            color=scol,
            marker="D" if is_pos else ("v" if is_inv else "o"),
            markersize=5.2 if is_pos else 4.9,
            mfc=scol if (is_pos or is_inv) else "white",
            lw=1.45,
            zorder=4,
        )
        fw = "bold" if (is_pos or is_aki) else "normal"
        ax_at.text(0.01, y, f"{int(r['a_drug_event']):,} vs {int(r['c_comp_event']):,}", fontsize=8.3, color="#1f2937", va="center")
        ax_at.text(0.30, y, fmt_or_ci(ror, lo, hi), fontsize=8.4, color="#0f172a" if (is_pos or is_inv) else "#6b7280", va="center", fontweight=fw)
        ax_at.text(0.79, y, q_str, fontsize=8.2, color=scol if is_pos else "#475569", va="center", fontweight=fw)

    ax_a.set_yticks(yticks_a)
    ax_a.set_yticklabels(ylabs_a, fontsize=8.5)
    ax_a.tick_params(axis="x", labelsize=8.8)
    ax_a.set_xlabel("Strictly Disjoint Head-to-Head ROR (BC serious:1; >1 = 1st drug higher)", fontsize=9.1)
    ax_a.set_title("A. Disjoint Head-to-Head CDK4/6i Profile & Non-Nested Cr/AKI Split", loc="left", pad=8, fontsize=10.8, color="#1e3a8a")

    # ---- Panel B: Pillar 3 Co-Medication / DDI Forensics ----
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.95, 1.32], wspace=0.025)
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_bt = fig.add_subplot(gs_b[0, 1])
    ax_bt.set_zorder(1)
    ax_bt.patch.set_alpha(0.0)
    ax_b.set_zorder(2)

    ddi_sections = [
        (
            "qt_prolonging_comed_excl_tamoxifen",
            "1. High-Risk QT-Prolonging Co-Meds (Excl. Tamoxifen)",
            [
                ("Ribociclib", "qtc_prolongation_tdp", "Ribo: QTc / TdP Comp."),
                ("Ribociclib", "qtc_specific_pt", "Ribo: QTc Single-PT"),
                ("Palbociclib", "qtc_prolongation_tdp", "Palbo: QTc / TdP Comp."),
                ("Palbociclib", "qtc_specific_pt", "Palbo: QTc Single-PT"),
                ("Abemaciclib", "qtc_prolongation_tdp", "Abema: QTc / TdP Comp."),
                ("Abemaciclib", "qtc_specific_pt", "Abema: QTc Single-PT"),
            ],
        ),
        (
            "cyp3a4_inhibitors",
            "2. Strong / Moderate CYP3A4 Inhibitors (PK + Protopathic)",
            [
                ("Abemaciclib", "ild_pneumonitis", "Abema: ILD / Pneumonitis"),
                ("Palbociclib", "ild_pneumonitis", "Palbo: ILD / Pneumonitis"),
                ("Ribociclib", "ild_pneumonitis", "Ribo: ILD / Pneumonitis"),
                ("Palbociclib", "hepatotoxicity_dili", "Palbo: Hepatotox. / DILI"),
                ("Ribociclib", "qtc_prolongation_tdp", "Ribo: QTc / TdP Comp."),
                ("Abemaciclib", "fatal_outcome", "Abema: Fatal Outcome"),
                ("Ribociclib", "neutropenia_febrile", "Ribo: Neutropenia / FN"),
            ],
        ),
        (
            "tamoxifen_co_reporting",
            "3. Tamoxifen Co-Reporting (Null QTc & Prior-Line Channeling)",
            [
                ("Ribociclib", "qtc_specific_pt", "Ribo: QTc Single-PT (Null)"),
                ("Ribociclib", "qtc_prolongation_tdp", "Ribo: QTc / TdP Comp."),
                ("Ribociclib", "vte_pe_dvt", "Ribo: VTE / PE / DVT"),
                ("Ribociclib", "hepatotoxicity_dili", "Ribo: Hepatotox. / DILI"),
                ("Ribociclib", "fatal_outcome", "Ribo: Fatal (Channel.)"),
                ("Palbociclib", "fatal_outcome", "Palbo: Fatal (Channel.)"),
                ("Abemaciclib", "fatal_outcome", "Abema: Fatal Outcome"),
            ],
        ),
    ]

    xmin_b, xmax_b = 0.10, 14.0
    xticks_b = [0.15, 0.3, 0.5, 1, 2, 4, 8]
    style_log_xaxis(ax_b, xmin_b, xmax_b, xticks_b)
    ax_b.axvline(1.0, color="#6b7280", ls="--", lw=1.0, zorder=1)
    ax_b.grid(axis="x", color="#e5e7eb", lw=0.65, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    y_cur = 0.0
    rows_b = []
    sec_hdrs_b = []
    for s_idx, (mod, mtitle, items) in enumerate(ddi_sections):
        sec_hdrs_b.append((y_cur, mtitle))
        y_cur -= 1.02
        for drug, ep, lbl in items:
            rows_b.append((mod, drug, ep, lbl, y_cur))
            y_cur -= 0.94
        if s_idx < len(ddi_sections) - 1:
            y_cur -= 0.38

    y_min_b, y_max_b = y_cur - 0.15, 1.55
    ax_b.set_ylim(y_min_b, y_max_b)
    ax_bt.set_ylim(y_min_b, y_max_b)
    ax_bt.set_xlim(0, 1)
    ax_bt.axis("off")

    ax_bt.text(0.01, y_max_b - 0.10, "Co-Med vs No-Co-Med", fontsize=8.8, fontweight="bold", color="#1f2937", va="top")
    ax_bt.text(0.49, y_max_b - 0.10, "DDI ROR (95% CI)", fontsize=8.8, fontweight="bold", color="#1f2937", va="top")
    ax_bt.text(0.85, y_max_b - 0.10, r"$q_{\mathrm{BH}}$", fontsize=9.1, fontweight="bold", color="#1f2937", va="top")

    for gy, mtitle in sec_hdrs_b:
        ax_b.axhspan(gy - 0.42, gy + 0.44, color="#eff6ff", zorder=0)
        ax_bt.axhspan(gy - 0.42, gy + 0.44, color="#eff6ff", zorder=0)
        ax_b.text(xmin_b * 1.05, gy, mtitle, fontsize=9.0, fontweight="bold", color="#1e3a8a", va="center", ha="left", zorder=5, clip_on=False)

    yticks_b, ylabs_b = [], []
    for mod, drug, ep, lbl, y in rows_b:
        r = ddi.loc[(mod, drug, ep)]
        yticks_b.append(y)
        ylabs_b.append(lbl)
        col = DRUG_COLORS[drug]
        ror, lo, hi = float(r["ror"]), float(r["ror_ci_lo"]), float(r["ror_ci_hi"])
        is_sig = bool(r["is_signal"])
        is_inv = (hi < 1.0) and (float(r["neg_log10_q"]) >= -math.log10(0.05))
        if is_sig:
            ax_b.axhspan(y - 0.42, y + 0.42, color="#fef2f2" if drug == "Ribociclib" else "#f0fdfa", zorder=0)
            ax_bt.axhspan(y - 0.42, y + 0.42, color="#fef2f2" if drug == "Ribociclib" else "#f0fdfa", zorder=0)
        elif is_inv:
            ax_b.axhspan(y - 0.42, y + 0.42, color="#f8fafc", zorder=0)
            ax_bt.axhspan(y - 0.42, y + 0.42, color="#f8fafc", zorder=0)

        plot_clipped_ci_point(
            ax_b, y, ror, lo, hi, xmin_b, xmax_b,
            color=col, marker="D" if is_sig else ("v" if is_inv else "o"),
            markersize=5.4 if is_sig else 5.0, mfc=col if (is_sig or is_inv) else "white", lw=1.5, zorder=4
        )
        fw = "bold" if (is_sig or is_inv) else "normal"
        ax_bt.text(0.01, y, f"{int(r['a_drug_event'])}/{int(r['drug_n']):,} vs {int(r['c_comp_event']):,}/{int(r['comp_n']):,}", fontsize=8.0, color="#1f2937", va="center")
        ax_bt.text(0.49, y, fmt_or_ci(ror, lo, hi), fontsize=8.3, color="#0f172a" if (is_sig or is_inv) else "#6b7280", va="center", fontweight=fw)
        ax_bt.text(0.85, y, fmt_q_from_row(r), fontsize=8.2, color=col if (is_sig or is_inv) else "#64748b", va="center", fontweight=fw)

    ax_b.set_yticks(yticks_b)
    ax_b.set_yticklabels(ylabs_b, fontsize=8.5)
    ax_b.tick_params(axis="x", labelsize=8.8)
    ax_b.set_xlabel("Within-Drug Co-Medication ROR (BC serious:1; log scale)", fontsize=9.1)
    ax_b.set_title("B. Pillar 3 Exact Fisher Co-Medication & DDI Forensics", loc="left", pad=8, fontsize=10.8, color="#1e3a8a")

    # Shared top symbol legend defining all marker semantics clearly
    leg3 = [
        plt.Line2D([0], [0], marker="D", color="#111827", mfc="#111827", lw=1.4, markersize=5.8,
                   label=r"Positive FDR signal ($q_{\mathrm{BH}} < 0.05$ & $\mathrm{IC}_{025} > 0$)"),
        plt.Line2D([0], [0], marker="o", color="#475569", mfc="white", lw=1.2, markersize=5.6,
                   label="Non-signal"),
        plt.Line2D([0], [0], marker="v", color="#111827", mfc="#111827", lw=1.4, markersize=5.8,
                   label=r"Inverse FDR ($\mathrm{ROR}_{\mathrm{hi}} < 1$, $q_{\mathrm{BH}} < 0.05$)"),
        mpatches.Patch(facecolor="#fef9c3", edgecolor="#d97706", lw=0.8, label="Non-nested Cr/AKI split"),
    ]
    fig.legend(
        handles=leg3, loc="upper center", bbox_to_anchor=(0.54, 0.946), ncol=2,
        frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.4, columnspacing=1.5,
    )

    fig.suptitle(
        "Disjoint Head-to-Head CDK4/6i Asymmetries, Cr/AKI Split & Pillar 3 DDI Forensics (BC serious:1)",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.980,
    )

    out = FIG_DIR / "fig3_h2h_ddi_and_aki_forensics.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[make_figures] Saved {out.name}")


# ==============================================================================
# FIGURE 4: Live 2026 FDA USPI Matrix, Union Capture Audit & Reporter Mix
# Compact 12.6 x 9.3 canvas, #f1f5f9 contrast on dark navy, 2-line y-labels
# ==============================================================================
def make_fig4() -> None:
    df_lbl = pd.read_csv(ROOT / "fda_label_audit_cdk46.csv")
    df_coh = pd.read_csv(ROOT / "faers_cdk46_cohort_counts.csv")
    df_res = pd.read_csv(ROOT / "faers_cdk46_disproportionality_results.csv")

    ser_bc = df_res[(df_res["analysis_family"] == "bc_vs_rest_of_bc") & (df_res["seriousness_stratum"] == "serious_only")].set_index(["drug", "endpoint"])

    fig = plt.figure(figsize=(11.4, 8.8))
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.30, 0.90], hspace=0.45,
        left=0.190, right=0.980, top=0.862, bottom=0.064,
    )

    # ---- Panel A: Live 2026 FDA USPI Disclosure Matrix + Empirical FAERS ROR Overlay ----
    ax_lbl = fig.add_subplot(outer[0])

    domains = [
        ("qtc_score", "qtc_tier", "QTc /\nECG", "qtc_specific_pt"),
        ("tamoxifen_avoidance_score", "tamoxifen_avoidance_tier", "Tamox.\nAvoid.", None),
        ("hepatobiliary_score", "hepatobiliary_tier", "Hepato.\n/ LFT", "hepatotoxicity_dili"),
        ("ild_pneumonitis_score", "ild_pneumonitis_tier", "ILD /\nPneum.", "ild_pneumonitis"),
        ("vte_score", "vte_tier", "VTE /\nPE/DVT", "vte_pe_dvt"),
        ("scar_score", "scar_tier", "SCAR\nSJS/TEN", "scar_sjs_ten_dress"),
        ("neutropenia_score", "neutropenia_tier", "Neutr.\n/ CBC", "neutropenia_febrile"),
        ("diarrhea_score", "diarrhea_tier", "Diarr. /\nAntid.", "diarrhea_gi_toxicity"),
        ("creatinine_aki_score", "creatinine_aki_tier", "Cr / True\nAKI§", "aki_true_excl_creatinine"),
        ("strong_cyp3a4_score", "strong_cyp3a4_tier", "Strong\nCYP3A4", None),
    ]

    n_prod = len(df_lbl)
    n_dom = len(domains)
    score_mat = np.zeros((n_prod, n_dom))
    for i, r in df_lbl.iterrows():
        for j, (scol, _, _, _) in enumerate(domains):
            score_mat[i, j] = int(r[scol])

    cmap_lbl = ListedColormap(["#f1f5f9", "#bfdbfe", "#1e3a8a"])
    ax_lbl.imshow(score_mat, cmap=cmap_lbl, vmin=0, vmax=2, aspect="auto")

    for x in np.arange(-0.5, n_dom, 1):
        ax_lbl.axvline(x, color="white", lw=1.6)
    for y in np.arange(-0.5, n_prod, 1):
        ax_lbl.axhline(y, color="white", lw=1.6)
    ax_lbl.axhline(3.5, color="#0f172a", lw=2.2)

    pid_to_drug = {
        "kisqali": "Ribociclib",
        "ibrance": "Palbociclib",
        "verzenio": "Abemaciclib",
        "afinitor": "Everolimus",
        "piqray": "Alpelisib",
        "faslodex": "Fulvestrant",
        "femara": "Letrozole",
    }

    tier_abbr = {
        "Boxed Warning": "Boxed",
        "Warnings & Precautions": "W&P",
        "Drug Interactions": "DDI",
        "Adverse Reactions": "AR",
        "Clinical Pharmacology": "ClinPh",
        "Drug Interactions Only": "DDI",
        "Other Section Only": "Other",
        "Not Mentioned": "None",
    }

    for i, r in df_lbl.iterrows():
        pid = str(r["product_id"])
        faers_drug = pid_to_drug.get(pid)
        for j, (scol, tcol_name, _, faers_ep) in enumerate(domains):
            sc = int(r[scol])
            tier_full = str(r[tcol_name])
            tier_short = tier_abbr.get(tier_full, "None")

            badges = []
            if scol == "qtc_score" and bool(r["ecg_monitoring_specified"]):
                badges.append("ECG")
            if scol == "hepatobiliary_score" and bool(r["lft_monitoring_specified"]):
                badges.append("LFT")
            if scol == "ild_pneumonitis_score" and bool(r["ild_fatal_cases_disclosed_wp"]):
                badges.append("Fatal")
            if scol == "neutropenia_score" and bool(r["cbc_monitoring_specified"]):
                badges.append("CBC")
            if scol == "diarrhea_score" and bool(r["antidiarrheal_guidance_wp"]):
                badges.append("Antid.")
            if scol == "strong_cyp3a4_score" and bool(r["cyp3a4_dose_reduction_specified"]):
                badges.append("Dose↓")

            if scol == "creatinine_aki_score":
                true_aki_sc = int(r["true_aki_score"])
                if sc == 2 and true_aki_sc < 2 and bool(r["mate_transporter_creatinine_note"]):
                    top_txt = "W&P (MATE)\nAKI: AR"
                elif true_aki_sc == 2:
                    top_txt = "W&P (AKI)"
                elif sc == 1 and true_aki_sc == 0:
                    top_txt = f"{tier_short} (Cr)"
                else:
                    top_txt = tier_short
            else:
                top_txt = tier_short + (f" ({','.join(badges)})" if badges else "")

            bot_txt = ""
            is_discordant = False
            if faers_drug and faers_ep and (faers_drug, faers_ep) in ser_bc.index:
                fr = ser_bc.loc[(faers_drug, faers_ep)]
                rv = float(fr["ror"])
                sig = bool(fr["is_signal"])
                bot_txt = f"ROR {rv:.1f}{'*' if sig else ''}" if rv >= 10 else f"ROR {rv:.2f}{'*' if sig else ''}"
                eff_score = int(r["true_aki_score"]) if scol == "creatinine_aki_score" else sc
                if sig and eff_score < 2 and pid in ("kisqali", "ibrance", "verzenio"):
                    is_discordant = True

            tcol = "white" if sc == 2 else "#0f172a"
            if is_discordant:
                rect = mpatches.Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, fill=False, edgecolor="#dc2626", lw=2.3, zorder=6)
                ax_lbl.add_patch(rect)
            if bot_txt:
                is_multiline_top = "\n" in top_txt
                y_top = i - 0.16 if not is_multiline_top else i - 0.16
                y_bot = i + 0.23 if not is_multiline_top else i + 0.28
                ax_lbl.text(j, y_top, top_txt, ha="center", va="center", fontsize=7.2 if is_multiline_top else 8.1, fontweight="bold", color=tcol, zorder=5, linespacing=0.92)
                if sc == 2 and "*" in bot_txt:
                    bcol = "#fef08a"
                elif is_discordant:
                    bcol = "#b91c1c"
                elif sc == 2:
                    bcol = "#f1f5f9"
                else:
                    bcol = "#334155"
                ax_lbl.text(j, y_bot, bot_txt, ha="center", va="center", fontsize=7.6 if is_multiline_top else 7.9, fontweight="bold" if ("*" in bot_txt) else "normal", color=bcol, zorder=5)
            else:
                ax_lbl.text(j, i, top_txt, ha="center", va="center", fontsize=8.2, fontweight="bold", color=tcol, zorder=5)

    # Condense all y-labels cleanly to exactly 2 lines (incl. Kisqali Femara Co-Pack)
    y_lbls_a = []
    for _, r in df_lbl.iterrows():
        ebc = " [EBC✓]" if bool(r["ebc_adjuvant_approved"]) else ""
        pid = str(r["product_id"])
        if pid == "kisqali_femara_copack":
            line1 = f"Kisqali Femara Co-Pack{ebc}"
            line2 = f"(ribo + letrozole; {r['effective_time']})"
        else:
            line1 = f"{r['display_name']}{ebc}"
            line2 = f"(SPL {r['effective_time']})"
        y_lbls_a.append(f"{line1}\n{line2}")

    ax_lbl.set_yticks(range(n_prod))
    ax_lbl.set_yticklabels(y_lbls_a, fontsize=8.3, linespacing=1.08)
    ax_lbl.set_xticks(range(n_dom))
    ax_lbl.set_xticklabels([d[2] for d in domains], fontsize=8.4, fontweight="bold")
    ax_lbl.tick_params(length=0)
    ax_lbl.set_title("A. Live 2026 FDA USPI Matrix & BC serious:1 FAERS RORs (Red Box = CDK4/6i Signal* Below True-Toxicity W&P)", loc="left", pad=30, fontsize=10.3, color="#1e3a8a")

    leg_a = [
        mpatches.Patch(facecolor="#1e3a8a", label="Tier 2: Warnings & Precautions / DDI"),
        mpatches.Patch(facecolor="#bfdbfe", label="Tier 1: Adverse Reactions / ClinPharm"),
        mpatches.Patch(facecolor="#f1f5f9", edgecolor="#94a3b8", label="Tier 0: Not Mentioned"),
        mpatches.Patch(facecolor="none", edgecolor="#dc2626", lw=2.1, label="CDK4/6i True-Toxicity Discordance"),
    ]
    ax_lbl.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.50, 1.115), ncol=4, fontsize=8.1, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", columnspacing=1.0)

    # ---- Bottom Row: Panel B (Union Capture Recovery) + Panel C (Reporter Mix & Serious Share) ----
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.96, 1.10], wspace=0.45)
    ax_cap = fig.add_subplot(bot_gs[0, 0])
    ax_rep = fig.add_subplot(bot_gs[0, 1])

    # ---- Panel B: Union vs Generic-Only Capture Recovery ----
    cap_drugs = ["Tamoxifen", "Letrozole", "Everolimus", "Ribociclib", "Abemaciclib", "Fulvestrant", "Alpelisib", "Palbociclib"]
    coh_idx = df_coh.set_index("drug")
    y_cap = np.arange(len(cap_drugs))[::-1]

    gains_glob = [float(coh_idx.loc[d, "global_union_gain_pct"]) for d in cap_drugs]
    gains_bc = [float(coh_idx.loc[d, "bc_union_gain_pct"]) for d in cap_drugs]
    abs_glob = [int(coh_idx.loc[d, "global_union_gain_n"]) for d in cap_drugs]
    abs_bc = [int(coh_idx.loc[d, "bc_union_gain_n"]) for d in cap_drugs]

    h_bar = 0.37
    ax_cap.barh(y_cap + h_bar / 2, gains_glob, height=h_bar, color="#1e3a8a", alpha=0.88, label="Global FAERS (% Gain)")
    ax_cap.barh(y_cap - h_bar / 2, gains_bc, height=h_bar, color="#0f766e", alpha=0.88, label="Breast Cancer (% Gain)")
    ax_cap.set_xscale("log")
    ax_cap.set_xlim(0.05, 22000)
    ax_cap.xaxis.set_minor_locator(NullLocator())
    ax_cap.set_xticks([0.1, 0.5, 2, 10, 50, 400])
    ax_cap.set_xticklabels(["0.1%", "0.5%", "2%", "10%", "50%", "400%"], fontsize=8.3)

    for yi, gg, gb, ag, ab in zip(y_cap, gains_glob, gains_bc, abs_glob, abs_bc):
        ax_cap.text(gg * 1.14, yi + h_bar / 2, f"+{gg:.1f}% (+{ag:,})", va="center", ha="left", fontsize=7.6, color="#1e3a8a", fontweight="bold" if gg > 10 else "normal")
        ax_cap.text(gb * 1.14, yi - h_bar / 2, f"+{gb:.1f}% (+{ab:,})", va="center", ha="left", fontsize=7.6, color="#0f766e", fontweight="bold" if gb > 10 else "normal")

    ax_cap.set_yticks(y_cap)
    ax_cap.set_yticklabels(cap_drugs, fontsize=8.6, fontweight="bold")
    ax_cap.set_xlabel("Relative Capture Gain vs generic_name Only (log)", fontsize=8.7)
    ax_cap.grid(axis="x", color="#e5e7eb", lw=0.65)
    ax_cap.spines["top"].set_visible(False)
    ax_cap.spines["right"].set_visible(False)
    ax_cap.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax_cap.set_title("B. Union vs generic_name-Only Capture Audit", loc="left", pad=38, fontsize=10.2, color="#1e3a8a")

    # ---- Panel C: Reporter Qualification Mix & Serious Share inside BC FAERS ----
    rep_order = [
        ("Abemaciclib", "Abemaciclib"),
        ("Palbociclib", "Palbociclib"),
        ("Ribociclib", "Ribociclib"),
        ("Alpelisib", "Alpelisib"),
        ("Everolimus", "Everolimus"),
        ("Endocrine_Mono_No_CDK46", "CDK4/6i-Free ET\nRegimens"),
        ("Breast_Cancer_All_FAERS", "All Breast Cancer\nFAERS"),
    ]
    y_rep = np.arange(len(rep_order))[::-1]

    cons_pcts = [float(coh_idx.loc[k, "bc_consumer_pct"]) for k, _ in rep_order]
    hcp_pcts = [float(coh_idx.loc[k, "bc_hcp_pct"]) for k, _ in rep_order]
    oth_pcts = [max(0.0, 100.0 - c - h) for c, h in zip(cons_pcts, hcp_pcts)]
    ser_pcts = [float(coh_idx.loc[k, "bc_serious_share_pct"]) for k, _ in rep_order]

    ax_rep.barh(y_rep, cons_pcts, height=0.60, color="#ea580c", alpha=0.88, label="Consumer (qual:5)")
    ax_rep.barh(y_rep, hcp_pcts, left=cons_pcts, height=0.60, color="#1d4ed8", alpha=0.85, label="HCP (1/2/3)")
    ax_rep.barh(y_rep, oth_pcts, left=np.array(cons_pcts) + np.array(hcp_pcts), height=0.60, color="#cbd5e1", label="Other / Unspec.")
    ax_rep.plot(ser_pcts, y_rep, "D", color="#0f172a", markerfacecolor="#facc15", markeredgewidth=1.4, markersize=6.8, zorder=6, label="Serious (serious:1 %)")

    for yi, cp, hp, sp in zip(y_rep, cons_pcts, hcp_pcts, ser_pcts):
        cx = cp / 2.0
        if abs(cx - sp) < 8.0:
            cx = max(9.0, sp - 12.5)
        hx = cp + hp / 2.0
        if abs(hx - sp) < 10.0:
            hx = cp + hp * 0.27 if sp >= hx else cp + hp * 0.73
        ax_rep.text(cx, yi, fmt_pct1(cp), ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        ax_rep.text(hx, yi, fmt_pct1(hp), ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        ax_rep.text(102.0, yi, f"Ser: {fmt_pct1(sp)}", ha="left", va="center", fontsize=8.1, fontweight="bold", color="#0f172a")

    ax_rep.set_xlim(0, 128)
    ax_rep.set_xticks([0, 20, 40, 60, 80, 100])
    ax_rep.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.4)
    ax_rep.set_yticks(y_rep)
    ax_rep.set_yticklabels([lbl for _, lbl in rep_order], fontsize=8.4, fontweight="bold")
    ax_rep.set_xlabel("Proportion of Breast-Cancer FAERS Reports (%)", fontsize=8.7)
    ax_rep.grid(axis="x", color="#e5e7eb", lw=0.65)
    ax_rep.spines["top"].set_visible(False)
    ax_rep.spines["right"].set_visible(False)
    ax_rep.legend(loc="upper center", bbox_to_anchor=(0.47, 1.175), ncol=2, fontsize=7.9, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")
    ax_rep.set_title("C. BC Reporter Mix & Serious-Report Share", loc="left", pad=38, fontsize=10.2, color="#1e3a8a")

    fig.suptitle(
        "Pillar 4 Regulatory Disclosure Matrix & FAERS Capture / Reporter-Mix Audits",
        fontsize=12.8, fontweight="bold", color="#0f172a", y=0.974,
    )

    out = FIG_DIR / "fig4_fda_uspi_and_capture_audit.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[make_figures] Saved {out.name}")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("[make_figures] All 4 300-DPI publication figures generated successfully.")


if __name__ == "__main__":
    main()
