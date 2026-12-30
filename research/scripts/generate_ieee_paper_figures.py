#!/usr/bin/env python3
"""
Generate 4 publication-grade 300-DPI figures (vector PDF + PNG) for the
IEEE Access manuscript from verified Tier 2 (n = 969 full FLEURS) and
Phase B2 (physical iPhone XS & Samsung Galaxy A55 5G) JSON benchmarks.
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "research/paper/figures"
os.makedirs(OUT_DIR, exist_ok=True)

TIER2 = json.load(open("research/benchmarks/tier2/tier2_all_results.json", encoding="utf-8"))
V2_JSON = json.load(open("research/benchmarks/benchmark_results_v2.json", encoding="utf-8"))
IOS = json.load(open("research/benchmarks/mobile_ios_iphone_xs_release.json", encoding="utf-8"))
AND = json.load(open("research/benchmarks/mobile_android_galaxy_a55_release.json", encoding="utf-8"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

NAVY = "#1B365D"
TEAL = "#00798C"
CORAL = "#C84B31"
AMBER = "#D98E04"
SLATE = "#5C6B73"
PURPLE = "#5B3E96"


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        path = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved {stem}.pdf & {stem}.png")


# =============================================================================
# FIGURE 1: Full FLEURS (n=969) Igbo ASR Pareto Frontier + Quantization Knee
# =============================================================================
def build_fig1():
    rows = TIER2["table1_asr_full_fleurs"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))

    ncair_order = ["NCAIR1/Igbo-ASR (Q4_0)", "NCAIR1/Igbo-ASR (Q5_1)", "NCAIR1/Igbo-ASR (Q8_0)", "NCAIR1/Igbo-ASR (FP16)"]
    by_name = {r["Model"]: r for r in rows}

    sizes = [by_name[m]["Size (MB)"] for m in ncair_order]
    wers = [by_name[m]["WER (%)"] for m in ncair_order]
    nodias = [by_name[m]["No-Dia WER (%)"] for m in ncair_order]
    ci_lo, ci_hi = [], []
    for m in ncair_order:
        lo, hi = [float(x) for x in by_name[m]["WER 95% CI"].strip("[]").split(",")]
        ci_lo.append(by_name[m]["WER (%)"] - lo)
        ci_hi.append(hi - by_name[m]["WER (%)"])

    ax.errorbar(
        sizes, wers, yerr=[ci_lo, ci_hi],
        fmt="-o", color=NAVY, linewidth=2.0, markersize=6.5, capsize=3.5,
        label="NCAIR1/Igbo-ASR — Primary WER (95% CI)",
    )
    ax.plot(
        sizes, nodias, "--s", color=TEAL, linewidth=1.7, markersize=5.5,
        label="NCAIR1/Igbo-ASR — Diacritic-Stripped WER",
    )

    # Highlight deployed Q5_1 knee
    q5 = by_name["NCAIR1/Igbo-ASR (Q5_1)"]
    ax.scatter([q5["Size (MB)"]], [q5["WER (%)"]], s=140, facecolors="none", edgecolors=CORAL, linewidths=2.2, zorder=6)

    # Meta MMS-1B-All server reference point
    mms = by_name["Meta MMS-1B-All (ibo, FP16)"]
    mms_lo, mms_hi = [float(x) for x in mms["WER 95% CI"].strip("[]").split(",")]
    ax.errorbar(
        [mms["Size (MB)"]], [mms["WER (%)"]],
        yerr=[[mms["WER (%)"] - mms_lo], [mms_hi - mms["WER (%)"]]],
        fmt="D", color=PURPLE, markersize=7.5, capsize=3.5, zorder=6,
        label="Meta MMS-1B-All (ibo, 3.85 GB server ref.)",
    )
    ax.scatter([mms["Size (MB)"]], [mms["No-Dia WER (%)"]], marker="D", s=38, facecolors="none", edgecolors=PURPLE, linewidths=1.5)

    # Clean annotations (non-overlapping)
    ax.annotate("Q4_0 (138.7 MB)\n46.85% (p < 0.001)", xy=(138.72, 46.85), xytext=(110, 49.4),
                fontsize=7.8, color=CORAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))
    ax.annotate("Q5_1 Deployed (181.3 MB)\n45.54% (p = 0.694 vs FP16)", xy=(181.28, 45.54), xytext=(248, 48.9),
                fontsize=7.8, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))
    ax.annotate("Q8_0\n(252 MB)", xy=(252.21, 45.47), xytext=(265, 42.6), fontsize=7.6, color=SLATE,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8))
    ax.annotate("FP16\n(465 MB)", xy=(465.01, 45.43), xytext=(520, 46.8), fontsize=7.6, color=SLATE,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8))
    ax.annotate("Meta MMS-1B\n(3,850 MB, 21.2×)\n43.68% WER", xy=(3850, 43.68), xytext=(1350, 42.0),
                fontsize=7.8, color=PURPLE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9))

    ax.set_xscale("log")
    ax.set_xlim(95, 5200)
    ax.set_ylim(36.5, 51.8)
    ax.set_xticks([100, 150, 200, 300, 500, 1000, 2000, 4000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Model Storage Footprint (MB, log scale)")
    ax.set_ylabel("Word Error Rate — WER (%) ↓")
    ax.set_title("Full FLEURS ig_ng (n = 969) Igbo ASR Quantization Knee vs. Meta MMS-1B Baseline")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    save_fig(fig, "fig1_asr_pareto_tier2")


# =============================================================================
# FIGURE 2: Two-Panel NMT Baselines (NLLB-200 vs MarianMT) & Truecaser Ablation
# =============================================================================
def build_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.45), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Out-of-domain & News (FLEURS, MAFAND-MT) — ig->en & en->ig BLEU
    nllb = TIER2["nllb_200_600m_baseline"]
    cats = ["FLEURS\n(ig→en)", "MAFAND\n(ig→en)", "FLEURS\n(en→ig)", "MAFAND\n(en→ig)"]
    base_pt = [
        V2_JSON["ig_en"]["base_pt_beam4"]["fleurs_test"]["bleu"],
        V2_JSON["ig_en"]["base_pt_beam4"]["mafand_test"]["bleu"],
        V2_JSON["en_ig"]["base_pt_beam4"]["fleurs_test"]["bleu"],
        V2_JSON["en_ig"]["base_pt_beam4"]["mafand_test"]["bleu"],
    ]
    v2_full_map = {(r["Direction"], r["Dataset"]): r["BLEU"] for r in V2_JSON["onnx_quant_verification"] if r["Variant"] == "FT Full-INT8"}
    ft_full = [
        v2_full_map[("ig_en", "fleurs_test")],
        v2_full_map[("ig_en", "mafand_test")],
        v2_full_map[("en_ig", "fleurs_test")],
        v2_full_map[("en_ig", "mafand_test")],
    ]
    nllb_vals = [
        nllb["ig_en::FLEURS"]["bleu"],
        nllb["ig_en::MAFAND-MT"]["bleu"],
        nllb["en_ig::FLEURS"]["bleu"],
        nllb["en_ig::MAFAND-MT"]["bleu"],
    ]

    x = np.arange(len(cats))
    w = 0.26
    b1 = ax1.bar(x - w, base_pt, w, label="Base MarianMT (500 MB)", color=SLATE, alpha=0.85)
    b2 = ax1.bar(x, ft_full, w, label="v2 Full-INT8 (127 MB, App)", color=TEAL)
    b3 = ax1.bar(x + w, nllb_vals, w, label="NLLB-200-600M (Server Ref.)", color=NAVY)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 32.5)
    ax1.set_ylabel("Corpus BLEU (sacreBLEU) ↑")
    ax1.set_title("(a) Out-of-Domain & News NMT (Full Splits)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel (b): Truecaser re-test on shipped v2 Full-INT8 (FLEURS & MAFAND-MT)
    tc_map = {(r["Dataset"], r["Input Casing"]): r["BLEU"] for r in TIER2["v2_truecaser_retest"]}
    ds_labels = ["FLEURS\n(ig→en)", "MAFAND-MT\n(ig→en)"]
    unc = [tc_map[("FLEURS", "Uncased")], tc_map[("MAFAND-MT", "Uncased")]]
    sinit = [tc_map[("FLEURS", "Sent-Initial Baseline")], tc_map[("MAFAND-MT", "Sent-Initial Baseline")]]
    spm_tc = [tc_map[("FLEURS", "source.spm Truecaser")], tc_map[("MAFAND-MT", "source.spm Truecaser")]]
    gold = [tc_map[("FLEURS", "Gold Cased")], tc_map[("MAFAND-MT", "Gold Cased")]]

    x2 = np.arange(len(ds_labels))
    w2 = 0.19
    r1 = ax2.bar(x2 - 1.5*w2, unc, w2, label="Uncased", color=CORAL, alpha=0.85)
    r2 = ax2.bar(x2 - 0.5*w2, sinit, w2, label="Sent-Init Only", color=AMBER)
    r3 = ax2.bar(x2 + 0.5*w2, spm_tc, w2, label="source.spm TC", color=TEAL)
    r4 = ax2.bar(x2 + 1.5*w2, gold, w2, label="Gold Cased", color=NAVY)
    for bars in (r1, r2, r3, r4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)

    # Clean non-overlapping significance annotations
    ax2.annotate("p=0.048*", xy=(0 + 0.5*w2, 9.45), xytext=(0 + 0.1*w2, 10.65),
                 ha="center", fontsize=7.0, color=TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))
    ax2.annotate("p<0.001**", xy=(1 + 0.5*w2, 10.15), xytext=(1 - 0.15*w2, 11.45),
                 ha="center", fontsize=7.0, color=TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_labels)
    ax2.set_ylim(0, 14.2)
    ax2.set_ylabel("Corpus BLEU (v2 Full-INT8) ↑")
    ax2.set_title("(b) Truecaser on Shipped v2 Full-INT8")
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(pad=1.0)
    save_fig(fig, "fig2_nmt_baselines_truecaser")


# =============================================================================
# FIGURE 3: Shipped v2 Full-INT8 Cascade & 100%-Coverage Error Taxonomy (n=969)
# =============================================================================
def build_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel (a): Shipped v2 Full-INT8 Cascade (n = 969)
    casc = TIER2["v2_full_int8_cascade"]
    short_labels = ["Oracle\n(Gold)", "Q5_1\nRaw", "Q5_1 +\nSent-Init", "Q5_1 +\nsource.spm"]
    bleus = [r["BLEU"] for r in casc]
    chrfs = [r["chrF++"] for r in casc]
    x = np.arange(len(short_labels))
    w = 0.36
    b1 = ax1.bar(x - w/2, bleus, w, label="BLEU", color=NAVY)
    b2 = ax1.bar(x + w/2, chrfs, w, label="chrF++", color=TEAL)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax1.annotate("p = 0.002 vs.\nSent-Init", xy=(3 - w/2, 6.2), xytext=(2.15, 14.5),
                 ha="center", fontsize=7.2, color=CORAL, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CORAL, lw=0.7, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.8)
    ax1.set_ylim(0, 36.5)
    ax1.set_ylabel("Score (n = 969 Full FLEURS) ↑")
    ax1.set_title("(a) Shipped v2 Full-INT8 Cascade")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): 100%-Coverage Error Taxonomy (N = 969)
    counts = TIER2["error_taxonomy_counts"]
    N = 969
    items = [
        ("Multiple Named Entities", counts["multiple_named_entities"], NAVY),
        ("Diacritic Mismatch (≥10 WER)", counts["diacritic_mismatch_ge10wer"], CORAL),
        ("Numerals / Dates", counts["contains_numerals_or_dates"], AMBER),
        ("Low WER (≤25%)", counts["low_wer_le25"], TEAL),
        ("Severe ASR Collapse (≥70% WER)", counts["severe_asr_collapse_ge70wer"], CORAL),
        ("Gold Omits All Subdots", counts["gold_omits_subdots"], PURPLE),
        ("Whisper Repetition Tail (≥3×)", counts["whisper_repetition_tail"], SLATE),
    ]
    labels = [it[0] for it in items][::-1]
    pcts = [100.0 * it[1] / N for it in items][::-1]
    raws = [it[1] for it in items][::-1]
    cols = [it[2] for it in items][::-1]

    y = np.arange(len(labels))
    bars = ax2.barh(y, pcts, color=cols, height=0.62, alpha=0.9)
    for bar, pct, cnt in zip(bars, pcts, raws):
        ax2.text(pct + 0.7, bar.get_y() + bar.get_height()/2, f"{pct:.1f}% ({cnt})", va="center", fontsize=7.4)

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.set_xlim(0, 48.0)
    ax2.set_xlabel("Share of Full FLEURS ig_ng Utterances (%, N = 969)")
    ax2.set_title("(b) 100%-Coverage Error Taxonomy")

    fig.tight_layout(pad=1.0)
    save_fig(fig, "fig3_cascade_taxonomy_tier2")


# =============================================================================
# FIGURE 4: Physical Mobile Release-Mode Profiling (iPhone XS vs Galaxy A55)
# =============================================================================
def build_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.35), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Panel (a): Sustained Whisper Q5_1 Pass 1->4 latency drift
    passes = [1, 2, 3, 4]
    ios_p = [IOS["thermal_pass_progression_stt_mean_ms"][f"pass_{k}"] / 1000.0 for k in passes]
    and_p = [AND["thermal_pass_progression_stt_mean_ms"][f"pass_{k}"] / 1000.0 for k in passes]

    ax1.plot(passes, ios_p, "-o", color=CORAL, linewidth=2.1, markersize=6.5, label="iPhone XS (A12, 6c): +24.1%")
    ax1.plot(passes, and_p, "-s", color=TEAL, linewidth=2.1, markersize=6.5, label="Galaxy A55 (Exynos 1480, 8c): +4.0%")
    for px, iy, ay in zip(passes, ios_p, and_p):
        ax1.text(px, iy + 0.45, f"{iy:.2f}s", ha="center", fontsize=7.3, color=CORAL)
        ax1.text(px, ay - 0.95, f"{ay:.2f}s", ha="center", fontsize=7.3, color=TEAL)

    ax1.set_xticks(passes)
    ax1.set_xticklabels([f"Pass {k}" for k in passes])
    ax1.set_ylim(18.5, 31.2)
    ax1.set_ylabel("Mean Whisper Q5_1 Latency (s) ↓")
    ax1.set_title("(a) CPU Whisper Drift (96.7–98.7% of E2E)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (b): Bidirectional Full-INT8 NMT Throughput (tok/s)
    modes = ["ig→en\nGreedy (×1)", "ig→en\nBeam (×3)", "en→ig\nGreedy (×1)"]
    ios_tps = [
        IOS["summary"]["nmt_ig_en_greedy_tps"]["mean"],
        IOS["summary"]["nmt_ig_en_beam3_tps"]["mean"],
        IOS["summary"]["nmt_en_ig_greedy_tps"]["mean"],
    ]
    and_tps = [
        AND["summary"]["nmt_ig_en_greedy_tps"]["mean"],
        AND["summary"]["nmt_ig_en_beam3_tps"]["mean"],
        AND["summary"]["nmt_en_ig_greedy_tps"]["mean"],
    ]
    x = np.arange(len(modes))
    w = 0.34
    b1 = ax2.bar(x - w/2, ios_tps, w, label="iPhone XS (iOS --release)", color=NAVY)
    b2 = ax2.bar(x + w/2, and_tps, w, label="Galaxy A55 (Android --release)", color=TEAL)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.3)

    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.set_ylim(0, 54.0)
    ax2.set_ylabel("Decoding Throughput (tokens/s) ↑")
    ax2.set_title("(b) Full-INT8 ONNX NMT Throughput (2.4× A12 Lead)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.tight_layout(pad=1.0)
    save_fig(fig, "fig4_mobile_cross_platform")


# =============================================================================
# FIGURE 5: Native whisper.cpp Bottleneck Decomposition Waterfall (Galaxy A55)
# =============================================================================
def build_fig5():
    nat = json.load(open("research/benchmarks/mobile_android_galaxy_a55_native_whispercpp.json", encoding="utf-8"))
    cfgs = nat["clips_5_bundled_igbo"]["configs"]

    # Order from slowest native baseline down to sub-real-time optimized
    labels = [
        "Native ARMv8.0\n(-l auto, 2× enc)",
        "EchoLang Flutter\n(--release, -l auto)",
        "Native ARMv8.2\n(+dotprod/i8mm)",
        "ARMv8.2 + -l yo\n(1× enc pass)",
        "ARMv8.2 + -l yo\n+ -ac 512",
    ]
    # Re-order: [Native v8.0, Flutter, Native v8.2, v8.2 -l yo, v8.2 -l yo -ac 512]
    order = [cfgs[1], cfgs[0], cfgs[2], cfgs[3], cfgs[4]]
    totals_s = [c["total_mean_ms"] / 1000.0 for c in order]
    rtfs = [c["mean_rtf"] for c in order]
    enc_s = [(c["encode_mean_ms"] or 0.0) / 1000.0 for c in order]
    dec_other_s = [t - e if e > 0 else 0.0 for t, e in zip(totals_s, enc_s)]

    fig, ax = plt.subplots(figsize=(6.8, 3.35))
    x = np.arange(len(labels))
    w = 0.54

    for i in range(len(labels)):
        if enc_s[i] > 0:
            ax.bar(x[i], enc_s[i], w, color=NAVY if i < 4 else TEAL, label="Whisper Encoder" if i == 0 else "")
            ax.bar(x[i], dec_other_s[i], w, bottom=enc_s[i], color=AMBER, label="Decoder + Overhead" if i == 0 else "")
        else:
            ax.bar(x[i], totals_s[i], w, color=SLATE, alpha=0.85, label="Flutter E2E STT (Total)")

        badge = f"{totals_s[i]:.2f}s\n(RTF {rtfs[i]:.2f})"
        y_txt = totals_s[i] + 0.55 if i < 4 else 7.15
        ax.text(x[i], y_txt, badge, ha="center", va="bottom", fontsize=7.6,
                fontweight="bold" if i in (3, 4) else "normal",
                color=TEAL if i == 4 else NAVY,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85) if i == 4 else None)

    # Real-time threshold line (6.49 s mean clip duration = RTF 1.0)
    ax.axhline(6.494, color=CORAL, linestyle="--", linewidth=1.3, label="Real-Time Threshold (RTF = 1.0, 6.49 s)")
    ax.annotate("6.4× speedup\n(sub-real-time CPU!)", xy=(3.82, 4.3), xytext=(2.85, 19.8),
                ha="center", fontsize=8.0, color=TEAL, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.9)
    ax.set_ylim(0, 31.0)
    ax.set_ylabel("Mean STT Latency per Clip (s) ↓")
    ax.set_title("Samsung Galaxy A55 5G: Native whisper.cpp Bottleneck Decomposition (NCAIR1 Q5_1)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.5)
    fig.tight_layout(pad=0.8)
    save_fig(fig, "fig5_native_bottleneck_waterfall")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("✅ All 5 IEEE Access publication figures generated in", OUT_DIR)
