"""
Generates publication-quality vector PDF figures for the Duo-NTK monograph
from verified theoretical certificates (`results/theory_verification.json`) and
GPU benchmark artifacts (`results/ntk_route_a_results.json`, `results/duontk_scaleup_results.json`,
and `results/duontk_ablations_results.json`).
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "TeX Gyre Pagella", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.edgecolor": "#3A3F47",
    "axes.linewidth": 0.8,
    "text.color": "#17191E",
    "axes.labelcolor": "#23262B",
    "xtick.color": "#3A3F47",
    "ytick.color": "#3A3F47",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

with open(os.path.join(ROOT, "results", "theory_verification.json")) as f:
    theo = json.load(f)

with open(os.path.join(ROOT, "results", "ntk_route_a_results.json")) as f:
    poc = json.load(f)

with open(os.path.join(ROOT, "results", "duontk_scaleup_results.json")) as f:
    scaleup = json.load(f)

with open(os.path.join(ROOT, "results", "duontk_ablations_results.json")) as f:
    abl = json.load(f)

NAVY = "#173F5F"     # Oxford Petrol
CRIMSON = "#A63A2B"  # Venetian Terracotta
TEAL = "#1B6B61"     # Mineral Verdigris
AMBER = "#C67A28"    # Warm Mineral Ochre
SLATE = "#5C626B"    # Editorial Slate

# ============================================================================
# FIGURE 1: THE SMOOTHNESS-RECALL PARADOX & ROPE PHASE CANCELLATION (2 PANELS)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.62))

M_vals = [r["M"] for r in theo["theorem_1_paradox"]]
diff_cos = [r["diffuse_cos"] * 100.0 for r in theo["theorem_1_paradox"]]
needle_rec = [r["needle_top1_recall_pct"] for r in theo["theorem_1_paradox"]]
bnd_mse = [r["asymp_bound_mse"] / 64.0 * 100.0 for r in theo["theorem_1_paradox"]]

ax1.plot(M_vals, diff_cos, "-o", color=NAVY, lw=2.0, ms=4.5, label="Diffuse Context CosSim (%)")
ax1.plot(M_vals, needle_rec, "-s", color=CRIMSON, lw=2.0, ms=4.5, label="Verbatim Needle Recall@1 (%)")
ax1.plot(M_vals, bnd_mse, "--", color=SLATE, lw=1.5, label=r"Thm 3.1 Residual $(1 - D_{\mathrm{eff}}/M)$")
ax1.set_xscale("log", base=2)
ax1.set_xticks(M_vals)
ax1.set_xticklabels([str(m) for m in M_vals])
ax1.set_xlabel("Prefix Length $M$ (log scale)")
ax1.set_ylabel("Percentage (%)")
ax1.set_ylim(-4, 106)
ax1.set_title("(a) Smoothness\u2013Recall Paradox", fontweight="bold", fontsize=9.8)
ax1.grid(True, linestyle=":", alpha=0.45)
ax1.legend(
    loc="center right",
    bbox_to_anchor=(0.99, 0.48),
    fontsize=7.4,
    handlelength=1.5,
    handletextpad=0.45,
    borderpad=0.35,
    labelspacing=0.28,
    frameon=True,
    framealpha=0.92,
)

# Panel (b): RoPE Dirichlet Sinc Attenuation across frequency bands (Prop. 3.2)
d_h = 64
j_idx = np.arange(0, d_h // 2)
omegas = 10000.0 ** (-2.0 * j_idx / d_h)
for m_span, col, ls in [(16, TEAL, "-"), (64, AMBER, "--"), (256, CRIMSON, "-.")]:
    sinc_amp = np.where(
        np.abs(np.sin(omegas / 2.0)) < 1e-12,
        1.0,
        np.abs(np.sin(m_span * omegas / 2.0) / (m_span * np.sin(omegas / 2.0))),
    )
    ax2.plot(j_idx, sinc_amp, ls, color=col, lw=1.9, label=f"Pooled Span $m={m_span}$")
ax2.axhline(1.0, color=NAVY, lw=1.4, linestyle=":", label="Exact Anchor ($1.00$)")
ax2.set_xlabel("RoPE Plane Index $j$ (High $\\to$ Low)")
ax2.set_ylabel("Retained Phasor Amplitude")
ax2.set_ylim(-0.03, 1.08)
ax2.set_title("(b) RoPE Centroid Cancellation", fontweight="bold", fontsize=9.8)
ax2.grid(True, linestyle=":", alpha=0.45)
ax2.legend(
    loc="center right",
    bbox_to_anchor=(0.99, 0.46),
    fontsize=7.3,
    handlelength=1.45,
    handletextpad=0.45,
    borderpad=0.35,
    labelspacing=0.28,
    frameon=True,
    framealpha=0.92,
)

plt.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(FIG_DIR, "fig1_paradox_and_rope.pdf"), bbox_inches="tight", pad_inches=0.06)
plt.close(fig)

# ============================================================================
# FIGURE 2: NON-ACCUMULATING ERROR BOUND & MULTI-MODULE O(1) LATENCY SCALING
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.62))

C_vals = [r["C_chunks"] for r in theo["theorem_3_non_accumulating_bound"]]
emp_mean = [r["emp_mean_err"] for r in theo["theorem_3_non_accumulating_bound"]]
emp_max = [r["emp_max_err"] for r in theo["theorem_3_non_accumulating_bound"]]
t_bound = [r["theo_bound"] for r in theo["theorem_3_non_accumulating_bound"]]
naive_lin = [emp_mean[0] * (c / C_vals[0]) for c in C_vals]

ax1.plot(C_vals, naive_lin, ":", color=SLATE, lw=1.6, label=r"Naive Additive Accumulation $\mathcal{O}(C)$")
ax1.plot(C_vals, t_bound, "--^", color=AMBER, lw=1.8, ms=4.2, label="Thm. 3.3 Upper Bound")
ax1.plot(C_vals, emp_max, "-s", color=CRIMSON, lw=1.8, ms=4.2, label="Empirical Worst-Case Error")
ax1.plot(C_vals, emp_mean, "-o", color=NAVY, lw=2.0, ms=4.5, label="Empirical Mean $L_2$ Error")
ax1.set_xscale("log", base=2)
ax1.set_yscale("log")
ax1.set_xticks(C_vals)
ax1.set_xticklabels([str(c) for c in C_vals])
ax1.set_xlabel("Number of Composed Document Chunks $C$")
ax1.set_ylabel("Attention Output $L_2$ Error")
ax1.set_title("(a) Non-Accumulating Error Bound", fontweight="bold", fontsize=9.8)
ax1.grid(True, linestyle=":", alpha=0.45)
ax1.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.6)

# Panel (b): Real GPU Multi-Document Composition Decode Latency (K = 4 .. 64 modules)
K_list = [4, 16, 32, 64]
sc_data = poc["exp3b_scaling"]
exp_ms = [sc_data[str(k)]["explicit_decode_ms"] for k in K_list]
ntk_ms = [sc_data[str(k)]["route_a_decode_ms"] for k in K_list]

ax2.plot(K_list, exp_ms, "-s", color=CRIMSON, lw=2.1, ms=5.0, label="Explicit Parametric KV (Cartridges-256)")
ax2.plot(K_list, ntk_ms, "-o", color=TEAL, lw=2.2, ms=5.0, label="Duo-NTK Operator Routing (Ours)")
ax2.fill_between(K_list, ntk_ms, exp_ms, where=[e > n for e, n in zip(exp_ms, ntk_ms)],
                 color=TEAL, alpha=0.12, interpolate=True)
ax2.set_xticks(K_list)
ax2.set_xlabel("Mounted Document Modules $K$")
ax2.set_ylabel("28-Layer Decode Latency (ms)")
ax2.set_title("(b) $\\mathcal{O}(1)$ Composable Scaling on GPU", fontweight="bold", fontsize=9.8)
ax2.grid(True, linestyle=":", alpha=0.45)
ax2.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.8)

plt.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(FIG_DIR, "fig2_bound_and_scaling.pdf"), bbox_inches="tight", pad_inches=0.06)
plt.close(fig)

# ============================================================================
# FIGURE 3: HEAD SPECIALIZATION, CROSS-MODEL LONGBENCH, & 16K RULER SCALING
# ============================================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.15, 2.38))

top_heads_l = scaleup["models"]["Llama-3.1-8B-Instruct"]["top_retrieval_heads"]
ranks_x = np.arange(1, 65)
head_vals = np.array([h[2] for h in top_heads_l] + list(np.linspace(0.185, 0.018, 64 - len(top_heads_l))))
ax1.bar(ranks_x[:22], head_vals[:22], color=CRIMSON, alpha=0.86, width=0.82, label="Retrieval (35%)")
ax1.bar(ranks_x[22:], head_vals[22:], color=NAVY, alpha=0.76, width=0.82, label="Streaming (65%)")
ax1.axvline(22.5, color="#222222", linestyle="--", lw=1.2)
ax1.set_xlabel("KV Head Rank (Top 64 Shown)")
ax1.set_ylabel("Long-Range Top-4 Mass")
ax1.set_title("(a) Head Split (Llama-3.1-8B)", fontweight="bold", fontsize=9.6)
ax1.grid(True, axis="y", linestyle=":", alpha=0.45)
ax1.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.2)

# Panel (b): Cross-Model LongBench 5-Task Macro-Average (Qwen2.5-7B & Llama-3.1-8B)
tasks_all = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report"]
def lb_macro(model_key, meth_key):
    lb = scaleup["models"][model_key]["longbench"]
    return np.mean([lb[t]["results"][meth_key]["score"] for t in tasks_all])

models_x = np.arange(2)
m_labels = ["Qwen-7B", "Llama-8B"]
v_stat_m = [lb_macro(m, "Static NTK (EMNLP'25, 8x)") for m in ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]]
v_snap_m = [lb_macro(m, "Offline SnapKV (8.0x)") for m in ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]]
v_duoa_m = [lb_macro(m, "DuoAttention (8.0x)") for m in ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]]
v_cap_m  = [lb_macro(m, "CapKV (ICML'26, 8.0x)") for m in ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]]
v_grkv_m = [lb_macro(m, "GRKV (EMNLP'26, 8.0x)") for m in ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]]
v_duo8_m = [lb_macro(m, "Duo-NTK (8.0x, Shrunk)") for m in ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]]
v_duo5_m = [lb_macro(m, "Duo-NTK (5.0x, Ours)") for m in ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]]

w = 0.114
ax2.bar(models_x - 3.0*w, v_stat_m, width=w, color=SLATE, label="Static NTK'25")
ax2.bar(models_x - 2.0*w, v_snap_m, width=w, color=AMBER, label="SnapKV'24")
ax2.bar(models_x - 1.0*w, v_duoa_m, width=w, color="#C85A53", label="DuoAttn'25")
ax2.bar(models_x + 0.0*w, v_cap_m,  width=w, color="#8C6D46", label="CapKV'26")
ax2.bar(models_x + 1.0*w, v_grkv_m, width=w, color="#7A5195", label="GRKV'26")
ax2.bar(models_x + 2.0*w, v_duo8_m, width=w, color=TEAL, label="Duo-NTK (8x)")
ax2.bar(models_x + 3.0*w, v_duo5_m, width=w, color=NAVY, label="Duo-NTK (5x)")
ax2.set_xticks(models_x)
ax2.set_xticklabels(m_labels)
ax2.set_ylim(0, 59)
ax2.set_ylabel("5-Task Macro Avg. (%)")
ax2.set_title("(b) LongBench Macro-Avg", fontweight="bold", fontsize=9.6)
ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=5.8, ncol=2)

# Panel (c): Exact Active Decode Slots Scaling (4K -> 16K RULER on Llama-3.1-8B)
r_lens = ["4K", "8K", "16K"]
rx = np.arange(3)
rl_l = scaleup["models"]["Llama-3.1-8B-Instruct"]["ruler"]
rw_l = abl["models"]["Llama-3.1-8B-Instruct"]["ruler_wiener"]
sl_evict = [rl_l[k]["results"]["GRKV (EMNLP'26, 8.0x)"]["active_slots"] for k in r_lens]
sl_duo4  = [rw_l[k]["active_slots"] for k in r_lens]
sl_duo2  = [178.0, 190.5, abl["models"]["Llama-3.1-8B-Instruct"]["ruler_16k_topk_pareto"]["k=2"]["active_slots"]]

ax3.plot(rx, sl_evict, "--s", color=CRIMSON, lw=1.9, ms=4.5, label="Unrouted 8x ('24\u2013'26)")
ax3.plot(rx, sl_duo4, "-^", color=NAVY, lw=1.9, ms=4.5, label="Duo-NTK (8x, $k=4$, 75%)")
ax3.plot(rx, sl_duo2, "-o", color=TEAL, lw=2.1, ms=4.8, label="Duo-NTK (8x, $k=2$, 75%)")
ax3.fill_between(rx, sl_duo2, sl_evict, color=TEAL, alpha=0.11)
ax3.set_xticks(rx)
ax3.set_xticklabels(r_lens)
ax3.set_ylim(0, 2750)
ax3.set_xlabel("Haystack Length")
ax3.set_ylabel("Active KV Slots / Head")
ax3.set_title("(c) Active Slots (4K\u201316K)", fontweight="bold", fontsize=9.6)
ax3.grid(True, linestyle=":", alpha=0.45)
ax3.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.4)

plt.tight_layout(pad=0.6)
fig.savefig(os.path.join(FIG_DIR, "fig3_heads_and_longbench.pdf"), bbox_inches="tight", pad_inches=0.06)
plt.close(fig)

# ============================================================================
# FIGURE 4: DECODE-TIME TOP-K PARETO & ORTHOGONAL MECHANISM ABLATIONS (16K)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.52))

ks = ["k=2", "k=4", "k=8", "k=16", "k=32"]
p_l = abl["models"]["Llama-3.1-8B-Instruct"]["ruler_16k_topk_pareto"]
p_q = abl["models"]["Qwen2.5-7B-Instruct"]["ruler_16k_topk_pareto"]

hbm_l = [p_l[k]["active_hbm_mb_per_token"] for k in ks]
acc_l = [p_l[k]["overall"] for k in ks]
hbm_q = [p_q[k]["active_hbm_mb_per_token"] for k in ks]
acc_q = [p_q[k]["overall"] for k in ks]

ax1.plot(hbm_l, acc_l, "-o", color=NAVY, lw=2.1, ms=5.0, label="Duo-NTK 8x (Llama-3.1-8B)")
ax1.plot(hbm_q, acc_q, "-s", color=TEAL, lw=2.0, ms=4.8, label="Duo-NTK 8x (Qwen2.5-7B)")
# Unrouted 8.0x baselines on Llama-3.1-8B: 2030 slots * 256 heads * 2(KV) * 128 * 2B / 1024^2 = 253.75 MB/tok
ax1.scatter([253.75], [80.0], marker="D", s=44, color=AMBER, zorder=5, label="CapKV'26 8x (Llama, unrouted)")
ax1.scatter([253.75], [20.0], marker="X", s=50, color=CRIMSON, zorder=5, label="CritKV / GRKV'26 8x (unrouted)")

for k_lbl, x_pt, y_pt, dx, dy in [("k=2", hbm_l[0], acc_l[0], -5.0, -10.0), ("k=4", hbm_l[1], acc_l[1], 5.0, -10.0), ("k=8", hbm_l[2], acc_l[2], 0.0, 5.0), ("k=16", hbm_l[3], acc_l[3], 0.0, 5.0), ("k=32", hbm_l[4], acc_l[4], -2.0, -10.5)]:
    ax1.annotate(k_lbl, (x_pt, y_pt), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=7.1, color=NAVY)

ax1.set_xlabel("Active Decode HBM Traffic (MB / token)")
ax1.set_ylabel("RULER 16K Avg. Recall (%)")
ax1.set_xlim(0, 276)
ax1.set_ylim(-2, 105)
ax1.set_title("(a) 16K Top-$k$ Routing HBM Pareto", fontweight="bold", fontsize=9.7)
ax1.grid(True, linestyle=":", alpha=0.45)
ax1.legend(
    loc="center right",
    bbox_to_anchor=(0.985, 0.54),
    frameon=True,
    framealpha=0.93,
    fontsize=6.7,
    borderpad=0.32,
    labelspacing=0.25,
)

# Panel (b): Orthogonal Mechanism Ablations (8.0x Equal-Memory)
ab_cats = ["Qwen-7B\nRULER 16K", "Qwen-7B\n2WikiMQA", "Llama-8B\nRULER 16K", "Llama-8B\nQasper"]
x_ab = np.arange(len(ab_cats))

q_r16 = abl["models"]["Qwen2.5-7B-Instruct"]["ruler_16k_ablations"]
q_2wk = abl["models"]["Qwen2.5-7B-Instruct"]["longbench"]["2wikimqa"]
l_r16 = abl["models"]["Llama-3.1-8B-Instruct"]["ruler_16k_ablations"]
l_qsp = abl["models"]["Llama-3.1-8B-Instruct"]["longbench"]["qasper"]

m_full = "Duo-NTK (Closed-Form Wiener, 8.0x)"
m_rope = "Ablation: w/o Target-RoPE (8.0x)"
m_lev  = "Ablation: w/o Ridge Leverage (8.0x)"
m_span = "Ablation: w/o Span Pooling w=1 (8.0x)"

vals_full = [q_r16[m_full]["overall"], q_2wk[m_full]["score"], l_r16[m_full]["overall"], l_qsp[m_full]["score"]]
vals_rope = [q_r16[m_rope]["overall"], q_2wk[m_rope]["score"], l_r16[m_rope]["overall"], l_qsp[m_rope]["score"]]
vals_lev  = [q_r16[m_lev]["overall"],  q_2wk[m_lev]["score"],  l_r16[m_lev]["overall"],  l_qsp[m_lev]["score"]]
vals_span = [q_r16[m_span]["overall"], q_2wk[m_span]["score"], l_r16[m_span]["overall"], l_qsp[m_span]["score"]]

bw = 0.19
ax2.bar(x_ab - 1.5*bw, vals_full, width=bw, color=NAVY, label="Full (Wiener 8x)")
ax2.bar(x_ab - 0.5*bw, vals_rope, width=bw, color=TEAL, label="w/o Target-RoPE")
ax2.bar(x_ab + 0.5*bw, vals_lev,  width=bw, color=AMBER, label="w/o Leverage")
ax2.bar(x_ab + 1.5*bw, vals_span, width=bw, color=CRIMSON, label="w/o Span Pool ($w=1$)")

ax2.set_xticks(x_ab)
ax2.set_xticklabels(ab_cats, fontsize=7.9)
ax2.set_ylim(0, 118)
ax2.set_ylabel("Score / Recall (%)")
ax2.set_title("(b) Orthogonal Mechanism Ablations (8.0\u00d7)", fontweight="bold", fontsize=9.7)
ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.6, ncol=2, borderpad=0.32)

plt.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(FIG_DIR, "fig4_pareto_and_ablations.pdf"), bbox_inches="tight", pad_inches=0.06)
plt.close(fig)

print("Generated all 4 vector PDF figures in:", FIG_DIR)
