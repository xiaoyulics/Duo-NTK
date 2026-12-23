<div align="center">

# Beyond the Smoothness–Recall Paradox
### Dual-Regime Composable NTK Memory for Long-Context Transformers

**Xiaoyu Li**<sup>1</sup> · **Chiwun Yang**<sup>2</sup> · **Penghao Jiang**<sup>1</sup> · **Zheng Gao**<sup>1</sup> · **Jiaojiao Jiang**<sup>1</sup>

<sup>1</sup>University of New South Wales &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>City University of Hong Kong

[![Monograph PDF](https://img.shields.io/badge/Monograph-42p_PDF-173F5F?style=flat-square)](paper/main.pdf)
[![arXiv Source](https://img.shields.io/badge/arXiv-Submission_ZIP-A63A2B?style=flat-square)](duontk_arxiv_submission.zip)
[![Backbones](https://img.shields.io/badge/Backbones-Qwen2.5_%7C_Llama--3.1-1B6B61?style=flat-square)](#main-benchmarks-longbench--ruler-4k16k)
[![Regime](https://img.shields.io/badge/Regime-Training--Free_%7C_Closed--Form-5C626B?style=flat-square)](#how-duo-ntk-works)
[![Hardware](https://img.shields.io/badge/GPU-Single_16GB_T4-173F5F?style=flat-square)](#byte-exact-16k-memory--hbm-ledger)

[Overview](#overview) · [Why Static NTK Fails](#first-principles-diagnosis-why-static--pooled-operators-fail) · [How Duo-NTK Works](#how-duo-ntk-works) · [Main Benchmarks](#main-benchmarks-longbench--ruler-4k16k) · [16K Memory Ledger](#byte-exact-16k-memory--hbm-ledger) · [Quick Start](#quick-start--reproducibility) · [Repository Map](#repository-structure) · [Citation](#citation)

</div>

---

<p align="center">
  <img src="assets/fig0_duontk_architecture.png" width="96%" alt="Duo-NTK Dual-Regime Composable Memory Architecture"/>
</p>

## Overview

**Duo-NTK** (*Head-Specialized Dual-Regime Composable NTK Memory*) is a **training-free, closed-form** KV cache compression and modular prefix composition framework for RoPE-based Grouped-Query Attention (GQA) Transformers. Derived from a unified post-prefix attention reconstruction objective over the **exact partitioned Log-Sum-Exp (LSE) monoid**, Duo-NTK compiles `16K`-token prefixes in **9.9–22.3 seconds on a single 16GB GPU** without gradient backpropagation or custom CUDA kernels:

- **65% Diffuse Streaming Heads ($\mathcal{H}_{\mathrm{str}}$) $\rightarrow$ Zero KV Slots:** Compiled via batched $d \times d$ Cholesky ridge regression at post-prefix **Target-RoPE** positions into compact rank-$6$ operators governed by **closed-form 2D holdout Wiener shrinkage** ($\gamma_h^* = R^2 / (R^2 + \eta^2)$), occupying `< 0.90%` of Full KV memory across the entire Transformer.
- **35% Sparse Retrieval Heads ($\mathcal{H}_{\mathrm{ret}}$) $\rightarrow$ $2.64\times$ Concentrated Span Anchors + $\mathrm{Top}\text{-}k$ LSE Routing:** Freed memory concentrates un-averaged 5-gram **Nyström ridge-leverage** anchors onto factual copying heads ($D_1(\omega_j) \equiv 1$, zero RoPE phase cancellation), while decode-time $\mathrm{Top}\text{-}k$ chunk LSE routing bounds active per-token HBM traffic at $\mathcal{O}(\rho_{\mathrm{ret}} k a d)$ independently of total context length $M$.

| Dimension | Full KV (`1.0x`) | Static NTK (`EMNLP'25`) | Unrouted `8.0x` 2026 SOTA (`CapKV` / `CriticalKV` / `GRKV`) | **Duo-NTK (`8.0x`, Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient / Aux-LLM Training** | None | None | None | **None (Closed-form Cholesky/SVD)** |
| **LongBench 5-Task Avg (`Qwen2.5-7B`)** | `42.09` | `16.23` | `23.54 – 25.09` | **`32.45` (#1 across 12 methods)** |
| **LongBench 5-Task Avg (`Llama-3.1-8B`)** | `44.82` | `9.47` | `26.84 – 27.96` | **`34.99` (#1 across 12 methods)** |
| **16K RULER Recall (`Llama-3.1-8B`)** | `100.0%` | `0.0%` | `20.0% – 80.0%` | **`75.0%` (`k=2/4`) · `90.0%` (`k=8`, `100%` S-NIAH)** |
| **Active Decode KV Slots @ `16K`** | `16,242` | `96` *(0% recall)* | `2,030` *($\mathcal{O}(M)$ growth)* | **`227` (`k=2`) · `337` (`k=4`) · `557` (`k=8`)** |
| **Active Decode HBM Traffic @ `16K`** | `2,030.3 MB/tok` | `14.3 MB/tok` | `253.8 MB/tok` | **`28.3 – 69.6 MB/tok` (`29.2x–71.6x` $\downarrow$)** |

---

## First-Principles Diagnosis: Why Static & Pooled Operators Fail

<p align="center">
  <img src="assets/fig1_paradox_and_rope.png" width="94%" alt="Smoothness-Recall Paradox and RoPE Centroid Cancellation"/>
</p>

Scaling single-operator prefix linearization (`NTK-Attention`, Liang et al., EMNLP 2025) or post-RoPE token pooling to modern instruction-tuned LLMs exposes three formal obstacles proved in `Section 3.1` and verified symbolically in [`scripts/verify_duontk_theory.py`](scripts/verify_duontk_theory.py):

1. **Theorem 3.1 — The Smoothness–Recall Paradox:** Any static rank-$D_{\mathrm{eff}}$ prefix operator acts as a spectral low-pass value filter. As prefix length $M$ grows, diffuse queries average $\mathcal{O}(M)$ tokens toward the value centroid $\bar{v}$ and achieve $1 - \mathcal{O}(1/M)$ output cosine similarity (`0.9992` at $M=2048$), masking an irreducible subspace projection lower bound on sharp needle lookup:
   $$\mathcal{R}_{\mathrm{needle}}(Z) \ge \left(1 - \frac{D_{\mathrm{eff}}}{M - 1}\right)\mathrm{Var}_{\mathrm{cent}}(V),$$
   driving verbatim passkey recall to **`0.0%`** across `4K–16K`.
2. **Proposition 3.2 — RoPE Non-Commutativity & Dirichlet Cancellation:** Under $SO(2)^{d/2}$ Rotary Position Embeddings, token averaging fails to commute with position rotation ($[\mathrm{Avg}_m, \mathcal{R}_\tau] \neq 0$). Averaging $m$ contiguous post-RoPE keys multiplies rotary plane $j$ by the discrete Dirichlet kernel $D_m(\omega_j) = \left|\frac{\sin(m\omega_j/2)}{m\sin(\omega_j/2)}\right|$, destroying **`> 98%`** of high-frequency key energy at span $m = 256$ and biasing chunk $\mathrm{LSE}$ masses downward via Jensen's inequality.
3. **Proposition 3.4 — Out-of-Sample Streaming Variance & Closed-Form Wiener Gate:** Fitting finite-sample linear operators onto low-signal heads where estimation noise exceeds explainable variance ($\eta^2 > R^2$) inflates test risk above hard zeroing ($\mathcal{R}(1) > \mathcal{R}(0)$). Evaluating a closed-form $2 \times 2$ active-set quadratic solver (**Proposition B.2**) on strictly disjoint post-prefix Target-RoPE holdout queries $Q_{\mathrm{val}}$ recovers the minimax shrinkage factor $\gamma_h^* = \frac{R^2}{R^2 + \eta^2}$ without downstream task labels.

---

## How Duo-NTK Works

Duo-NTK partitions the persistent prefix $[0, M)$ into pinned boundary tokens $\mathcal{I}_{\mathrm{edge}} = [0, s) \cup [M - \tau_{\mathrm{tail}}, M)$ ($s=32, \tau_{\mathrm{tail}}=64$, retained in live FlashAttention) and $C$ modular middle chunks $\{\mathcal{I}_c\}_{c=1}^C$, operating over the exact abelian **Partitioned LSE Monoid** $(\mathbb{R}^d \times (\mathbb{R} \cup \{-\infty\}), \oplus)$:

$$(O_1, \ell_1) \oplus (O_2, \ell_2) = \left(\frac{e^{\ell_1} O_1 + e^{\ell_2} O_2}{e^{\ell_1} + e^{\ell_2}},\; \log(e^{\ell_1} + e^{\ell_2})\right).$$

### Unified Operator Quotient & Exact Backward Degenerations

Six major training-free KV compression paradigms emerge as exact boundary limits of Duo-NTK's three structural coordinates $(\rho_{\mathrm{ret}}, \gamma_h, k)$ (`Table 1` in the monograph):

| Compression Paradigm | Chunking $C$ | Retrieval Ratio $\rho_{\mathrm{ret}}$ | Streaming Gate $\gamma_h$ | Salience & Value Rule | Routing $k$ | Active Decode HBM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static NTK-Attention** *(EMNLP'25)* | $C = 1$ | $\rho_{\mathrm{ret}} = 0$ | $\gamma_h = 1$ | Intra-doc ridge $Z$ | $k = 1$ | $\mathcal{O}(D_{\mathrm{eff}} d)$ |
| **StreamingLLM** *(ICLR'24)* | $C \ge 1$ | $\rho_{\mathrm{ret}} = 0$ | $b_c^{(h)} \to -\infty$ | Sink + widened tail only | $k = 0$ | $\mathcal{O}((s+\tau_{\mathrm{tail}})d)$ |
| **Offline SnapKV** *(NeurIPS'24)* | $C = 1$ | $\rho_{\mathrm{ret}} = 1$ | N/A | Tail $\mathrm{Pool}_5$ (`1.0 / 0 / 0`) | $k = C$ | $\mathcal{O}(M d / \kappa_{\mathrm{comp}})$ |
| **CapKV** *(ICML'26)* | $C = 1$ | $\rho_{\mathrm{ret}} = 1$ | N/A | $W_O$ ridge leverage (`0 / 0 / 1.0`) | $k = C$ | $\mathcal{O}(M d / \kappa_{\mathrm{comp}})$ |
| **DuoAttention** *(ICLR'25)* | $C = 1$ | $\rho_{\mathrm{ret}} = 0.35$ | $b_c^{(h)} \to -\infty$ | Unrouted full/pruned $\mathcal{H}_{\mathrm{ret}}$ | $k = C$ | $\mathcal{O}(M d / \kappa_{\mathrm{comp}})$ |
| **GRKV** *(EMNLP'26)* | $C = 1$ | $\rho_{\mathrm{ret}} = 1$ | N/A | Woodbury ridge $V_{\mathrm{ret}} + \Delta V^*$ | $k = C$ | $\mathcal{O}(M d / \kappa_{\mathrm{comp}})$ |
| **Duo-NTK (Ours)** | $C \in [4, 32]$ | $\rho_{\mathrm{ret}} = 0.35$ | $\gamma_h^* = \frac{R^2}{R^2+\eta^2}$ | **Tail + Target-RoPE + $\hat{\ell}_{\mathrm{lev}}$** | **$\mathrm{Top}\text{-}k$** | **$\mathcal{O}(\rho_{\mathrm{ret}} k a d)$** |

---

## Main Benchmarks: LongBench & RULER (4K–16K)

<p align="center">
  <img src="assets/fig3_heads_and_longbench.png" width="96%" alt="Head Specialization, LongBench Macro-Averages, and 4K-16K Active Slot Scaling"/>
</p>

All twelve training-free baselines (`2023–2026`) and Duo-NTK are evaluated under **strictly matched floating-point memory budgets** ($\kappa_{\mathrm{comp}} = 8.0\times$, identical pinned sink $s=32$ and tail $\tau_{\mathrm{tail}}=64$, greedy decoding `temperature=0`) on `Qwen/Qwen2.5-7B-Instruct` ($H_{\mathrm{kv}}=4, G=7$) and `meta-llama/Llama-3.1-8B-Instruct` ($H_{\mathrm{kv}}=8, G=4$).

### 1. LongBench 5-Task Suite (`8.0x` Equal Memory + `5.0x` Hi-Fi)

| Method (`Venue`) | Comp. | `Qwen2.5-7B` Slots | `Qwen2.5-7B` Avg. | `Llama-3.1-8B` Slots | `Llama-3.1-8B` Qasper | `Llama-3.1-8B` Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full KV Cache *(Oracle)* | `1.0x` | `5,262` | `42.09` | `5,240` | `53.58` | `44.82` |
| Static NTK-Attention *(EMNLP'25)* | `32.6x` | `96` | `16.23` | `96` | `7.07` | `9.47` |
| StreamingLLM *(ICLR'24)* | `8.0x` | `658` | `22.04` | `655` | `27.18` | `24.19` |
| MeanPool KV | `8.0x` | `658` | `19.80` | `655` | `6.25` | `14.24` |
| H2O *(NeurIPS'23)* | `8.0x` | `662` | `26.00` | `655` | `24.94` | `33.05` |
| CaM *(ICML'24)* | `8.0x` | `662` | `26.09` | `655` | `32.18` | `29.15` |
| Offline SnapKV *(NeurIPS'24)* | `8.0x` | `658` | `22.56` | `655` | `24.63` | `29.12` |
| Offline PyramidKV *(arXiv'24)* | `8.0x` | `658` | `22.67` | `655` | `27.04` | `28.75` |
| Ada-KV *(arXiv'24)* | `8.0x` | `662` | `24.05` | `655` | `26.50` | `26.81` |
| DuoAttention *(ICLR'25)* | `8.0x` | `662` | `29.04` | `655` | `35.03` | `26.34` |
| **CapKV** *(ICML'26)* | `8.0x` | `662` | `25.09` | `655` | `27.85` | `26.84` |
| **CriticalKV** *(ICML'26)* | `8.0x` | `662` | `23.92` | `655` | `27.18` | `27.96` |
| **GRKV** *(EMNLP'26)* | `8.0x` | `662` | `23.54` | `655` | `27.47` | `27.77` |
| **Duo-NTK (Hybrid $\gamma=1$, Ours)** | `8.0x` | **`252`** | `27.05` | **`253`** | `36.85` | `29.25` |
| **Duo-NTK (Closed-Form Wiener $\gamma_h^*$, Ours)** | `8.0x` | **`252`** | `27.04` | **`253`** | **`46.92`** | `28.43` |
| **Duo-NTK (Shrunk $\gamma=0$, Ours)** | `8.0x` | **`252`** | **`32.45`** | **`253`** | `43.46` | **`34.99`** |
| **Duo-NTK (`5.0x` Hi-Fi, Ours)** | `5.0x` | `508` | **`33.59`** | `509` | **`49.92`** | **`39.52`** *(88.2% Oracle)* |

### 2. RULER Exact Needle & Multi-Key Retrieval (`4K / 8K / 16K`) & HBM Routing Pareto

<p align="center">
  <img src="assets/fig4_pareto_and_ablations.png" width="95%" alt="Decode-Time Top-k HBM Routing Pareto Frontier and Orthogonal Mechanism Ablations"/>
</p>

On `16K` RULER (`Meta-Llama-3.1-8B-Instruct`, same compiled `8.0x` `252.9 MB` cache vs. `2,030.2 MB` Full KV), varying the decode-time $\mathrm{Top}\text{-}k$ chunk budget without recompiling traces a clean latency/accuracy Pareto frontier:

| Method / Decode Routing Setting (`Llama-3.1-8B`, `16K`) | Persistent Cache | Active Slots / Head | Active HBM / Token | `16K` S-NIAH | `16K` MK-NIAH | `16K` RULER Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full KV Cache (`1.0x` Oracle) | `2,030.2 MB` | `16,242` | `2,030.25 MB/tok` | `100.0%` | `100.0%` | `100.0%` |
| Static NTK (`EMNLP'25`) / H2O / CaM | `253.8 MB` | `96 – 2,030` | `14.3 – 253.8 MB/tok` | `0.0%` | `0.0%` | `0.0%` |
| SnapKV / Ada-KV / StreamingLLM | `253.8 MB` | `2,030` | `253.75 MB/tok` | `20.0%` | `0.0%` | `10.0%` |
| CriticalKV *(ICML'26)* / GRKV *(EMNLP'26)* | `253.8 MB` | `2,030` | `253.75 MB/tok` | `40.0%` | `0.0%` | `20.0%` |
| CapKV *(ICML'26, unrouted)* | `253.8 MB` | `2,030` | `253.75 MB/tok` | `80.0%` | `80.0%` | `80.0%` |
| **Duo-NTK (`8.0x` Wiener $\gamma_h^*$, `k = 2`)** | **`252.9 MB`** | **`227` (`9.0x` $\downarrow$)** | **`28.34 MB/tok` (`71.6x` $\downarrow$)** | **`100.0%`** | `50.0%` | **`75.0%`** |
| **Duo-NTK (`8.0x` Wiener $\gamma_h^*$, `k = 4`, default)** | **`252.9 MB`** | **`337` (`6.0x` $\downarrow$)** | **`42.10 MB/tok` (`48.2x` $\downarrow$)** | **`100.0%`** | `50.0%` | **`75.0%`** |
| **Duo-NTK (`8.0x` Wiener $\gamma_h^*$, `k = 8`)** | **`252.9 MB`** | **`557` (`3.6x` $\downarrow$)** | **`69.61 MB/tok` (`29.2x` $\downarrow$)** | **`100.0%`** | **`80.0%`** | **`90.0%` (`+10%` vs CapKV)** |

### 3. Non-Accumulating Multi-Chunk Bound & $K = 64$ Multi-Module Scaling

<p align="center">
  <img src="assets/fig2_bound_and_scaling.png" width="94%" alt="Theorem 3.3 Non-Accumulating Error Bound and Multi-Cartridge Scaling"/>
</p>

- **Theorem 3.3 (`Figure 2a`):** Because partitioned LSE weights form a convex simplex $\sum_s w_s^*(q) = 1$, composing $C = 2 \dots 128$ approximate chunks bounds global attention error by $\varepsilon_O + 2(\tanh\varepsilon_\ell + \delta_k(q))V_{\max}$ **independently of chunk count $C$**, eliminating $\mathcal{O}(C\varepsilon)$ linear drift.
- **Multi-Cartridge Composition (`Figure 2b`):** Mounting $K = 4 \rightarrow 64$ pre-compiled document cartridges (`1,024` $\rightarrow$ `16,384` tokens on `Qwen2.5-1.5B-Instruct`) grows explicit KV decode latency linearly from `8.49 ms` to `87.89 ms` (`469.8 MB`), whereas Duo-NTK maintains flat **`29.2–30.3 ms`** latency across `48` routed slots (**`2.90x` speedup** and **`10.67x` VRAM reduction** at $K=64$).

---

## Byte-Exact 16K Memory & HBM Ledger

Worked float-by-float breakdown of a compiled `16K` RULER prefix ($M = 16{,}242$, $C = 32$ chunks of $m_c = 504$ tokens, effective pinned edge `114` slots) on `Meta-Llama-3.1-8B-Instruct` (`256` KV heads = `90` $\mathcal{H}_{\mathrm{ret}}$ + `166` $\mathcal{H}_{\mathrm{str}}$, rank $r_s = 6$) at `8.02x` total compression (`Appendix D.2`, `Table 15`):

| Storage Component (`Llama-3.1-8B`, $M = 16{,}242$) | Exact Float Formula | Stored Floats | FP16 Size | Cache Share |
| :--- | :--- | ---: | ---: | ---: |
| *Uncompressed Full KV Baseline (`1.0x`)* | $256 \times 2 \times 16{,}242 \times 128$ | `1,064,435,712` | `2,030.25 MB` | — |
| **1. Pinned Edge Cache** ($\mathcal{I}_{\mathrm{sink}} \cup \mathcal{I}_{\mathrm{tail}}$, all `256` heads) | $256 \times 2 \times 114 \times 128$ | `7,471,104` | `14.25 MB` | `5.63%` |
| **2. Streaming Wiener-NTK Operators** (`166` heads $\in \mathcal{H}_{\mathrm{str}}$) | $166 \times [32(2 \cdot 6 \cdot 128 + 256 + 1) + 130]$ | `9,545,996` | **`18.21 MB`** | **`7.19%`** *(0.90% of Full KV)* |
| **3. Retrieval Span Anchors** (`90` heads $\in \mathcal{H}_{\mathrm{ret}}$, $a = 157$) | $90 \times 32 \times 2 \times 157 \times 128$ | `115,752,960` | **`220.78 MB`** | **`87.18%`** *(31.15% density)* |
| **Total Compiled Duo-NTK Bank (`8.02x` exact)** | **Components 1 + 2 + 3** | **`132,770,060`** | **`253.24 MB`** | **`100.0%`** |

---

## Quick Start & Reproducibility

### 1. Environment Setup

```bash
pip install torch>=2.2.0 transformers>=4.45.0 datasets accelerate numpy scipy matplotlib rouge-score
```

### 2. Verify All Symbolic & Monte-Carlo Theorems (CPU, < 5 seconds)

Reproduces all exactness certificates (`< 1e-15` partitioned LSE monoid & RoPE Dirichlet identities) and multi-scale trajectories (`Tables 8–11`) into [`results/theory_verification.json`](results/theory_verification.json):

```bash
python3 scripts/verify_duontk_theory.py
```

### 3. Run Single-16GB-GPU Benchmarks (`Qwen2.5` & `Llama-3.1`)

```bash
# 1) Qwen2.5-1.5B 28-layer operator reconstruction, off-context KL_Drift, and K=4..64 scaling
python3 scripts/run_duontk_breakthrough.py

# 2) LongBench (5 tasks) + RULER (4K / 8K / 16K) on Qwen2.5-7B-Instruct & Llama-3.1-8B-Instruct
python3 scripts/scaleup_longbench_ruler.py
python3 scripts/scaleup_continue_ruler_llama.py

# 3) Targeted eviction/merging & 2026 SOTA baselines (H2O, CaM, Ada-KV, DuoAttention, CapKV'26, CriticalKV'26, GRKV'26)
python3 scripts/scaleup_extra_baselines.py
python3 scripts/scaleup_2026_baselines.py

# 4) Closed-form 2D holdout Wiener shrinkage, orthogonal ablations, and Top-k HBM Pareto sweep
python3 scripts/scaleup_first_principles_ablations.py
```

### 4. Regenerate Vector Figures & Compile the 42-Page Monograph

```bash
python3 scripts/generate_figures.py
python3 scripts/build_paper.py
```

---

## Repository Structure

```text
ntk_composable_memory/
├── assets/                                    # Retina PNG renders of all monograph figures
├── paper/
│   ├── main.tex                               # 42-page Swiss-editorial research monograph root
│   ├── main.pdf                               # Compiled monograph (0 Overfulls, 0 warnings)
│   ├── impeccable-mono.sty                    # Bespoke Swiss-humanist monograph style package
│   ├── preamble.tex / macros.tex / theorems.tex
│   ├── references.bib                         # 57 verified BibTeX entries (2017–2026)
│   ├── figures/                               # Publication vector PDFs (fig0 .. fig4)
│   └── sections/
│       ├── 0_abstract.tex .. 7_limitations.tex
│       ├── 9a_appendix_guide_notation.tex     # Reader's Guide, TikZ Proof-DAG, 32-row Notation Table
│       ├── 9b_appendix_proofs.tex             # Full proofs of Lemma B.1, Thms 3.1 & 3.3, Props 3.2, 3.4 & B.2
│       ├── 9c_appendix_baselines_backbones.tex# Qwen2.5 vs Llama-3.1 GQA specs & 13-method math taxonomy
│       ├── 9d_appendix_algorithms.tex         # Copy-pasteable Algorithms 1–2 & 16K byte-exact ledger
│       ├── 9e_appendix_exp_details.tex        # Chat splits, prompt templates & full ablation matrices
│       ├── 9g_appendix_related_work.tex       # Extended theoretical & systems survey (Appendix F)
│       └── 9f_appendix_open_problems.tex      # Formalized Open Problems G.1–G.4 (Appendix G)
├── results/
│   ├── theory_verification.json               # Symbolic & Monte-Carlo theorem trajectories
│   ├── ntk_route_a_results.json               # Qwen2.5-1.5B 28-layer reconstruction, safety & K=64 scaling
│   ├── duontk_scaleup_results.json            # Full 12-baseline LongBench & RULER (4K–16K) benchmarks
│   └── duontk_ablations_results.json          # Holdout Wiener, orthogonal ablations & Top-k HBM Pareto
├── scripts/
│   ├── verify_duontk_theory.py                # Exact numerical certificates for Theorems & Propositions
│   ├── scaleup_longbench_ruler.py             # Core LongBench + RULER GPU evaluation harness
│   ├── scaleup_extra_baselines.py             # H2O, CaM, Ada-KV, DuoAttention GPU evaluation
│   ├── scaleup_2026_baselines.py              # CapKV (ICML'26), CriticalKV (ICML'26), GRKV (EMNLP'26)
│   ├── scaleup_first_principles_ablations.py  # Closed-form 2D holdout Wiener & HBM routing Pareto sweep
│   ├── generate_figures.py                    # Publication vector plot generator
│   └── build_paper.py                         # Automated 4-step pdflatex + bibtex compiler
├── duontk_arxiv_submission.zip                # AutoTeX-verified arXiv upload archive
└── arxiv_submission_metadata.txt              # 7-bit ASCII (<1,920 chars) arXiv web-form metadata
```

---

## Citation

If you find **Duo-NTK**, our theoretical pathology bounds, or our 2023–2026 KV compression benchmark suite useful in your research, please cite:

```bibtex
@article{li2026duontk,
  title={Beyond the Smoothness--Recall Paradox: Dual-Regime Composable {NTK} Memory for Long-Context Transformers},
  author={Li, Xiaoyu and Yang, Chiwun and Jiang, Penghao and Gao, Zheng and Jiang, Jiaojiao},
  journal={arXiv preprint},
  year={2026}
}
```
