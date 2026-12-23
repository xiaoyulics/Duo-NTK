<p align="center">
  <img src="assets/duo-ntk.svg" width="100%" alt="Duo-NTK — KV cache compression for streaming and retrieval heads">
</p>

<h3 align="center">
  Beyond the Smoothness–&#8288;Recall&nbsp;Paradox<br>
  <sub>Dual-Regime Composable NTK Memory for Long&#8209;Context&nbsp;Transformers</sub>
</h3>

<p align="center">
  Xiaoyu Li<sup>1</sup> &nbsp;·&nbsp; Chiwun Yang<sup>2</sup> &nbsp;·&nbsp; Penghao Jiang<sup>1</sup> &nbsp;·&nbsp; Zheng Gao<sup>1</sup> &nbsp;·&nbsp; Jiaojiao Jiang<sup>1</sup><br>
  <sub><sup>1</sup> University&nbsp;of&nbsp;New&nbsp;South&nbsp;Wales &nbsp;&nbsp; <sup>2</sup>&nbsp;City&nbsp;University&nbsp;of&nbsp;Hong&nbsp;Kong</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.37426"><strong>arXiv</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2612.37426">PDF</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick&nbsp;start</a> &nbsp;·&nbsp;
  <a href="#citation">BibTeX</a>
</p>

---

**Duo-NTK** compresses the key–value cache of a reusable prefix without training. It uses low-rank operators for broad context and keeps individual keys and values for exact retrieval.

## Why two kinds of memory?

In a [synthetic test](results/theory_verification.json) with 2,048 tokens, a single static operator reached **0.9992 cosine similarity** on diffuse queries. On queries that asked for one specific value, the same operator scored **0% top-1 recall**.

Duo-NTK keeps the prefix boundaries intact and splits the middle into chunks. Two groups of heads share the memory budget.

- **Streaming heads (≈65%)** summarize each chunk with a low-rank operator. Held-out queries determine how much of its prediction to use.
- **Retrieval heads (≈35%)** keep selected token spans in their original form. At decode time, each head reads the top *k* chunks for the current query.

<details>
<summary><strong>Architecture and attention reconstruction</strong></summary>

![Duo-NTK compiles the middle of a prefix into streaming operators and retrieval anchors, then combines them with live attention.](assets/fig0_duontk_architecture.png)

The compiler fits streaming operators at the rotary positions where future queries will appear. Retrieval heads score neighboring tokens together but keep their keys separate, preserving positional information. At each step, log-sum-exp weights combine the chunk outputs with live attention.

[Method](paper/sections/3_theory_method.tex) · [Proofs](paper/sections/9b_appendix_proofs.tex) · [Algorithms and memory accounting](paper/sections/9d_appendix_algorithms.tex)

</details>

## Results

### LongBench

At **8× compression**, the shrunk variant (γ = 0) scored **32.45** on Qwen2.5-7B and **34.99** on Llama-3.1-8B. Across five tasks, it led the strongest baseline at that budget by 3.41 points on Qwen and 1.94 on Llama.

<picture>
  <source media="(max-width: 580px)" srcset="assets/longbench-mobile.svg">
  <img src="assets/longbench.svg" width="100%" alt="LongBench five-task averages. At 8× compression the best baseline scores 29.04 on Qwen and 33.05 on Llama. Full KV scores 42.09 and 44.82.">
</picture>

<details>
<summary><strong>All 12 baselines, Duo-NTK variants and evaluation settings</strong></summary>

Each score averages five tasks with 16 examples per task. Qasper, MultiFieldQA-en, HotpotQA and 2WikiMQA use token F1. GovReport uses ROUGE-L. The shrunk variant turns off the streaming correction. All rows use 8× compression unless marked otherwise.

| Method | Qwen | Llama |
| :--- | ---: | ---: |
| Full KV (1×) | 42.09 | 44.82 |
| Static NTK (≈33×) | 16.23 | 9.47 |
| StreamingLLM | 22.04 | 24.19 |
| MeanPool KV | 19.80 | 14.24 |
| H₂O | 26.00 | 33.05 |
| CaM | 26.09 | 29.15 |
| Offline SnapKV | 22.56 | 29.12 |
| Offline PyramidKV | 22.67 | 28.75 |
| Ada-KV | 24.05 | 26.81 |
| DuoAttention | 29.04 | 26.34 |
| CapKV | 25.09 | 26.84 |
| CriticalKV | 23.92 | 27.96 |
| GRKV | 23.54 | 27.77 |
| Duo-NTK · hybrid | 27.05 | 29.25 |
| Duo-NTK · Wiener | 27.04 | 28.43 |
| **Duo-NTK · shrunk** | **32.45** | **34.99** |
| Duo-NTK (5×) | 33.59 | 39.52 |

[Per-task scores](results/duontk_scaleup_results.json) · [Wiener and ablation scores](results/duontk_ablations_results.json) · [Evaluation protocol](paper/sections/9e_appendix_exp_details.tex)

</details>

### RULER at 16K

On Llama-3.1-8B, the Wiener variant reduced the average cache size from **2,030.2 MiB to 252.9 MiB**. Reading eight chunks instead of two raised two-key recall from **50% to 80%** without recompiling the prefix. Single-key recall held at 100% throughout.

| Chunks | Slots | Two keys | Mean recall |
| ---: | ---: | ---: | ---: |
| 2 | 227 | 50% | 75% |
| 4 | 337 | 50% | 75% |
| **8** | **557** | **80%** | **90%** |
| 16 | 997 | 80% | 90% |
| 32 | 1,877 | 70% | 85% |

The [routing experiment](results/duontk_ablations_results.json) uses five single-key and five two-key prompts. Each prompt scores the fraction of requested keys recovered. Slots are the mean number of active KV entries per head, rounded to the nearest integer.

<details>
<summary><strong>More figures and limits of the method</strong></summary>

**Why token averaging loses detail.** Averaging rotated keys can cancel high-frequency components, even when the original keys carry a strong signal.

![Diffuse similarity and exact recall diverge as prefixes grow. Longer pooling windows attenuate more rotary frequencies.](assets/fig1_paradox_and_rope.png)

**Scaling across documents.** Reusing a compiled prefix amortizes the initial prefill. With just a few short documents, routing overhead can outweigh the savings.

![Chunk composition error and measured decoding latency as the number of documents grows.](assets/fig2_bound_and_scaling.png)

**Head specialization.** The distribution of long-range attention guides the split between retrieval and streaming heads.

![Head scores, LongBench averages and active slots from 4K to 16K.](assets/fig3_heads_and_longbench.png)

**Routing limits.** Queries whose answers span many chunks may need a larger routing budget. In the same 16K sweep, Qwen2.5-7B averaged 35% recall at every tested value of *k*.

![Recall versus estimated KV traffic for both models, with component ablations.](assets/fig4_pareto_and_ablations.png)

[Scaling measurements](results/ntk_route_a_results.json) · [Limitations](paper/sections/7_limitations.tex)

</details>

## Quick start

Run the numerical experiments on a CPU with NumPy. No model download is needed.

```bash
git clone https://github.com/xiaoyulics/Duo-NTK.git
cd Duo-NTK
python3 -m pip install "numpy>=1.26"
python3 scripts/verify_duontk_theory.py
```

The script writes [theory_verification.json](results/theory_verification.json). Look for the row with `M=2048` to see the gap between diffuse similarity and exact recall.

<details>
<summary><strong>Test the compiler and run the GPU benchmarks</strong></summary>

Install the [experiment dependencies](requirements.txt) and test the Wiener solver and attention forward pass on a small CPU model.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/scaleup_first_principles_ablations.py --unit-test
```

The benchmark scripts target a CUDA runtime with a writable `/content` directory. The reported runs used a Tesla T4. The core benchmark writes `/content/duontk_scaleup_results.json`. The routing and ablation runs write `/content/duontk_ablations_results.json`.

```bash
python3 scripts/scaleup_longbench_ruler.py
DUONTK_TARGET_MODEL=qwen python3 scripts/scaleup_first_principles_ablations.py
DUONTK_TARGET_MODEL=llama python3 scripts/scaleup_first_principles_ablations.py
```

The [continuation script](scripts/scaleup_continue_ruler_llama.py) resumes partial runs and includes saved Qwen results. The [extra baselines](scripts/scaleup_extra_baselines.py) and [2026 baselines](scripts/scaleup_2026_baselines.py) extend the core checkpoint. Use an isolated runtime for the extra baselines because that script can clear cached Qwen weights.

</details>

<details>
<summary><strong>Rebuild the paper from the saved results</strong></summary>

With the Python dependencies, pdfLaTeX and BibTeX installed, run the following from the repository root.

```bash
python3 scripts/generate_figures.py
python3 scripts/build_paper.py
```

[LaTeX source](paper/main.tex) · [Compiled paper](paper/main.pdf) · [Result files](results/)

</details>

## Citation

[arXiv:2612.37426](https://arxiv.org/abs/2612.37426) &nbsp;·&nbsp; [Export BibTeX](https://arxiv.org/bibtex/2612.37426)

```bibtex
@misc{li2026smoothnessrecallparadoxdualregimecomposable,
  title         = {Beyond the Smoothness-Recall Paradox: Dual-Regime Composable
                   {NTK} Memory for Long-Context Transformers},
  author        = {Xiaoyu Li and Chiwun Yang and Penghao Jiang and
                   Zheng Gao and Jiaojiao Jiang},
  year          = {2026},
  eprint        = {2612.37426},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.37426}
}
```
