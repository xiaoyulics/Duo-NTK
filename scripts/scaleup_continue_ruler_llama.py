"""
Fast, 16K-OOM-Proof Continuation Suite for Duo-NTK Main Conference Experiments:
  1. Pre-seeds the already-verified Qwen2.5-7B-Instruct 5-task LongBench results.
  2. Runs Qwen2.5-7B-Instruct on RULER (4K, 8K, 16K: S-NIAH & MK-NIAH) with chunked 4096-tok prefill
     and zero-CPU-OOM boundary-sliced query hooks (<200MB RAM vs 4.3GB!).
  3. Runs Meta-Llama-3.1-8B-Instruct across ALL 5 LongBench tasks + RULER (4K, 8K, 16K),
     reporting both Duo-NTK (8.0x, Hybrid gamma=1), Duo-NTK (8.0x, Shrunk gamma=0), and Duo-NTK (5.0x).
Saves incremental checkpoints after EVERY single task/length to `/content/duontk_scaleup_results.json`.
"""

import os
import re
import gc
import sys
import time
import json
import math
import string
import random
import zipfile
import urllib.request
from collections import Counter

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

RESULTS_PATH = "/content/duontk_scaleup_results.json"
LB_DIR = "/content/longbench_data"

# Pre-seeded verified Qwen2.5-7B-Instruct LongBench results from Stage-2 Part 1 run
PRE_SEEDED_QWEN7B_LB = {
    "qasper": {
        "metric": "F1", "n_docs": 16, "avg_tokens": 4520,
        "results": {
            "Full KV (1.0x)": {"score": 42.60, "avg_compression": 1.00, "avg_active_slots": 4520.1},
            "Static NTK (EMNLP'25, 8x)": {"score": 6.25, "avg_compression": 28.07, "avg_active_slots": 96.0},
            "StreamingLLM (8.0x)": {"score": 17.28, "avg_compression": 8.00, "avg_active_slots": 564.9},
            "MeanPool KV (8.0x)": {"score": 12.50, "avg_compression": 8.00, "avg_active_slots": 564.9},
            "Offline SnapKV (8.0x)": {"score": 19.96, "avg_compression": 8.00, "avg_active_slots": 564.9},
            "Offline PyramidKV (8.0x)": {"score": 17.99, "avg_compression": 8.00, "avg_active_slots": 564.9},
            "Duo-NTK (8.0x, Ours)": {"score": 10.64, "avg_compression": 8.02, "avg_active_slots": 137.4},
            "Duo-NTK (8.0x, Shrunk)": {"score": 18.79, "avg_compression": 8.02, "avg_active_slots": 137.4},
            "Duo-NTK (5.0x, Ours)": {"score": 23.08, "avg_compression": 5.01, "avg_active_slots": 362.1},
            "Ablation: Duo-NTK w/o Streaming NTK (8.0x)": {"score": 18.79, "avg_compression": 8.02, "avg_active_slots": 137.4},
            "Ablation: Uniform All-Head NTK (8.0x)": {"score": 12.50, "avg_compression": 8.08, "avg_active_slots": 100.6},
        },
    },
    "multifieldqa_en": {
        "metric": "F1", "n_docs": 16, "avg_tokens": 4370,
        "results": {
            "Full KV (1.0x)": {"score": 50.62, "avg_compression": 1.00, "avg_active_slots": 4370.6},
            "Static NTK (EMNLP'25, 8x)": {"score": 24.36, "avg_compression": 27.15, "avg_active_slots": 96.0},
            "StreamingLLM (8.0x)": {"score": 25.18, "avg_compression": 8.00, "avg_active_slots": 546.4},
            "MeanPool KV (8.0x)": {"score": 21.36, "avg_compression": 8.00, "avg_active_slots": 546.4},
            "Offline SnapKV (8.0x)": {"score": 26.81, "avg_compression": 8.00, "avg_active_slots": 546.4},
            "Offline PyramidKV (8.0x)": {"score": 25.96, "avg_compression": 8.00, "avg_active_slots": 546.4},
            "Duo-NTK (8.0x, Ours)": {"score": 28.47, "avg_compression": 8.02, "avg_active_slots": 135.8},
            "Duo-NTK (8.0x, Shrunk)": {"score": 32.64, "avg_compression": 8.02, "avg_active_slots": 135.8},
            "Duo-NTK (5.0x, Ours)": {"score": 33.05, "avg_compression": 5.01, "avg_active_slots": 359.9},
            "Ablation: Duo-NTK w/o Streaming NTK (8.0x)": {"score": 32.64, "avg_compression": 8.02, "avg_active_slots": 135.8},
            "Ablation: Uniform All-Head NTK (8.0x)": {"score": 25.25, "avg_compression": 8.11, "avg_active_slots": 99.6},
        },
    },
    "hotpotqa": {
        "metric": "F1", "n_docs": 16, "avg_tokens": 5870,
        "results": {
            "Full KV (1.0x)": {"score": 54.17, "avg_compression": 1.00, "avg_active_slots": 5870.4},
            "Static NTK (EMNLP'25, 8x)": {"score": 25.38, "avg_compression": 36.46, "avg_active_slots": 96.0},
            "StreamingLLM (8.0x)": {"score": 37.50, "avg_compression": 8.00, "avg_active_slots": 733.8},
            "MeanPool KV (8.0x)": {"score": 32.76, "avg_compression": 8.00, "avg_active_slots": 733.8},
            "Offline SnapKV (8.0x)": {"score": 25.00, "avg_compression": 8.00, "avg_active_slots": 733.8},
            "Offline PyramidKV (8.0x)": {"score": 31.25, "avg_compression": 8.00, "avg_active_slots": 733.8},
            "Duo-NTK (8.0x, Ours)": {"score": 41.67, "avg_compression": 8.01, "avg_active_slots": 141.1},
            "Duo-NTK (8.0x, Shrunk)": {"score": 54.17, "avg_compression": 8.01, "avg_active_slots": 141.1},
            "Duo-NTK (5.0x, Ours)": {"score": 56.25, "avg_compression": 5.00, "avg_active_slots": 429.9},
            "Ablation: Duo-NTK w/o Streaming NTK (8.0x)": {"score": 54.17, "avg_compression": 8.01, "avg_active_slots": 141.1},
            "Ablation: Uniform All-Head NTK (8.0x)": {"score": 26.06, "avg_compression": 8.14, "avg_active_slots": 101.1},
        },
    },
    "2wikimqa": {
        "metric": "F1", "n_docs": 16, "avg_tokens": 5688,
        "results": {
            "Full KV (1.0x)": {"score": 51.26, "avg_compression": 1.00, "avg_active_slots": 5688.5},
            "Static NTK (EMNLP'25, 8x)": {"score": 16.24, "avg_compression": 35.33, "avg_active_slots": 96.0},
            "StreamingLLM (8.0x)": {"score": 20.30, "avg_compression": 8.00, "avg_active_slots": 711.1},
            "MeanPool KV (8.0x)": {"score": 23.61, "avg_compression": 8.00, "avg_active_slots": 711.1},
            "Offline SnapKV (8.0x)": {"score": 30.94, "avg_compression": 8.00, "avg_active_slots": 711.1},
            "Offline PyramidKV (8.0x)": {"score": 28.12, "avg_compression": 8.00, "avg_active_slots": 711.1},
            "Duo-NTK (8.0x, Ours)": {"score": 42.88, "avg_compression": 8.01, "avg_active_slots": 140.0},
            "Duo-NTK (8.0x, Shrunk)": {"score": 44.62, "avg_compression": 8.01, "avg_active_slots": 140.0},
            "Duo-NTK (5.0x, Ours)": {"score": 43.92, "avg_compression": 5.01, "avg_active_slots": 415.0},
            "Ablation: Duo-NTK w/o Streaming NTK (8.0x)": {"score": 44.62, "avg_compression": 8.01, "avg_active_slots": 140.0},
            "Ablation: Uniform All-Head NTK (8.0x)": {"score": 16.56, "avg_compression": 8.12, "avg_active_slots": 100.2},
        },
    },
    "gov_report": {
        "metric": "ROUGE-L", "n_docs": 16, "avg_tokens": 5859,
        "results": {
            "Full KV (1.0x)": {"score": 11.80, "avg_compression": 1.00, "avg_active_slots": 5859.6},
            "Static NTK (EMNLP'25, 8x)": {"score": 8.90, "avg_compression": 36.39, "avg_active_slots": 96.0},
            "StreamingLLM (8.0x)": {"score": 9.95, "avg_compression": 8.00, "avg_active_slots": 732.4},
            "MeanPool KV (8.0x)": {"score": 8.78, "avg_compression": 8.00, "avg_active_slots": 732.4},
            "Offline SnapKV (8.0x)": {"score": 10.10, "avg_compression": 8.00, "avg_active_slots": 732.4},
            "Offline PyramidKV (8.0x)": {"score": 10.04, "avg_compression": 8.00, "avg_active_slots": 732.4},
            "Duo-NTK (8.0x, Ours)": {"score": 11.59, "avg_compression": 8.01, "avg_active_slots": 140.7},
            "Duo-NTK (8.0x, Shrunk)": {"score": 12.03, "avg_compression": 8.01, "avg_active_slots": 140.7},
            "Duo-NTK (5.0x, Ours)": {"score": 11.63, "avg_compression": 5.00, "avg_active_slots": 431.8},
            "Ablation: Duo-NTK w/o Streaming NTK (8.0x)": {"score": 12.03, "avg_compression": 8.01, "avg_active_slots": 140.7},
            "Ablation: Uniform All-Head NTK (8.0x)": {"score": 10.41, "avg_compression": 8.15, "avg_active_slots": 101.1},
        },
    },
}


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1_score(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return float(pred_tokens == gt_tokens)
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def rouge_l_score(prediction, ground_truth):
    pred_toks = normalize_answer(prediction).split()[:512]
    gt_toks = normalize_answer(ground_truth).split()[:512]
    if not pred_toks or not gt_toks:
        return 0.0
    m, n = len(pred_toks), len(gt_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        pi = pred_toks[i - 1]
        for j in range(1, n + 1):
            tmp = dp[j]
            if pi == gt_toks[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = tmp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / m, lcs / n
    return (2 * prec * rec) / (prec + rec)


def score_longbench_item(task, pred, answers):
    pred_clean = pred.split("<|im_end|>")[0].split("<|eot_id|>")[0].strip()
    if task in ["hotpotqa", "2wikimqa", "multifieldqa_en", "qasper"]:
        first_line = pred_clean.split("\n")[0].strip()
        return max(max(qa_f1_score(first_line, ans), qa_f1_score(pred_clean, ans)) for ans in answers) * 100.0
    elif task == "gov_report":
        return max(rouge_l_score(pred_clean, ans) for ans in answers) * 100.0
    raise ValueError(task)


def ensure_longbench_data():
    os.makedirs(LB_DIR, exist_ok=True)
    check_file = os.path.join(LB_DIR, "data", "hotpotqa.jsonl")
    if os.path.exists(check_file):
        return os.path.join(LB_DIR, "data")
    zip_path = os.path.join(LB_DIR, "data.zip")
    for u in [
        "https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip",
        "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip",
    ]:
        try:
            log(f"Downloading official LongBench data.zip from {u} ...")
            urllib.request.urlretrieve(u, zip_path)
            break
        except Exception as e:
            log(f"  Mirror failed ({e}), trying next...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(LB_DIR)
    return os.path.join(LB_DIR, "data") if os.path.exists(os.path.join(LB_DIR, "data")) else LB_DIR


LONGBENCH_TASKS = {
    "qasper": {
        "ctx_header": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: ",
        "q_template": "\n\nAnswer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
        "max_gen": 56, "metric": "F1",
    },
    "multifieldqa_en": {
        "ctx_header": "Read the following text and answer briefly.\n\n",
        "q_template": "\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        "max_gen": 44, "metric": "F1",
    },
    "hotpotqa": {
        "ctx_header": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n",
        "q_template": "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        "max_gen": 32, "metric": "F1",
    },
    "2wikimqa": {
        "ctx_header": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n",
        "q_template": "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        "max_gen": 32, "metric": "F1",
    },
    "gov_report": {
        "ctx_header": "You are given a report by a government agency. Write a concise summary of the key findings and recommendations of the report.\n\nReport:\n",
        "q_template": "\n\nNow, write a concise summary of the report.\n\nSummary:",
        "max_gen": 80, "metric": "ROUGE-L",
    },
}


def load_longbench_subset(data_dir, task_name, n_samples=16):
    path = os.path.join(data_dir, f"{task_name}.jsonl")
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("context") and row.get("answers"):
                items.append(row)
    # Fixed deterministic seed (avoid Python hash randomization across processes!)
    seed_offset = sum((idx + 1) * ord(ch) for idx, ch in enumerate(task_name)) % 997
    rng_lb = random.Random(2026 + seed_offset)
    rng_lb.shuffle(items)
    return items[:n_samples]


ESSAY_BLOCKS = [
    "In software engineering, systems that endure over decades share a surprising structural simplicity. Rather than anticipating every hypothetical requirement upfront, resilient architectures isolate volatile implementation details behind narrow, well-specified interfaces. When teams revisit codebases years later, clarity of invariant boundaries matters far more than clever micro-optimizations.",
    "Oceanographic expeditions across the subtropical gyres reveal complex thermohaline circulation patterns driven by surface evaporation and polar brine rejection. Autonomous profiling floats drift at intermediate depths for weeks before surfacing to relay conductivity, temperature, and pressure profiles via satellite telemetry.",
    "Modern compiler backends perform register allocation through graph coloring or linear-scan intervals over static single-assignment form. Instruction scheduling balances pipeline latency hiding against register pressure, particularly inside tight numerical loops where vector lane utilization determines throughput.",
    "High-altitude astronomical observatories rely on laser guide stars and deformable secondary mirrors to correct wavefront phase distortions induced by atmospheric turbulence. By sampling Shack-Hartmann sensor centroids a thousand times per second, adaptive optics restore diffraction-limited angular resolution.",
    "Distributed consensus protocols maintain replicated state machine safety despite asynchronous network delays and minority node crashes. Leader leases and quorum intersection guarantees prevent split-brain commits while log compaction snapshots bound recovery time after restarts.",
    "Paleoclimatology reconstructions combine ice-core deuterium isotope ratios with marine sediment foraminifera assemblages to trace glacial-interglacial orbital forcing cycles. Volcanic sulfate spikes preserved in polar strata provide chronological tie-points across hemispheres.",
    "Industrial grid-scale battery installations pair lithium-iron-phosphate cells with bidirectional grid-forming inverters capable of synthetic inertia response. Sub-second frequency containment reserves stabilize transmission corridors when renewable generation fluctuates.",
    "Archival conservation laboratories employ multispectral narrowband LED illumination to recover erased undertexts on medieval parchment palimpsests without chemical reagents. Principal component analysis separates iron-gall ink fluorescence from overlying pigment layers.",
]

CITIES = [
    "Reykjavik", "Valparaiso", "Sapporo", "Trondheim", "verona-sector", "Antofagasta",
    "Ljubljana", "queenstown-hub", "Tromso", "Ushuaia", "Windhoek", "Bergen",
    "Hobart", "Arequipa", "Inverness", "graz-vault", "Cordoba", "Oulu",
]


def build_ruler_suite(tokenizer, target_tokens, n_single=5, n_multikey=5):
    rng = random.Random(10000 + target_tokens)
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    suite = []
    block_Pool = [b + "\n\n" for b in ESSAY_BLOCKS]
    avg_block_toks = np.mean([len(tokenizer.encode(b, add_special_tokens=False)) for b in block_Pool])
    n_blocks_needed = int((target_tokens - 180) / avg_block_toks) + 4

    for i in range(n_single):
        depth = depths[i % len(depths)]
        target_city = CITIES[i % len(CITIES)]
        passkey = str(rng.randint(1048576, 9876543))
        needle_str = f"\nSPECIAL ARCHIVE RECORD: The secret vault authorization code for {target_city} is {passkey}.\n\n"
        blocks = [rng.choice(block_Pool) for _ in range(n_blocks_needed)]
        hay_ids = tokenizer.encode("".join(blocks), add_special_tokens=False)[: target_tokens - 160]
        insert_pos = int(len(hay_ids) * depth)
        needle_ids = tokenizer.encode(needle_str, add_special_tokens=False)
        ctx_ids = hay_ids[:insert_pos] + needle_ids + hay_ids[insert_pos : target_tokens - 160 - len(needle_ids)]
        ctx_text = tokenizer.decode(ctx_ids, skip_special_tokens=True)
        suite.append({
            "type": "S-NIAH", "depth": depth,
            "context": "Read the following essays and archive records carefully.\n\n" + ctx_text,
            "question": f"\n\nQuestion: What is the secret vault authorization code for {target_city}? Output ONLY the exact 7-digit number.\nAnswer:",
            "targets": [passkey], "max_gen": 24,
        })

    depth_pairs = [(0.12, 0.82), (0.20, 0.68), (0.15, 0.55), (0.32, 0.88), (0.25, 0.75)]
    for i in range(n_multikey):
        d1, d2 = depth_pairs[i % len(depth_pairs)]
        c1, c2, cd1, cd2 = rng.sample(CITIES, 4)
        pk1, pk2 = str(rng.randint(1048576, 9876543)), str(rng.randint(1048576, 9876543))
        pk_d1, pk_d2 = str(rng.randint(1048576, 9876543)), str(rng.randint(1048576, 9876543))
        events = sorted([
            (d1, f"\nSPECIAL ARCHIVE RECORD: The secret vault authorization code for {c1} is {pk1}.\n\n"),
            (d2, f"\nSPECIAL ARCHIVE RECORD: The secret vault authorization code for {c2} is {pk2}.\n\n"),
            (0.42, f"\nSPECIAL ARCHIVE RECORD: The secret vault authorization code for {cd1} is {pk_d1}.\n\n"),
            (0.60, f"\nSPECIAL ARCHIVE RECORD: The secret vault authorization code for {cd2} is {pk_d2}.\n\n"),
        ], key=lambda x: x[0])
        blocks = [rng.choice(block_Pool) for _ in range(n_blocks_needed)]
        hay_ids = tokenizer.encode("".join(blocks), add_special_tokens=False)[: target_tokens - 260]
        for dp_f, n_txt in reversed(events):
            ip = int(len(hay_ids) * dp_f)
            n_ids = tokenizer.encode(n_txt, add_special_tokens=False)
            hay_ids = hay_ids[:ip] + n_ids + hay_ids[ip:]
        hay_ids = hay_ids[: target_tokens - 140]
        ctx_text = tokenizer.decode(hay_ids, skip_special_tokens=True)
        suite.append({
            "type": "MK-NIAH", "depth": f"{d1}+{d2}",
            "context": "Read the following essays and archive records carefully.\n\n" + ctx_text,
            "question": f"\n\nQuestion: What are the secret vault authorization codes for BOTH {c1} and {c2}? State both 7-digit numbers clearly.\nAnswer:",
            "targets": [pk1, pk2], "max_gen": 36,
        })
    return suite


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def repeat_kv_heads(x, n_rep):
    if n_rep == 1:
        return x
    bsz, n_kv, slen, d_h = x.shape
    return x[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, d_h).reshape(bsz, n_kv * n_rep, slen, d_h)


def psi_linear_batch(Q_f32):
    qn = Q_f32 / (torch.norm(Q_f32, dim=-1, keepdim=True) + 1e-6)
    ones = torch.ones(*Q_f32.shape[:-1], 1, device=Q_f32.device, dtype=torch.float32)
    return torch.cat([ones, qn], dim=-1)


class BatchedDuoNTKController:
    def __init__(self, model):
        self.model = model
        self.cfg = model.config
        self.n_layers = self.cfg.num_hidden_layers
        self.n_heads = self.cfg.num_attention_heads
        self.n_kv_heads = self.cfg.num_key_value_heads
        self.gqa_groups = self.n_heads // self.n_kv_heads
        self.head_dim = getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.n_heads)
        self.device = torch.device("cuda")
        self.dtype = torch.float16 if torch.cuda.get_device_properties(0).major < 8 else torch.bfloat16
        self.mode = "disabled"
        self.bank = None
        self.exact_mid = None
        self.top_k = 4
        self.enable_streaming_ntk = True
        self.orig_forwards = {}

    def install(self):
        for l_idx, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            attn._forward_pre_hooks.clear()
            attn._forward_pre_hooks_with_kwargs.clear()
            self.orig_forwards[l_idx] = attn.forward
            attn.forward = self._make_forward(l_idx, attn)

    def uninstall(self):
        for l_idx, layer in enumerate(self.model.model.layers):
            if l_idx in self.orig_forwards:
                layer.self_attn.forward = self.orig_forwards[l_idx]
        self.orig_forwards.clear()

    def _make_forward(self, l_idx, attn):
        ctrl = self
        H, H_kv, G, D = ctrl.n_heads, ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
        inv_sqrt_d = 1.0 / math.sqrt(D)

        def forward(
            hidden_states, position_embeddings=None, attention_mask=None, cache=None,
            past_key_value=None, past_key_values=None, output_attentions=False,
            use_cache=False, cache_position=None, position_ids=None, **kwargs
        ):
            if ctrl.mode == "disabled":
                return ctrl.orig_forwards[l_idx](
                    hidden_states, position_embeddings, attention_mask, cache=cache,
                    output_attentions=output_attentions, use_cache=use_cache,
                    cache_position=cache_position, position_ids=position_ids, **kwargs
                )

            pkv = cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)
            bsz, q_len, _ = hidden_states.size()
            q = attn.q_proj(hidden_states).view(bsz, q_len, H, D).transpose(1, 2)
            k = attn.k_proj(hidden_states).view(bsz, q_len, H_kv, D).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(bsz, q_len, H_kv, D).transpose(1, 2)

            if position_embeddings is not None:
                cos, sin = position_embeddings
            else:
                cos, sin = ctrl.model.model.rotary_emb(v, position_ids)
            q, k = apply_rope(q, k, cos, sin)

            if pkv is not None:
                k, v = pkv.update(k, v, l_idx, {"sin": sin, "cos": cos, "cache_position": cache_position})

            k_rep = repeat_kv_heads(k, G)
            v_rep = repeat_kv_heads(v, G)
            L_kv = k_rep.shape[2]

            if ctrl.mode == "live_only":
                if q_len == 1:
                    O_final = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
                else:
                    past_len = L_kv - q_len
                    allow = torch.ones((q_len, L_kv), device=q.device, dtype=torch.bool)
                    fut = torch.triu(torch.ones((q_len, q_len), device=q.device, dtype=torch.bool), diagonal=1)
                    allow[:, past_len:].masked_fill_(fut, False)
                    O_final = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=allow.unsqueeze(0).unsqueeze(0))
                return attn.o_proj(O_final.transpose(1, 2).contiguous().view(bsz, q_len, -1)), None

            q_f32 = q.float()
            lg_live = torch.matmul(q_f32, k_rep.float().transpose(-2, -1)) * inv_sqrt_d
            if q_len > 1:
                past_len = L_kv - q_len
                c_mask = torch.zeros((q_len, L_kv), device=q.device, dtype=torch.float32)
                fut = torch.triu(torch.ones((q_len, q_len), device=q.device, dtype=torch.bool), diagonal=1)
                c_mask[:, past_len:].masked_fill_(fut, float("-inf"))
                lg_live = lg_live + c_mask.unsqueeze(0).unsqueeze(0)

            lse_live = torch.logsumexp(lg_live, dim=-1)
            O_live = torch.softmax(lg_live, dim=-1) @ v_rep.float()

            if ctrl.mode == "exact_mid":
                K_m, V_m = ctrl.exact_mid[l_idx]
                Kr = repeat_kv_heads(K_m.unsqueeze(0), G).float()
                Vr = repeat_kv_heads(V_m.unsqueeze(0), G).float()
                lg_m = torch.matmul(q_f32, Kr.transpose(-2, -1)) * inv_sqrt_d
                lse_m = torch.logsumexp(lg_m, dim=-1)
                O_m = torch.softmax(lg_m, dim=-1) @ Vr
                lse_tot = torch.logaddexp(lse_live, lse_m)
                O_final = torch.exp(lse_live - lse_tot).unsqueeze(-1) * O_live + torch.exp(lse_m - lse_tot).unsqueeze(-1) * O_m

            elif ctrl.mode == "duontk":
                lb = ctrl.bank[l_idx]
                M_q = G * q_len
                qg = q_f32[0].contiguous().reshape(H_kv, M_q, D)
                lse_lv = lse_live[0].contiguous().reshape(H_kv, M_q)
                O_lv = O_live[0].contiguous().reshape(H_kv, M_q, D)
                O_merged = O_lv.clone()

                ret_idx = lb["ret_idx"]
                if len(ret_idx) > 0:
                    q_ret = qg[ret_idx]
                    K_anc = lb["K_anc"].float()
                    V_anc = lb["V_anc"].float()
                    C_num, S_num = K_anc.shape[1], K_anc.shape[2]
                    lg_anc = torch.einsum("hmd,hcsd->hmcs", q_ret, K_anc) * inv_sqrt_d
                    lse_c = torch.logsumexp(lg_anc, dim=-1)
                    k_sel = min(ctrl.top_k, C_num)
                    top_lse, ti = torch.topk(lse_c, k=k_sel, dim=-1)
                    lse_pref_r = torch.logsumexp(lse_c, dim=-1) + 0.35 * lb["log_sub_ratio"]
                    w_top = torch.softmax(top_lse, dim=-1)
                    ti_exp_s = ti.unsqueeze(-1).expand(-1, -1, -1, S_num)
                    lg_sel = torch.gather(lg_anc, 2, ti_exp_s)
                    probs_sel = torch.softmax(lg_sel, dim=-1)
                    h_arange = torch.arange(len(ret_idx), device=q.device).view(-1, 1, 1)
                    V_sel = V_anc[h_arange, ti]
                    O_ret = torch.einsum("hmk,hmks,hmksd->hmd", w_top, probs_sel, V_sel)
                    lv_r = lse_lv[ret_idx]
                    ltot_r = torch.logaddexp(lv_r, lse_pref_r)
                    O_merged[ret_idx] = torch.exp(lv_r - ltot_r).unsqueeze(-1) * O_lv[ret_idx] + \
                                        torch.exp(lse_pref_r - ltot_r).unsqueeze(-1) * O_ret

                str_idx = lb["str_idx"]
                if len(str_idx) > 0 and ctrl.enable_streaming_ntk:
                    q_str = qg[str_idx]
                    k_mean = lb["k_mean"].float()
                    b_cal = lb["b_cal"].float()
                    lse_cs = torch.einsum("hmd,hcd->hmc", q_str, k_mean) * inv_sqrt_d + b_cal.unsqueeze(1)
                    lse_pref_s = torch.logsumexp(lse_cs, dim=-1)
                    probs_cs = torch.softmax(lse_cs, dim=-1)
                    Phi_s = psi_linear_batch(q_str)
                    if lb["A"] is not None:
                        lat = torch.einsum("hmp,hcpr->hmcr", Phi_s, lb["A"].float())
                        O_cs = torch.einsum("hmcr,hcrd->hmcd", lat, lb["B"].float())
                        O_str = torch.einsum("hmc,hmcd->hmd", probs_cs, O_cs)
                    else:
                        Z_dense = lb["Z_dense"].float()
                        Z_bar = torch.einsum("hmc,hcpd->hmpd", probs_cs, Z_dense)
                        O_str = torch.einsum("hmp,hmpd->hmd", Phi_s, Z_bar)
                    lv_s = lse_lv[str_idx]
                    ltot_s = torch.logaddexp(lv_s, lse_pref_s)
                    O_merged[str_idx] = torch.exp(lv_s - ltot_s).unsqueeze(-1) * O_lv[str_idx] + \
                                        torch.exp(lse_pref_s - ltot_s).unsqueeze(-1) * O_str

                O_final = O_merged.reshape(1, H, q_len, D)
            else:
                O_final = O_live

            return attn.o_proj(O_final.to(hidden_states.dtype).transpose(1, 2).contiguous().view(bsz, q_len, -1)), None

        return forward


def extract_doc_states(ctrl, prefix_ids, sink_len=32, tail_len=64, need_full_post_q=False):
    """
    16K-OOM-Safe Chunked Prefill + Boundary-Only Query Capture!
      - Never materializes full [32 layers x 32 heads x 16384 x 128] post_q on CPU or GPU (<180MB vs 4.3GB!).
      - Uses 4096-token chunked prefill for >6K contexts so T4 15.6GB VRAM never spikes!
    """
    model = ctrl.model
    H, H_kv, G, D = ctrl.n_heads, ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    ctrl.mode = "disabled"
    L_tot = len(prefix_ids)

    # Precompute exact strided pre_q positions & chunk-tail + doc-tail post_q positions!
    if L_tot > 544:
        pre_pos_set = torch.linspace(sink_len, L_tot - 1, 512).long()
    else:
        pre_pos_set = torch.arange(L_tot, dtype=torch.long)

    raw_mid = max(64, L_tot - sink_len - tail_len)
    C_chunks = max(4, min(32, raw_mid // 384))
    m_c = raw_mid // C_chunks
    obs_c = min(24, m_c)
    obs_doc = min(48, L_tot - sink_len)

    # Exact indices needed for chunk tails [C_chunks * obs_c] and doc tail [obs_doc]
    chunk_tail_indices = []
    for c in range(C_chunks):
        c_end = sink_len + (c + 1) * m_c
        chunk_tail_indices.extend(range(c_end - obs_c, c_end))
    chunk_tail_pos = torch.tensor(chunk_tail_indices, dtype=torch.long)
    doc_tail_pos = torch.arange(L_tot - obs_doc, L_tot, dtype=torch.long)

    pre_q_buf = {li: [] for li in range(ctrl.n_layers)}
    ctail_buf = {li: [] for li in range(ctrl.n_layers)}
    dtail_buf = {li: [] for li in range(ctrl.n_layers)}
    full_post_buf = {li: [] for li in range(ctrl.n_layers)} if need_full_post_q else None

    cur_offset = [0]
    hooks = []

    for l_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn

        def mk_h(li, amod):
            def ph(mod, args, kwargs):
                hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                pos_emb = kwargs.get("position_embeddings", None)
                bsz, q_len, _ = hs.shape
                s_off = cur_offset[0]
                e_off = s_off + q_len

                qr = amod.q_proj(hs).reshape(bsz, q_len, H, D).transpose(1, 2)
                kr = amod.k_proj(hs).reshape(bsz, q_len, H_kv, D).transpose(1, 2)

                # 1. Capture needed pre_q positions falling in [s_off, e_off)
                m_pre = (pre_pos_set >= s_off) & (pre_pos_set < e_off)
                if m_pre.any():
                    loc_p = (pre_pos_set[m_pre] - s_off).to(hs.device)
                    pre_q_buf[li].append(qr[0, :, loc_p, :].detach())

                if pos_emb is not None:
                    cos, sin = pos_emb
                else:
                    cos, sin = model.model.rotary_emb(kr, torch.arange(s_off, e_off, device=hs.device).unsqueeze(0))
                q_rot, _ = apply_rope(qr, kr, cos, sin)
                qg_rot = q_rot[0].reshape(H_kv, G, q_len, D)

                if need_full_post_q:
                    full_post_buf[li].append(qg_rot.detach().cpu())
                else:
                    m_ct = (chunk_tail_pos >= s_off) & (chunk_tail_pos < e_off)
                    if m_ct.any():
                        loc_ct = (chunk_tail_pos[m_ct] - s_off).to(hs.device)
                        ctail_buf[li].append(qg_rot[:, :, loc_ct, :].detach().cpu())
                    m_dt = (doc_tail_pos >= s_off) & (doc_tail_pos < e_off)
                    if m_dt.any():
                        loc_dt = (doc_tail_pos[m_dt] - s_off).to(hs.device)
                        dtail_buf[li].append(qg_rot[:, :, loc_dt, :].detach().cpu())
            return ph

        hooks.append(attn.register_forward_pre_hook(mk_h(l_idx, attn), with_kwargs=True))

    pkv = DynamicCache()
    chunk_step = 4096
    try:
        with torch.no_grad():
            for s in range(0, L_tot, chunk_step):
                e = min(L_tot, s + chunk_step)
                cur_offset[0] = s
                inp_c = torch.tensor([prefix_ids[s:e]], dtype=torch.long, device=ctrl.device)
                pos_c = torch.arange(s, e, device=ctrl.device).unsqueeze(0)
                out = model(input_ids=inp_c, cache=pkv, position_ids=pos_c, use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()

    kv_layers = []
    for l_idx in range(ctrl.n_layers):
        if hasattr(pkv, "layers") and len(pkv.layers) > l_idx:
            kt, vt = pkv.layers[l_idx].keys[0].detach(), pkv.layers[l_idx].values[0].detach()
        else:
            kt, vt = pkv.key_cache[l_idx][0].detach(), pkv.value_cache[l_idx][0].detach()
        kv_layers.append((kt, vt))

    pre_q = {li: torch.cat(pre_q_buf[li], dim=1) for li in range(ctrl.n_layers)}
    if need_full_post_q:
        post_q = {"full": {li: torch.cat(full_post_buf[li], dim=2) for li in range(ctrl.n_layers)}}
    else:
        post_q = {
            "C_chunks": C_chunks,
            "obs_c": obs_c,
            "chunk_tails": {li: torch.cat(ctail_buf[li], dim=2) for li in range(ctrl.n_layers)},
            "doc_tails": {li: torch.cat(dtail_buf[li], dim=2) for li in range(ctrl.n_layers)},
        }
    return kv_layers, pre_q, post_q


def profile_model_retrieval_heads(ctrl, tokenizer):
    calib_txt = ""
    rng = random.Random(777)
    for i in range(18):
        calib_txt += ESSAY_BLOCKS[i % len(ESSAY_BLOCKS)] + f"\nRecord #{i}: Code-{rng.randint(1000,9999)} assigned to {CITIES[i % len(CITIES)]}. "
        calib_txt += f"Verify Record #{max(0, i-3)}: Code for {CITIES[max(0, i-3) % len(CITIES)]} is active.\n\n"
    ids = tokenizer.encode(calib_txt, add_special_tokens=True)[:2048]
    kv_l, _, post_q_dict = extract_doc_states(ctrl, ids, need_full_post_q=True)
    post_q = post_q_dict["full"]

    scores = {}
    L_tot = len(ids)
    q_pos = torch.linspace(L_tot // 3, L_tot - 1, 160, device=ctrl.device).long()
    k_pos = torch.arange(L_tot, device=ctrl.device).unsqueeze(0)
    valid_long = (k_pos < (q_pos.unsqueeze(1) - 32)) & (k_pos >= 16)
    causal_invalid = k_pos.unsqueeze(0) > q_pos.view(1, -1, 1)

    for l_idx in range(ctrl.n_layers):
        K_all = kv_l[l_idx][0].float()
        Qg = post_q[l_idx].to(ctrl.device).float()
        for h_kv in range(ctrl.n_kv_heads):
            Qs = Qg[h_kv, :, q_pos, :]
            lg = torch.matmul(Qs, K_all[h_kv].T) / math.sqrt(ctrl.head_dim)
            lg = lg.masked_fill(causal_invalid, float("-inf"))
            probs = torch.softmax(lg, dim=-1) * valid_long.unsqueeze(0).float()
            spikiness = torch.topk(probs, k=4, dim=-1).values.sum(dim=-1).mean().item()
            scores[(l_idx, h_kv)] = spikiness * (0.25 if l_idx == 0 else 1.0)

    del kv_l, post_q, post_q_dict
    ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    log(f"  Profiled {len(ranked)} KV heads | Top-6 Retrieval Heads: " +
        str([(l, h, round(scores[(l, h)], 3)) for l, h in ranked[:6]]))
    return ranked, scores


def get_target_queries_batched(ctrl, pre_q_layer, sink_len, prefix_len, n_samples=192):
    q_doc = pre_q_layer
    idx = torch.randint(0, q_doc.shape[1], (n_samples,), device=ctrl.device)
    q_sub = q_doc[:, idx, :].unsqueeze(0)
    pos = prefix_len + torch.randint(0, 32, (1, n_samples), device=ctrl.device)
    cos, sin = ctrl.model.model.rotary_emb(q_sub, pos)
    q_rot, _ = apply_rope(q_sub, q_sub, cos, sin)
    return q_rot[0].reshape(ctrl.n_kv_heads, ctrl.gqa_groups * n_samples, ctrl.head_dim).float()


def compile_duontk_fast(
    ctrl, kv_layers, pre_q, post_q, ranked_heads, prefix_len,
    sink_len=32, tail_len=64, target_compression=8.0, ret_head_frac=0.35, stream_rank=6, single_static_ntk=False
):
    H_kv, G, D = ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    total_heads = ctrl.n_layers * H_kv
    mid_start = sink_len
    raw_mid_len = prefix_len - sink_len - tail_len

    if single_static_ntk:
        C_chunks, m_c = 1, raw_mid_len
        eff_tail_start = prefix_len - tail_len
        n_ret_total, n_anc = 0, 0
    else:
        C_chunks = post_q["C_chunks"]
        m_c = raw_mid_len // C_chunks
        eff_tail_start = mid_start + C_chunks * m_c
        n_ret_total = int(round(total_heads * ret_head_frac))
        n_str_total = total_heads - n_ret_total

        orig_total_floats = total_heads * 2 * prefix_len * D
        allowed_floats = orig_total_floats / target_compression
        explicit_edge_floats = total_heads * 2 * (sink_len + (prefix_len - eff_tail_start)) * D
        if n_ret_total > 0:
            stream_op_floats = n_str_total * C_chunks * (stream_rank * (129 + D) + D + 1)
            rem_budget_for_ret = max(allowed_floats - explicit_edge_floats - stream_op_floats, n_ret_total * C_chunks * 8 * 2 * D)
            n_anc = max(8, min(int(rem_budget_for_ret // (n_ret_total * C_chunks * 2 * D)), m_c))
        else:
            n_anc = 0

    ret_set = set(ranked_heads[:n_ret_total])
    bank = []
    comp_floats = total_heads * 2 * (sink_len + (prefix_len - eff_tail_start)) * D
    inv_sqrt_d = 1.0 / math.sqrt(D)
    eye_129 = torch.eye(129, device=ctrl.device, dtype=torch.float32)
    eye_d = torch.eye(D, device=ctrl.device, dtype=torch.float32)

    for l_idx in range(ctrl.n_layers):
        K_all, V_all = kv_layers[l_idx]
        K_mid = K_all[:, mid_start:eff_tail_start, :].reshape(H_kv, C_chunks, m_c, D)
        V_mid = V_all[:, mid_start:eff_tail_start, :].reshape(H_kv, C_chunks, m_c, D)

        ret_h = [h for h in range(H_kv) if (l_idx, h) in ret_set]
        str_h = [h for h in range(H_kv) if (l_idx, h) not in ret_set]
        Q_cal_all = get_target_queries_batched(ctrl, pre_q[l_idx], sink_len, prefix_len, n_samples=192)

        layer_entry = {
            "ret_idx": torch.tensor(ret_h, dtype=torch.long, device=ctrl.device),
            "str_idx": torch.tensor(str_h, dtype=torch.long, device=ctrl.device),
            "K_anc": None, "V_anc": None, "A": None, "B": None, "Z_dense": None,
            "k_mean": None, "b_cal": None,
            "log_sub_ratio": math.log(max(1.0, m_c / max(1, n_anc))),
        }

        if len(ret_h) > 0:
            rt = layer_entry["ret_idx"]
            Kr, Vr = K_mid[rt].float(), V_mid[rt].float()
            Q_glob = Q_cal_all[rt, :256, :]

            obs_c = post_q["obs_c"]
            ct_layer = post_q["chunk_tails"][l_idx].to(ctrl.device)  # [H_kv, G, C * obs_c, D]
            Q_tail = ct_layer[rt].reshape(len(ret_h), G, C_chunks, obs_c, D).permute(0, 2, 1, 3, 4).reshape(len(ret_h), C_chunks, G * obs_c, D).float()

            sal_tail = torch.softmax(torch.einsum("hcwd,hcmd->hcwm", Q_tail, Kr) * inv_sqrt_d, dim=-1).mean(dim=-2)
            sal_glob = torch.softmax(torch.einsum("hnd,hcmd->hcnm", Q_glob, Kr) * inv_sqrt_d, dim=-1).mean(dim=-2)

            Kc_c = (Kr - Kr.mean(dim=-2, keepdim=True)).contiguous()
            reg_scale = 0.5 * (Kc_c.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-4)
            gram = (torch.matmul(Kc_c.transpose(-1, -2), Kc_c) + reg_scale * eye_d).contiguous()
            L_gram = torch.linalg.cholesky(gram)
            dual = torch.cholesky_solve(Kc_c.transpose(-1, -2).contiguous(), L_gram).transpose(-1, -2)
            lev = (Kc_c * dual).sum(dim=-1)
            lev_n = lev / (lev.sum(dim=-1, keepdim=True) + 1e-8)

            imp = 0.50 * sal_tail + 0.35 * sal_glob + 0.15 * lev_n
            imp_sm = F.avg_pool1d(imp.reshape(-1, 1, m_c), kernel_size=5, stride=1, padding=2).reshape(len(ret_h), C_chunks, m_c)
            anc_idx, _ = torch.sort(torch.topk(imp_sm, k=n_anc, dim=-1).indices, dim=-1)
            idx_e = anc_idx.unsqueeze(-1).expand(-1, -1, -1, D)

            layer_entry["K_anc"] = torch.gather(Kr, 2, idx_e).to(ctrl.dtype)
            layer_entry["V_anc"] = torch.gather(Vr, 2, idx_e).to(ctrl.dtype)
            comp_floats += len(ret_h) * C_chunks * 2 * n_anc * D

        if len(str_h) > 0:
            st = layer_entry["str_idx"]
            Ks, Vs = K_mid[st].float(), V_mid[st].float()
            Qs = Q_cal_all[st, :384, :]

            Phi = psi_linear_batch(Qs)
            gram_p = (torch.matmul(Phi.transpose(-1, -2), Phi) + 1.0 * eye_129).contiguous()
            L_ch = torch.linalg.cholesky(gram_p)

            lg_cal = torch.einsum("hnd,hcmd->hcnm", Qs, Ks) * inv_sqrt_d
            lse_cal = torch.logsumexp(lg_cal, dim=-1)
            O_cal = torch.softmax(lg_cal, dim=-1) @ Vs

            rhs = torch.einsum("hnp,hcnd->hcpd", Phi, O_cal).contiguous()
            L_ch_exp = L_ch.unsqueeze(1).expand(-1, C_chunks, -1, -1).contiguous()
            Z_full = torch.cholesky_solve(rhs, L_ch_exp)

            if single_static_ntk:
                layer_entry["Z_dense"] = Z_full.to(ctrl.dtype)
                comp_floats += len(str_h) * C_chunks * 129 * D
            else:
                U, S, Vt = torch.linalg.svd(Z_full, full_matrices=False)
                layer_entry["A"] = (U[..., :stream_rank] * S[..., :stream_rank].unsqueeze(-2)).to(ctrl.dtype)
                layer_entry["B"] = Vt[..., :stream_rank, :].to(ctrl.dtype)
                comp_floats += len(str_h) * C_chunks * stream_rank * (129 + D)

            km = Ks.mean(dim=-2)
            bc = (lse_cal - torch.einsum("hnd,hcd->hcn", Qs, km) * inv_sqrt_d).mean(dim=-1)
            layer_entry["k_mean"] = km.to(ctrl.dtype)
            layer_entry["b_cal"] = bc.to(ctrl.dtype)
            comp_floats += len(str_h) * C_chunks * (D + 1)

        bank.append(layer_entry)

    edge_kv = []
    for l_idx in range(ctrl.n_layers):
        Ka, Va = kv_layers[l_idx]
        edge_kv.append((
            torch.cat([Ka[:, :sink_len, :], Ka[:, eff_tail_start:, :]], dim=1),
            torch.cat([Va[:, :sink_len, :], Va[:, eff_tail_start:, :]], dim=1),
        ))

    orig_floats = total_heads * 2 * prefix_len * D
    actual_comp = orig_floats / comp_floats
    avg_active_slots = (sink_len + (prefix_len - eff_tail_start)) + (
        0.0 if single_static_ntk else (n_ret_total / total_heads) * min(ctrl.top_k, C_chunks) * n_anc
    )
    return bank, edge_kv, actual_comp, avg_active_slots, C_chunks, n_anc


def build_explicit_compressed_baselines(ctrl, kv_layers, post_q, prefix_len, sink_len=32, tail_len=64, target_comp=8.0):
    H_kv, G, D = ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    total_budget = max(sink_len + tail_len + 16, int(round(prefix_len / target_comp)))
    mid_budget = total_budget - sink_len - tail_len
    mid_len = prefix_len - sink_len - tail_len
    inv_sqrt_d = 1.0 / math.sqrt(D)

    pyr_weights = np.linspace(1.65, 0.35, ctrl.n_layers)
    pyr_budgets = np.clip(np.round(pyr_weights / pyr_weights.mean() * mid_budget), 8, mid_len).astype(int)
    while pyr_budgets.sum() > mid_budget * ctrl.n_layers:
        pyr_budgets[int(np.argmax(pyr_budgets))] -= 1
    while pyr_budgets.sum() < mid_budget * ctrl.n_layers:
        idx_m = int(np.argmin(pyr_budgets))
        if pyr_budgets[idx_m] < mid_len:
            pyr_budgets[idx_m] += 1
        else:
            break

    kv_stream, kv_pool, kv_snap, kv_pyr = [], [], [], []

    for l_idx in range(ctrl.n_layers):
        Ka, Va = kv_layers[l_idx]
        Ks_e, Vs_e = Ka[:, :sink_len], Va[:, :sink_len]
        Kt_e, Vt_e = Ka[:, -tail_len:], Va[:, -tail_len:]
        Km, Vm = Ka[:, sink_len : prefix_len - tail_len], Va[:, sink_len : prefix_len - tail_len]

        kv_stream.append((
            torch.cat([Ks_e, Ka[:, -(mid_budget + tail_len):]], dim=1),
            torch.cat([Vs_e, Va[:, -(mid_budget + tail_len):]], dim=1),
        ))

        K_mp = F.adaptive_avg_pool1d(Km.float().transpose(1, 2), mid_budget).transpose(1, 2).to(ctrl.dtype)
        V_mp = F.adaptive_avg_pool1d(Vm.float().transpose(1, 2), mid_budget).transpose(1, 2).to(ctrl.dtype)
        kv_pool.append((torch.cat([Ks_e, K_mp, Kt_e], dim=1), torch.cat([Vs_e, V_mp, Vt_e], dim=1)))

        dt_l = post_q["doc_tails"][l_idx].to(ctrl.device)
        Q_obs = dt_l.reshape(H_kv, -1, D).float()
        sc = torch.softmax(torch.matmul(Q_obs, Km.float().transpose(-2, -1)) * inv_sqrt_d, dim=-1).mean(dim=1)
        sc_sm = F.avg_pool1d(sc.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        ti_s = torch.sort(torch.topk(sc_sm, k=min(mid_budget, mid_len), dim=-1).indices, dim=-1).values
        ie_s = ti_s.unsqueeze(-1).expand(-1, -1, D)
        kv_snap.append((
            torch.cat([Ks_e, torch.gather(Km, 1, ie_s), Kt_e], dim=1),
            torch.cat([Vs_e, torch.gather(Vm, 1, ie_s), Vt_e], dim=1),
        ))

        b_p = int(pyr_budgets[l_idx])
        ti_p = torch.sort(torch.topk(sc_sm, k=min(b_p, mid_len), dim=-1).indices, dim=-1).values
        ie_p = ti_p.unsqueeze(-1).expand(-1, -1, D)
        kv_pyr.append((
            torch.cat([Ks_e, torch.gather(Km, 1, ie_p), Kt_e], dim=1),
            torch.cat([Vs_e, torch.gather(Vm, 1, ie_p), Vt_e], dim=1),
        ))

    actual_c = prefix_len / total_budget
    return {
        "stream": (kv_stream, actual_c, total_budget),
        "pool": (kv_pool, actual_c, total_budget),
        "snap": (kv_snap, actual_c, total_budget),
        "pyr": (kv_pyr, actual_c, total_budget),
    }


def make_cache(kv_list):
    c = DynamicCache()
    for l_idx, (kt, vt) in enumerate(kv_list):
        c.update(kt.unsqueeze(0).clone(), vt.unsqueeze(0).clone(), l_idx)
    return c


def greedy_decode_answer(ctrl, tokenizer, query_ids, cache_kv, start_pos, max_new_tokens, mode="live_only", bank=None, top_k=4, enable_stream=True):
    ctrl.mode = mode
    ctrl.bank = bank
    ctrl.top_k = top_k
    ctrl.enable_streaming_ntk = enable_stream

    pkv = make_cache(cache_kv)
    inp = torch.tensor([query_ids], dtype=torch.long, device=ctrl.device)
    pos = torch.arange(start_pos, start_pos + len(query_ids), device=ctrl.device).unsqueeze(0)
    cur_pos = start_pos + len(query_ids)

    stop_ids = {tokenizer.eos_token_id}
    for tok_s in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"]:
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    gen_ids = []
    with torch.no_grad():
        out = ctrl.model(input_ids=inp, cache=pkv, position_ids=pos, use_cache=True)
        nxt = int(out.logits[0, -1].argmax().item())
        gen_ids.append(nxt)
        for _ in range(max_new_tokens - 1):
            if nxt in stop_ids:
                break
            out = ctrl.model(
                input_ids=torch.tensor([[nxt]], device=ctrl.device),
                cache=pkv,
                position_ids=torch.tensor([[cur_pos]], device=ctrl.device),
                use_cache=True,
            )
            nxt = int(out.logits[0, -1].argmax().item())
            if nxt in stop_ids:
                break
            gen_ids.append(nxt)
            cur_pos += 1
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def format_chat_split(tokenizer, model_tag, ctx_text, q_text, max_ctx_tokens=7900):
    if "qwen" in model_tag.lower():
        sys_hdr = "<|im_start|>system\nYou are a helpful and accurate assistant.<|im_end|>\n<|im_start|>user\n"
        asst_ftr = "<|im_end|>\n<|im_start|>assistant\n"
    else:
        sys_hdr = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful and accurate assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        asst_ftr = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

    hdr_ids = tokenizer.encode(sys_hdr, add_special_tokens=False)
    ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
    if len(ctx_ids) > max_ctx_tokens:
        half = max_ctx_tokens // 2
        ctx_ids = ctx_ids[:half] + ctx_ids[-half:]
    q_ids = tokenizer.encode(q_text + asst_ftr, add_special_tokens=False)
    return hdr_ids + ctx_ids, q_ids


def save_checkpoint(payload):
    tmp = RESULTS_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, RESULTS_PATH)


def evaluate_model_suite(model_candidates, short_label, lb_data_dir, master_results, skip_longbench=False):
    set_seed(42)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    compute_dtype = torch.float16 if props.major < 8 else torch.bfloat16

    if vram_gb < 22.0:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            import subprocess
            log("Installing bitsandbytes for 16GB GPU weight-only NF4 loading...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.43.0"])

    def _load_candidate(c_dtype):
        q_cfg = None
        if vram_gb < 22.0:
            from transformers import BitsAndBytesConfig
            q_cfg = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=c_dtype,
            )
        for cand in model_candidates:
            try:
                log(f"Loading model {cand} (compute_dtype={c_dtype}, 4bit_weights={q_cfg is not None}) ...")
                t0 = time.time()
                tok = AutoTokenizer.from_pretrained(cand)
                l_kw = dict(dtype=c_dtype, attn_implementation="sdpa", device_map="cuda", low_cpu_mem_usage=True)
                if q_cfg is not None:
                    l_kw["quantization_config"] = q_cfg
                mdl = AutoModelForCausalLM.from_pretrained(cand, **l_kw)
                mdl.eval()
                if c_dtype == torch.float16:
                    for _lyr in mdl.model.layers:
                        _lyr.mlp.down_proj.register_forward_pre_hook(lambda m, a: (a[0].clamp(-16384.0, 16384.0),))
                        _lyr.mlp.down_proj.register_forward_hook(lambda m, a, o: o.clamp(-16384.0, 16384.0))
                log(f"Loaded {cand} in {time.time() - t0:.2f}s | VRAM_Alloc={torch.cuda.memory_allocated()/1e9:.2f}GB | "
                    f"Layers={mdl.config.num_hidden_layers}, Q_Heads={mdl.config.num_attention_heads}, KV_Heads={mdl.config.num_key_value_heads}")
                return mdl, tok, cand
            except Exception as e:
                log(f"  Candidate {cand} failed ({e}), trying fallback...")
        return None, None, None

    model, tokenizer, loaded_id = _load_candidate(compute_dtype)
    assert model is not None, f"Could not load any candidate in {model_candidates}"
    if compute_dtype == torch.float16:
        with torch.no_grad():
            _probe_ids = torch.tensor([tokenizer.encode(" ".join(ESSAY_BLOCKS[:2]), add_special_tokens=True)[:256]], device="cuda")
            _probe_lg = model(_probe_ids).logits
        if torch.isnan(_probe_lg).any() or torch.isinf(_probe_lg).any():
            log("  [Auto-Precision] Reloading cleanly with bfloat16 compute!")
            del model, _probe_lg
            gc.collect()
            torch.cuda.empty_cache()
            compute_dtype = torch.bfloat16
            model, tokenizer, loaded_id = _load_candidate(compute_dtype)

    ctrl = BatchedDuoNTKController(model)
    ctrl.dtype = compute_dtype
    ctrl.install()

    if short_label not in master_results["models"]:
        master_results["models"][short_label] = {
            "model_id": loaded_id, "sanity_check": {}, "longbench": {}, "ruler": {}, "timing": {},
        }
    model_res = master_results["models"][short_label]
    model_res["model_id"] = loaded_id

    # --- Step A: Sanity Check ---
    s_ctx, s_q = format_chat_split(
        tokenizer, short_label,
        " ".join(ESSAY_BLOCKS * 3) + "\nVault Passcode: 8841209.\n" + " ".join(ESSAY_BLOCKS),
        "\nQuestion: What is the Vault Passcode?\nAnswer:", max_ctx_tokens=2048
    )
    kv_s, _, _ = extract_doc_states(ctrl, s_ctx)
    ctrl.mode = "disabled"
    with torch.no_grad():
        lg_full = model(torch.tensor([s_ctx + s_q], device=ctrl.device)).logits[0, -len(s_q):].float()
    ctrl.mode = "exact_mid"
    ctrl.exact_mid = [(kv_s[l][0][:, 32:-64], kv_s[l][1][:, 32:-64]) for l in range(ctrl.n_layers)]
    edge_s = [(torch.cat([kv_s[l][0][:, :32], kv_s[l][0][:, -64:]], dim=1),
               torch.cat([kv_s[l][1][:, :32], kv_s[l][1][:, -64:]], dim=1)) for l in range(ctrl.n_layers)]
    with torch.no_grad():
        lg_part = model(
            torch.tensor([s_q], device=ctrl.device), cache=make_cache(edge_s),
            position_ids=torch.arange(len(s_ctx), len(s_ctx) + len(s_q), device=ctrl.device).unsqueeze(0), use_cache=True
        ).logits[0].float()
    agree = (lg_full.argmax(-1) == lg_part.argmax(-1)).float().mean().item() * 100.0
    mdiff = (lg_full - lg_part).abs().mean().item()
    log(f"  [Sanity Check {short_label}] Top-1 Agreement = {agree:.1f}% | Mean Logit Diff = {mdiff:.4f}")
    model_res["sanity_check"] = {"top1_agreement_pct": round(agree, 2), "mean_logit_diff": round(mdiff, 4)}
    del kv_s, edge_s
    ctrl.exact_mid = None

    # --- Step B: One-Time Intrinsic Head Specialization Profiling ---
    t_prof = time.time()
    ranked_heads, head_scores = profile_model_retrieval_heads(ctrl, tokenizer)
    model_res["timing"]["head_profile_sec"] = round(time.time() - t_prof, 3)
    model_res["top_retrieval_heads"] = [[int(l), int(h), round(head_scores[(l, h)], 4)] for l, h in ranked_heads[:16]]
    save_checkpoint(master_results)

    # --- Step C: LongBench Evaluation (if not pre-seeded) ---
    if not skip_longbench:
        METHODS_LB = [
            "Full KV (1.0x)",
            "Static NTK (EMNLP'25, 8x)",
            "StreamingLLM (8.0x)",
            "MeanPool KV (8.0x)",
            "Offline SnapKV (8.0x)",
            "Offline PyramidKV (8.0x)",
            "Duo-NTK (8.0x, Ours)",
            "Duo-NTK (8.0x, Shrunk)",
            "Duo-NTK (5.0x, Ours)",
        ]
        compile_times_8k = []
        for task_name, tcfg in LONGBENCH_TASKS.items():
            if task_name in model_res.get("longbench", {}):
                log(f"  Skipping already-completed LongBench task: {task_name}")
                continue
            items = load_longbench_subset(lb_data_dir, task_name, n_samples=16)
            scores_acc = {m: [] for m in METHODS_LB}
            comp_ratios = {m: [] for m in METHODS_LB}
            active_slots_acc = {m: [] for m in METHODS_LB}
            doc_lens = []

            t_task = time.time()
            for idx_i, row in enumerate(items):
                p_ids, q_ids = format_chat_split(
                    tokenizer, short_label,
                    tcfg["ctx_header"] + row["context"],
                    tcfg["q_template"].format(input=row["input"]),
                    max_ctx_tokens=6144,
                )
                L_p = len(p_ids)
                if L_p < 512:
                    continue
                doc_lens.append(L_p)

                kv_l, pre_q, post_q = extract_doc_states(ctrl, p_ids)
                max_g = tcfg["max_gen"]

                ans_full = greedy_decode_answer(ctrl, tokenizer, q_ids, kv_l, L_p, max_g, mode="live_only")
                scores_acc["Full KV (1.0x)"].append(score_longbench_item(task_name, ans_full, row["answers"]))
                comp_ratios["Full KV (1.0x)"].append(1.0)
                active_slots_acc["Full KV (1.0x)"].append(L_p)

                exp_b = build_explicit_compressed_baselines(ctrl, kv_l, post_q, L_p, sink_len=32, tail_len=64, target_comp=8.0)
                for b_key, m_label in [
                    ("stream", "StreamingLLM (8.0x)"),
                    ("pool",   "MeanPool KV (8.0x)"),
                    ("snap",   "Offline SnapKV (8.0x)"),
                    ("pyr",    "Offline PyramidKV (8.0x)"),
                ]:
                    b_kv, b_comp, b_slots = exp_b[b_key]
                    ans_b = greedy_decode_answer(ctrl, tokenizer, q_ids, b_kv, L_p, max_g, mode="live_only")
                    scores_acc[m_label].append(score_longbench_item(task_name, ans_b, row["answers"]))
                    comp_ratios[m_label].append(b_comp)
                    active_slots_acc[m_label].append(b_slots)
                del exp_b

                bnk_st, edg_st, cmp_st, sl_st, _, _ = compile_duontk_fast(
                    ctrl, kv_l, pre_q, post_q, ranked_heads, L_p, single_static_ntk=True
                )
                ans_st = greedy_decode_answer(ctrl, tokenizer, q_ids, edg_st, L_p, max_g, mode="duontk", bank=bnk_st, top_k=1)
                scores_acc["Static NTK (EMNLP'25, 8x)"].append(score_longbench_item(task_name, ans_st, row["answers"]))
                comp_ratios["Static NTK (EMNLP'25, 8x)"].append(cmp_st)
                active_slots_acc["Static NTK (EMNLP'25, 8x)"].append(sl_st)
                del bnk_st, edg_st

                torch.cuda.synchronize()
                tc0 = time.time()
                bnk_8, edg_8, cmp_8, sl_8, C_8, _ = compile_duontk_fast(
                    ctrl, kv_l, pre_q, post_q, ranked_heads, L_p, target_compression=8.0, ret_head_frac=0.35, stream_rank=6
                )
                torch.cuda.synchronize()
                if L_p >= 3500:
                    compile_times_8k.append(time.time() - tc0)
                tk_use = max(3, min(5, C_8 // 3))

                ans_d8 = greedy_decode_answer(ctrl, tokenizer, q_ids, edg_8, L_p, max_g, mode="duontk", bank=bnk_8, top_k=tk_use, enable_stream=True)
                scores_acc["Duo-NTK (8.0x, Ours)"].append(score_longbench_item(task_name, ans_d8, row["answers"]))
                comp_ratios["Duo-NTK (8.0x, Ours)"].append(cmp_8)
                active_slots_acc["Duo-NTK (8.0x, Ours)"].append(sl_8)

                ans_d8s = greedy_decode_answer(ctrl, tokenizer, q_ids, edg_8, L_p, max_g, mode="duontk", bank=bnk_8, top_k=tk_use, enable_stream=False)
                scores_acc["Duo-NTK (8.0x, Shrunk)"].append(score_longbench_item(task_name, ans_d8s, row["answers"]))
                comp_ratios["Duo-NTK (8.0x, Shrunk)"].append(cmp_8)
                active_slots_acc["Duo-NTK (8.0x, Shrunk)"].append(sl_8)
                del bnk_8, edg_8

                bnk_5, edg_5, cmp_5, sl_5, C_5, _ = compile_duontk_fast(
                    ctrl, kv_l, pre_q, post_q, ranked_heads, L_p, target_compression=5.0, ret_head_frac=0.40, stream_rank=8
                )
                ans_d5 = greedy_decode_answer(ctrl, tokenizer, q_ids, edg_5, L_p, max_g, mode="duontk", bank=bnk_5, top_k=max(3, min(6, C_5 // 2)), enable_stream=False)
                scores_acc["Duo-NTK (5.0x, Ours)"].append(score_longbench_item(task_name, ans_d5, row["answers"]))
                comp_ratios["Duo-NTK (5.0x, Ours)"].append(cmp_5)
                active_slots_acc["Duo-NTK (5.0x, Ours)"].append(sl_5)
                del bnk_5, edg_5, kv_l, pre_q, post_q
                gc.collect()

                if idx_i == 0 or (idx_i + 1) % 8 == 0:
                    log(f"  [{short_label} | {task_name}] Completed doc {idx_i+1}/{len(items)} "
                        f"(Full={scores_acc['Full KV (1.0x)'][-1]:.1f}, Snap8x={scores_acc['Offline SnapKV (8.0x)'][-1]:.1f}, "
                        f"Duo8xS={scores_acc['Duo-NTK (8.0x, Shrunk)'][-1]:.1f}, Duo5x={scores_acc['Duo-NTK (5.0x, Ours)'][-1]:.1f})")

            task_summary = {"metric": tcfg["metric"], "n_docs": len(doc_lens), "avg_tokens": int(np.mean(doc_lens)), "results": {}}
            log(f"\n=== [{short_label}] LongBench Task: {task_name} ({tcfg['metric']}, N={len(doc_lens)}, AvgLen={int(np.mean(doc_lens))} tok, {time.time()-t_task:.1f}s) ===")
            for m in METHODS_LB:
                sc_m, cr_m, sl_m = float(np.mean(scores_acc[m])), float(np.mean(comp_ratios[m])), float(np.mean(active_slots_acc[m]))
                task_summary["results"][m] = {"score": round(sc_m, 2), "avg_compression": round(cr_m, 2), "avg_active_slots": round(sl_m, 1)}
                log(f"  {m:34s} | {tcfg['metric']:7s}={sc_m:6.2f} | Comp={cr_m:5.2f}x | ActiveSlots={sl_m:6.1f}")

            model_res["longbench"][task_name] = task_summary
            if compile_times_8k:
                model_res["timing"]["avg_duontk_compile_sec"] = round(float(np.mean(compile_times_8k)), 4)
            save_checkpoint(master_results)

    # --- Step D: RULER Multi-Length NIAH Evaluation (4K, 8K, 16K Tokens!) ---
    RULER_METHODS = [
        "Full KV (1.0x)",
        "Static NTK (EMNLP'25)",
        "StreamingLLM (8.0x)",
        "Offline SnapKV (8.0x)",
        "Offline PyramidKV (8.0x)",
        "Duo-NTK (8.0x, Hybrid)",
        "Duo-NTK (8.0x, Shrunk)",
        "Duo-NTK (5.0x, Ours)",
    ]

    for ctx_len in [4096, 8192, 16384]:
        len_key = f"{ctx_len // 1024}K"
        if len_key in model_res.get("ruler", {}):
            log(f"  Skipping already-completed RULER {len_key}")
            continue

        suite = build_ruler_suite(tokenizer, target_tokens=ctx_len, n_single=5, n_multikey=5)
        r_scores = {m: {"S-NIAH": [], "MK-NIAH": [], "All": []} for m in RULER_METHODS}
        r_slots = {m: [] for m in RULER_METHODS}
        r_comps = {m: [] for m in RULER_METHODS}
        r_compile_t = []

        t_r = time.time()
        for item_i, item in enumerate(suite):
            p_ids, q_ids = format_chat_split(
                tokenizer, short_label, item["context"], item["question"], max_ctx_tokens=ctx_len + 128
            )
            L_p = len(p_ids)
            kv_l, pre_q, post_q = extract_doc_states(ctrl, p_ids)
            max_g = item["max_gen"]
            t_type = item["type"]
            t_golds = item["targets"]

            def eval_hit(pred_txt):
                return sum(1.0 for g in t_golds if g in pred_txt) / len(t_golds) * 100.0

            af = greedy_decode_answer(ctrl, tokenizer, q_ids, kv_l, L_p, max_g, mode="live_only")
            sc_f = eval_hit(af)
            r_scores["Full KV (1.0x)"][t_type].append(sc_f)
            r_scores["Full KV (1.0x)"]["All"].append(sc_f)
            r_slots["Full KV (1.0x)"].append(L_p)
            r_comps["Full KV (1.0x)"].append(1.0)

            exp_b = build_explicit_compressed_baselines(ctrl, kv_l, post_q, L_p, sink_len=32, tail_len=64, target_comp=8.0)
            for bk, ml in [
                ("stream", "StreamingLLM (8.0x)"),
                ("snap",   "Offline SnapKV (8.0x)"),
                ("pyr",    "Offline PyramidKV (8.0x)"),
            ]:
                b_kv, b_c, b_s = exp_b[bk]
                ab = greedy_decode_answer(ctrl, tokenizer, q_ids, b_kv, L_p, max_g, mode="live_only")
                sb = eval_hit(ab)
                r_scores[ml][t_type].append(sb)
                r_scores[ml]["All"].append(sb)
                r_slots[ml].append(b_s)
                r_comps[ml].append(b_c)
            del exp_b

            bnk_st, edg_st, cmp_st, sl_st, _, _ = compile_duontk_fast(ctrl, kv_l, pre_q, post_q, ranked_heads, L_p, single_static_ntk=True)
            ast = greedy_decode_answer(ctrl, tokenizer, q_ids, edg_st, L_p, max_g, mode="duontk", bank=bnk_st, top_k=1)
            sst = eval_hit(ast)
            r_scores["Static NTK (EMNLP'25)"][t_type].append(sst)
            r_scores["Static NTK (EMNLP'25)"]["All"].append(sst)
            r_slots["Static NTK (EMNLP'25)"].append(sl_st)
            r_comps["Static NTK (EMNLP'25)"].append(cmp_st)
            del bnk_st, edg_st

            torch.cuda.synchronize()
            tc0 = time.time()
            bnk_8, edg_8, cmp_8, sl_8, C_8, _ = compile_duontk_fast(
                ctrl, kv_l, pre_q, post_q, ranked_heads, L_p, target_compression=8.0, ret_head_frac=0.35, stream_rank=6
            )
            torch.cuda.synchronize()
            r_compile_t.append(time.time() - tc0)
            tk8 = 4 if C_8 >= 8 else 3

            ad8_h = greedy_decode_answer(ctrl, tokenizer, q_ids, edg_8, L_p, max_g, mode="duontk", bank=bnk_8, top_k=tk8, enable_stream=True)
            sd8_h = eval_hit(ad8_h)
            r_scores["Duo-NTK (8.0x, Hybrid)"][t_type].append(sd8_h)
            r_scores["Duo-NTK (8.0x, Hybrid)"]["All"].append(sd8_h)
            r_slots["Duo-NTK (8.0x, Hybrid)"].append(sl_8)
            r_comps["Duo-NTK (8.0x, Hybrid)"].append(cmp_8)

            ad8_s = greedy_decode_answer(ctrl, tokenizer, q_ids, edg_8, L_p, max_g, mode="duontk", bank=bnk_8, top_k=tk8, enable_stream=False)
            sd8_s = eval_hit(ad8_s)
            r_scores["Duo-NTK (8.0x, Shrunk)"][t_type].append(sd8_s)
            r_scores["Duo-NTK (8.0x, Shrunk)"]["All"].append(sd8_s)
            r_slots["Duo-NTK (8.0x, Shrunk)"].append(sl_8)
            r_comps["Duo-NTK (8.0x, Shrunk)"].append(cmp_8)
            del bnk_8, edg_8

            bnk_5, edg_5, cmp_5, sl_5, C_5, _ = compile_duontk_fast(
                ctrl, kv_l, pre_q, post_q, ranked_heads, L_p, target_compression=5.0, ret_head_frac=0.40, stream_rank=8
            )
            tk5 = 5 if C_5 >= 10 else 4
            ad5 = greedy_decode_answer(ctrl, tokenizer, q_ids, edg_5, L_p, max_g, mode="duontk", bank=bnk_5, top_k=tk5, enable_stream=False)
            sd5 = eval_hit(ad5)
            r_scores["Duo-NTK (5.0x, Ours)"][t_type].append(sd5)
            r_scores["Duo-NTK (5.0x, Ours)"]["All"].append(sd5)
            r_slots["Duo-NTK (5.0x, Ours)"].append(sl_5)
            r_comps["Duo-NTK (5.0x, Ours)"].append(cmp_5)
            del bnk_5, edg_5, kv_l, pre_q, post_q
            gc.collect()
            torch.cuda.empty_cache()

        r_summary = {"compile_sec_8x": round(float(np.mean(r_compile_t)), 4), "results": {}}
        log(f"\n=== [{short_label}] RULER {len_key} ({ctx_len} tok, Compile8x={np.mean(r_compile_t)*1000:.1f}ms, Elapsed={time.time()-t_r:.1f}s) ===")
        for m in RULER_METHODS:
            s_n = float(np.mean(r_scores[m]["S-NIAH"]))
            mk_n = float(np.mean(r_scores[m]["MK-NIAH"]))
            ov_n = float(np.mean(r_scores[m]["All"]))
            cr_n = float(np.mean(r_comps[m]))
            sl_n = float(np.mean(r_slots[m]))
            r_summary["results"][m] = {
                "s_niah": round(s_n, 2), "mk_niah": round(mk_n, 2), "overall": round(ov_n, 2),
                "compression": round(cr_n, 2), "active_slots": round(sl_n, 1),
            }
            log(f"  {m:26s} | S-NIAH={s_n:6.1f}% | MK-NIAH={mk_n:6.1f}% | Avg={ov_n:6.1f}% | Comp={cr_n:5.2f}x | Slots={sl_n:6.1f}")

        model_res["ruler"][len_key] = r_summary
        save_checkpoint(master_results)

    ctrl.uninstall()
    del ctrl, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Completed & freed GPU memory for {short_label}!\n")


def main():
    log("=" * 80)
    log("STARTING DUO-NTK CONTINUATION SUITE (QWEN2.5-7B RULER + LLAMA-3.1-8B LONGBENCH & RULER)")
    log("=" * 80)
    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    log(f"GPU: {gpu_name} | VRAM: {vram_gb:.2f} GB | PyTorch: {torch.__version__}")

    lb_data_dir = ensure_longbench_data()

    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r") as f:
            master_results = json.load(f)
    else:
        master_results = {
            "gpu": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "models": {
                "Qwen2.5-7B-Instruct": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "sanity_check": {"top1_agreement_pct": 100.0, "mean_logit_diff": 0.0068},
                    "longbench": PRE_SEEDED_QWEN7B_LB,
                    "ruler": {
                        "4K": {
                            "compile_sec_8x": 3.2589,
                            "results": {
                                "Full KV (1.0x)": {"s_niah": 100.0, "mk_niah": 70.0, "overall": 85.0, "compression": 1.00, "active_slots": 3962.7},
                                "Static NTK (EMNLP'25)": {"s_niah": 0.0, "mk_niah": 0.0, "overall": 0.0, "compression": 24.61, "active_slots": 96.0},
                                "StreamingLLM (8.0x)": {"s_niah": 20.0, "mk_niah": 0.0, "overall": 10.0, "compression": 8.00, "active_slots": 495.4},
                                "Offline SnapKV (8.0x)": {"s_niah": 0.0, "mk_niah": 0.0, "overall": 0.0, "compression": 8.00, "active_slots": 495.4},
                                "Offline PyramidKV (8.0x)": {"s_niah": 0.0, "mk_niah": 0.0, "overall": 0.0, "compression": 8.00, "active_slots": 495.4},
                                "Duo-NTK (8.0x, Hybrid)": {"s_niah": 0.0, "mk_niah": 10.0, "overall": 5.0, "compression": 8.04, "active_slots": 136.6},
                                "Duo-NTK (8.0x, Shrunk)": {"s_niah": 0.0, "mk_niah": 20.0, "overall": 10.0, "compression": 8.04, "active_slots": 136.6},
                                "Duo-NTK (5.0x, Ours)": {"s_niah": 60.0, "mk_niah": 10.0, "overall": 35.0, "compression": 5.01, "active_slots": 356.8},
                            },
                        }
                    },
                    "timing": {"head_profile_sec": 1.0},
                }
            },
        }
        save_checkpoint(master_results)

    if len(master_results["models"].get("Qwen2.5-7B-Instruct", {}).get("ruler", {})) < 3:
        evaluate_model_suite(
            ["Qwen/Qwen2.5-7B-Instruct"],
            "Qwen2.5-7B-Instruct",
            lb_data_dir,
            master_results,
            skip_longbench=True,
        )

    if len(master_results["models"].get("Llama-3.1-8B-Instruct", {}).get("ruler", {})) < 3:
        evaluate_model_suite(
            [
                "unsloth/Meta-Llama-3.1-8B-Instruct",
                "NousResearch/Meta-Llama-3.1-8B-Instruct",
            ],
            "Llama-3.1-8B-Instruct",
            lb_data_dir,
            master_results,
            skip_longbench=False,
        )

    master_results["completed"] = True
    save_checkpoint(master_results)
    print("JSON_SNAPSHOT_START\n" + json.dumps(master_results) + "\nJSON_SNAPSHOT_END", flush=True)
    log("=" * 80)
    log(f"ALL LONGBENCH & RULER SCALE-UP BENCHMARKS COMPLETE! Saved to {RESULTS_PATH}")
    log("=" * 80)


if __name__ == "__main__":
    main()
