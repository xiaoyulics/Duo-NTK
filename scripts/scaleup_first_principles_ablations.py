"""
First-Principles Diagnostic & Ablation Suite for Duo-NTK (One Model Per Clean Colab Session):
  1. Closed-Form Out-of-Sample Wiener Shrinkage (`Duo-NTK (Closed-Form Wiener, 8.0x)`):
     Implements Proposition 3.4 directly during prefix compilation with zero task labels:
     splits Target-RoPE calibration queries into N_fit=256 fit queries and N_val=128 disjoint
     post-prefix validation queries, solving the exact 2x2 non-negative Wiener normal equations
     (alpha_0,h*, alpha_1,h*) minimizing E_{q in Q_val} || O_fused(q) - O_exact(q) ||_2^2.
  2. Orthogonal Mechanism Ablations (at strictly matched 8.0x total memory on LongBench + RULER 16K):
     - `Ablation: w/o Target-RoPE (Historical RoPE)` (fits operators & global salience on unrotated intra-doc queries)
     - `Ablation: w/o Ridge Leverage` (removes Nystrom ridge-leverage prior from retrieval salience)
     - `Ablation: w/o Span Pooling (w=1)` (pointwise token top-k without 5-gram contiguous pooling)
  3. Decode-Time Top-k Routing Pareto Scan on RULER 16K (8.0x compiled cache, k in {2, 4, 8, 16, 32}):
     Isolates compile-time anchor retention vs. decode-time Top-k chunk truncation, and measures
     compile wall-clock time (s), total compressed cache memory (MB), and active HBM I/O bytes/step.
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
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
except ImportError:
    AutoModelForCausalLM = AutoTokenizer = DynamicCache = None

RESULTS_PATH = "/content/duontk_ablations_results.json"
LB_DIR = "/content/longbench_data"


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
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
    seed_offset = sum((idx + 1) * ord(ch) for idx, ch in enumerate(task_name)) % 997
    rng_lb = random.Random(2026 + seed_offset)
    rng_lb.shuffle(items)
    return items[:n_samples]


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
    cos_u = cos.unsqueeze(1) if cos.dim() == 3 else cos
    sin_u = sin.unsqueeze(1) if sin.dim() == 3 else sin
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def repeat_kv_heads(x, n_rep):
    if n_rep == 1:
        return x
    b, h_kv, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)


def solve_closed_form_wiener_2d(Delta_true, X0, X1, ridge=1e-4):
    """
    Exact closed-form 2x2 non-negative Wiener normal equations per streaming head h:
        min_{alpha0 in [0,1], alpha1 >= 0, alpha1 <= alpha0}
            sum_{q in Q_val} || alpha0 * X0(q) + alpha1 * X1(q) - Delta_true(q) ||_2^2
    Shapes:
      Delta_true, X0, X1: [H_str, N_val, D]
    Returns:
      alpha0: [H_str] in [0, 1] (zero-order mean confidence gate)
      alpha1: [H_str] in [0, 1] (first-order NTK slope shrinkage weight)
      r2_val: [H_str] (out-of-sample relative risk reduction)
    """
    H_s = Delta_true.shape[0]
    g00 = (X0 * X0).sum(dim=(-2, -1))
    g11 = (X1 * X1).sum(dim=(-2, -1))
    g01 = (X0 * X1).sum(dim=(-2, -1))
    b0 = (X0 * Delta_true).sum(dim=(-2, -1))
    b1 = (X1 * Delta_true).sum(dim=(-2, -1))
    tot_var = (Delta_true * Delta_true).sum(dim=(-2, -1)) + 1e-8

    # Candidate 1: Interior 2x2 ridge-stabilized Wiener solution
    r0 = ridge * (g00 + 1e-6)
    r1 = ridge * (g11 + 1e-6)
    a00 = g00 + r0
    a11 = g11 + r1
    det = (a00 * a11 - g01 * g01).clamp(min=1e-12)
    u0 = ((a11 * b0 - g01 * b1) / det).clamp(0.0, 1.0)
    u1 = ((a00 * b1 - g01 * b0) / det).clamp(0.0, 1.0)
    u1 = torch.minimum(u1, u0)

    # Candidate 2: Pure zero-order mean shrinkage (alpha1 = 0)
    z0 = (b0 / (g00 + r0 + 1e-8)).clamp(0.0, 1.0)
    z1 = torch.zeros_like(z0)

    # Candidate 3: Complete shrinkage to live cache (alpha0 = 0, alpha1 = 0)
    n0 = torch.zeros_like(z0)
    n1 = torch.zeros_like(z0)

    def eval_err(c0, c1):
        pred = c0.view(H_s, 1, 1) * X0 + c1.view(H_s, 1, 1) * X1
        return ((pred - Delta_true) ** 2).sum(dim=(-2, -1))

    err_u = eval_err(u0, u1)
    err_z = eval_err(z0, z1)
    err_n = eval_err(n0, n1)

    best0, best1, best_err = u0.clone(), u1.clone(), err_u.clone()
    m_z = err_z < best_err
    best0 = torch.where(m_z, z0, best0)
    best1 = torch.where(m_z, z1, best1)
    best_err = torch.where(m_z, err_z, best_err)

    m_n = err_n <= best_err
    best0 = torch.where(m_n, n0, best0)
    best1 = torch.where(m_n, n1, best1)
    best_err = torch.where(m_n, err_n, best_err)

    r2_gain = (1.0 - best_err / tot_var).clamp(min=0.0)
    return best0, best1, r2_gain


class DuoNTKAblationController:
    def __init__(self, model):
        self.model = model
        self.cfg = model.config
        self.n_layers = self.cfg.num_hidden_layers
        self.n_heads = self.cfg.num_attention_heads
        self.n_kv_heads = getattr(self.cfg, "num_key_value_heads", self.n_heads)
        self.head_dim = getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.n_heads)
        self.gqa_groups = self.n_heads // self.n_kv_heads
        self.device = next(model.parameters()).device
        self.dtype = torch.float16
        self.mode = "disabled"
        self.bank = None
        self.top_k = 4
        self.streaming_regime = "wiener"  # "wiener", "unshrunk", "zero"
        self._orig_forwards = {}

    def patch(self):
        for l_idx, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            self._orig_forwards[l_idx] = attn.forward
            attn.forward = self._make_forward(l_idx, attn)

    def unpatch(self):
        for l_idx, layer in enumerate(self.model.model.layers):
            if l_idx in self._orig_forwards:
                layer.self_attn.forward = self._orig_forwards[l_idx]
        self._orig_forwards.clear()

    def _make_forward(self, l_idx, attn):
        ctrl = self
        H, H_kv, G, D = ctrl.n_heads, ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
        inv_sqrt_d = 1.0 / math.sqrt(D)

        def forward(
            hidden_states,
            position_embeddings=None,
            attention_mask=None,
            past_key_values=None,
            past_key_value=None,
            cache_position=None,
            position_ids=None,
            **kwargs,
        ):
            if ctrl.mode == "disabled":
                return ctrl._orig_forwards[l_idx](
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    **kwargs,
                )

            cache = kwargs.get("cache", None)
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

            if ctrl.mode == "duontk":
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
                if len(str_idx) > 0 and ctrl.streaming_regime != "zero":
                    q_str = qg[str_idx]
                    k_mean = lb["k_mean"].float()
                    b_cal = lb["b_cal"].float()
                    lse_cs = torch.einsum("hmd,hcd->hmc", q_str, k_mean) * inv_sqrt_d + b_cal.unsqueeze(1)
                    lse_pref_s = torch.logsumexp(lse_cs, dim=-1)
                    probs_cs = torch.softmax(lse_cs, dim=-1)

                    v_mean = lb["v_mean"].float()  # [H_str, C, D]
                    O_mean = torch.einsum("hmc,hcd->hmd", probs_cs, v_mean)
                    q_cent = (q_str - lb["q_mean"].float().unsqueeze(1)) * inv_sqrt_d  # [H_str, M_q, D]
                    lat = torch.einsum("hmd,hcdr->hmcr", q_cent, lb["A"].float())
                    dO_cs = torch.einsum("hmcr,hcrd->hmcd", lat, lb["B"].float())
                    dO_ntk = torch.einsum("hmc,hmcd->hmd", probs_cs, dO_cs)

                    lv_s = lse_lv[str_idx]
                    ltot_s = torch.logaddexp(lv_s, lse_pref_s)
                    w_mid = torch.exp(lse_pref_s - ltot_s).unsqueeze(-1)  # [H_str, M_q, 1]

                    if ctrl.streaming_regime == "wiener":
                        a0 = lb["alpha0"].float().view(-1, 1, 1)
                        a1 = lb["alpha1"].float().view(-1, 1, 1)
                    else:
                        a0 = torch.ones((len(str_idx), 1, 1), device=q.device)
                        a1 = torch.ones((len(str_idx), 1, 1), device=q.device)

                    O_lv_s = O_lv[str_idx]
                    O_merged[str_idx] = O_lv_s + w_mid * (a0 * (O_mean - O_lv_s) + a1 * dO_ntk)

                O_final = O_merged.reshape(1, H, q_len, D)
            else:
                O_final = O_live

            return attn.o_proj(O_final.to(hidden_states.dtype).transpose(1, 2).contiguous().view(bsz, q_len, -1)), None

        return forward


def extract_doc_states(ctrl, prefix_ids, sink_len=32, tail_len=64, need_full_post_q=False):
    model = ctrl.model
    H, H_kv, G, D = ctrl.n_heads, ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    ctrl.mode = "disabled"
    L_tot = len(prefix_ids)

    if L_tot > 544:
        pre_pos_set = torch.linspace(sink_len, L_tot - 1, 512).long()
    else:
        pre_pos_set = torch.arange(L_tot, dtype=torch.long)

    raw_mid = max(64, L_tot - sink_len - tail_len)
    C_chunks = max(4, min(32, raw_mid // 384))
    m_c = raw_mid // C_chunks
    obs_c = min(24, m_c)
    obs_doc = min(48, L_tot - sink_len)

    chunk_tail_indices = []
    for c in range(C_chunks):
        c_end = sink_len + (c + 1) * m_c
        chunk_tail_indices.extend(range(c_end - obs_c, c_end))
    chunk_tail_pos = torch.tensor(chunk_tail_indices, dtype=torch.long)
    doc_tail_pos = torch.arange(L_tot - obs_doc, L_tot, dtype=torch.long)

    pre_q_buf = {li: [] for li in range(ctrl.n_layers)}
    hist_q_buf = {li: [] for li in range(ctrl.n_layers)}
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

                if pos_emb is not None:
                    cos, sin = pos_emb
                else:
                    cos, sin = model.model.rotary_emb(kr, torch.arange(s_off, e_off, device=hs.device).unsqueeze(0))
                q_rot, _ = apply_rope(qr, kr, cos, sin)
                qg_rot = q_rot[0].reshape(H_kv, G, q_len, D)

                m_pre = (pre_pos_set >= s_off) & (pre_pos_set < e_off)
                if m_pre.any():
                    loc_p = (pre_pos_set[m_pre] - s_off).to(hs.device)
                    pre_q_buf[li].append(qr[0, :, loc_p, :].detach())
                    hist_q_buf[li].append(q_rot[0, :, loc_p, :].detach())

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
                _ = model(input_ids=inp_c, cache=pkv, position_ids=pos_c, use_cache=True, logits_to_keep=1)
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
    hist_q = {li: torch.cat(hist_q_buf[li], dim=1) for li in range(ctrl.n_layers)}
    if need_full_post_q:
        post_q = {"full": {li: torch.cat(full_post_buf[li], dim=2) for li in range(ctrl.n_layers)}}
    else:
        post_q = {
            "C_chunks": C_chunks,
            "obs_c": obs_c,
            "hist_q": hist_q,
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
    return ranked, scores


def sample_calibration_queries_split(ctrl, pre_q_layer, hist_q_layer, prefix_len, n_fit_tok=128, n_val_tok=64, use_target_rope=True):
    """
    Splits across token positions so BOTH Q_fit [H_kv, G * n_fit_tok, D] and
    disjoint Q_val [H_kv, G * n_val_tok, D] cover 100% of all G GQA query heads!
     Note: Q_val ALWAYS uses post-prefix Target-RoPE positions so out-of-sample Wiener
    shrinkage is evaluated on the true downstream post-prefix query distribution.
    """
    H_kv, G, D = ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    n_tot = n_fit_tok + n_val_tok
    n_avail = pre_q_layer.shape[1]
    if n_avail >= n_tot:
        perm = torch.randperm(n_avail, device=ctrl.device)[:n_tot]
    else:
        perm = torch.randint(0, n_avail, (n_tot,), device=ctrl.device)
    idx_fit, idx_val = perm[:n_fit_tok], perm[n_fit_tok:]

    if use_target_rope:
        q_sub_f = pre_q_layer[:, idx_fit, :].unsqueeze(0)
        pos_f = prefix_len + torch.randint(0, 32, (1, n_fit_tok), device=ctrl.device)
        cos_f, sin_f = ctrl.model.model.rotary_emb(q_sub_f, pos_f)
        qf_rot, _ = apply_rope(q_sub_f, q_sub_f, cos_f, sin_f)
        Q_fit = qf_rot[0].reshape(H_kv, G * n_fit_tok, D).float()
    else:
        Q_fit = hist_q_layer[:, idx_fit, :].reshape(H_kv, G * n_fit_tok, D).float()

    q_sub_v = pre_q_layer[:, idx_val, :].unsqueeze(0)
    pos_v = prefix_len + torch.randint(0, 32, (1, n_val_tok), device=ctrl.device)
    cos_v, sin_v = ctrl.model.model.rotary_emb(q_sub_v, pos_v)
    qv_rot, _ = apply_rope(q_sub_v, q_sub_v, cos_v, sin_v)
    Q_val = qv_rot[0].reshape(H_kv, G * n_val_tok, D).float()
    return Q_fit, Q_val


def compile_duontk_first_principles(
    ctrl,
    kv_layers,
    pre_q,
    post_q,
    ranked_heads,
    prefix_len,
    sink_len=32,
    tail_len=64,
    target_compression=8.0,
    ret_head_frac=0.35,
    stream_rank=6,
    use_target_rope=True,
    use_leverage=True,
    span_pool_k=5,
):
    """
    Compiles Duo-NTK with exact closed-form out-of-sample Wiener shrinkage (Prop. 3.4)
    and strictly matched total memory budget (counting every single stored float, including
    v_mean, q_mean, alpha0, alpha1, A_c, B_c, k_mean, b_cal, K_anc, V_anc, and edge KV).
    """
    t0 = time.perf_counter()
    H_kv, G, D = ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    total_heads = ctrl.n_layers * H_kv
    mid_start = sink_len
    raw_mid_len = prefix_len - sink_len - tail_len

    C_chunks = post_q["C_chunks"]
    m_c = raw_mid_len // C_chunks
    eff_tail_start = mid_start + C_chunks * m_c
    n_ret_total = int(round(total_heads * ret_head_frac))
    n_str_total = total_heads - n_ret_total

    orig_total_floats = total_heads * 2 * prefix_len * D
    allowed_floats = orig_total_floats / target_compression
    explicit_edge_floats = total_heads * 2 * (sink_len + (prefix_len - eff_tail_start)) * D

    # Exact float count of centered Wiener-NTK streaming operators:
    # per (str_head, chunk): A [D x r_s], B [r_s x D], v_mean [D], k_mean [D], b_cal [1]
    # per str_head: q_mean [D], alpha0 [1], alpha1 [1]
    stream_op_floats = n_str_total * (C_chunks * (2 * stream_rank * D + 2 * D + 1) + (D + 2))
    rem_budget_for_ret = max(allowed_floats - explicit_edge_floats - stream_op_floats, n_ret_total * C_chunks * 8 * 2 * D)
    n_anc = max(8, min(int(rem_budget_for_ret // (n_ret_total * C_chunks * 2 * D)), m_c))

    ret_set = set(ranked_heads[:n_ret_total])
    bank = []
    comp_floats = explicit_edge_floats
    inv_sqrt_d = 1.0 / math.sqrt(D)
    eye_d = torch.eye(D, device=ctrl.device, dtype=torch.float32)

    alpha0_stats, gamma_stats, r2_stats = [], [], []

    for l_idx in range(ctrl.n_layers):
        K_all, V_all = kv_layers[l_idx]
        K_mid = K_all[:, mid_start:eff_tail_start, :].reshape(H_kv, C_chunks, m_c, D)
        V_mid = V_all[:, mid_start:eff_tail_start, :].reshape(H_kv, C_chunks, m_c, D)
        K_edge_l = torch.cat([K_all[:, :sink_len, :], K_all[:, eff_tail_start:, :]], dim=1)
        V_edge_l = torch.cat([V_all[:, :sink_len, :], V_all[:, eff_tail_start:, :]], dim=1)

        ret_h = [h for h in range(H_kv) if (l_idx, h) in ret_set]
        str_h = [h for h in range(H_kv) if (l_idx, h) not in ret_set]

        Q_fit_all, Q_val_all = sample_calibration_queries_split(
            ctrl, pre_q[l_idx], post_q["hist_q"][l_idx], prefix_len,
            n_fit_tok=96, n_val_tok=48, use_target_rope=use_target_rope
        )

        layer_entry = {
            "ret_idx": torch.tensor(ret_h, dtype=torch.long, device=ctrl.device),
            "str_idx": torch.tensor(str_h, dtype=torch.long, device=ctrl.device),
            "K_anc": None, "V_anc": None, "A": None, "B": None,
            "v_mean": None, "q_mean": None, "k_mean": None, "b_cal": None,
            "alpha0": None, "alpha1": None,
            "log_sub_ratio": math.log(max(1.0, m_c / max(1, n_anc))),
        }

        if len(ret_h) > 0:
            rt = layer_entry["ret_idx"]
            Kr, Vr = K_mid[rt].float(), V_mid[rt].float()
            Q_glob = Q_fit_all[rt]

            obs_c = post_q["obs_c"]
            ct_layer = post_q["chunk_tails"][l_idx].to(ctrl.device)
            Q_tail = ct_layer[rt].reshape(len(ret_h), G, C_chunks, obs_c, D).permute(0, 2, 1, 3, 4).reshape(len(ret_h), C_chunks, G * obs_c, D).float()

            sal_tail = torch.softmax(torch.einsum("hcwd,hcmd->hcwm", Q_tail, Kr) * inv_sqrt_d, dim=-1).mean(dim=-2)
            sal_glob = torch.softmax(torch.einsum("hnd,hcmd->hcnm", Q_glob, Kr) * inv_sqrt_d, dim=-1).mean(dim=-2)

            if use_leverage:
                Kc_c = (Kr - Kr.mean(dim=-2, keepdim=True)).contiguous()
                reg_scale = 0.5 * (Kc_c.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-4)
                gram = (torch.matmul(Kc_c.transpose(-1, -2), Kc_c) + reg_scale * eye_d).contiguous()
                L_gram = torch.linalg.cholesky(gram)
                dual = torch.cholesky_solve(Kc_c.transpose(-1, -2).contiguous(), L_gram).transpose(-1, -2)
                lev = (Kc_c * dual).sum(dim=-1)
                lev_n = lev / (lev.sum(dim=-1, keepdim=True) + 1e-8)
                imp = 0.50 * sal_tail + 0.35 * sal_glob + 0.15 * lev_n
            else:
                imp = (0.50 / 0.85) * sal_tail + (0.35 / 0.85) * sal_glob

            if span_pool_k > 1:
                pad_k = span_pool_k // 2
                imp_sm = F.avg_pool1d(imp.reshape(-1, 1, m_c), kernel_size=span_pool_k, stride=1, padding=pad_k).reshape(len(ret_h), C_chunks, m_c)
            else:
                imp_sm = imp

            anc_idx, _ = torch.sort(torch.topk(imp_sm, k=n_anc, dim=-1).indices, dim=-1)
            idx_e = anc_idx.unsqueeze(-1).expand(-1, -1, -1, D)
            layer_entry["K_anc"] = torch.gather(Kr, 2, idx_e).to(ctrl.dtype)
            layer_entry["V_anc"] = torch.gather(Vr, 2, idx_e).to(ctrl.dtype)
            comp_floats += len(ret_h) * C_chunks * 2 * n_anc * D

        if len(str_h) > 0:
            st = layer_entry["str_idx"]
            Ks, Vs = K_mid[st].float(), V_mid[st].float()
            Ke_s, Ve_s = K_edge_l[st].float(), V_edge_l[st].float()

            Q_fit = Q_fit_all[st]
            Q_val = Q_val_all[st]
            n_fit = Q_fit.shape[1]

            q_mean = Q_fit.mean(dim=1)  # [H_str, D]
            Phi_fit = (Q_fit - q_mean.unsqueeze(1)) * inv_sqrt_d  # [H_str, n_fit, D]
            # Data-adaptive ridge penalty scaled to trace/D
            lam = ((Phi_fit * Phi_fit).sum(dim=(-2, -1)) / max(1, D) * (D / max(1, n_fit))).clamp(min=1.0).view(-1, 1, 1)
            gram_p = (torch.matmul(Phi_fit.transpose(-1, -2), Phi_fit) + lam * eye_d.unsqueeze(0)).contiguous()
            L_ch = torch.linalg.cholesky(gram_p)

            lg_fit = torch.einsum("hnd,hcmd->hcnm", Q_fit, Ks) * inv_sqrt_d
            lse_fit = torch.logsumexp(lg_fit, dim=-1)
            O_fit = torch.softmax(lg_fit, dim=-1) @ Vs  # [H_str, C, n_fit, D]

            v_mean = O_fit.mean(dim=2)  # [H_str, C, D]
            Y_fit = O_fit - v_mean.unsqueeze(2)

            rhs = torch.einsum("hnp,hcnd->hcpd", Phi_fit, Y_fit).contiguous()
            L_ch_exp = L_ch.unsqueeze(1).expand(-1, C_chunks, -1, -1).contiguous()
            Z_cent = torch.cholesky_solve(rhs, L_ch_exp)  # [H_str, C, D, D]

            U, S, Vt = torch.linalg.svd(Z_cent, full_matrices=False)
            A_lr = U[..., :stream_rank] * S[..., :stream_rank].unsqueeze(-2)  # [H_str, C, D, r_s]
            B_lr = Vt[..., :stream_rank, :]  # [H_str, C, r_s, D]

            km = Ks.mean(dim=-2)  # [H_str, C, D]
            res_lse = lse_fit - torch.einsum("hnd,hcd->hcn", Q_fit, km) * inv_sqrt_d
            bc = res_lse.mean(dim=-1)  # [H_str, C]

            # Holdout closed-form 2D Wiener calibration against exact full-prefix attention!
            lg_val_edge = torch.matmul(Q_val, Ke_s.transpose(-1, -2)) * inv_sqrt_d  # [H_str, n_val, L_edge]
            lse_val_lv = torch.logsumexp(lg_val_edge, dim=-1)  # [H_str, n_val]
            O_val_lv = torch.softmax(lg_val_edge, dim=-1) @ Ve_s  # [H_str, n_val, D]

            lg_val_mid = torch.einsum("hnd,hcmd->hcnm", Q_val, Ks) * inv_sqrt_d  # [H_str, C, n_val, m_c]
            lse_val_c_true = torch.logsumexp(lg_val_mid, dim=-1).transpose(1, 2)  # [H_str, n_val, C]
            O_val_c_true = (torch.softmax(lg_val_mid, dim=-1) @ Vs).permute(0, 2, 1, 3)  # [H_str, n_val, C, D]
            lse_val_mid_true = torch.logsumexp(lse_val_c_true, dim=-1)
            probs_val_true = torch.softmax(lse_val_c_true, dim=-1)
            O_val_mid_true = torch.einsum("hnc,hncd->hnd", probs_val_true, O_val_c_true)
            ltot_true = torch.logaddexp(lse_val_lv, lse_val_mid_true)
            O_val_exact = torch.exp(lse_val_lv - ltot_true).unsqueeze(-1) * O_val_lv + \
                          torch.exp(lse_val_mid_true - ltot_true).unsqueeze(-1) * O_val_mid_true

            # Predicted streaming estimator components on Q_val
            lse_val_cs_hat = torch.einsum("hnd,hcd->hnc", Q_val, km) * inv_sqrt_d + bc.unsqueeze(1)
            lse_val_pref_hat = torch.logsumexp(lse_val_cs_hat, dim=-1)
            probs_val_hat = torch.softmax(lse_val_cs_hat, dim=-1)
            ltot_hat = torch.logaddexp(lse_val_lv, lse_val_pref_hat)
            w_mid_hat = torch.exp(lse_val_pref_hat - ltot_hat).unsqueeze(-1)  # [H_str, n_val, 1]

            O_val_mean = torch.einsum("hnc,hcd->hnd", probs_val_hat, v_mean)
            Phi_val = (Q_val - q_mean.unsqueeze(1)) * inv_sqrt_d
            lat_v = torch.einsum("hnd,hcdr->hncr", Phi_val, A_lr)
            dO_v = torch.einsum("hnc,hncr,hcrd->hnd", probs_val_hat, lat_v, B_lr)

            Delta_true = O_val_exact - O_val_lv
            X0 = w_mid_hat * (O_val_mean - O_val_lv)
            X1 = w_mid_hat * dO_v
            a0_opt, a1_opt, r2_val = solve_closed_form_wiener_2d(Delta_true, X0, X1)

            alpha0_stats.extend(a0_opt.detach().cpu().tolist())
            gamma_eff = (a1_opt / (a0_opt + 1e-6)).clamp(0.0, 1.0)
            gamma_stats.extend(gamma_eff.detach().cpu().tolist())
            r2_stats.extend(r2_val.detach().cpu().tolist())

            layer_entry["A"] = A_lr.to(ctrl.dtype)
            layer_entry["B"] = B_lr.to(ctrl.dtype)
            layer_entry["v_mean"] = v_mean.to(ctrl.dtype)
            layer_entry["q_mean"] = q_mean.to(ctrl.dtype)
            layer_entry["k_mean"] = km.to(ctrl.dtype)
            layer_entry["b_cal"] = bc.to(ctrl.dtype)
            layer_entry["alpha0"] = a0_opt.to(ctrl.dtype)
            layer_entry["alpha1"] = a1_opt.to(ctrl.dtype)
            comp_floats += len(str_h) * (C_chunks * (2 * stream_rank * D + 2 * D + 1) + (D + 2))

        bank.append(layer_entry)

    edge_kv = []
    for l_idx in range(ctrl.n_layers):
        Ka, Va = kv_layers[l_idx]
        edge_kv.append((
            torch.cat([Ka[:, :sink_len, :], Ka[:, eff_tail_start:, :]], dim=1),
            torch.cat([Va[:, :sink_len, :], Va[:, eff_tail_start:, :]], dim=1),
        ))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    compile_sec = time.perf_counter() - t0

    actual_comp = orig_total_floats / comp_floats
    edge_slots = sink_len + (prefix_len - eff_tail_start)
    avg_active_slots = edge_slots + (n_ret_total / total_heads) * min(4, C_chunks) * n_anc
    mem_mb = (comp_floats * 2.0) / (1024.0 ** 2)  # FP16 bytes -> MB
    stats = {
        "compile_sec": compile_sec,
        "mem_mb": mem_mb,
        "full_kv_mb": (orig_total_floats * 2.0) / (1024.0 ** 2),
        "C_chunks": C_chunks,
        "n_anc": n_anc,
        "edge_slots": edge_slots,
        "n_ret_total": n_ret_total,
        "total_heads": total_heads,
        "mean_alpha0": float(np.mean(alpha0_stats)) if alpha0_stats else 0.0,
        "mean_gamma": float(np.mean(gamma_stats)) if gamma_stats else 0.0,
        "frac_active_wiener": float(np.mean([g > 0.05 for g in gamma_stats])) if gamma_stats else 0.0,
        "mean_val_r2": float(np.mean(r2_stats)) if r2_stats else 0.0,
    }
    return bank, edge_kv, actual_comp, avg_active_slots, stats


def make_dynamic_cache(kv_tuples):
    c = DynamicCache()
    for l_idx, (k, v) in enumerate(kv_tuples):
        c.update(k.unsqueeze(0).clone(), v.unsqueeze(0).clone(), l_idx)
    return c


@torch.no_grad()
def generate_answer(ctrl, tokenizer, base_kv_tuples, query_ids, prefix_len, max_new_tokens=32, mode="duontk", bank=None, top_k=4, streaming_regime="wiener"):
    ctrl.mode = mode
    ctrl.bank = bank
    ctrl.top_k = top_k
    ctrl.streaming_regime = streaming_regime
    pkv = make_dynamic_cache(base_kv_tuples)

    q_len = len(query_ids)
    inp = torch.tensor([query_ids], dtype=torch.long, device=ctrl.device)
    pos = torch.arange(prefix_len, prefix_len + q_len, device=ctrl.device).unsqueeze(0)
    out = ctrl.model(input_ids=inp, cache=pkv, position_ids=pos, use_cache=True, logits_to_keep=1)
    next_tok = int(out.logits[0, -1].argmax().item())
    gen_ids = [next_tok]
    eos_id = tokenizer.eos_token_id

    for step in range(1, max_new_tokens):
        if eos_id is not None and next_tok == eos_id:
            break
        cur_pos = torch.tensor([[prefix_len + q_len + step - 1]], device=ctrl.device)
        cur_inp = torch.tensor([[next_tok]], dtype=torch.long, device=ctrl.device)
        out = ctrl.model(input_ids=cur_inp, cache=pkv, position_ids=cur_pos, use_cache=True, logits_to_keep=1)
        next_tok = int(out.logits[0, -1].argmax().item())
        gen_ids.append(next_tok)

    ctrl.mode = "disabled"
    ctrl.bank = None
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def load_model_4bit(model_candidates):
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    c_dtype = torch.float16 if props.major < 8 else torch.bfloat16

    q_cfg = None
    if vram_gb < 22.0:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            import subprocess
            log("Installing bitsandbytes for 16GB GPU weight-only NF4 loading...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.43.0"])
        from transformers import BitsAndBytesConfig
        q_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=c_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    last_err = None
    for m_id in model_candidates:
        try:
            log(f"Loading backbone {m_id} (dtype={c_dtype}, 4bit={q_cfg is not None}) ...")
            t0 = time.time()
            tok = AutoTokenizer.from_pretrained(m_id)
            l_kw = dict(dtype=c_dtype, attn_implementation="sdpa", device_map="cuda", low_cpu_mem_usage=True)
            if q_cfg is not None:
                l_kw["quantization_config"] = q_cfg
            model = AutoModelForCausalLM.from_pretrained(m_id, **l_kw)
            model.eval()
            if c_dtype == torch.float16:
                for _lyr in model.model.layers:
                    _lyr.mlp.down_proj.register_forward_pre_hook(lambda m, a: (a[0].clamp(-16384.0, 16384.0),))
                    _lyr.mlp.down_proj.register_forward_hook(lambda m, a, o: o.clamp(-16384.0, 16384.0))
            log(f"Loaded {m_id} in {time.time() - t0:.2f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")
            return m_id, model, tok, c_dtype
        except Exception as e:
            log(f"  Candidate {m_id} failed: {e}")
            last_err = e
    raise RuntimeError(f"All model candidates failed: {last_err}")


def save_checkpoint(data):
    tmp = RESULTS_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, RESULTS_PATH)


def run_ablations_for_model(model_candidates, short_name, lb_data_dir, master_results):
    set_seed(42)
    m_id, model, tokenizer, c_dtype = load_model_4bit(model_candidates)
    ctrl = DuoNTKAblationController(model)
    ctrl.dtype = c_dtype
    ctrl.patch()

    if short_name not in master_results["models"]:
        master_results["models"][short_name] = {
            "model_id": m_id,
            "longbench": {},
            "ruler_wiener": {},
            "ruler_16k_ablations": {},
            "ruler_16k_topk_pareto": {},
            "hardware_profile": {},
        }
    m_res = master_results["models"][short_name]
    ranked_heads, _ = profile_model_retrieval_heads(ctrl, tokenizer)

    ablation_methods = [
        "Duo-NTK (Closed-Form Wiener, 8.0x)",
        "Ablation: w/o Target-RoPE (8.0x)",
        "Ablation: w/o Ridge Leverage (8.0x)",
        "Ablation: w/o Span Pooling w=1 (8.0x)",
    ]

    # 1. LongBench 5-task evaluation (exact same 16-doc subset & chat template as main tables)
    for task_name, t_cfg in LONGBENCH_TASKS.items():
        if task_name in m_res["longbench"] and all(k in m_res["longbench"][task_name] for k in ablation_methods):
            log(f"[{short_name}] LongBench {task_name} already checkpointed.")
            continue

        items = load_longbench_subset(lb_data_dir, task_name, n_samples=16)
        acc = {m: [] for m in ablation_methods}
        comps = {m: [] for m in ablation_methods}
        slots = {m: [] for m in ablation_methods}
        wiener_meta = {"alpha0": [], "gamma": [], "compile_sec": [], "mem_mb": []}

        log(f"[{short_name}] LongBench '{task_name}' ({len(items)} docs)...")
        for row in items:
            p_ids, q_ids = format_chat_split(
                tokenizer, short_name,
                t_cfg["ctx_header"] + row["context"],
                t_cfg["q_template"].format(input=row["input"]),
                max_ctx_tokens=6144,
            )
            L_p = len(p_ids)
            if L_p < 512:
                continue
            ans = row["answers"]
            kv_l, pre_q, post_q = extract_doc_states(ctrl, p_ids, sink_len=32, tail_len=64, need_full_post_q=False)

            for m_label, tr_flag, lv_flag, sp_k in [
                ("Duo-NTK (Closed-Form Wiener, 8.0x)", True, True, 5),
                ("Ablation: w/o Target-RoPE (8.0x)", False, True, 5),
                ("Ablation: w/o Ridge Leverage (8.0x)", True, False, 5),
                ("Ablation: w/o Span Pooling w=1 (8.0x)", True, True, 1),
            ]:
                b_m, e_m, c_m, sl_m, st_m = compile_duontk_first_principles(
                    ctrl, kv_l, pre_q, post_q, ranked_heads, L_p,
                    target_compression=8.0, use_target_rope=tr_flag, use_leverage=lv_flag, span_pool_k=sp_k
                )
                pred_m = generate_answer(ctrl, tokenizer, e_m, q_ids, L_p, t_cfg["max_gen"], bank=b_m, top_k=4, streaming_regime="wiener")
                acc[m_label].append(score_longbench_item(task_name, pred_m, ans))
                comps[m_label].append(c_m)
                slots[m_label].append(sl_m)
                if m_label == "Duo-NTK (Closed-Form Wiener, 8.0x)":
                    wiener_meta["alpha0"].append(st_m["mean_alpha0"])
                    wiener_meta["gamma"].append(st_m["mean_gamma"])
                    wiener_meta["compile_sec"].append(st_m["compile_sec"])
                    wiener_meta["mem_mb"].append(st_m["mem_mb"])
                del b_m, e_m

            del kv_l, pre_q, post_q
            torch.cuda.empty_cache()

        m_res["longbench"][task_name] = {
            m: {
                "score": round(float(np.mean(acc[m])), 2),
                "avg_compression": round(float(np.mean(comps[m])), 2),
                "avg_active_slots": round(float(np.mean(slots[m])), 1),
            }
            for m in ablation_methods
        }
        m_res["longbench"][task_name]["wiener_diagnostics"] = {
            "mean_alpha0": round(float(np.mean(wiener_meta["alpha0"])), 3),
            "mean_gamma": round(float(np.mean(wiener_meta["gamma"])), 3),
            "mean_compile_sec": round(float(np.mean(wiener_meta["compile_sec"])), 3),
            "mean_cache_mb": round(float(np.mean(wiener_meta["mem_mb"])), 2),
        }
        for m in ablation_methods:
            log(f"  -> {task_name:15s} | {m:38s}: {m_res['longbench'][task_name][m]['score']:5.2f}")
        save_checkpoint(master_results)

    # 2. RULER 4K, 8K, 16K (exact build_ruler_suite protocol!) + 16K Ablations & Top-k Pareto Scan
    for ctx_len in [4096, 8192, 16384]:
        len_key = f"{ctx_len // 1024}K"
        if len_key in m_res["ruler_wiener"] and (ctx_len != 16384 or m_res.get("ruler_16k_done", False)):
            log(f"[{short_name}] RULER {len_key} already checkpointed.")
            continue

        log(f"[{short_name}] Running RULER {len_key} ...")
        suite = build_ruler_suite(tokenizer, target_tokens=ctx_len, n_single=5, n_multikey=5)
        w_scores = {"S-NIAH": [], "MK-NIAH": [], "All": [], "slots": [], "comp": [], "compile_sec": [], "mem_mb": [], "full_mb": [], "alpha0": [], "gamma": []}
        topk_list = [2, 4, 8, 16, 32]
        pareto_acc = {k: {"S-NIAH": [], "MK-NIAH": [], "All": [], "slots": [], "hbm_mb": []} for k in topk_list}
        ab16_acc = {m: {"S-NIAH": [], "MK-NIAH": [], "All": [], "slots": [], "comp": []} for m in ablation_methods[1:]}

        for item in suite:
            p_ids, q_ids = format_chat_split(
                tokenizer, short_name, item["context"], item["question"], max_ctx_tokens=ctx_len + 128
            )
            L_p = len(p_ids)
            kv_l, pre_q, post_q = extract_doc_states(ctrl, p_ids, sink_len=32, tail_len=64, need_full_post_q=False)
            max_g = item["max_gen"]
            t_type = item["type"]
            t_golds = item["targets"]

            def eval_hit(pred_txt):
                return sum(1.0 for g in t_golds if g in pred_txt) / len(t_golds) * 100.0

            b_w, e_w, c_w, sl_w, st_w = compile_duontk_first_principles(
                ctrl, kv_l, pre_q, post_q, ranked_heads, L_p,
                target_compression=8.0, use_target_rope=True, use_leverage=True, span_pool_k=5
            )
            ans_k4 = generate_answer(ctrl, tokenizer, e_w, q_ids, L_p, max_g, bank=b_w, top_k=4, streaming_regime="wiener")
            sc_k4 = eval_hit(ans_k4)
            w_scores[t_type].append(sc_k4)
            w_scores["All"].append(sc_k4)
            w_scores["slots"].append(sl_w)
            w_scores["comp"].append(c_w)
            w_scores["compile_sec"].append(st_w["compile_sec"])
            w_scores["mem_mb"].append(st_w["mem_mb"])
            w_scores["full_mb"].append(st_w["full_kv_mb"])
            w_scores["alpha0"].append(st_w["mean_alpha0"])
            w_scores["gamma"].append(st_w["mean_gamma"])

            if ctx_len == 16384:
                for k_scan in topk_list:
                    k_eff = min(k_scan, st_w["C_chunks"])
                    act_sl = st_w["edge_slots"] + (st_w["n_ret_total"] / st_w["total_heads"]) * k_eff * st_w["n_anc"]
                    hbm_mb = (st_w["total_heads"] * 2 * act_sl * ctrl.head_dim * 2.0) / (1024.0 ** 2)
                    sc_k = sc_k4 if k_scan == 4 else eval_hit(
                        generate_answer(ctrl, tokenizer, e_w, q_ids, L_p, max_g, bank=b_w, top_k=k_scan, streaming_regime="wiener")
                    )
                    pareto_acc[k_scan][t_type].append(sc_k)
                    pareto_acc[k_scan]["All"].append(sc_k)
                    pareto_acc[k_scan]["slots"].append(act_sl)
                    pareto_acc[k_scan]["hbm_mb"].append(hbm_mb)

                for ab_label, tr_flag, lv_flag, sp_k in [
                    ("Ablation: w/o Target-RoPE (8.0x)", False, True, 5),
                    ("Ablation: w/o Ridge Leverage (8.0x)", True, False, 5),
                    ("Ablation: w/o Span Pooling w=1 (8.0x)", True, True, 1),
                ]:
                    b_ab, e_ab, c_ab, sl_ab, _ = compile_duontk_first_principles(
                        ctrl, kv_l, pre_q, post_q, ranked_heads, L_p,
                        target_compression=8.0, use_target_rope=tr_flag, use_leverage=lv_flag, span_pool_k=sp_k
                    )
                    sc_ab = eval_hit(generate_answer(ctrl, tokenizer, e_ab, q_ids, L_p, max_g, bank=b_ab, top_k=4, streaming_regime="wiener"))
                    ab16_acc[ab_label][t_type].append(sc_ab)
                    ab16_acc[ab_label]["All"].append(sc_ab)
                    ab16_acc[ab_label]["slots"].append(sl_ab)
                    ab16_acc[ab_label]["comp"].append(c_ab)
                    del b_ab, e_ab

            del b_w, e_w, kv_l, pre_q, post_q
            gc.collect()
            torch.cuda.empty_cache()

        m_res["ruler_wiener"][len_key] = {
            "s_niah": round(float(np.mean(w_scores["S-NIAH"])), 2),
            "mk_niah": round(float(np.mean(w_scores["MK-NIAH"])), 2),
            "overall": round(float(np.mean(w_scores["All"])), 2),
            "compression": round(float(np.mean(w_scores["comp"])), 2),
            "active_slots": round(float(np.mean(w_scores["slots"])), 1),
            "compile_sec": round(float(np.mean(w_scores["compile_sec"])), 3),
            "cache_mb": round(float(np.mean(w_scores["mem_mb"])), 2),
            "full_kv_mb": round(float(np.mean(w_scores["full_mb"])), 2),
            "mean_alpha0": round(float(np.mean(w_scores["alpha0"])), 3),
            "mean_gamma": round(float(np.mean(w_scores["gamma"])), 3),
        }
        log(f"  -> RULER {len_key} Closed-Form Wiener: S={m_res['ruler_wiener'][len_key]['s_niah']}% | MK={m_res['ruler_wiener'][len_key]['mk_niah']}% | Avg={m_res['ruler_wiener'][len_key]['overall']}% (compile={m_res['ruler_wiener'][len_key]['compile_sec']}s, MB={m_res['ruler_wiener'][len_key]['cache_mb']})")

        if ctx_len == 16384:
            m_res["hardware_profile"]["16k"] = m_res["ruler_wiener"]["16K"]
            for k_scan in topk_list:
                pa = pareto_acc[k_scan]
                m_res["ruler_16k_topk_pareto"][f"k={k_scan}"] = {
                    "s_niah": round(float(np.mean(pa["S-NIAH"])), 2),
                    "mk_niah": round(float(np.mean(pa["MK-NIAH"])), 2),
                    "overall": round(float(np.mean(pa["All"])), 2),
                    "active_slots": round(float(np.mean(pa["slots"])), 1),
                    "active_hbm_mb_per_token": round(float(np.mean(pa["hbm_mb"])), 2),
                }
                log(f"     [Top-k={k_scan:2d}] slots={m_res['ruler_16k_topk_pareto'][f'k={k_scan}']['active_slots']:5.1f} | Avg={m_res['ruler_16k_topk_pareto'][f'k={k_scan}']['overall']:5.1f}%")

            m_res["ruler_16k_ablations"]["Duo-NTK (Closed-Form Wiener, 8.0x)"] = m_res["ruler_wiener"]["16K"]
            for ab_label in ablation_methods[1:]:
                aa = ab16_acc[ab_label]
                m_res["ruler_16k_ablations"][ab_label] = {
                    "s_niah": round(float(np.mean(aa["S-NIAH"])), 2),
                    "mk_niah": round(float(np.mean(aa["MK-NIAH"])), 2),
                    "overall": round(float(np.mean(aa["All"])), 2),
                    "active_slots": round(float(np.mean(aa["slots"])), 1),
                    "compression": round(float(np.mean(aa["comp"])), 2),
                }
                log(f"     [{ab_label}] Avg={m_res['ruler_16k_ablations'][ab_label]['overall']:5.1f}%")
            m_res["ruler_16k_done"] = True

        save_checkpoint(master_results)

    ctrl.unpatch()
    del ctrl, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def run_local_cpu_unit_test():
    """Fast local CPU PyTorch sanity test verifying 2D Wiener solver, compiler & forward einsums."""
    set_seed(123)
    H_s, N_v, D = 10, 64, 32
    X0 = torch.randn(H_s, N_v, D)
    X1 = torch.randn(H_s, N_v, D)
    Delta = 0.15 * torch.randn(H_s, N_v, D)
    Delta[5:] += 0.80 * X0[5:] + 0.50 * X1[5:]
    a0, a1, r2 = solve_closed_form_wiener_2d(Delta, X0, X1)
    assert a0.shape == (H_s,) and a1.shape == (H_s,) and r2.shape == (H_s,)
    assert float(a0[:5].mean()) < 0.08, f"Expected noisy heads to shrink near 0, got {a0[:5]}"
    assert float(a0[5:].mean()) > 0.70 and float(a1[5:].mean()) > 0.40, f"Expected signal heads to retain >0.7/>0.4, got {a0[5:]}, {a1[5:]}"
    print(f"[UNIT TEST 1 PASSED] Noisy heads alpha0={a0[:5].mean():.3f}, alpha1={a1[:5].mean():.3f} | Signal heads alpha0={a0[5:].mean():.3f}, alpha1={a1[5:].mean():.3f}, R2={r2[5:].mean():.3f}")

    class MockRotary(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.d = d
        def forward(self, x, position_ids):
            freqs = 10000.0 ** (-torch.arange(0, self.d // 2, dtype=torch.float32) * 2.0 / self.d)
            ang = position_ids.float().unsqueeze(-1) * freqs
            emb = torch.cat([ang, ang], dim=-1)
            return emb.cos(), emb.sin()

    class MockAttn(nn.Module):
        def __init__(self, h, h_kv, d):
            super().__init__()
            self.q_proj = nn.Linear(h * d, h * d, bias=False)
            self.k_proj = nn.Linear(h * d, h_kv * d, bias=False)
            self.v_proj = nn.Linear(h * d, h_kv * d, bias=False)
            self.o_proj = nn.Linear(h * d, h * d, bias=False)
        def forward(self, hidden_states, **kwargs):
            return hidden_states, None

    class MockLayer(nn.Module):
        def __init__(self, h, h_kv, d):
            super().__init__()
            self.self_attn = MockAttn(h, h_kv, d)

    class MockInner(nn.Module):
        def __init__(self, L, h, h_kv, d):
            super().__init__()
            self.layers = nn.ModuleList([MockLayer(h, h_kv, d) for _ in range(L)])
            self.rotary_emb = MockRotary(d)

    class MockCfg:
        num_hidden_layers = 2
        num_attention_heads = 8
        num_key_value_heads = 4
        head_dim = 32
        hidden_size = 256

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = MockCfg()
            self.model = MockInner(2, 8, 4, 32)

    m = MockModel()
    ctrl = DuoNTKAblationController(m)
    ctrl.dtype = torch.float32
    ctrl.patch()
    L_p, C_c, obs_c = 1600, 4, 24
    kv_layers = [(torch.randn(4, L_p, 32), torch.randn(4, L_p, 32)) for _ in range(2)]
    pre_q = {li: torch.randn(8, 200, 32) for li in range(2)}
    post_q = {
        "C_chunks": C_c,
        "obs_c": obs_c,
        "hist_q": {li: torch.randn(8, 200, 32) for li in range(2)},
        "chunk_tails": {li: torch.randn(4, 2, C_c * obs_c, 32) for li in range(2)},
    }
    ranked = [(0, 0), (1, 1), (0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3)]
    for tr_f, lv_f, sp_k in [(True, True, 5), (False, True, 5), (True, False, 5), (True, True, 1)]:
        bank, edge_kv, comp, slots, st = compile_duontk_first_principles(
            ctrl, kv_layers, pre_q, post_q, ranked, L_p,
            target_compression=8.0, use_target_rope=tr_f, use_leverage=lv_f, span_pool_k=sp_k
        )
        ctrl.mode = "duontk"
        ctrl.bank = bank
        ctrl.top_k = 2
        hs = torch.randn(1, 5, 256)
        pos_ids = torch.arange(L_p, L_p + 5).unsqueeze(0)
        out_y, _ = m.model.layers[0].self_attn(hs, position_ids=pos_ids)
        assert out_y.shape == (1, 5, 256) and not torch.isnan(out_y).any()
    print(f"[UNIT TEST 2 PASSED] End-to-end compile & forward verified! comp={comp:.2f}x, slots={slots:.1f}")


TARGET_MODEL = os.environ.get("DUONTK_TARGET_MODEL", "auto")


def main():
    if "--unit-test" in sys.argv:
        run_local_cpu_unit_test()
        return

    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r") as f:
            master_results = json.load(f)
    else:
        master_results = {"models": {}, "completed": False}

    lb_data_dir = ensure_longbench_data()

    def needs_run(m_key):
        m = master_results.get("models", {}).get(m_key, {})
        return not m.get("ruler_16k_done", False) or len(m.get("longbench", {})) < 5

    if TARGET_MODEL == "qwen" or (TARGET_MODEL == "auto" and needs_run("Qwen2.5-7B-Instruct")):
        run_ablations_for_model(
            ["Qwen/Qwen2.5-7B-Instruct"],
            "Qwen2.5-7B-Instruct",
            lb_data_dir,
            master_results,
        )
        stage_done = "QWEN2.5-7B"
    elif TARGET_MODEL == "llama" or (TARGET_MODEL == "auto" and needs_run("Llama-3.1-8B-Instruct")):
        run_ablations_for_model(
            ["unsloth/Meta-Llama-3.1-8B-Instruct", "NousResearch/Meta-Llama-3.1-8B-Instruct"],
            "Llama-3.1-8B-Instruct",
            lb_data_dir,
            master_results,
        )
        master_results["completed"] = True
        stage_done = "LLAMA-3.1-8B (ALL DONE)"
    else:
        master_results["completed"] = True
        stage_done = "ALREADY COMPLETE"

    save_checkpoint(master_results)
    print("JSON_SNAPSHOT_START\n" + json.dumps(master_results) + "\nJSON_SNAPSHOT_END", flush=True)
    log(f"FIRST-PRINCIPLES ABLATION STAGE COMPLETE: {stage_done}")


if __name__ == "__main__":
    main()
