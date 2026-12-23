"""
2026 SOTA Training-Free Baselines Benchmark Suite for Duo-NTK (LongBench + RULER 4K/8K/16K):
Evaluates 3 flagship 2026 top-conference training-free KV compression methods at strictly matched
8.0x total memory compression across Qwen/Qwen2.5-7B-Instruct and Meta-Llama-3.1-8B-Instruct:
  1. CapKV (ICML 2026)      -- Information-Theoretic Capacity Maximization via Output-Space Statistical
                               Leverage Scores: Score(i) = w_i * u_i^T (lambda I + sum_j w_j u_j u_j^T)^{-1} u_i
                               (Yang, Tang, Zhen, & Lv, ICML 2026).
  2. CriticalKV (ICML 2026) -- Output-Perturbation-Constrained Adaptive KV Eviction using exact downstream
                               output-projection norms ||v_i W_O^{(h)}||_2 * A_i with cross-head budget allocation
                               (Feng, Lv, Guo, Cao, Zhou, & Xie, ICML 2026).
  3. GRKV (EMNLP 2026)      -- Global Ridge Regression KV Reconstruction over CriticalKV span carriers via
                               Woodbury dual ridge solve on surrogate query window with relative update cap
                               (Peng, Wu, Wu, Han, Xie, Tu, & Lai, EMNLP 2026, 2026.emnlp-main.2199).

Runs ONE incomplete model per clean Colab VM invocation to guarantee zero 12.7GB host-RAM OOM,
saves incremental checkpoints to `/content/duontk_scaleup_results.json`, and emits JSON_SNAPSHOT.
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

RESULTS_PATH = "/content/duontk_scaleup_results.json"
LB_DIR = "/content/longbench_data"

METHODS_2026 = [
    "CapKV (ICML'26, 8.0x)",
    "CriticalKV (ICML'26, 8.0x)",
    "GRKV (EMNLP'26, 8.0x)",
]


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


def precompute_wo_isometries(model, n_layers, n_heads, n_kv_heads, head_dim, device, dtype):
    """
    Precomputes exact D x D output-projection isometry matrices P_{l, h} in R^{D x D}
    such that for any value vector v in R^D on KV head h, u = v @ P_{l, h} satisfies:
      ||u||_2^2 == (1/G) sum_{g=1}^G ||v @ W_O^{(l, h, g)}||_2^2
      <u_i, u_j> == (1/G) sum_{g=1}^G <v_i @ W_O^{(l, h, g)}, v_j @ W_O^{(l, h, g)}>
    Works identically for both standard FP16/BF16 Linear and bitsandbytes NF4 Linear4bit!
    """
    G = n_heads // n_kv_heads
    in_dim = n_heads * head_dim
    eye_in = torch.eye(in_dim, device=device, dtype=dtype)
    wo_factors = []
    with torch.no_grad():
        for l_idx in range(n_layers):
            attn = model.model.layers[l_idx].self_attn
            # Pass identity basis through o_proj -> exact [in_dim, hidden_size] matrix
            W_eff = attn.o_proj(eye_in).float()  # [H * D, hidden_size]
            W_gqa = W_eff.reshape(n_kv_heads, G, head_dim, -1)  # [H_kv, G, D, hidden_size]
            # Gram matrix in value head space: [H_kv, D, D]
            gram_wo = torch.einsum("hgdo,hgeo->hde", W_gqa, W_gqa) / float(G)
            evals, evecs = torch.linalg.eigh(gram_wo)
            evals_pos = evals.clamp(min=1e-8)
            # P_h = evecs * sqrt(evals): [H_kv, D, D] so v @ P_h has exact W_O inner products
            P_layer = evecs * torch.sqrt(evals_pos).unsqueeze(-2)
            wo_factors.append(P_layer.detach())
    del eye_in
    return wo_factors


class Hetero2026Controller:
    def __init__(self, model):
        self.model = model
        self.cfg = model.config
        self.n_layers = self.cfg.num_hidden_layers
        self.n_heads = self.cfg.num_attention_heads
        self.n_kv_heads = self.cfg.num_key_value_heads
        self.gqa_groups = self.n_heads // self.n_kv_heads
        self.head_dim = getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.n_heads)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.float16
            if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).major < 8)
            else torch.bfloat16
        )
        self.mode = "disabled"
        self.hetero_mid = None
        self.orig_forwards = {}
        self.wo_factors = None

    def install(self):
        self.wo_factors = precompute_wo_isometries(
            self.model, self.n_layers, self.n_heads, self.n_kv_heads, self.head_dim, self.device, self.dtype
        )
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

            hm = ctrl.hetero_mid[l_idx]
            if hm is None:
                O_final = O_live
            else:
                K_pad, V_pad, valid_mask, active_h = hm
                M_q = G * q_len
                qg = q_f32[0].contiguous().reshape(H_kv, M_q, D)
                lse_lv = lse_live[0].contiguous().reshape(H_kv, M_q)
                O_lv = O_live[0].contiguous().reshape(H_kv, M_q, D)
                O_merged = O_lv.clone()

                if active_h.any():
                    q_act = qg[active_h]
                    Ka = K_pad[active_h].float()
                    Va = V_pad[active_h].float()
                    vm = valid_mask[active_h].unsqueeze(1)
                    lg_m = torch.matmul(q_act, Ka.transpose(-2, -1)) * inv_sqrt_d
                    lg_m = lg_m.masked_fill(~vm, float("-inf"))
                    lse_m = torch.logsumexp(lg_m, dim=-1)
                    O_m = torch.softmax(lg_m, dim=-1) @ Va

                    lv_a = lse_lv[active_h]
                    ltot_a = torch.logaddexp(lv_a, lse_m)
                    O_merged[active_h] = (
                        torch.exp(lv_a - ltot_a).unsqueeze(-1) * O_lv[active_h]
                        + torch.exp(lse_m - ltot_a).unsqueeze(-1) * O_m
                    )
                O_final = O_merged.reshape(1, H, q_len, D)

            return attn.o_proj(O_final.to(hidden_states.dtype).transpose(1, 2).contiguous().view(bsz, q_len, -1)), None

        return forward


def extract_doc_states_2026(ctrl, prefix_ids, sink_len=32, tail_len=64):
    """
    16K-OOM-Safe Chunked Prefill capturing full KV cache and post-RoPE surrogate/observation
    window queries (`obs_doc = 64`) across all layers (< 60MB CPU RAM!).
    """
    model = ctrl.model
    H, H_kv, G, D = ctrl.n_heads, ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    ctrl.mode = "disabled"
    L_tot = len(prefix_ids)

    obs_doc = min(64, L_tot - sink_len)
    doc_tail_pos = torch.arange(L_tot - obs_doc, L_tot, dtype=torch.long)
    dtail_buf = {li: [] for li in range(ctrl.n_layers)}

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

                m_dt = (doc_tail_pos >= s_off) & (doc_tail_pos < e_off)
                if not m_dt.any():
                    return

                qr = amod.q_proj(hs).reshape(bsz, q_len, H, D).transpose(1, 2)
                kr = amod.k_proj(hs).reshape(bsz, q_len, H_kv, D).transpose(1, 2)
                if pos_emb is not None:
                    cos, sin = pos_emb
                else:
                    cos, sin = model.model.rotary_emb(kr, torch.arange(s_off, e_off, device=hs.device).unsqueeze(0))
                q_rot, _ = apply_rope(qr, kr, cos, sin)
                qg_rot = q_rot[0].reshape(H_kv, G, q_len, D)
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
                model(input_ids=inp_c, cache=pkv, position_ids=pos_c, use_cache=True, logits_to_keep=1)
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

    doc_tails = {li: torch.cat(dtail_buf[li], dim=2) for li in range(ctrl.n_layers)}
    return kv_layers, doc_tails


def build_2026_baselines(ctrl, kv_layers, doc_tails, prefix_len, sink_len=32, tail_len=64, target_comp=8.0):
    """
    Constructs all three 2026 top-venue baselines under STRICTLY MATCHED 8.0x total memory compression:
      1. CapKV (ICML 2026):
         Output-space mutual information capacity maximization via statistical leverage scores:
           u_{h,i} = v_{h,i} @ P_{l,h}  (exact output-projected value direction in R^D)
           A_h = reg * I_D + sum_i w_{h,i} u_{h,i} u_{h,i}^T
           Score_CapKV(h, i) = w_{h,i} * (u_{h,i}^T A_h^{-1} u_{h,i})
      2. CriticalKV (ICML 2026):
         Output-perturbation upper-bound scoring s_{h,i} = Pool_5(A_{h,i}) * ||v_{h,i} W_O^{(l,h)}||_2
         with adaptive per-head budget allocation across all KV heads in layer l.
      3. GRKV (EMNLP 2026):
         Global Ridge Regression KV Reconstruction over CriticalKV span-retained carriers:
           Delta V_h^* = A_ret^T (A_ret A_ret^T + lambda_gr I)^{-1} (Y_full - A_ret V_ret)
         with relative update norm cap ||Delta V_{h,j}||_2 <= 0.10 ||V_{ret,j}||_2 (Peng et al., EMNLP 2026).
    """
    H_kv, G, D = ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    total_heads = ctrl.n_layers * H_kv
    total_budget = max(sink_len + tail_len + 16, int(round(prefix_len / target_comp)))
    mid_budget = total_budget - sink_len - tail_len
    mid_end = prefix_len - tail_len
    mid_len = mid_end - sink_len
    k_keep = min(mid_budget, mid_len)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    eye_d = torch.eye(D, device=ctrl.device, dtype=torch.float32)

    kv_cap = []
    edge_kv = []
    crit_mid = []
    grkv_mid = []

    crit_total_slots = 0

    for l_idx in range(ctrl.n_layers):
        Ka, Va = kv_layers[l_idx]
        Ks_e, Vs_e = Ka[:, :sink_len], Va[:, :sink_len]
        Kt_e, Vt_e = Ka[:, mid_end:], Va[:, mid_end:]
        Km, Vm = Ka[:, sink_len:mid_end], Va[:, sink_len:mid_end]
        Km_f, Vm_f = Km.float(), Vm.float()
        edge_kv.append((torch.cat([Ks_e, Kt_e], dim=1), torch.cat([Vs_e, Vt_e], dim=1)))

        # Surrogate / observation query window Q_win: [H_kv, G * obs_doc, D]
        Q_win = doc_tails[l_idx].to(ctrl.device).reshape(H_kv, -1, D).float()
        # Surrogate full middle attention distribution: [H_kv, M_win, mid_len]
        probs_mid = torch.softmax(torch.matmul(Q_win, Km_f.transpose(-2, -1)) * inv_sqrt_d, dim=-1)
        attn_w = probs_mid.mean(dim=1)  # [H_kv, mid_len]
        w_sm = F.avg_pool1d(attn_w.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)  # [H_kv, mid_len]

        # Output-projected value representations u_{h,i} = v_{h,i} @ P_{l,h}: [H_kv, mid_len, D]
        P_wo = ctrl.wo_factors[l_idx]  # [H_kv, D, D]
        U_proj = torch.matmul(Vm_f, P_wo)  # [H_kv, mid_len, D]
        proj_norms = torch.norm(U_proj, dim=-1)  # exact ||v_{h,i} W_O^{(l,h)}||_2: [H_kv, mid_len]

        # ---------------------------------------------------------------------
        # 1. CapKV (ICML 2026): Log-Det Mutual Information Output Leverage
        # ---------------------------------------------------------------------
        # Weighted output covariance A_h = reg * I_D + sum_i w_{h,i} u_{h,i} u_{h,i}^T
        U_sqrt_w = U_proj * torch.sqrt(w_sm.clamp(min=1e-10)).unsqueeze(-1)  # [H_kv, mid_len, D]
        reg_cap = 0.10 * (U_sqrt_w.pow(2).sum(dim=-2).mean(dim=-1, keepdim=True).unsqueeze(-1) + 1e-4)
        A_cap = (torch.matmul(U_sqrt_w.transpose(-1, -2), U_sqrt_w) + reg_cap * eye_d).contiguous()
        L_cap = torch.linalg.cholesky(A_cap)
        A_inv_U = torch.cholesky_solve(U_proj.transpose(-1, -2).contiguous(), L_cap).transpose(-1, -2)
        quad_u = (U_proj * A_inv_U).sum(dim=-1).clamp(min=0.0)  # u_i^T A_h^{-1} u_i
        cap_score = w_sm * quad_u
        cap_sm = F.avg_pool1d(cap_score.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        ti_cap = torch.sort(torch.topk(cap_sm, k=k_keep, dim=-1).indices, dim=-1).values
        ie_cap = ti_cap.unsqueeze(-1).expand(-1, -1, D)
        kv_cap.append((
            torch.cat([Ks_e, torch.gather(Km, 1, ie_cap), Kt_e], dim=1),
            torch.cat([Vs_e, torch.gather(Vm, 1, ie_cap), Vt_e], dim=1),
        ))

        # ---------------------------------------------------------------------
        # 2. CriticalKV (ICML 2026): Output-Perturbation Adaptive Eviction
        # ---------------------------------------------------------------------
        # Perturbation score = smoothed attention mass * downstream W_O value norm
        crit_score = w_sm * (proj_norms / (proj_norms.mean(dim=-1, keepdim=True) + 1e-6))
        crit_sm = F.avg_pool1d(crit_score.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)

        layer_tot_mid = H_kv * k_keep
        min_floor = min(8, k_keep)
        top_floor_idx = torch.topk(crit_sm, k=min_floor, dim=-1).indices
        boosted = crit_sm.clone()
        boosted.scatter_(1, top_floor_idx, float(crit_sm.max().item()) + 10.0)
        global_top = torch.topk(boosted.view(-1), k=min(layer_tot_mid, H_kv * mid_len)).indices
        sel_mask = torch.zeros(H_kv * mid_len, dtype=torch.bool, device=ctrl.device)
        sel_mask[global_top] = True
        sel_mask = sel_mask.view(H_kv, mid_len)

        b_heads = sel_mask.sum(dim=-1)
        b_max = max(1, int(b_heads.max().item()))
        K_pad_crit = torch.zeros((H_kv, b_max, D), dtype=ctrl.dtype, device=ctrl.device)
        V_pad_crit = torch.zeros((H_kv, b_max, D), dtype=ctrl.dtype, device=ctrl.device)
        V_pad_grkv = torch.zeros((H_kv, b_max, D), dtype=ctrl.dtype, device=ctrl.device)
        vm_crit = torch.zeros((H_kv, b_max), dtype=torch.bool, device=ctrl.device)
        act_crit = b_heads > 0

        # Subsample up to M_sub = 96 surrogate queries for fast Woodbury dual ridge solve in GRKV
        M_win_tot = Q_win.shape[1]
        if M_win_tot > 96:
            q_sub_idx = torch.linspace(0, M_win_tot - 1, 96, device=ctrl.device).long()
            Q_sub = Q_win[:, q_sub_idx, :]               # [H_kv, 96, D]
            P_sub = probs_mid[:, q_sub_idx, :]           # [H_kv, 96, mid_len]
        else:
            Q_sub = Q_win
            P_sub = probs_mid
        M_sub = Q_sub.shape[1]
        Y_full_sub = torch.matmul(P_sub, Vm_f)           # [H_kv, M_sub, D]
        eye_msub = torch.eye(M_sub, device=ctrl.device, dtype=torch.float32)

        # ---------------------------------------------------------------------
        # 3. GRKV (EMNLP 2026): Global Ridge Regression over CriticalKV Carriers
        # ---------------------------------------------------------------------
        for h in range(H_kv):
            bh = int(b_heads[h].item())
            crit_total_slots += (sink_len + tail_len + bh)
            if bh > 0:
                idx_h = torch.nonzero(sel_mask[h], as_tuple=False).squeeze(-1)
                Kh_ret = Km_f[h, idx_h]                  # [bh, D]
                Vh_ret = Vm_f[h, idx_h]                  # [bh, D]
                K_pad_crit[h, :bh] = Kh_ret.to(ctrl.dtype)
                V_pad_crit[h, :bh] = Vh_ret.to(ctrl.dtype)
                vm_crit[h, :bh] = True

                # Compressed attention matrix A_ret on surrogate query window Q_sub[h]: [M_sub, bh]
                A_ret = torch.softmax(torch.matmul(Q_sub[h], Kh_ret.T) * inv_sqrt_d, dim=-1)
                res_Y = Y_full_sub[h] - torch.matmul(A_ret, Vh_ret)  # [M_sub, D]

                # Woodbury dual ridge solve: Delta V^* = A_ret^T (A_ret A_ret^T + lambda_gr I)^{-1} res_Y
                lambda_gr = 0.25
                gram_dual = (torch.matmul(A_ret, A_ret.T) + lambda_gr * eye_msub).contiguous()
                L_dual = torch.linalg.cholesky(gram_dual)
                alpha_dual = torch.cholesky_solve(res_Y.contiguous(), L_dual)  # [M_sub, D]
                delta_V = torch.matmul(A_ret.T, alpha_dual)                    # [bh, D]

                # GRKV relative update cap (0.10 * ||V_ret||_2 per carrier token)
                v_norm = torch.norm(Vh_ret, dim=-1, keepdim=True) + 1e-6
                dv_norm = torch.norm(delta_V, dim=-1, keepdim=True) + 1e-8
                cap_scale = torch.clamp(0.10 * v_norm / dv_norm, max=1.0)
                Vh_grkv = Vh_ret + cap_scale * delta_V
                V_pad_grkv[h, :bh] = Vh_grkv.to(ctrl.dtype)

        crit_mid.append((K_pad_crit, V_pad_crit, vm_crit, act_crit))
        grkv_mid.append((K_pad_crit, V_pad_grkv, vm_crit, act_crit))

    comp_cap = prefix_len / total_budget
    slots_crit_avg = crit_total_slots / total_heads
    comp_crit = (total_heads * prefix_len) / crit_total_slots

    return {
        "CapKV (ICML'26, 8.0x)": ("live_only", kv_cap, None, comp_cap, float(total_budget)),
        "CriticalKV (ICML'26, 8.0x)": ("hetero_mid", edge_kv, crit_mid, comp_crit, float(slots_crit_avg)),
        "GRKV (EMNLP'26, 8.0x)": ("hetero_mid", edge_kv, grkv_mid, comp_crit, float(slots_crit_avg)),
    }


def make_cache(kv_list):
    c = DynamicCache()
    for l_idx, (kt, vt) in enumerate(kv_list):
        c.update(kt.unsqueeze(0).clone(), vt.unsqueeze(0).clone(), l_idx)
    return c


def greedy_decode_answer(ctrl, tokenizer, query_ids, cache_kv, start_pos, max_new_tokens, mode="live_only", hetero_mid=None):
    ctrl.mode = mode
    ctrl.hetero_mid = hetero_mid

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


def run_2026_for_model(model_candidates, short_label, lb_data_dir, master_results):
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
                log(f"Loaded {cand} in {time.time() - t0:.2f}s | VRAM_Alloc={torch.cuda.memory_allocated()/1e9:.2f}GB")
                return mdl, tok, cand
            except Exception as e:
                log(f"  Candidate {cand} failed ({e}), trying fallback...")
        return None, None, None

    model, tokenizer, _ = _load_candidate(compute_dtype)
    assert model is not None, f"Could not load {model_candidates}"

    ctrl = Hetero2026Controller(model)
    ctrl.dtype = compute_dtype
    ctrl.install()
    log(f"  Precomputed exact W_O output-projection isometries across {ctrl.n_layers} layers!")

    model_res = master_results["models"][short_label]

    # --- 1. LongBench 5 Tasks ---
    for task_name, tcfg in LONGBENCH_TASKS.items():
        existing_res = model_res["longbench"][task_name]["results"]
        if all(m in existing_res for m in METHODS_2026):
            log(f"  [{short_label}] Skipping already-merged 2026 LongBench task: {task_name}")
            continue

        items = load_longbench_subset(lb_data_dir, task_name, n_samples=16)
        scores_acc = {m: [] for m in METHODS_2026}
        comp_ratios = {m: [] for m in METHODS_2026}
        active_slots_acc = {m: [] for m in METHODS_2026}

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

            kv_l, doc_tails = extract_doc_states_2026(ctrl, p_ids)
            max_g = tcfg["max_gen"]

            b_pack = build_2026_baselines(ctrl, kv_l, doc_tails, L_p, sink_len=32, tail_len=64, target_comp=8.0)
            for m_name in METHODS_2026:
                mode_m, cache_m, hmid_m, comp_m, slots_m = b_pack[m_name]
                ans_m = greedy_decode_answer(ctrl, tokenizer, q_ids, cache_m, L_p, max_g, mode=mode_m, hetero_mid=hmid_m)
                scores_acc[m_name].append(score_longbench_item(task_name, ans_m, row["answers"]))
                comp_ratios[m_name].append(comp_m)
                active_slots_acc[m_name].append(slots_m)

            del b_pack, kv_l, doc_tails
            ctrl.hetero_mid = None
            gc.collect()

            if idx_i == 0 or (idx_i + 1) % 8 == 0:
                log(f"  [{short_label} | {task_name}] Doc {idx_i+1}/{len(items)} "
                    f"(CapKV={scores_acc[METHODS_2026[0]][-1]:.1f}, "
                    f"CritKV={scores_acc[METHODS_2026[1]][-1]:.1f}, "
                    f"GRKV={scores_acc[METHODS_2026[2]][-1]:.1f})")

        log(f"\n=== [{short_label}] 2026 Baselines LongBench: {task_name} ({time.time()-t_task:.1f}s) ===")
        for m in METHODS_2026:
            sc_m, cr_m, sl_m = float(np.mean(scores_acc[m])), float(np.mean(comp_ratios[m])), float(np.mean(active_slots_acc[m]))
            existing_res[m] = {"score": round(sc_m, 2), "avg_compression": round(cr_m, 2), "avg_active_slots": round(sl_m, 1)}
            log(f"  {m:28s} | {tcfg['metric']:7s}={sc_m:6.2f} | Comp={cr_m:5.2f}x | ActiveSlots={sl_m:6.1f}")
        save_checkpoint(master_results)

    # --- 2. RULER (4K, 8K, 16K) ---
    for ctx_len in [4096, 8192, 16384]:
        len_key = f"{ctx_len // 1024}K"
        existing_r = model_res["ruler"][len_key]["results"]
        if all(m in existing_r for m in METHODS_2026):
            log(f"  [{short_label}] Skipping already-merged 2026 RULER {len_key}")
            continue

        suite = build_ruler_suite(tokenizer, target_tokens=ctx_len, n_single=5, n_multikey=5)
        r_scores = {m: {"S-NIAH": [], "MK-NIAH": [], "All": []} for m in METHODS_2026}
        r_slots = {m: [] for m in METHODS_2026}
        r_comps = {m: [] for m in METHODS_2026}

        t_r = time.time()
        for item in suite:
            p_ids, q_ids = format_chat_split(
                tokenizer, short_label, item["context"], item["question"], max_ctx_tokens=ctx_len + 128
            )
            L_p = len(p_ids)
            kv_l, doc_tails = extract_doc_states_2026(ctrl, p_ids)
            max_g = item["max_gen"]
            t_type = item["type"]
            t_golds = item["targets"]

            def eval_hit(pred_txt):
                return sum(1.0 for g in t_golds if g in pred_txt) / len(t_golds) * 100.0

            b_pack = build_2026_baselines(ctrl, kv_l, doc_tails, L_p, sink_len=32, tail_len=64, target_comp=8.0)
            for m_name in METHODS_2026:
                mode_m, cache_m, hmid_m, comp_m, slots_m = b_pack[m_name]
                ans_m = greedy_decode_answer(ctrl, tokenizer, q_ids, cache_m, L_p, max_g, mode=mode_m, hetero_mid=hmid_m)
                sm = eval_hit(ans_m)
                r_scores[m_name][t_type].append(sm)
                r_scores[m_name]["All"].append(sm)
                r_slots[m_name].append(slots_m)
                r_comps[m_name].append(comp_m)

            del b_pack, kv_l, doc_tails
            ctrl.hetero_mid = None
            gc.collect()
            torch.cuda.empty_cache()

        log(f"\n=== [{short_label}] 2026 Baselines RULER {len_key} ({time.time()-t_r:.1f}s) ===")
        for m in METHODS_2026:
            s_n = float(np.mean(r_scores[m]["S-NIAH"]))
            mk_n = float(np.mean(r_scores[m]["MK-NIAH"]))
            ov_n = float(np.mean(r_scores[m]["All"]))
            cr_n = float(np.mean(r_comps[m]))
            sl_n = float(np.mean(r_slots[m]))
            existing_r[m] = {
                "s_niah": round(s_n, 2), "mk_niah": round(mk_n, 2), "overall": round(ov_n, 2),
                "compression": round(cr_n, 2), "active_slots": round(sl_n, 1),
            }
            log(f"  {m:28s} | S-NIAH={s_n:6.1f}% | MK-NIAH={mk_n:6.1f}% | Avg={ov_n:6.1f}% | Comp={cr_n:5.2f}x | Slots={sl_n:6.1f}")
        save_checkpoint(master_results)

    ctrl.uninstall()
    del ctrl, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Completed 2026 baselines for {short_label}!\n")


def main():
    log("=" * 80)
    log("STARTING 2026 SOTA BASELINES SUITE (CapKV ICML'26, CriticalKV ICML'26, GRKV EMNLP'26)")
    log("=" * 80)
    assert torch.cuda.is_available(), "CUDA GPU required!"
    log(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")
    assert os.path.exists(RESULTS_PATH), f"Missing {RESULTS_PATH}!"

    with open(RESULTS_PATH, "r") as f:
        master_results = json.load(f)

    lb_data_dir = ensure_longbench_data()

    def model_needs_2026(m_label):
        m_res = master_results["models"][m_label]
        lb_ok = all(all(m in m_res["longbench"][t]["results"] for m in METHODS_2026) for t in LONGBENCH_TASKS)
        rl_ok = all(all(m in m_res["ruler"][k]["results"] for m in METHODS_2026) for k in ["4K", "8K", "16K"])
        return not (lb_ok and rl_ok)

    # Run ONE incomplete model per clean VM session to avoid 12.7GB host RAM multi-model pressure!
    if model_needs_2026("Qwen2.5-7B-Instruct"):
        run_2026_for_model(
            ["Qwen/Qwen2.5-7B-Instruct"],
            "Qwen2.5-7B-Instruct",
            lb_data_dir,
            master_results,
        )
        stage_done = "QWEN2.5-7B"
    elif model_needs_2026("Llama-3.1-8B-Instruct"):
        run_2026_for_model(
            ["unsloth/Meta-Llama-3.1-8B-Instruct", "NousResearch/Meta-Llama-3.1-8B-Instruct"],
            "Llama-3.1-8B-Instruct",
            lb_data_dir,
            master_results,
        )
        master_results["baselines_2026_completed"] = True
        stage_done = "LLAMA-3.1-8B (ALL DONE)"
    else:
        master_results["baselines_2026_completed"] = True
        stage_done = "ALREADY COMPLETE"

    save_checkpoint(master_results)
    print("JSON_SNAPSHOT_START\n" + json.dumps(master_results) + "\nJSON_SNAPSHOT_END", flush=True)
    log("=" * 80)
    log(f"2026 BASELINES STAGE COMPLETE: {stage_done}")
    log("=" * 80)


if __name__ == "__main__":
    main()
