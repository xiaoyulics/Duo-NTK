"""
Incremental Targeted Baseline Suite for Duo-NTK (LongBench + RULER 4K/8K/16K):
Evaluates 4 high-priority reviewer baselines at strictly matched 8.0x total memory compression
across BOTH Qwen/Qwen2.5-7B-Instruct and Meta-Llama-3.1-8B-Instruct, using the EXACT same
16-document LongBench seeds, prompts, RULER haystacks, NF4+FP16 loading, and metrics:
  1. H2O (8.0x)          -- Global cumulative Heavy-Hitter Oracle (Zhang et al., NeurIPS 2023)
  2. CaM (8.0x)          -- Cache Merging of evicted values into surviving anchors (Zhang et al., ICML 2024)
  3. Ada-KV (8.0x)       -- Adaptive per-head budget allocation within each layer (Feng et al., 2024 / ICLR 2025)
  4. DuoAttention (8.0x) -- Retrieval vs. Streaming head split at matched 8.0x budget (Xiao et al., ICLR 2025)

Merges results directly into `/content/duontk_scaleup_results.json` and prints a full JSON snapshot on completion.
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

EXTRA_LB_METHODS = [
    "H2O (8.0x)",
    "CaM (8.0x)",
    "Ada-KV (8.0x)",
    "DuoAttention (8.0x)",
]

EXTRA_RULER_METHODS = [
    "H2O (8.0x)",
    "CaM (8.0x)",
    "Ada-KV (8.0x)",
    "DuoAttention (8.0x)",
]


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


class HeteroBaselineController:
    """
    Supports both standard homogeneous per-layer caches (`live_only`, used by H2O and CaM)
    AND exact heterogeneous per-KV-head caches (`hetero_mid`, used by Ada-KV and DuoAttention,
    where different KV heads within the same layer retain different numbers of KV slots via
    exact Partitioned LSE Monoid combination with live Sink + Tail + Query!).
    """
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
        self.hetero_mid = None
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

            # Exact heterogeneous per-head middle cache merged via LSE monoid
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
                # active_h: boolean [H_kv] indicating heads with >0 middle tokens
                M_q = G * q_len
                qg = q_f32[0].contiguous().reshape(H_kv, M_q, D)
                lse_lv = lse_live[0].contiguous().reshape(H_kv, M_q)
                O_lv = O_live[0].contiguous().reshape(H_kv, M_q, D)
                O_merged = O_lv.clone()

                if active_h.any():
                    q_act = qg[active_h]                           # [H_a, M_q, D]
                    Ka = K_pad[active_h].float()                   # [H_a, B_max, D]
                    Va = V_pad[active_h].float()                   # [H_a, B_max, D]
                    vm = valid_mask[active_h].unsqueeze(1)         # [H_a, 1, B_max]
                    lg_m = torch.matmul(q_act, Ka.transpose(-2, -1)) * inv_sqrt_d
                    lg_m = lg_m.masked_fill(~vm, float("-inf"))
                    lse_m = torch.logsumexp(lg_m, dim=-1)          # [H_a, M_q]
                    O_m = torch.softmax(lg_m, dim=-1) @ Va         # [H_a, M_q, D]

                    lv_a = lse_lv[active_h]
                    ltot_a = torch.logaddexp(lv_a, lse_m)
                    O_merged[active_h] = (
                        torch.exp(lv_a - ltot_a).unsqueeze(-1) * O_lv[active_h]
                        + torch.exp(lse_m - ltot_a).unsqueeze(-1) * O_m
                    )
                O_final = O_merged.reshape(1, H, q_len, D)

            return attn.o_proj(O_final.to(hidden_states.dtype).transpose(1, 2).contiguous().view(bsz, q_len, -1)), None

        return forward


def extract_doc_states_for_baselines(ctrl, prefix_ids, sink_len=32, tail_len=64, need_full_post_q=False):
    """
    16K-OOM-Safe Chunked Prefill capturing:
      - Full KV cache across all layers
      - Doc-tail post-RoPE queries (`obs_doc = 48`) for Ada-KV & DuoAttention
      - Strided global prefix post-RoPE queries (`n_stride = 384` across [sink_len, L_tot)) + exact positions
        for faithful H2O & CaM cumulative causal Heavy-Hitter attention scoring (<90MB RAM!).
    """
    model = ctrl.model
    H, H_kv, G, D = ctrl.n_heads, ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    ctrl.mode = "disabled"
    L_tot = len(prefix_ids)

    obs_doc = min(48, L_tot - sink_len)
    doc_tail_pos = torch.arange(L_tot - obs_doc, L_tot, dtype=torch.long)

    if L_tot > 416:
        stride_pos = torch.linspace(sink_len, L_tot - 1, 384).long()
    else:
        stride_pos = torch.arange(sink_len, L_tot, dtype=torch.long)

    dtail_buf = {li: [] for li in range(ctrl.n_layers)}
    stride_buf = {li: [] for li in range(ctrl.n_layers)}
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

                if need_full_post_q:
                    full_post_buf[li].append(qg_rot.detach().cpu())
                else:
                    m_dt = (doc_tail_pos >= s_off) & (doc_tail_pos < e_off)
                    if m_dt.any():
                        loc_dt = (doc_tail_pos[m_dt] - s_off).to(hs.device)
                        dtail_buf[li].append(qg_rot[:, :, loc_dt, :].detach().cpu())
                    m_st = (stride_pos >= s_off) & (stride_pos < e_off)
                    if m_st.any():
                        loc_st = (stride_pos[m_st] - s_off).to(hs.device)
                        stride_buf[li].append(qg_rot[:, :, loc_st, :].detach().cpu())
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

    if need_full_post_q:
        post_q = {"full": {li: torch.cat(full_post_buf[li], dim=2) for li in range(ctrl.n_layers)}}
    else:
        post_q = {
            "stride_pos": stride_pos,
            "stride_q": {li: torch.cat(stride_buf[li], dim=2) for li in range(ctrl.n_layers)},
            "doc_tails": {li: torch.cat(dtail_buf[li], dim=2) for li in range(ctrl.n_layers)},
        }
    return kv_layers, post_q


def profile_model_retrieval_heads(ctrl, tokenizer):
    calib_txt = ""
    rng = random.Random(777)
    for i in range(18):
        calib_txt += ESSAY_BLOCKS[i % len(ESSAY_BLOCKS)] + f"\nRecord #{i}: Code-{rng.randint(1000,9999)} assigned to {CITIES[i % len(CITIES)]}. "
        calib_txt += f"Verify Record #{max(0, i-3)}: Code for {CITIES[max(0, i-3) % len(CITIES)]} is active.\n\n"
    ids = tokenizer.encode(calib_txt, add_special_tokens=True)[:2048]
    kv_l, post_q_dict = extract_doc_states_for_baselines(ctrl, ids, need_full_post_q=True)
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


def build_four_targeted_baselines(
    ctrl, kv_layers, post_q, ranked_heads, prefix_len, sink_len=32, tail_len=64, target_comp=8.0, ret_frac=0.35
):
    """
    Constructs all 4 targeted baselines under STRICTLY MATCHED 8.0x total memory compression:
      1. H2O (8.0x): Global cumulative causal heavy-hitter eviction across prefix queries.
      2. CaM (8.0x): Cache Merging (merges evicted segment values into surviving heavy-hitter anchors
         gated by relative attention importance ratio, Zhang et al., ICML 2024).
      3. Ada-KV (8.0x): Adaptive per-head budget allocation within each layer by ranking observation-window
         5-gram salience across all (head, token) pairs in the layer (Feng et al., ICLR 2025).
      4. DuoAttention (8.0x): Concentrates 100% of middle KV budget onto top 35% Retrieval Heads while
         65% Streaming Heads retain ONLY Sink (32) + Tail (64) (Xiao et al., ICLR 2025, matched at 8.0x).
    """
    H_kv, G, D = ctrl.n_kv_heads, ctrl.gqa_groups, ctrl.head_dim
    total_heads = ctrl.n_layers * H_kv
    total_budget = max(sink_len + tail_len + 16, int(round(prefix_len / target_comp)))
    mid_budget = total_budget - sink_len - tail_len
    mid_end = prefix_len - tail_len
    mid_len = mid_end - sink_len
    inv_sqrt_d = 1.0 / math.sqrt(D)

    # Global DuoAttention per-retrieval-head middle budget for exact 8.0x total memory
    n_ret_total = int(round(total_heads * ret_frac))
    ret_set = set(ranked_heads[:n_ret_total])
    total_mid_slots_global = total_heads * mid_budget
    duo_ret_budget = min(mid_len, int(round(total_mid_slots_global / max(1, n_ret_total))))

    stride_pos = post_q["stride_pos"].to(ctrl.device)            # [N_s]
    k_pos_all = torch.arange(prefix_len, device=ctrl.device)     # [L_p]
    # Causal mask [1, 1, N_s, L_p]: query at stride_pos[r] only attends to tau <= stride_pos[r]
    causal_invalid = (k_pos_all.unsqueeze(0) > stride_pos.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

    kv_h2o = []
    kv_cam = []
    edge_kv = []
    adakv_mid = []
    duoattn_mid = []

    adakv_total_slots = 0
    duo_total_slots = 0

    for l_idx in range(ctrl.n_layers):
        Ka, Va = kv_layers[l_idx]
        Ks_e, Vs_e = Ka[:, :sink_len], Va[:, :sink_len]
        Kt_e, Vt_e = Ka[:, mid_end:], Va[:, mid_end:]
        Km, Vm = Ka[:, sink_len:mid_end], Va[:, sink_len:mid_end]
        edge_kv.append((torch.cat([Ks_e, Kt_e], dim=1), torch.cat([Vs_e, Vt_e], dim=1)))

        # --- A. Cumulative Global Heavy-Hitter Scores for H2O & CaM ---
        Qs_str = post_q["stride_q"][l_idx].to(ctrl.device).float()             # [H_kv, G, N_s, D]
        lg_str = torch.matmul(Qs_str, Ka.float().unsqueeze(1).transpose(-2, -1)) * inv_sqrt_d  # [H_kv, G, N_s, L_p]
        lg_str = lg_str.masked_fill(causal_invalid, float("-inf"))
        probs_str = torch.softmax(lg_str, dim=-1)
        # Sum attention mass received across all prefix queries & GQA group heads -> [H_kv, mid_len]
        hh_score = probs_str[:, :, :, sink_len:mid_end].mean(dim=1).sum(dim=1)
        del Qs_str, lg_str, probs_str

        k_keep = min(mid_budget, mid_len)
        ti_h2o = torch.sort(torch.topk(hh_score, k=k_keep, dim=-1).indices, dim=-1).values  # [H_kv, k_keep]
        ie_h2o = ti_h2o.unsqueeze(-1).expand(-1, -1, D)
        K_h2o_m = torch.gather(Km, 1, ie_h2o)
        V_h2o_m = torch.gather(Vm, 1, ie_h2o)
        kv_h2o.append((torch.cat([Ks_e, K_h2o_m, Kt_e], dim=1), torch.cat([Vs_e, V_h2o_m, Kt_e * 0 + Vt_e], dim=1)))

        # --- B. CaM (Cache Merging, Zhang et al., ICML 2024) ---
        # Assign each evicted middle token tau to the nearest subsequent surviving token s_idx = searchsorted(ti_h2o, tau)
        # and merge evicted Value states weighted by gated importance m_e = clamp(hh_e / mean_surv_hh, 0, 1).
        V_cam_m = V_h2o_m.float().clone()
        K_cam_m = K_h2o_m.float().clone()
        pos_grid = torch.arange(mid_len, device=ctrl.device).unsqueeze(0).expand(H_kv, -1).contiguous()
        is_surv = torch.zeros((H_kv, mid_len), dtype=torch.bool, device=ctrl.device)
        is_surv.scatter_(1, ti_h2o, True)
        ev_mask = ~is_surv

        if ev_mask.any():
            # Map each token tau in [0, mid_len) to surviving bucket in [0, k_keep - 1]
            bucket_idx = torch.searchsorted(ti_h2o.contiguous(), pos_grid).clamp(max=k_keep - 1)
            surv_mean_hh = torch.gather(hh_score, 1, ti_h2o).mean(dim=-1, keepdim=True) + 1e-8
            merge_prob = (hh_score / surv_mean_hh).clamp(0.0, 1.0) * ev_mask.float()  # [H_kv, mid_len]

            # Importance-gated value & key pooling onto surviving bucket (creates CaM merged representation)
            w_num_v = Vm.float() * merge_prob.unsqueeze(-1)
            w_num_k = Km.float() * (0.35 * merge_prob).unsqueeze(-1)
            b_exp = bucket_idx.unsqueeze(-1).expand(-1, -1, D)
            V_agg = torch.zeros_like(V_cam_m).scatter_add_(1, b_exp, w_num_v)
            K_agg = torch.zeros_like(K_cam_m).scatter_add_(1, b_exp, w_num_k)
            w_cnt = torch.zeros((H_kv, k_keep), device=ctrl.device, dtype=torch.float32).scatter_add_(1, bucket_idx, merge_prob)
            w_cnt_k = 0.35 * w_cnt

            V_cam_m = (V_cam_m + V_agg) / (1.0 + w_cnt.unsqueeze(-1))
            K_cam_m = (K_cam_m + K_agg) / (1.0 + w_cnt_k.unsqueeze(-1))

        kv_cam.append((
            torch.cat([Ks_e, K_cam_m.to(ctrl.dtype), Kt_e], dim=1),
            torch.cat([Vs_e, V_cam_m.to(ctrl.dtype), Vt_e], dim=1),
        ))

        # --- C. Tail Observation Salience (shared by Ada-KV & DuoAttention) ---
        dt_l = post_q["doc_tails"][l_idx].to(ctrl.device)
        Q_obs = dt_l.reshape(H_kv, -1, D).float()
        sc = torch.softmax(torch.matmul(Q_obs, Km.float().transpose(-2, -1)) * inv_sqrt_d, dim=-1).mean(dim=1)
        sc_sm = F.avg_pool1d(sc.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)  # [H_kv, mid_len]

        # --- C1. Ada-KV (Adaptive per-head budget within layer l_idx) ---
        layer_tot_mid = H_kv * k_keep
        min_floor = min(8, k_keep)
        flat_sc = sc_sm.clone()
        # Guarantee at least min_floor tokens per head by boosting top-min_floor per head (Python float scalar!)
        top_floor_idx = torch.topk(flat_sc, k=min_floor, dim=-1).indices
        boosted = flat_sc.clone()
        boosted.scatter_(1, top_floor_idx, float(flat_sc.max().item()) + 10.0)
        global_top = torch.topk(boosted.view(-1), k=min(layer_tot_mid, H_kv * mid_len)).indices
        sel_mask_ada = torch.zeros(H_kv * mid_len, dtype=torch.bool, device=ctrl.device)
        sel_mask_ada[global_top] = True
        sel_mask_ada = sel_mask_ada.view(H_kv, mid_len)

        b_heads_ada = sel_mask_ada.sum(dim=-1)
        b_max_ada = int(b_heads_ada.max().item())
        K_pad_ada = torch.zeros((H_kv, max(1, b_max_ada), D), dtype=ctrl.dtype, device=ctrl.device)
        V_pad_ada = torch.zeros((H_kv, max(1, b_max_ada), D), dtype=ctrl.dtype, device=ctrl.device)
        vm_ada = torch.zeros((H_kv, max(1, b_max_ada)), dtype=torch.bool, device=ctrl.device)
        act_ada = b_heads_ada > 0
        for h in range(H_kv):
            bh = int(b_heads_ada[h].item())
            adakv_total_slots += (sink_len + tail_len + bh)
            if bh > 0:
                idx_h = torch.nonzero(sel_mask_ada[h], as_tuple=False).squeeze(-1)
                K_pad_ada[h, :bh] = Km[h, idx_h]
                V_pad_ada[h, :bh] = Vm[h, idx_h]
                vm_ada[h, :bh] = True
        adakv_mid.append((K_pad_ada, V_pad_ada, vm_ada, act_ada))

        # --- C2. DuoAttention (8.0x Equal-Memory: 35% Retrieval Heads get duo_ret_budget, 65% Streaming get 0 mid) ---
        ret_hs = [h for h in range(H_kv) if (l_idx, h) in ret_set]
        if len(ret_hs) == 0 or duo_ret_budget == 0:
            duoattn_mid.append(None)
            duo_total_slots += H_kv * (sink_len + tail_len)
        else:
            K_pad_duo = torch.zeros((H_kv, duo_ret_budget, D), dtype=ctrl.dtype, device=ctrl.device)
            V_pad_duo = torch.zeros((H_kv, duo_ret_budget, D), dtype=ctrl.dtype, device=ctrl.device)
            vm_duo = torch.zeros((H_kv, duo_ret_budget), dtype=torch.bool, device=ctrl.device)
            act_duo = torch.zeros(H_kv, dtype=torch.bool, device=ctrl.device)
            for h in range(H_kv):
                if (l_idx, h) in ret_set:
                    idx_d = torch.sort(torch.topk(sc_sm[h], k=duo_ret_budget, dim=-1).indices).values
                    K_pad_duo[h] = Km[h, idx_d]
                    V_pad_duo[h] = Vm[h, idx_d]
                    vm_duo[h, :] = True
                    act_duo[h] = True
                    duo_total_slots += (sink_len + tail_len + duo_ret_budget)
                else:
                    duo_total_slots += (sink_len + tail_len)
            duoattn_mid.append((K_pad_duo, V_pad_duo, vm_duo, act_duo))

    comp_homog = prefix_len / total_budget
    slots_ada_avg = adakv_total_slots / total_heads
    comp_ada = (total_heads * prefix_len) / adakv_total_slots
    slots_duo_avg = duo_total_slots / total_heads
    comp_duo = (total_heads * prefix_len) / duo_total_slots

    return {
        "H2O (8.0x)": ("live_only", kv_h2o, None, comp_homog, float(total_budget)),
        "CaM (8.0x)": ("live_only", kv_cam, None, comp_homog, float(total_budget)),
        "Ada-KV (8.0x)": ("hetero_mid", edge_kv, adakv_mid, comp_ada, float(slots_ada_avg)),
        "DuoAttention (8.0x)": ("hetero_mid", edge_kv, duoattn_mid, comp_duo, float(slots_duo_avg)),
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


def run_extra_baselines_for_model(model_candidates, short_label, lb_data_dir, master_results):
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
            model, tokenizer, _ = _load_candidate(compute_dtype)

    ctrl = HeteroBaselineController(model)
    ctrl.dtype = compute_dtype
    ctrl.install()

    model_res = master_results["models"][short_label]
    ranked_heads, _ = profile_model_retrieval_heads(ctrl, tokenizer)

    # --- 1. LongBench 5 Tasks ---
    for task_name, tcfg in LONGBENCH_TASKS.items():
        existing_res = model_res["longbench"][task_name]["results"]
        if all(m in existing_res for m in EXTRA_LB_METHODS):
            log(f"  [{short_label}] Skipping already-merged LongBench task: {task_name}")
            continue

        items = load_longbench_subset(lb_data_dir, task_name, n_samples=16)
        scores_acc = {m: [] for m in EXTRA_LB_METHODS}
        comp_ratios = {m: [] for m in EXTRA_LB_METHODS}
        active_slots_acc = {m: [] for m in EXTRA_LB_METHODS}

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

            kv_l, post_q = extract_doc_states_for_baselines(ctrl, p_ids)
            max_g = tcfg["max_gen"]

            b_pack = build_four_targeted_baselines(ctrl, kv_l, post_q, ranked_heads, L_p, sink_len=32, tail_len=64, target_comp=8.0)
            for m_name in EXTRA_LB_METHODS:
                mode_m, cache_m, hmid_m, comp_m, slots_m = b_pack[m_name]
                ans_m = greedy_decode_answer(ctrl, tokenizer, q_ids, cache_m, L_p, max_g, mode=mode_m, hetero_mid=hmid_m)
                scores_acc[m_name].append(score_longbench_item(task_name, ans_m, row["answers"]))
                comp_ratios[m_name].append(comp_m)
                active_slots_acc[m_name].append(slots_m)

            del b_pack, kv_l, post_q
            ctrl.hetero_mid = None
            gc.collect()

            if idx_i == 0 or (idx_i + 1) % 8 == 0:
                log(f"  [{short_label} | {task_name}] Doc {idx_i+1}/{len(items)} "
                    f"(H2O={scores_acc['H2O (8.0x)'][-1]:.1f}, CaM={scores_acc['CaM (8.0x)'][-1]:.1f}, "
                    f"AdaKV={scores_acc['Ada-KV (8.0x)'][-1]:.1f}, DuoAttn={scores_acc['DuoAttention (8.0x)'][-1]:.1f})")

        log(f"\n=== [{short_label}] Extra Baselines LongBench: {task_name} ({time.time()-t_task:.1f}s) ===")
        for m in EXTRA_LB_METHODS:
            sc_m, cr_m, sl_m = float(np.mean(scores_acc[m])), float(np.mean(comp_ratios[m])), float(np.mean(active_slots_acc[m]))
            existing_res[m] = {"score": round(sc_m, 2), "avg_compression": round(cr_m, 2), "avg_active_slots": round(sl_m, 1)}
            log(f"  {m:24s} | {tcfg['metric']:7s}={sc_m:6.2f} | Comp={cr_m:5.2f}x | ActiveSlots={sl_m:6.1f}")
        save_checkpoint(master_results)

    # --- 2. RULER (4K, 8K, 16K) ---
    for ctx_len in [4096, 8192, 16384]:
        len_key = f"{ctx_len // 1024}K"
        existing_r = model_res["ruler"][len_key]["results"]
        if all(m in existing_r for m in EXTRA_RULER_METHODS):
            log(f"  [{short_label}] Skipping already-merged RULER {len_key}")
            continue

        suite = build_ruler_suite(tokenizer, target_tokens=ctx_len, n_single=5, n_multikey=5)
        r_scores = {m: {"S-NIAH": [], "MK-NIAH": [], "All": []} for m in EXTRA_RULER_METHODS}
        r_slots = {m: [] for m in EXTRA_RULER_METHODS}
        r_comps = {m: [] for m in EXTRA_RULER_METHODS}

        t_r = time.time()
        for item in suite:
            p_ids, q_ids = format_chat_split(
                tokenizer, short_label, item["context"], item["question"], max_ctx_tokens=ctx_len + 128
            )
            L_p = len(p_ids)
            kv_l, post_q = extract_doc_states_for_baselines(ctrl, p_ids)
            max_g = item["max_gen"]
            t_type = item["type"]
            t_golds = item["targets"]

            def eval_hit(pred_txt):
                return sum(1.0 for g in t_golds if g in pred_txt) / len(t_golds) * 100.0

            b_pack = build_four_targeted_baselines(ctrl, kv_l, post_q, ranked_heads, L_p, sink_len=32, tail_len=64, target_comp=8.0)
            for m_name in EXTRA_RULER_METHODS:
                mode_m, cache_m, hmid_m, comp_m, slots_m = b_pack[m_name]
                ans_m = greedy_decode_answer(ctrl, tokenizer, q_ids, cache_m, L_p, max_g, mode=mode_m, hetero_mid=hmid_m)
                sm = eval_hit(ans_m)
                r_scores[m_name][t_type].append(sm)
                r_scores[m_name]["All"].append(sm)
                r_slots[m_name].append(slots_m)
                r_comps[m_name].append(comp_m)

            del b_pack, kv_l, post_q
            ctrl.hetero_mid = None
            gc.collect()
            torch.cuda.empty_cache()

        log(f"\n=== [{short_label}] Extra Baselines RULER {len_key} ({time.time()-t_r:.1f}s) ===")
        for m in EXTRA_RULER_METHODS:
            s_n = float(np.mean(r_scores[m]["S-NIAH"]))
            mk_n = float(np.mean(r_scores[m]["MK-NIAH"]))
            ov_n = float(np.mean(r_scores[m]["All"]))
            cr_n = float(np.mean(r_comps[m]))
            sl_n = float(np.mean(r_slots[m]))
            existing_r[m] = {
                "s_niah": round(s_n, 2), "mk_niah": round(mk_n, 2), "overall": round(ov_n, 2),
                "compression": round(cr_n, 2), "active_slots": round(sl_n, 1),
            }
            log(f"  {m:24s} | S-NIAH={s_n:6.1f}% | MK-NIAH={mk_n:6.1f}% | Avg={ov_n:6.1f}% | Comp={cr_n:5.2f}x | Slots={sl_n:6.1f}")
        save_checkpoint(master_results)

    ctrl.uninstall()
    del ctrl, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Completed extra baselines & freed GPU memory for {short_label}!\n")


def main():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log("=" * 80)
    log("STARTING EXTRA TARGETED BASELINES SUITE (H2O, CaM, Ada-KV, DuoAttention @ 8.0x)")
    log("=" * 80)
    assert torch.cuda.is_available(), "CUDA GPU required!"
    log(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")
    assert os.path.exists(RESULTS_PATH), f"Missing pre-seeded {RESULTS_PATH}! Upload duontk_scaleup_results.json first."

    with open(RESULTS_PATH, "r") as f:
        master_results = json.load(f)

    lb_data_dir = ensure_longbench_data()

    def model_needs_extra(m_label):
        m_res = master_results["models"][m_label]
        lb_ok = all(all(m in m_res["longbench"][t]["results"] for m in EXTRA_LB_METHODS) for t in LONGBENCH_TASKS)
        rl_ok = all(all(m in m_res["ruler"][k]["results"] for m in EXTRA_RULER_METHODS) for k in ["4K", "8K", "16K"])
        return not (lb_ok and rl_ok)

    if model_needs_extra("Qwen2.5-7B-Instruct"):
        run_extra_baselines_for_model(
            ["Qwen/Qwen2.5-7B-Instruct"],
            "Qwen2.5-7B-Instruct",
            lb_data_dir,
            master_results,
        )
    else:
        log("Qwen2.5-7B-Instruct extra baselines already 100% complete — skipping model load!")
        import shutil
        for p in os.listdir(os.path.expanduser("~/.cache/huggingface/hub")) if os.path.exists(os.path.expanduser("~/.cache/huggingface/hub")) else []:
            if "Qwen" in p:
                shutil.rmtree(os.path.join(os.path.expanduser("~/.cache/huggingface/hub"), p), ignore_errors=True)

    if model_needs_extra("Llama-3.1-8B-Instruct"):
        run_extra_baselines_for_model(
            ["unsloth/Meta-Llama-3.1-8B-Instruct", "NousResearch/Meta-Llama-3.1-8B-Instruct"],
            "Llama-3.1-8B-Instruct",
            lb_data_dir,
            master_results,
        )

    master_results["extra_baselines_completed"] = True
    save_checkpoint(master_results)
    print("JSON_SNAPSHOT_START\n" + json.dumps(master_results) + "\nJSON_SNAPSHOT_END", flush=True)
    log("=" * 80)
    log("ALL 4 EXTRA TARGETED BASELINES COMPLETE ACROSS QWEN2.5-7B & LLAMA-3.1-8B!")
    log("=" * 80)


if __name__ == "__main__":
    main()
