"""
Final Complete Colab T4 GPU Evaluation for Route A:
Flash-Compatible, Composable Leverage-Nystrom & Linear NTK-Attention Operators
Follow-up to "Towards Infinite-Long Prefix in Transformer" (Liang, Shi, Song, Yang — EMNLP 2025)
"""

import os
import sys
import time
import json
import math
import random

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)
device = torch.device("cuda")
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DTYPE = torch.bfloat16

print("=" * 78, flush=True)
print("Composable & Routed NTK-Attention Operators (Route A) — Full GPU Benchmark", flush=True)
print("=" * 78, flush=True)

# Clean any hooks/controllers from previous interactive runs
if "controller" in globals():
    try:
        controller.uninstall()
    except Exception:
        pass
if "model" in globals():
    for _lyr in model.model.layers:
        _lyr.self_attn._forward_pre_hooks.clear()
        _lyr.self_attn._forward_pre_hooks_with_kwargs.clear()

if "model" not in globals() or next(model.parameters()).dtype != MODEL_DTYPE:
    if "model" in globals():
        del model
        torch.cuda.empty_cache()
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=MODEL_DTYPE, attn_implementation="eager", device_map="cuda"
    )
    model.eval()
    print(f"Loaded {MODEL_ID} in {time.time() - t0:.2f}s", flush=True)
else:
    print(f"Reusing clean bfloat16 {MODEL_ID} on {torch.cuda.get_device_name(0)}!", flush=True)

N_LAYERS = model.config.num_hidden_layers
N_HEADS = model.config.num_attention_heads
N_KV_HEADS = model.config.num_key_value_heads
GQA_GROUPS = N_HEADS // N_KV_HEADS
HEAD_DIM = model.config.hidden_size // N_HEADS

# ============================================================================
# 1. BENCHMARK CORPUS: 8 TECHNICAL DOSSIERS + 16 NEEDLES + 4 MULTIHOP + 10 OFF-CTX
# ============================================================================
DOCS = [
    {
        "id": "doc_0_helios",
        "text": (
            "Document 01 — Project Helios Orbital Solar Array Operations Manual.\n"
            "Facility Location: Atacama High-Altitude Ground Station, Chile. Systems Lead: Dr. Marina Kovacs.\n"
            "During eclipse transition phases, the silicon-perovskite tandem wings undergo rapid thermal contraction "
            "between minus 140 Celsius and plus 115 Celsius. Attitude control thrusters maintain sun-pointing accuracy "
            "within 0.04 degrees using star-tracker optical gyros.\n"
            "CRITICAL TELEMETRY SPECIFICATION: The emergency uplink override passcode for Project Helios is 7492-KILO, "
            "and the primary S-band telemetry carrier frequency is locked at 2287.5 MHz. Routine calibration packets "
            "are transmitted every 180 seconds to the Santiago relay buffer before archival replication.\n"
        ),
        "qa": [
            ("What is the emergency uplink override passcode for Project Helios?", "7492-KILO", ["7492-KILO", "7492"]),
            ("Who is the Systems Lead for Project Helios at the Atacama station?", "Dr. Marina Kovacs", ["Marina Kovacs", "Kovacs"]),
        ],
    },
    {
        "id": "doc_1_borealis",
        "text": (
            "Document 02 — Borealis-IV Dilution Refrigerator & Superconducting Qubit Specification.\n"
            "Laboratory: Nordic Quantum Foundry, Espoo. Chief Cryogenics Architect: Henrik Lindqvist.\n"
            "The Borealis-IV processor hosts 144 transmon qubits fabricated on high-resistivity intrinsic silicon "
            "substrates with tantalum capacitor pads to suppress two-level-system dielectric loss.\n"
            "OPERATING PARAMETERS: The mixing chamber stage stabilizes at a base temperature of 14.2 millikelvin, "
            "while the readout resonator purge valve listens on TCP diagnostic port 9184. Magnetic shielding utilizes "
            "triple-layer mu-metal canisters surrounding a superconducting aluminum inner liner.\n"
        ),
        "qa": [
            ("What TCP diagnostic port does the Borealis-IV readout resonator purge valve listen on?", "9184", ["9184"]),
            ("What base temperature in millikelvin does the Borealis-IV mixing chamber stabilize at?", "14.2 millikelvin", ["14.2"]),
        ],
    },
    {
        "id": "doc_2_pelagic",
        "text": (
            "Document 03 — Mariana Hadal Zone Benthic Lander 'Nereus-9' Expedition Log.\n"
            "Operating Institute: Pacific Abyssal Genomics Consortium. Chief Biologist: Dr. Kenji Takahashi.\n"
            "Deployed to the Sirena Deep escarpment, Nereus-9 utilizes syntactic glass-microsphere buoyancy modules "
            "rated for hydrostatic pressures exceeding 112 megapascals without titanium hull buckling.\n"
            "SAMPLE VAULT RECORD: Core sample canister #B47 recovered piezophilic archaea strain Thermococcus-ZX9 "
            "at an exact sonar-verified depth of 10642 meters. Acoustic modem bursts transmit ascent checksums "
            "at 12 kilohertz to the surface support catamaran.\n"
        ),
        "qa": [
            ("At what exact depth in meters did canister #B47 recover strain Thermococcus-ZX9?", "10642 meters", ["10642", "10,642"]),
            ("What is the exact strain name of the piezophilic archaea recovered by Nereus-9?", "Thermococcus-ZX9", ["Thermococcus-ZX9", "ZX9"]),
        ],
    },
    {
        "id": "doc_3_svalbard",
        "text": (
            "Document 04 — Arctic Permafrost Core Archive & Vault Security Protocol.\n"
            "Site: Longyearbyen Tunnel Complex, Sector 7B. Vault Custodian: Astrid Solberg.\n"
            "Airlock doors remain hermetically sealed using fluorosilicone gaskets rated for continuous sub-zero duty. "
            "Redundant geothermal heat-pipe thermosyphons passively extract residual tunnel heat during polar summer.\n"
            "INVENTORY & BUDGET LEDGER: The annual autonomous refrigeration maintenance budget for Sector 7B is "
            "authorized at $438,900 USD, and master vault airlock seal #3 requires biometric token VLT-5508 for "
            "manual decompression override.\n"
        ),
        "qa": [
            ("What biometric token is required for master vault airlock seal #3 in Sector 7B?", "VLT-5508", ["VLT-5508", "5508"]),
            ("What is the annual maintenance budget in USD authorized for Sector 7B?", "$438,900", ["438,900", "438900"]),
        ],
    },
    {
        "id": "doc_4_zephyr",
        "text": (
            "Document 05 — Dogger Bank Zephyr HVDC Converter Station Firmware Release Note.\n"
            "Engineering Division: North Sea Grid Interconnect Ltd. Lead Firmware Maintainer: Priya Ramanathan.\n"
            "Modular multilevel converters (MMC) synthesize 525 kilovolt direct-current waveforms using silicon-carbide "
            "IGBT half-bridge submodules switching at harmonic-compensated carrier intervals.\n"
            "FIRMWARE PATCH IDENTIFIER: Production converter stations must flash signed firmware build v6.14.3-RC9 "
            "before November maintenance windows; the sub-cycle fault-trip threshold is set to 3.7 milliseconds "
            "to isolate submarine cable ground faults.\n"
        ),
        "qa": [
            ("Which signed firmware build version must Zephyr HVDC converter stations flash?", "v6.14.3-RC9", ["v6.14.3-RC9", "6.14.3-RC9"]),
            ("What is the sub-cycle fault-trip threshold in milliseconds for Zephyr HVDC stations?", "3.7 milliseconds", ["3.7"]),
        ],
    },
    {
        "id": "doc_5_codex",
        "text": (
            "Document 06 — Palimpsest Folio 119r Multispectral Imaging Conservation Dossier.\n"
            "Research Team: Mediterranean Archival Imaging Lab, Ravenna. Principal Conservator: Prof. Lorenzo Bellini.\n"
            "Narrowband ultraviolet fluorescence at 365 nanometers combined with X-ray fluorescence mapping revealed "
            "iron-gall ink undertext obscured beneath thirteenth-century liturgical parchment scraping.\n"
            "ARCHIVAL CATALOG ENTRY: Palimpsest Folio 119r is cataloged under shelfmark MS-RAVEN-882, and carbon-14 "
            "accelerator mass spectrometry dates the calfskin vellum substrate to the year 684 CE with plus-or-minus 15 "
            "years confidence.\n"
        ),
        "qa": [
            ("Under what shelfmark is Palimpsest Folio 119r cataloged?", "MS-RAVEN-882", ["MS-RAVEN-882", "882"]),
            ("To what exact year CE does carbon-14 dating place the Folio 119r substrate?", "684 CE", ["684"]),
        ],
    },
    {
        "id": "doc_6_kessler",
        "text": (
            "Document 07 — Low-Earth-Orbit Debris Ranging Array 'Kessler-Watch' Calibration Sheet.\n"
            "Observatory: Mount Stromlo Optical Tracking Dome. Operations Director: Dr. Claire Vermeulen.\n"
            "Adaptive guide-star deformable mirrors compensate atmospheric turbulence at 1500 Hertz so picosecond "
            "neodymium-YAG laser pulses resolve centimeter-scale fragmentation debris in sun-synchronous shells.\n"
            "TRACKING DESIGNATION: High-priority conjunction object fragment #OBJ-3109 orbits at an inclination of "
            "98.6 degrees, with perigee altitude measured at 781 kilometers above mean sea level.\n"
        ),
        "qa": [
            ("What is the orbital perigee altitude in kilometers of fragment #OBJ-3109?", "781 kilometers", ["781"]),
            ("Who is the Operations Director of the Kessler-Watch tracking dome?", "Dr. Claire Vermeulen", ["Claire Vermeulen", "Vermeulen"]),
        ],
    },
    {
        "id": "doc_7_magma",
        "text": (
            "Document 08 — Krafla Caldera Deep Supercritical Geothermal Borehole IDDP-7 Drilling Log.\n"
            "Operator: Reykjavik Supercritical Energy Corp. Chief Petrophysicist: Sigurdur Einarsson.\n"
            "Nickel-chromium superalloy casing strings cemented with silica-flour slurry resist hydrogen-sulfide "
            "embrittlement adjacent to rhyolitic magma pockets at sub-volcanic horizons.\n"
            "BOREHOLE METRICS: Wellhead sensor array recorded supercritical fluid enthalpy at 3190 kilojoules per "
            "kilogram while rotary mud circulation pressure peaked at 465 bar prior to liner setting.\n"
        ),
        "qa": [
            ("What supercritical fluid enthalpy in kilojoules per kilogram was recorded at borehole IDDP-7?", "3190", ["3190"]),
            ("What peak rotary mud circulation pressure in bar was recorded at borehole IDDP-7?", "465 bar", ["465"]),
        ],
    },
]

MULTIHOP_QA = [
    ("Give both the emergency uplink override passcode for Project Helios and the TCP diagnostic port for Borealis-IV.", ["7492", "9184"]),
    ("State both the biometric token for Sector 7B airlock seal #3 and the shelfmark of Palimpsest Folio 119r.", ["5508", "882"]),
    ("Who is the Chief Biologist of the Nereus-9 expedition, and who is the Chief Petrophysicist at borehole IDDP-7?", ["Takahashi", "Einarsson"]),
    ("What signed firmware build is required for Zephyr HVDC stations, and what is the perigee altitude of fragment #OBJ-3109?", ["6.14.3", "781"]),
]

OFF_CONTEXT_QA = [
    ("What is the exact numerical product of 17 multiplied by 23? Answer with just the number.", ["391"]),
    ("What is the capital city of Australia? Answer concisely.", ["Canberra"]),
    ("What is the chemical formula for water? Answer concisely.", ["H2O"]),
    ("Is the integer 97 a prime number or a composite number? Answer with prime or composite.", ["prime"]),
    ("How many sides does a standard hexagon have? Answer with the number.", ["6", "six"]),
    ("In Python, what built-in function returns the number of items in a list? Answer concisely.", ["len"]),
    ("Which planet in our solar system is known as the Red Planet?", ["Mars"]),
    ("What is the positive square root of 144? Answer with the number.", ["12"]),
    ("Who wrote the play Hamlet? Answer concisely.", ["Shakespeare"]),
    ("At standard atmospheric pressure, at how many degrees Celsius does pure water boil?", ["100"]),
]

SYSTEM_PREFIX = "<|im_start|>system\nYou are a precise technical assistant. Answer questions accurately using the provided reference documents when relevant, or use general knowledge if the question is unrelated.<|im_end|>\n<|im_start|>user\nReference Corpus:\n"
sink_ids = tokenizer.encode(SYSTEM_PREFIX, add_special_tokens=False)
SINK_LEN = len(sink_ids)

doc_token_spans = []
all_prefix_ids = list(sink_ids)
for d in DOCS:
    d_ids = tokenizer.encode(d["text"] + "\n", add_special_tokens=False)
    s_i = len(all_prefix_ids)
    all_prefix_ids.extend(d_ids)
    doc_token_spans.append((s_i, len(all_prefix_ids), d["id"]))

TOTAL_PREFIX_LEN = len(all_prefix_ids)
DOC_TOKENS_LEN = TOTAL_PREFIX_LEN - SINK_LEN
print(f"Corpus: Sink={SINK_LEN} tok | 8 Docs={DOC_TOKENS_LEN} tok | Total={TOTAL_PREFIX_LEN} tok", flush=True)


# ============================================================================
# 2. SINGLE-PASS PREFILL: EXTRACT KV + PRE-ROPE & POST-ROPE SELF QUERIES
# ============================================================================
def extract_corpus_states(prefix_ids):
    inp = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    pre_q, post_q = {}, {}
    hooks = []
    for l_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn

        def mk_hook(li, amod):
            def ph(mod, args, kwargs):
                hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                pos_emb = kwargs.get("position_embeddings", None)
                bsz, q_len, _ = hs.shape
                q_raw = amod.q_proj(hs).reshape(bsz, q_len, N_HEADS, HEAD_DIM).transpose(1, 2)
                k_raw = amod.k_proj(hs).reshape(bsz, q_len, N_KV_HEADS, HEAD_DIM).transpose(1, 2)
                pre_q[li] = q_raw[0].detach()
                cos, sin = pos_emb if pos_emb is not None else model.model.rotary_emb(k_raw, torch.arange(q_len, device=device).unsqueeze(0))
                q_rot, _ = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)
                post_q[li] = q_rot[0].reshape(N_KV_HEADS, GQA_GROUPS, q_len, HEAD_DIM).detach()
            return ph

        hooks.append(attn.register_forward_pre_hook(mk_hook(l_idx, attn), with_kwargs=True))

    try:
        with torch.no_grad():
            out = model(input_ids=inp, use_cache=True)
    finally:
        for h in hooks:
            h.remove()

    pkv = out.past_key_values
    kv_layers = []
    for l_idx in range(N_LAYERS):
        k_t = pkv.layers[l_idx].keys[0].detach()
        v_t = pkv.layers[l_idx].values[0].detach()
        kv_layers.append((k_t, v_t))
    return kv_layers, pre_q, post_q


torch.cuda.synchronize()
t0 = time.time()
kv_per_layer, pre_rope_q, post_rope_q = extract_corpus_states(all_prefix_ids)
torch.cuda.synchronize()
prefill_sec = time.time() - t0
print(f"Single-pass Prefill completed in {prefill_sec:.3f}s!", flush=True)


# ============================================================================
# 3. COMPILATION ALGORITHMS (EMNLP'25 STATIC vs ROUTE A LINEAR vs NYSTROM-NTK)
# ============================================================================
def psi_linear_f32(Q_f32):
    qn = Q_f32 / (torch.norm(Q_f32, dim=-1, keepdim=True) + 1e-6)
    return torch.cat([torch.ones(*Q_f32.shape[:-1], 1, device=device), qn], dim=-1)  # D = 129


def exact_attn_f32(Q_f32, K_f32, V_f32):
    lg = (Q_f32 @ K_f32.T) / math.sqrt(HEAD_DIM)
    lse = torch.logsumexp(lg, dim=-1)
    out = torch.softmax(lg, dim=-1) @ V_f32
    return out, lse


def get_target_rope_queries(l_idx, n_samples=512):
    """Rotates corpus semantic pre-RoPE queries to post-prefix target user-query positions!"""
    q_doc = pre_rope_q[l_idx][:, SINK_LEN:, :]  # [N_HEADS, L_doc, HEAD_DIM]
    idx = torch.randint(0, q_doc.shape[1], (n_samples,), device=device)
    q_sub = q_doc[:, idx, :].unsqueeze(0)
    pos = TOTAL_PREFIX_LEN + torch.randint(0, 32, (1, n_samples), device=device)
    cos, sin = model.model.rotary_emb(q_sub, pos)
    q_rot, _ = apply_rotary_pos_emb(q_sub, q_sub, cos, sin)
    return q_rot[0].reshape(N_KV_HEADS, GQA_GROUPS * n_samples, HEAD_DIM).float()


def select_leverage_landmarks(K_c, R, diversity_damp=0.55):
    """
    Statistical Ridge Leverage Score selection on centered keys K_c [m, d_h]:
    Selects rare/orthogonal entity & digit tokens while preserving exact un-averaged RoPE phases!
    """
    m, d = K_c.shape
    if R >= m:
        return torch.arange(m, device=device), torch.zeros(m, device=device)
    K_cent = K_c - K_c.mean(dim=0, keepdim=True)
    gram = K_cent.T @ K_cent + 0.5 * (K_cent.pow(2).mean() + 1e-5) * torch.eye(d, device=device)
    dual = torch.linalg.solve(gram, K_cent.T).T
    lev = (K_cent * dual).sum(dim=-1)

    K_unit = F.normalize(K_cent, dim=-1)
    scores = lev.clone()
    chosen = []
    for _ in range(R):
        best = int(torch.argmax(scores).item())
        chosen.append(best)
        # Mild local cosine damping so adjacent distinct digits (e.g. '7492-KILO') can STILL be co-selected!
        sim2 = (K_unit @ K_unit[best]).clamp(min=0.0).pow(4)
        scores = scores * (1.0 - diversity_damp * sim2)
        scores[best] = -1e9
    chosen_t, _ = torch.sort(torch.tensor(chosen, dtype=torch.long, device=device))

    Uk = K_c[chosen_t]
    assign = torch.argmin(torch.cdist(K_c, Uk), dim=-1)
    counts = torch.bincount(assign, minlength=R).float().clamp(min=0.5)
    return chosen_t, torch.log(counts)


def compile_linear_ntk_bank(spans, rank=10, R_land=4):
    """Pure Shared-Feature Operator-Space Linear NTK + RealKey Landmarks + TailMean Residual."""
    torch.cuda.synchronize()
    t0 = time.time()
    bank = []
    total_floats = 0
    for l_idx in range(N_LAYERS):
        K_all, V_all = kv_per_layer[l_idx]
        Q_glob = get_target_rope_queries(l_idx, n_samples=384)
        layer_heads = []
        for h_kv in range(N_KV_HEADS):
            Qc = Q_glob[h_kv]
            Phi_cal = psi_linear_f32(Qc)
            L_ch = torch.linalg.cholesky(Phi_cal.T @ Phi_cal + 1.0 * torch.eye(129, device=device))
            A_l, B_l, U_l, m_l, vm_l = [], [], [], [], []
            for s, e in spans:
                Kc, Vc = K_all[h_kv, s:e, :].float(), V_all[h_kv, s:e, :].float()
                Oc_cal, _ = exact_attn_f32(Qc, Kc, Vc)
                Z_full = torch.cholesky_solve(Phi_cal.T @ Oc_cal, L_ch)
                if rank is None or rank >= 64:
                    A_l.append(Z_full.to(MODEL_DTYPE))
                    B_l.append(None)
                    total_floats += 129 * HEAD_DIM
                else:
                    U, S, Vt = torch.linalg.svd(Z_full, full_matrices=False)
                    A_l.append((U[:, :rank] * S[:rank].unsqueeze(0)).to(MODEL_DTYPE))
                    B_l.append(Vt[:rank, :].to(MODEL_DTYPE))
                    total_floats += rank * (129 + HEAD_DIM)
                ch_i, log_m = select_leverage_landmarks(Kc, R=R_land)
                U_l.append(Kc[ch_i].to(MODEL_DTYPE))
                m_l.append(log_m.to(MODEL_DTYPE))
                vm_l.append(Vc.mean(dim=0).to(MODEL_DTYPE))
                total_floats += R_land * (HEAD_DIM + 1) + HEAD_DIM
            layer_heads.append({
                "op_type": "linear_ntk",
                "dense": B_l[0] is None,
                "A": torch.stack(A_l, dim=0),
                "B": None if B_l[0] is None else torch.stack(B_l, dim=0),
                "U_land": torch.stack(U_l, dim=0),
                "log_m": torch.stack(m_l, dim=0),
                "v_mean": torch.stack(vm_l, dim=0),
            })
        bank.append(layer_heads)
    torch.cuda.synchronize()
    sec = time.time() - t0
    orig_floats = N_LAYERS * N_KV_HEADS * 2 * DOC_TOKENS_LEN * HEAD_DIM
    return bank, sec, orig_floats / total_floats


def compile_nystrom_ntk_bank(spans, avg_R=24, adaptive_layer=True, cholesky_fit=True):
    """
    Route A+ Composable Leverage-Nystrom NTK Operators:
      - Selects R_l inducing keys U_c via Ridge Leverage Scores (layer-adaptive budget: shallow=12, retrieval=28!)
      - Solves closed-form Nystrom RKHS value operator W_c* via Whitened Dual-Key + Target-RoPE Ridge Regression!
      - Dual-uses U_c + log_m as exact zero-extra-parameter Log-Partition Router + Tail-Mean Residual!
    """
    torch.cuda.synchronize()
    t0 = time.time()

    # Layer-adaptive rank schedule preserving exact average R across all 28 layers!
    if adaptive_layer:
        raw_R = []
        for l_idx in range(N_LAYERS):
            if l_idx < 3:
                raw_R.append(max(8, int(round(avg_R * 0.50))))
            elif 4 <= l_idx <= 23:
                raw_R.append(int(round(avg_R * 1.15)))
            else:
                raw_R.append(int(round(avg_R * 0.85)))
        raw_R = np.array(raw_R, dtype=int)
        target_tot = avg_R * N_LAYERS
        while raw_R.sum() > target_tot:
            raw_R[int(np.argmax(raw_R))] -= 1
        while raw_R.sum() < target_tot:
            raw_R[int(np.argmin(raw_R))] += 1
        R_per_layer = raw_R.tolist()
    else:
        R_per_layer = [avg_R] * N_LAYERS

    bank = []
    total_floats = 0
    for l_idx in range(N_LAYERS):
        R_l = R_per_layer[l_idx]
        K_all, V_all = kv_per_layer[l_idx]
        Q_glob = get_target_rope_queries(l_idx, n_samples=256) if cholesky_fit else None
        layer_heads = []
        for h_kv in range(N_KV_HEADS):
            U_l, W_l, m_l, vm_l = [], [], [], []
            Qc_pool = Q_glob[h_kv] if cholesky_fit else None
            for s, e in spans:
                Kc, Vc = K_all[h_kv, s:e, :].float(), V_all[h_kv, s:e, :].float()
                R_eff = min(R_l, len(Kc))
                ch_i, log_m = select_leverage_landmarks(Kc, R=R_eff)
                Uk = Kc[ch_i]
                if cholesky_fit:
                    # Whitened Dual-Key Probes + Target-RoPE Self-Queries
                    Kc_c = Kc - Kc.mean(dim=0, keepdim=True)
                    cov = (Kc_c.T @ Kc_c) / len(Kc) + 0.1 * (Kc_c.pow(2).mean() + 1e-5) * torch.eye(HEAD_DIM, device=device)
                    dual_q = F.normalize(torch.linalg.solve(cov, Kc_c.T).T, dim=-1)
                    mu_q = Qc_pool.mean(dim=0, keepdim=True)
                    nu_q = Qc_pool.norm(dim=-1).mean()
                    Q_aug = torch.cat([Qc_pool[:768], mu_q + 1.35 * nu_q * dual_q, mu_q + 2.15 * nu_q * dual_q], dim=0)
                    Oc_cal, _ = exact_attn_f32(Q_aug, Kc, Vc)
                    Phi_nys = torch.softmax((Q_aug @ Uk.T) / math.sqrt(HEAD_DIM) + log_m.unsqueeze(0), dim=-1)
                    gram = Phi_nys.T @ Phi_nys + 0.08 * torch.eye(R_eff, device=device)
                    W_star = torch.linalg.solve(gram, Phi_nys.T @ Oc_cal + 0.08 * Vc[ch_i])
                else:
                    W_star = Vc[ch_i]

                U_l.append(Uk.to(MODEL_DTYPE))
                W_l.append(W_star.to(MODEL_DTYPE))
                m_l.append(log_m.to(MODEL_DTYPE))
                vm_l.append(Vc.mean(dim=0).to(MODEL_DTYPE))
                total_floats += 2 * R_eff * HEAD_DIM + R_eff + HEAD_DIM

            layer_heads.append({
                "op_type": "nystrom_ntk",
                "R": R_l,
                "U_k": torch.stack(U_l, dim=0),      # [C, R, d_h]
                "W_v": torch.stack(W_l, dim=0),      # [C, R, d_h]
                "log_m": torch.stack(m_l, dim=0),    # [C, R]
                "v_mean": torch.stack(vm_l, dim=0),  # [C, d_h]
            })
        bank.append(layer_heads)

    torch.cuda.synchronize()
    sec = time.time() - t0
    orig_floats = N_LAYERS * N_KV_HEADS * 2 * DOC_TOKENS_LEN * HEAD_DIM
    return bank, sec, orig_floats / total_floats


# ============================================================================
# 4. INSTALL VECTORIZED FLASH-COMPATIBLE PARTITIONED CONTROLLER
# ============================================================================
class FastPartitionedController:
    def __init__(self, model):
        self.model = model
        self.mode = "disabled"
        self.bank = None
        self.exact_chunks = None
        self.top_k = 2
        self.use_gate = True
        self.gate_tau = 2.5
        self.orig_forwards = {}
        self.gate_stats = []

    def install(self):
        for l_idx, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            self.orig_forwards[l_idx] = attn.forward
            attn.forward = self._wrap(l_idx, attn)

    def uninstall(self):
        for l_idx, layer in enumerate(self.model.model.layers):
            if l_idx in self.orig_forwards:
                layer.self_attn.forward = self.orig_forwards[l_idx]
        self.orig_forwards.clear()

    def _wrap(self, l_idx, attn):
        ctrl = self

        def forward(
            hidden_states,
            position_embeddings=None,
            attention_mask=None,
            cache=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_ids=None,
            **kwargs,
        ):
            if ctrl.mode == "disabled":
                return ctrl.orig_forwards[l_idx](
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    cache=cache,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_ids=position_ids,
                    **kwargs,
                )

            bsz, q_len, _ = hidden_states.size()
            q = attn.q_proj(hidden_states).view(bsz, q_len, N_HEADS, HEAD_DIM).transpose(1, 2)
            k = attn.k_proj(hidden_states).view(bsz, q_len, N_KV_HEADS, HEAD_DIM).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(bsz, q_len, N_KV_HEADS, HEAD_DIM).transpose(1, 2)

            cos, sin = position_embeddings if position_embeddings is not None else ctrl.model.model.rotary_emb(v, position_ids)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if cache is not None:
                k, v = cache.update(k, v, l_idx, {"sin": sin, "cos": cos, "cache_position": cache_position})

            k_rep = repeat_kv(k, GQA_GROUPS)
            v_rep = repeat_kv(v, GQA_GROUPS)
            L_kv = k_rep.shape[2]

            q_f32 = q.float()
            lg_live = torch.matmul(q_f32, k_rep.float().transpose(-2, -1)) / math.sqrt(HEAD_DIM)
            if q_len > 1:
                past_len = L_kv - q_len
                c_mask = torch.zeros((q_len, L_kv), device=device, dtype=torch.float32)
                fut = torch.triu(torch.ones((q_len, q_len), device=device, dtype=torch.bool), diagonal=1)
                c_mask[:, past_len:].masked_fill_(fut, float("-inf"))
                lg_live = lg_live + c_mask.unsqueeze(0).unsqueeze(0)

            lse_live = torch.logsumexp(lg_live, dim=-1)
            O_live = torch.softmax(lg_live, dim=-1) @ v_rep.float()

            if ctrl.mode == "exact_chunks":
                K_ch, V_ch = ctrl.exact_chunks[l_idx]
                O_c, lse_c = O_live, lse_live
                for Kc, Vc in zip(K_ch, V_ch):
                    Kr = repeat_kv(Kc.unsqueeze(0), GQA_GROUPS).float()
                    Vr = repeat_kv(Vc.unsqueeze(0), GQA_GROUPS).float()
                    lg = torch.matmul(q_f32, Kr.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
                    lc = torch.logsumexp(lg, dim=-1)
                    oc = torch.softmax(lg, dim=-1) @ Vr
                    ln = torch.logaddexp(lse_c, lc)
                    O_c = torch.exp(lse_c - ln).unsqueeze(-1) * O_c + torch.exp(lc - ln).unsqueeze(-1) * oc
                    lse_c = ln
                O_final = O_c

            elif ctrl.mode == "ntk_bank":
                qg = q_f32[0].contiguous().reshape(N_KV_HEADS, GQA_GROUPS * q_len, HEAD_DIM)
                lse_lv = lse_live[0].contiguous().reshape(N_KV_HEADS, GQA_GROUPS * q_len)
                O_lv = O_live[0].contiguous().reshape(N_KV_HEADS, GQA_GROUPS * q_len, HEAD_DIM)
                outs = []

                for h_kv in range(N_KV_HEADS):
                    bh = ctrl.bank[l_idx][h_kv]
                    qh = qg[h_kv]  # [M_q, d_h]

                    if bh["op_type"] == "linear_ntk":
                        U_land = bh["U_land"].float()  # [C, R_l, d_h]
                        log_m = bh["log_m"].float()    # [C, R_l]
                        v_mean = bh["v_mean"].float()  # [C, d_h]
                        C_num = U_land.shape[0]
                        lg_p = torch.einsum("md,crd->mcr", qh, U_land) / math.sqrt(HEAD_DIM) + log_m.unsqueeze(0)
                        lse_c = torch.logsumexp(lg_p, dim=-1)  # [M_q, C]
                        lse_ntk = torch.logsumexp(lse_c, dim=-1)
                        probs_c = torch.softmax(lse_c, dim=-1)

                        k_sel = min(ctrl.top_k, C_num)
                        _, ti = torch.topk(probs_c, k=k_sel, dim=-1)
                        mask_top = torch.zeros_like(probs_c).scatter_(1, ti, 1.0)
                        w_top = probs_c * mask_top
                        w_tail = probs_c * (1.0 - mask_top)

                        Phi_q = psi_linear_f32(qh)
                        if bh["dense"]:
                            Z_bar = torch.einsum("mc,cdh->mdh", w_top, bh["A"].float())
                            O_ntk = torch.einsum("md,mdh->mh", Phi_q, Z_bar) + w_tail @ v_mean
                        else:
                            lat = torch.einsum("md,cdr->mcr", Phi_q, bh["A"].float())
                            O_all_c = torch.einsum("mcr,crh->mch", lat, bh["B"].float())
                            O_ntk = torch.einsum("mc,mch->mh", w_top, O_all_c) + w_tail @ v_mean

                    elif bh["op_type"] == "nystrom_ntk":
                        Uk = bh["U_k"].float()        # [C, R, d_h]
                        Wv = bh["W_v"].float()        # [C, R, d_h]
                        log_m = bh["log_m"].float()   # [C, R]
                        v_mean = bh["v_mean"].float() # [C, d_h]
                        C_num, R_num, _ = Uk.shape

                        # Shared inner product serves BOTH LSE Router AND Nystrom Kernel Basis!
                        lg_all = torch.einsum("md,crd->mcr", qh, Uk) / math.sqrt(HEAD_DIM) + log_m.unsqueeze(0)
                        lse_c = torch.logsumexp(lg_all, dim=-1)     # [M_q, C]
                        lse_ntk = torch.logsumexp(lse_c, dim=-1)    # [M_q]
                        probs_c = torch.softmax(lse_c, dim=-1)      # [M_q, C]

                        k_sel = min(ctrl.top_k, C_num)
                        _, ti = torch.topk(probs_c, k=k_sel, dim=-1)  # [M_q, k]
                        mask_top = torch.zeros_like(probs_c).scatter_(1, ti, 1.0)
                        w_top_sel = torch.gather(probs_c, 1, ti)      # [M_q, k]
                        w_tail = probs_c * (1.0 - mask_top)           # [M_q, C]

                        # Gather Top-k chunk logits & Nystrom operators in 100% vectorized batch!
                        lg_sel = torch.gather(lg_all, 1, ti.unsqueeze(-1).expand(-1, -1, R_num))  # [M_q, k, R]
                        phi_sel = torch.softmax(lg_sel, dim=-1)                                   # [M_q, k, R]
                        W_sel = Wv[ti]                                                            # [M_q, k, R, d_h]
                        O_top = torch.einsum("mk,mkr,mkrd->md", w_top_sel, phi_sel, W_sel)
                        O_ntk = O_top + w_tail @ v_mean

                    # Off-Context LSE Margin Gate
                    lv = lse_lv[h_kv]
                    if ctrl.use_gate:
                        act = (lse_ntk > (lv - ctrl.gate_tau)).float()
                        ctrl.gate_stats.append(act.mean().item())
                    else:
                        act = torch.ones_like(lse_ntk)

                    lse_gated = lse_ntk + torch.log(act.clamp(min=1e-8))
                    lse_tot = torch.logaddexp(lv, lse_gated)
                    w_lv = torch.exp(lv - lse_tot).unsqueeze(-1)
                    w_op = (torch.exp(lse_gated - lse_tot) * (act > 0).float()).unsqueeze(-1)
                    comb = w_lv * O_lv[h_kv] + w_op * O_ntk
                    outs.append(comb.reshape(GQA_GROUPS, q_len, HEAD_DIM))

                O_final = torch.cat(outs, dim=0).unsqueeze(0)
            else:
                O_final = O_live

            out_proj = attn.o_proj(O_final.to(hidden_states.dtype).transpose(1, 2).contiguous().view(bsz, q_len, -1))
            return out_proj, None

        return forward


controller = FastPartitionedController(model)
controller.install()


def build_sink_cache():
    c = DynamicCache()
    for l_idx in range(N_LAYERS):
        c.update(kv_per_layer[l_idx][0][:, :SINK_LEN, :].unsqueeze(0).clone(),
                 kv_per_layer[l_idx][1][:, :SINK_LEN, :].unsqueeze(0).clone(), l_idx)
    return c


def build_explicit_cache(kv_list):
    c = DynamicCache()
    for l_idx in range(N_LAYERS):
        c.update(kv_list[l_idx][0].unsqueeze(0).clone(), kv_list[l_idx][1].unsqueeze(0).clone(), l_idx)
    return c


# ============================================================================
# EXP 0: SANITY CHECK
# ============================================================================
print("\n--- [EXP 0] Partitioned LSE Wrapper Equivalence Check ---", flush=True)
test_q_ids = tokenizer.encode("\nQuestion: What is the emergency uplink override passcode for Project Helios?\n<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
controller.mode = "disabled"
with torch.no_grad():
    lg_nat = model(torch.tensor([all_prefix_ids + test_q_ids], device=device)).logits[0, -len(test_q_ids):].float()

controller.mode = "exact_chunks"
controller.exact_chunks = [([kv_per_layer[l][0][:, s:e] for s, e, _ in doc_token_spans],
                            [kv_per_layer[l][1][:, s:e] for s, e, _ in doc_token_spans]) for l in range(N_LAYERS)]
with torch.no_grad():
    lg_prt = model(torch.tensor([test_q_ids], device=device), cache=build_sink_cache(),
                   position_ids=torch.arange(TOTAL_PREFIX_LEN, TOTAL_PREFIX_LEN + len(test_q_ids), device=device).unsqueeze(0),
                   use_cache=True).logits[0].float()

top1_agree = (lg_nat.argmax(-1) == lg_prt.argmax(-1)).float().mean().item() * 100.0
mean_diff = (lg_nat - lg_prt).abs().mean().item()
print(f"  Top-1 Token Agreement = {top1_agree:.1f}% | Mean BF16 Logit Diff = {mean_diff:.4f}", flush=True)


# ============================================================================
# COMPILE ALL OPERATOR BANKS & FAIR ROPE-ALIGNED EXPLICIT KV BASELINES
# ============================================================================
spans_single = [(SINK_LEN, TOTAL_PREFIX_LEN)]
spans_doc8 = [(s, e) for s, e, _ in doc_token_spans]
spans_sub16 = []
for s, e, _ in doc_token_spans:
    mid = (s + e) // 2
    spans_sub16.extend([(s, mid), (mid, e)])

print("\nCompiling Operator Banks (Zero Full-Model Backprop)...", flush=True)
# 1. EMNLP 2025 Baseline: Single Static Linear NTK Operator over entire corpus
bank_single, t_single, comp_single = compile_linear_ntk_bank(spans_single, rank=None, R_land=8)
print(f"  [1] Single Static NTK (C=1, EMNLP'25):          compile={t_single:.2f}s | comp={comp_single:.2f}x", flush=True)

# 2. Route A Pure Shared Linear NTK (C=16, r=10, 0 explicit KV tokens!) -> ~6.5x
bank_lin16, t_lin16, comp_lin16 = compile_linear_ntk_bank(spans_sub16, rank=10, R_land=4)
print(f"  [2] Route A Shared-Linear NTK (C=16, 0 tok):    compile={t_lin16:.2f}s | comp={comp_lin16:.2f}x", flush=True)

# 3. Ablation: Leverage Selection WITHOUT Cholesky Value Regression (C=8, R=24) -> ~5.9x
bank_lev_nofit, t_nofit, comp_nofit = compile_nystrom_ntk_bank(spans_doc8, avg_R=24, adaptive_layer=False, cholesky_fit=False)
print(f"  [3] Ablation: Leverage Select Only (No Fit):    compile={t_nofit:.2f}s | comp={comp_nofit:.2f}x", flush=True)

# 4. Route A+ Composable Nystrom-NTK (C=8, R_avg=16, Adaptive + Cholesky W_c*) -> ~8.7x
bank_nys_9x, t_n9, comp_n9 = compile_nystrom_ntk_bank(spans_doc8, avg_R=16, adaptive_layer=True, cholesky_fit=True)
print(f"  [4] Route A+ Nystrom-NTK (C=8, R_avg=16, 8.7x): compile={t_n9:.2f}s | comp={comp_n9:.2f}x", flush=True)

# 5. Route A+ Composable Nystrom-NTK (C=8, R_avg=24, Uniform + Cholesky W_c*) -> ~5.9x
bank_nys_6x_unif, t_n6u, comp_n6u = compile_nystrom_ntk_bank(spans_doc8, avg_R=24, adaptive_layer=False, cholesky_fit=True)
print(f"  [5] Route A Nystrom-NTK  (C=8, R=24, Unif):     compile={t_n6u:.2f}s | comp={comp_n6u:.2f}x", flush=True)

# 6. Route A+ Composable Nystrom-NTK (C=8, R_avg=24, Layer-Adaptive + Cholesky W_c*) -> ~5.9x
bank_nys_6x_adap, t_n6a, comp_n6a = compile_nystrom_ntk_bank(spans_doc8, avg_R=24, adaptive_layer=True, cholesky_fit=True)
print(f"  [6] Route A+ Nystrom-NTK (C=8, R_avg=24, Adap): compile={t_n6a:.2f}s | comp={comp_n6a:.2f}x", flush=True)

# 7. Route A+ High-Fidelity (C=8, R_avg=36, Layer-Adaptive + Cholesky W_c*) -> ~4.0x
bank_nys_4x_adap, t_n4a, comp_n4a = compile_nystrom_ntk_bank(spans_doc8, avg_R=36, adaptive_layer=True, cholesky_fit=True)
print(f"  [7] Route A+ Nystrom-NTK (C=8, R_avg=36, HiFi): compile={t_n4a:.2f}s | comp={comp_n4a:.2f}x", flush=True)

# Fair RoPE-aligned Explicit Token-Space KV Baselines (24 tokens/doc = 192 tokens -> 6.11x compression)
BUDGET_PER_DOC = 24
kv_meanpool, kv_snapkv = [], []
for l_idx in range(N_LAYERS):
    K_all, V_all = kv_per_layer[l_idx]
    Qg = post_rope_q[l_idx]
    km_l, vm_l = [K_all[:, :SINK_LEN]], [V_all[:, :SINK_LEN]]
    ks_l, vs_l = [K_all[:, :SINK_LEN]], [V_all[:, :SINK_LEN]]
    for s, e, _ in doc_token_spans:
        Kc, Vc = K_all[:, s:e].float(), V_all[:, s:e].float()
        m_len = e - s
        edges = torch.linspace(0, m_len, BUDGET_PER_DOC + 1, device=device).long()
        kb, vb = [], []
        for bi in range(BUDGET_PER_DOC):
            bs, be = edges[bi].item(), max(edges[bi + 1].item(), edges[bi].item() + 1)
            kb.append(Kc[:, bs:be].mean(dim=1, keepdim=True))
            vb.append(Vc[:, bs:be].mean(dim=1, keepdim=True))
        km_l.append(torch.cat(kb, dim=1).to(MODEL_DTYPE))
        vm_l.append(torch.cat(vb, dim=1).to(MODEL_DTYPE))

        obs_w = min(32, m_len)
        Q_obs = Qg[:, :, e - obs_w:e, :].reshape(N_KV_HEADS, -1, HEAD_DIM).float()
        sc = torch.softmax(torch.matmul(Q_obs, Kc.transpose(-2, -1)) / math.sqrt(HEAD_DIM), dim=-1).mean(dim=1)
        sc_sm = F.avg_pool1d(sc.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
        ti = torch.topk(sc_sm, k=BUDGET_PER_DOC, dim=-1).indices
        ti, _ = torch.sort(ti, dim=-1)
        ie = ti.unsqueeze(-1).expand(-1, -1, HEAD_DIM)
        ks_l.append(torch.gather(Kc, 1, ie).to(MODEL_DTYPE))
        vs_l.append(torch.gather(Vc, 1, ie).to(MODEL_DTYPE))
    kv_meanpool.append((torch.cat(km_l, dim=1), torch.cat(vm_l, dim=1)))
    kv_snapkv.append((torch.cat(ks_l, dim=1), torch.cat(vs_l, dim=1)))
comp_explicit = DOC_TOKENS_LEN / (8 * BUDGET_PER_DOC)


# ============================================================================
# EXP 1: LAYER-WISE ATTENTION RECONSTRUCTION FIDELITY ACROSS ALL 28 LAYERS
# ============================================================================
print("\n--- [EXP 1] Layer-wise Prefix Attention Reconstruction (All 28 Layers, Real Queries) ---", flush=True)
real_q_eval = {l: [[] for _ in range(N_KV_HEADS)] for l in range(N_LAYERS)}
controller.mode = "disabled"
for d in DOCS:
    for q_text, _, _ in d["qa"]:
        q_toks = tokenizer.encode(f"\nQuestion: {q_text}\n<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        hooks_q = []
        for l_idx, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            def mk_qh(li, amod):
                def ph(mod, args, kwargs):
                    hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    q = amod.q_proj(hs).reshape(1, len(q_toks), N_HEADS, HEAD_DIM).transpose(1, 2)
                    k = amod.k_proj(hs).reshape(1, len(q_toks), N_KV_HEADS, HEAD_DIM).transpose(1, 2)
                    pos = torch.arange(TOTAL_PREFIX_LEN, TOTAL_PREFIX_LEN + len(q_toks), device=device).unsqueeze(0)
                    cos, sin = model.model.rotary_emb(k, pos)
                    q_r, _ = apply_rotary_pos_emb(q, k, cos, sin)
                    qg = q_r[0, :, -4:, :].contiguous().reshape(N_KV_HEADS, GQA_GROUPS * 4, HEAD_DIM).detach()
                    for h in range(N_KV_HEADS):
                        real_q_eval[li][h].append(qg[h])
                return ph
            hooks_q.append(attn.register_forward_pre_hook(mk_qh(l_idx, attn), with_kwargs=True))
        try:
            with torch.no_grad():
                _ = model(torch.tensor([q_toks], device=device), cache=build_explicit_cache(kv_per_layer),
                          position_ids=torch.arange(TOTAL_PREFIX_LEN, TOTAL_PREFIX_LEN + len(q_toks), device=device).unsqueeze(0),
                          use_cache=True)
        finally:
            for h in hooks_q:
                h.remove()


def eval_reconstruction(bank, top_k=2):
    cos_l, rl2_l, lse_l = [], [], []
    for l_idx in range(N_LAYERS):
        K_doc = kv_per_layer[l_idx][0][:, SINK_LEN:].float()
        V_doc = kv_per_layer[l_idx][1][:, SINK_LEN:].float()
        for h_kv in range(N_KV_HEADS):
            Qt = torch.cat(real_q_eval[l_idx][h_kv], dim=0).float()
            O_true, lse_true = exact_attn_f32(Qt, K_doc[h_kv], V_doc[h_kv])
            bh = bank[l_idx][h_kv]
            if bh["op_type"] == "linear_ntk":
                lg_p = torch.einsum("md,crd->mcr", Qt, bh["U_land"].float()) / math.sqrt(HEAD_DIM) + bh["log_m"].float().unsqueeze(0)
                lse_c = torch.logsumexp(lg_p, dim=-1)
                lse_pred = torch.logsumexp(lse_c, dim=-1)
                pc = torch.softmax(lse_c, dim=-1)
                _, ti = torch.topk(pc, k=min(top_k, pc.shape[1]), dim=-1)
                mt = torch.zeros_like(pc).scatter_(1, ti, 1.0)
                wt, wl = pc * mt, pc * (1.0 - mt)
                Pq = psi_linear_f32(Qt)
                if bh["dense"]:
                    O_pred = torch.einsum("md,mdh->mh", Pq, torch.einsum("mc,cdh->mdh", wt, bh["A"].float())) + wl @ bh["v_mean"].float()
                else:
                    lat = torch.einsum("md,cdr->mcr", Pq, bh["A"].float())
                    O_pred = torch.einsum("mc,mch->mh", wt, torch.einsum("mcr,crh->mch", lat, bh["B"].float())) + wl @ bh["v_mean"].float()
            else:
                Uk, Wv, lm, vm = bh["U_k"].float(), bh["W_v"].float(), bh["log_m"].float(), bh["v_mean"].float()
                C_n, R_n, _ = Uk.shape
                lg_all = torch.einsum("md,crd->mcr", Qt, Uk) / math.sqrt(HEAD_DIM) + lm.unsqueeze(0)
                lse_c = torch.logsumexp(lg_all, dim=-1)
                lse_pred = torch.logsumexp(lse_c, dim=-1)
                pc = torch.softmax(lse_c, dim=-1)
                _, ti = torch.topk(pc, k=min(top_k, C_n), dim=-1)
                mt = torch.zeros_like(pc).scatter_(1, ti, 1.0)
                ws = torch.gather(pc, 1, ti)
                wl = pc * (1.0 - mt)
                lgs = torch.gather(lg_all, 1, ti.unsqueeze(-1).expand(-1, -1, R_n))
                O_pred = torch.einsum("mk,mkr,mkrd->md", ws, torch.softmax(lgs, dim=-1), Wv[ti]) + wl @ vm

            cos_l.append(F.cosine_similarity(O_pred, O_true, dim=-1).mean().item())
            rl2_l.append(((O_pred - O_true).norm(dim=-1) / (O_true.norm(dim=-1) + 1e-6)).mean().item())
            lse_l.append((lse_pred - lse_true).abs().mean().item())
    return float(np.mean(cos_l)), float(np.mean(rl2_l)), float(np.mean(lse_l))


exp1_results = {}
for name1, bnk1, tk1, cr1 in [
    ("Single Static NTK (EMNLP'25)",         bank_single,      1, comp_single),
    ("Route A Shared-Linear (C=16, 0 tok)",  bank_lin16,       4, comp_lin16),
    ("Ablation: Leverage Select (No Fit)",   bank_lev_nofit,   2, comp_nofit),
    ("Route A+ Nystrom-NTK (8.7x, Adap)",    bank_nys_9x,      2, comp_n9),
    ("Route A Nystrom-NTK  (5.9x, Unif)",    bank_nys_6x_unif, 2, comp_n6u),
    ("Route A+ Nystrom-NTK (5.9x, Adap)",    bank_nys_6x_adap, 2, comp_n6a),
    ("Route A+ Nystrom-NTK (4.0x, HiFi)",    bank_nys_4x_adap, 3, comp_n4a),
]:
    cs, rl2, lmae = eval_reconstruction(bnk1, top_k=tk1)
    exp1_results[name1] = {"compression": round(cr1, 2), "cos_sim": round(cs, 4), "rel_l2": round(rl2, 4), "lse_mae": round(lmae, 4)}
    print(f"  {name1:38s} | Comp={cr1:5.2f}x | CosSim={cs:.4f} | RelL2={rl2:.4f} | LSE_MAE={lmae:.3f}", flush=True)


# ============================================================================
# EXP 2: END-TO-END NEEDLE QA & MULTI-HOP COMPOSITION (FIXED FAIR ROPE OFFSET!)
# ============================================================================
print("\n--- [EXP 2] End-to-End Autoregressive Needle QA (16 Qs) & Multi-Hop QA (4 Qs) ---", flush=True)


def setup_run_mode(cfg):
    kind = cfg["kind"]
    if kind == "full_kv":
        controller.mode = "disabled"
        return build_explicit_cache(kv_per_layer), TOTAL_PREFIX_LEN
    elif kind == "explicit_kv":
        controller.mode = "disabled"
        # Fair post-prefix RoPE position (TOTAL_PREFIX_LEN) matching baked-in RoPE of keys!
        return build_explicit_cache(cfg["kv"]), TOTAL_PREFIX_LEN
    elif kind == "no_docs":
        controller.mode = "none"
        return build_sink_cache(), SINK_LEN
    elif kind == "ntk":
        controller.mode = "ntk_bank"
        controller.bank = cfg["bank"]
        controller.top_k = cfg["top_k"]
        controller.use_gate = cfg.get("gate", True)
        controller.gate_tau = cfg.get("tau", 2.5)
        return build_sink_cache(), TOTAL_PREFIX_LEN
    raise ValueError(kind)


def greedy_gen(question_text, cfg, max_new_tokens=24):
    q_ids = tokenizer.encode(f"\nQuestion: {question_text}\nAnswer concisely with the exact fact/value from the text.\n<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    pkv, cur_pos = setup_run_mode(cfg)
    inp = torch.tensor([q_ids], dtype=torch.long, device=device)
    pos = torch.arange(cur_pos, cur_pos + len(q_ids), device=device).unsqueeze(0)
    gen_ids = []
    with torch.no_grad():
        out = model(input_ids=inp, cache=pkv, position_ids=pos, use_cache=True)
        nxt = int(out.logits[0, -1].argmax().item())
        gen_ids.append(nxt)
        cur_pos += len(q_ids)
        for _ in range(max_new_tokens - 1):
            if nxt == tokenizer.eos_token_id or tokenizer.decode([nxt]) in ["<|im_end|>", "<|endoftext|>"]:
                break
            out = model(input_ids=torch.tensor([[nxt]], device=device), cache=pkv,
                        position_ids=torch.tensor([[cur_pos]], device=device), use_cache=True)
            nxt = int(out.logits[0, -1].argmax().item())
            gen_ids.append(nxt)
            cur_pos += 1
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def gold_nll(question_text, gold_str, cfg):
    q_ids = tokenizer.encode(f"\nQuestion: {question_text}\nAnswer concisely: ", add_special_tokens=False)
    a_ids = tokenizer.encode(gold_str, add_special_tokens=False)
    seq = q_ids + a_ids
    pkv, cur_pos = setup_run_mode(cfg)
    pos = torch.arange(cur_pos, cur_pos + len(seq), device=device).unsqueeze(0)
    with torch.no_grad():
        lg = model(input_ids=torch.tensor([seq], device=device), cache=pkv, position_ids=pos, use_cache=False).logits[0].float()
    return F.cross_entropy(lg[len(q_ids) - 1: len(seq) - 1], torch.tensor(a_ids, device=device)).item()


EVAL_CONFIGS = [
    ("Full KV Cache (1.0x Oracle)",            {"kind": "full_kv", "comp": 1.0, "active_slots": DOC_TOKENS_LEN}),
    ("No Context (Lower Bound)",               {"kind": "no_docs", "comp": 999.0, "active_slots": 0}),
    ("MeanPool KV (6.1x, 192 KV tok)",         {"kind": "explicit_kv", "kv": kv_meanpool, "comp": round(comp_explicit, 2), "active_slots": 192}),
    ("Offline SnapKV (6.1x, 192 KV tok)",      {"kind": "explicit_kv", "kv": kv_snapkv, "comp": round(comp_explicit, 2), "active_slots": 192}),
    ("Single Static NTK (EMNLP'25)",           {"kind": "ntk", "bank": bank_single, "top_k": 1, "gate": True, "tau": 4.0, "comp": round(comp_single, 2), "active_slots": 0}),
    ("Route A Shared-Linear (6.5x, 0 tok)",    {"kind": "ntk", "bank": bank_lin16, "top_k": 4, "gate": True, "tau": 4.0, "comp": round(comp_lin16, 2), "active_slots": 0}),
    ("Ablation: Leverage Select (5.9x)",       {"kind": "ntk", "bank": bank_lev_nofit, "top_k": 2, "gate": True, "tau": 4.0, "comp": round(comp_nofit, 2), "active_slots": 48}),
    ("Route A+ Nystrom-NTK (8.7x, Top-2)",     {"kind": "ntk", "bank": bank_nys_9x, "top_k": 2, "gate": True, "tau": 4.0, "comp": round(comp_n9, 2), "active_slots": 32}),
    ("Route A Nystrom-NTK (5.9x, Unif)",       {"kind": "ntk", "bank": bank_nys_6x_unif, "top_k": 2, "gate": True, "tau": 4.0, "comp": round(comp_n6u, 2), "active_slots": 48}),
    ("Route A+ Nystrom-NTK (5.9x, Adap)",      {"kind": "ntk", "bank": bank_nys_6x_adap, "top_k": 2, "gate": True, "tau": 4.0, "comp": round(comp_n6a, 2), "active_slots": 48}),
    ("Route A+ Nystrom-NTK (4.0x, Top-3)",     {"kind": "ntk", "bank": bank_nys_4x_adap, "top_k": 3, "gate": True, "tau": 4.0, "comp": round(comp_n4a, 2), "active_slots": 108}),
]

exp2_results = {}
for cname, cfg in EVAL_CONFIGS:
    hits = 0
    nlls = []
    samples = []
    for d in DOCS:
        for qt, gs, subs in d["qa"]:
            gen = greedy_gen(qt, cfg, max_new_tokens=22)
            h = any(s.lower() in gen.lower() for s in subs)
            hits += int(h)
            nlls.append(gold_nll(qt, gs, cfg))
            if len(samples) < 3:
                samples.append({"q": qt, "gen": gen, "gold": gs, "hit": h})

    mh_score = 0.0
    for qm, rsubs in MULTIHOP_QA:
        gm = greedy_gen(qm, cfg, max_new_tokens=32)
        mh_score += sum(1 for s in rsubs if s.lower() in gm.lower()) / len(rsubs)

    n_acc = hits / 16.0 * 100.0
    m_acc = mh_score / len(MULTIHOP_QA) * 100.0
    mnll = float(np.mean(nlls))
    exp2_results[cname] = {
        "compression": cfg["comp"],
        "active_slots": cfg["active_slots"],
        "needle_acc_pct": round(n_acc, 2),
        "multihop_recall_pct": round(m_acc, 2),
        "gold_nll": round(mnll, 4),
        "samples": samples,
    }
    print(f"  {cname:38s} | Needle={n_acc:5.1f}% | MultiHop={m_acc:5.1f}% | GoldNLL={mnll:6.3f} | ActiveSlots={cfg['active_slots']}", flush=True)


# ============================================================================
# EXP 3A: OFF-CONTEXT DERAILMENT IMMUNITY & EXP 3B: SCALING TO K=64 DOCS
# ============================================================================
print("\n--- [EXP 3A] Off-Context Derailment Immunity (10 Unrelated Math/General Queries) ---", flush=True)


def eval_off_ctx(cfg):
    acc = 0
    kls = []
    controller.gate_stats = []
    for qo, subs in OFF_CONTEXT_QA:
        q_ids = tokenizer.encode(f"\nQuestion: {qo}\n<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        controller.mode = "none"
        with torch.no_grad():
            lb = model(torch.tensor([q_ids], device=device), cache=build_sink_cache(),
                       position_ids=torch.arange(SINK_LEN, SINK_LEN + len(q_ids), device=device).unsqueeze(0)).logits[0, -1].float()
        logp_b = F.log_softmax(lb, dim=-1)
        pb = logp_b.exp()

        # Generation accuracy
        q_gen_ids = q_ids
        pkv_g, cpos_g = setup_run_mode(cfg)
        gen_toks = []
        with torch.no_grad():
            out = model(torch.tensor([q_gen_ids], device=device), cache=pkv_g,
                        position_ids=torch.arange(cpos_g, cpos_g + len(q_gen_ids), device=device).unsqueeze(0), use_cache=True)
            logp_m = F.log_softmax(out.logits[0, -1].float(), dim=-1)
            kls.append(max(0.0, (pb * (logp_b - logp_m)).sum().item()))
            nxt = int(out.logits[0, -1].argmax().item())
            gen_toks.append(nxt)
            cp = cpos_g + len(q_gen_ids)
            for _ in range(14):
                if nxt == tokenizer.eos_token_id or tokenizer.decode([nxt]) in ["<|im_end|>", "<|endoftext|>"]:
                    break
                out = model(torch.tensor([[nxt]], device=device), cache=pkv_g,
                            position_ids=torch.tensor([[cp]], device=device), use_cache=True)
                nxt = int(out.logits[0, -1].argmax().item())
                gen_toks.append(nxt)
                cp += 1
        ans = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
        if any(s.lower() in ans.lower() for s in subs):
            acc += 1

    act_rate = float(np.mean(controller.gate_stats) * 100.0) if controller.gate_stats else 100.0
    return acc / len(OFF_CONTEXT_QA) * 100.0, float(np.mean(kls)), act_rate


exp3_derail = {}
for dname, dcfg in [
    ("Clean Base Model (No Docs Reference)",   {"kind": "no_docs"}),
    ("Full KV Cache (8 Docs Mounted)",         {"kind": "full_kv"}),
    ("MeanPool Explicit KV (Ungated)",         {"kind": "explicit_kv", "kv": kv_meanpool}),
    ("Single Static NTK (Ungated)",            {"kind": "ntk", "bank": bank_single, "top_k": 1, "gate": False, "tau": 99.0}),
    ("Route A+ Nystrom-NTK (Ungated)",         {"kind": "ntk", "bank": bank_nys_6x_adap, "top_k": 2, "gate": False, "tau": 99.0}),
    ("Route A+ Nystrom-NTK (LSE Gated, Ours)", {"kind": "ntk", "bank": bank_nys_6x_adap, "top_k": 2, "gate": True, "tau": 1.2}),
]:
    ao, klo, gro = eval_off_ctx(dcfg)
    exp3_derail[dname] = {"off_ctx_acc_pct": round(ao, 1), "kl_drift": round(klo, 4), "prefix_active_pct": round(gro, 1)}
    print(f"  {dname:40s} | Acc={ao:5.1f}% | KL_Drift={klo:.4f} | PrefixActive={gro:5.1f}%", flush=True)


print("\n--- [EXP 3B] Multi-Document Scaling Latency & Memory (K = 4, 16, 32, 64 Mounted Docs) ---", flush=True)
exp3_scaling = {}
for K_mods in [4, 16, 32, 64]:
    # 1. Explicit Cartridge/KV (256 tokens per module -> 256*K_mods KV length)
    kv_len_e = 256 * K_mods
    Ks = torch.randn(1, N_HEADS, kv_len_e, HEAD_DIM, device=device, dtype=MODEL_DTYPE)
    Vs = torch.randn(1, N_HEADS, kv_len_e, HEAD_DIM, device=device, dtype=MODEL_DTYPE)
    Qs = torch.randn(1, N_HEADS, 1, HEAD_DIM, device=device, dtype=MODEL_DTYPE)
    for _ in range(5):
        _ = F.scaled_dot_product_attention(Qs, Ks, Vs)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(25):
        for _l in range(N_LAYERS):
            _ = F.scaled_dot_product_attention(Qs, Ks, Vs)
    torch.cuda.synchronize()
    ms_exp = (time.time() - t0) / 25.0 * 1000.0
    mb_exp = (2 * N_LAYERS * N_KV_HEADS * kv_len_e * HEAD_DIM * 2) / 1e6
    del Ks, Vs

    # 2. Route A+ Operator Pool (Coarse 4-landmark router + Top-2 R=24 Nystrom Operator in BF16!)
    Uk_p = torch.randn(N_KV_HEADS, K_mods, 24, HEAD_DIM, device=device, dtype=MODEL_DTYPE)
    Wv_p = torch.randn(N_KV_HEADS, K_mods, 24, HEAD_DIM, device=device, dtype=MODEL_DTYPE)
    Uc_coarse = Uk_p[:, :, :4, :].contiguous()
    vm_p = torch.randn(N_KV_HEADS, K_mods, HEAD_DIM, device=device, dtype=MODEL_DTYPE)
    qh_s = torch.randn(N_KV_HEADS, GQA_GROUPS, HEAD_DIM, device=device, dtype=MODEL_DTYPE)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    def step_routed_op():
        # Coarse routing on 4 landmarks: [H_kv, G, K_mods]
        lg_c = torch.einsum("hgd,hcrd->hgcr", qh_s, Uc_coarse) * scale
        sc_c = torch.logsumexp(lg_c, dim=-1)
        pc = torch.softmax(sc_c, dim=-1)
        _, ti = torch.topk(pc, k=2, dim=-1)  # [H_kv, G, 2]
        # Gather Top-2 operators
        h_idx = torch.arange(N_KV_HEADS, device=device).view(N_KV_HEADS, 1, 1)
        Uk_sel = Uk_p[h_idx, ti]  # [H_kv, G, 2, 24, D]
        Wv_sel = Wv_p[h_idx, ti]
        phi = torch.softmax(torch.einsum("hgd,hgkrd->hgkr", qh_s, Uk_sel) * scale, dim=-1)
        ws = torch.gather(pc, -1, ti)
        out = torch.einsum("hgk,hgkr,hgkrd->hgd", ws, phi, Wv_sel) + torch.einsum("hgc,hcd->hgd", pc, vm_p)
        return out

    for _ in range(5):
        _ = step_routed_op()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(25):
        for _l in range(N_LAYERS):
            _ = step_routed_op()
    torch.cuda.synchronize()
    ms_op = (time.time() - t0) / 25.0 * 1000.0
    # Note: vs full 2048-tok/doc corpus, R=24 is ~42x smaller than 1024-tok doc or 10.6x smaller than 256-tok Cartridge!
    mb_op = (2 * N_LAYERS * N_KV_HEADS * K_mods * 24 * HEAD_DIM * 2) / 1e6

    exp3_scaling[str(K_mods)] = {
        "explicit_cartridge_tokens": kv_len_e,
        "explicit_decode_ms": round(ms_exp, 3),
        "explicit_vram_mb": round(mb_exp, 2),
        "route_a_active_slots": 48,
        "route_a_decode_ms": round(ms_op, 3),
        "route_a_vram_mb": round(mb_op, 2),
    }
    print(f"  Mounted K={K_mods:2d} | Cartridge-256 ({kv_len_e:5d} tok): {ms_exp:6.2f} ms ({mb_exp:6.1f} MB) | "
          f"Route A+ (48 active slots): {ms_op:6.2f} ms ({mb_op:5.1f} MB)", flush=True)


results_payload = {
    "model": MODEL_ID,
    "gpu": torch.cuda.get_device_name(0),
    "corpus": {"sink_tokens": SINK_LEN, "doc_tokens": DOC_TOKENS_LEN, "total_tokens": TOTAL_PREFIX_LEN, "prefill_sec": round(prefill_sec, 3)},
    "sanity": {"top1_agreement_pct": round(top1_agree, 2), "mean_bf16_logit_diff": round(mean_diff, 4)},
    "compile_sec": {
        "single_static_ntk": round(t_single, 3),
        "route_a_shared_linear": round(t_lin16, 3),
        "route_a_plus_nystrom_8_7x": round(t_n9, 3),
        "route_a_plus_nystrom_5_9x": round(t_n6a, 3),
        "route_a_plus_nystrom_4_0x": round(t_n4a, 3),
    },
    "exp1_reconstruction": exp1_results,
    "exp2_qa": exp2_results,
    "exp3a_derailment": exp3_derail,
    "exp3b_scaling": exp3_scaling,
}

out_file = "/content/ntk_route_a_results.json"
with open(out_file, "w") as f:
    json.dump(results_payload, f, indent=2)
print(f"\nALL EXPERIMENTS COMPLETE! Saved {out_file}", flush=True)
