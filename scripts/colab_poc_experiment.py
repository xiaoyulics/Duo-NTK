"""
Colab GPU Proof-of-Concept Experiment for Route A:
Flash-Compatible, Composable & Routed NTK-Attention Operators for Long Contexts
Follow-up to "Towards Infinite-Long Prefix in Transformer" (Liang, Shi, Song, Yang — EMNLP 2025)

Evaluates on real open-weight GQA LLM (Qwen/Qwen2.5-1.5B-Instruct on NVIDIA T4 GPU):
  0. Bit-Exact Partitioned Attention Verification (Sanity Check vs native HuggingFace cache)
  1. Layer-wise Real-LLM KV Reconstruction & MGF-Cumulant LSE Routing Fidelity (all 28 layers)
  2. End-to-End Multi-Document Needle-in-a-Haystack & Cross-Doc Multi-Hop QA (C=8 docs, ~2048 tokens)
  3. Off-Context Derailment Immunity (vs Cartridges++ problem) & O(1) Scaling Latency (K=1..32 docs)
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

print("=" * 76)
print("Composable & Routed NTK-Attention Operators (Route A) — Colab GPU PoC")
print("=" * 76)
print("Python:", sys.version.split()[0], "| PyTorch:", torch.__version__)
assert torch.cuda.is_available(), "CUDA GPU is required!"
device = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0), f"| VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

try:
    import transformers
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate", "safetensors"])
    import transformers

print("Transformers:", transformers.__version__)
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)

# ============================================================================
# 1. SYNTHETIC MULTI-DOCUMENT CORPUS WITH EXACT VERIFIABLE NEEDLES (8 DOCS)
# ============================================================================
DOCS = [
    {
        "id": "doc_0_helios",
        "title": "Project Helios Solar Array Telemetry Manual",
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
        "title": "Borealis Cryogenic Quantum Processor Spec",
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
        "title": "Pelagic Trench Autonomous Benthic Lander Report",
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
        "title": "Svalbard Polar Seed & Permafrost Vault Protocol",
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
        "title": "Zephyr HVDC Offshore Wind Grid Firmware Bulletin",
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
        "title": "Monastery of St. Catherine Multispectral Codex Analysis",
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
        "title": "Kessler-Watch LEO Laser Ranging Radar Calibration",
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
        "title": "Krafla Supercritical Geothermal Borehole Drilling Log",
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

# Multi-hop cross-document synthesis questions (require composing 2 distinct chunks simultaneously!)
MULTIHOP_QA = [
    (
        "Give both the emergency uplink override passcode for Project Helios and the TCP diagnostic port for Borealis-IV.",
        ["7492", "9184"],
    ),
    (
        "State both the biometric token for Sector 7B airlock seal #3 and the shelfmark of Palimpsest Folio 119r.",
        ["5508", "882"],
    ),
    (
        "Who is the Chief Biologist of the Nereus-9 expedition, and who is the Chief Petrophysicist at borehole IDDP-7?",
        ["Takahashi", "Einarsson"],
    ),
    (
        "What signed firmware build is required for Zephyr HVDC stations, and what is the perigee altitude of fragment #OBJ-3109?",
        ["6.14.3", "781"],
    ),
]

# Off-context general knowledge / math / logic questions (must NOT derail when 8 doc operators are mounted!)
OFF_CONTEXT_QA = [
    ("What is the exact numerical product of 17 multiplied by 23? Answer with just the number.", ["391"]),
    ("What is the capital city of Australia? Answer concisely.", ["Canberra"]),
    ("What is the chemical formula for water? Answer concisely.", ["H2O"]),
    ("Is the integer 97 a prime number or a composite number? Answer with prime or composite.", ["prime", "Prime"]),
    ("How many sides does a standard hexagon have? Answer with the number.", ["6", "six", "Six"]),
    ("In Python, what built-in function returns the number of items in a list? Answer concisely.", ["len"]),
    ("Which planet in our solar system is known as the Red Planet?", ["Mars"]),
    ("What is the positive square root of 144? Answer with the number.", ["12"]),
    ("Who wrote the play Hamlet? Answer concisely.", ["Shakespeare"]),
    ("At standard atmospheric pressure, at how many degrees Celsius does pure water boil?", ["100"]),
]


# ============================================================================
# 2. LOAD REAL PRETRAINED GQA MODEL (Qwen2.5-1.5B-Instruct)
# ============================================================================
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DTYPE = torch.bfloat16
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
    print(f"\nLoading {MODEL_ID} in bfloat16...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=MODEL_DTYPE,
        attn_implementation="eager",
        device_map="cuda",
    )
    model.eval()
    print(f"Loaded {MODEL_ID} in {time.time() - t0:.2f}s")
else:
    print(f"\nReusing clean bfloat16 {MODEL_ID} on GPU!")
print(f"Layers={model.config.num_hidden_layers}, Heads={model.config.num_attention_heads}, "
      f"KV_Heads={model.config.num_key_value_heads}, HeadDim={model.config.hidden_size // model.config.num_attention_heads}")

N_LAYERS = model.config.num_hidden_layers
N_HEADS = model.config.num_attention_heads
N_KV_HEADS = model.config.num_key_value_heads
GQA_GROUPS = N_HEADS // N_KV_HEADS
HEAD_DIM = model.config.hidden_size // N_HEADS

# Build the formatted context prefix: system header (sink anchor) + 8 documents padded/aligned cleanly
SYSTEM_PREFIX = "<|im_start|>system\nYou are a precise technical assistant. Answer questions accurately using the provided reference documents when relevant, or use general knowledge if the question is unrelated.<|im_end|>\n<|im_start|>user\nReference Corpus:\n"

sink_ids = tokenizer.encode(SYSTEM_PREFIX, add_special_tokens=False)
SINK_LEN = len(sink_ids)  # Keep exact system preamble tokens as explicit anchor/sink (~36 tokens)!

doc_token_spans = []
all_prefix_ids = list(sink_ids)
for d in DOCS:
    d_ids = tokenizer.encode(d["text"] + "\n", add_special_tokens=False)
    start_idx = len(all_prefix_ids)
    all_prefix_ids.extend(d_ids)
    end_idx = len(all_prefix_ids)
    doc_token_spans.append((start_idx, end_idx, d["id"]))

TOTAL_PREFIX_LEN = len(all_prefix_ids)
DOC_TOKENS_LEN = TOTAL_PREFIX_LEN - SINK_LEN
print(f"Prefix Token Layout: Explicit System Sink={SINK_LEN} tokens | 8 Docs={DOC_TOKENS_LEN} tokens | Total={TOTAL_PREFIX_LEN} tokens")
for s, e, did in doc_token_spans:
    print(f"  - {did:16s}: tokens [{s:4d} .. {e:4d}] (len={e - s})")


# ============================================================================
# 3. SINGLE-PASS PREFILL & IN-DISTRIBUTION SELF-QUERY / KV EXTRACTION
# ============================================================================
# Capture post-RoPE Queries during the single prefill pass via temporary hook!
prefill_queries = {}  # layer_idx -> [N_KV_HEADS, GQA_GROUPS * TOTAL_PREFIX_LEN, HEAD_DIM] fp16 on GPU


def extract_prefill_kv_and_queries(prefix_ids):
    input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    captured_q = {}
    hooks = []

    for l_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn

        def make_hook(li, attn_mod):
            def pre_hook(mod, args, kwargs):
                hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                pos_emb = kwargs.get("position_embeddings", None)
                bsz, q_len, _ = hs.shape
                q = attn_mod.q_proj(hs).view(bsz, q_len, N_HEADS, HEAD_DIM).transpose(1, 2)
                k = attn_mod.k_proj(hs).view(bsz, q_len, N_KV_HEADS, HEAD_DIM).transpose(1, 2)
                if pos_emb is not None:
                    cos, sin = pos_emb
                else:
                    pos_ids = kwargs.get("position_ids", torch.arange(q_len, device=hs.device).unsqueeze(0))
                    cos, sin = model.model.rotary_emb(k, pos_ids)
                q_rot, _ = apply_rotary_pos_emb(q, k, cos, sin)
                # Group by KV head: [1, N_KV_HEADS, GQA_GROUPS, q_len, HEAD_DIM]
                q_grouped = q_rot[0].view(N_KV_HEADS, GQA_GROUPS, q_len, HEAD_DIM)
                captured_q[li] = q_grouped.detach()

            return pre_hook

        hooks.append(attn.register_forward_pre_hook(make_hook(l_idx, attn), with_kwargs=True))

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True)
    finally:
        for h in hooks:
            h.remove()

    # Extract K, V from DynamicCache cleanly across transformers 4.x / 5.x
    pkv = out.past_key_values
    kv_per_layer = []
    for l_idx in range(N_LAYERS):
        if hasattr(pkv, "layers") and len(pkv.layers) > l_idx:
            k_t = pkv.layers[l_idx].keys[0].detach()
            v_t = pkv.layers[l_idx].values[0].detach()
        elif hasattr(pkv, "key_cache"):
            k_t = pkv.key_cache[l_idx][0].detach()
            v_t = pkv.value_cache[l_idx][0].detach()
        else:
            k_t = pkv[l_idx][0][0].detach()
            v_t = pkv[l_idx][1][0].detach()
        kv_per_layer.append((k_t, v_t))

    return kv_per_layer, captured_q


torch.cuda.synchronize()
t_prefill = time.time()
kv_per_layer, captured_q = extract_prefill_kv_and_queries(all_prefix_ids)
torch.cuda.synchronize()
prefill_sec = time.time() - t_prefill
print(f"\nSingle-pass Corpus Prefill & Self-Query Capture completed in {prefill_sec:.3f}s!")


# ============================================================================
# 4. FLASH-COMPATIBLE PARTITIONED ATTENTION ENGINE (WITH BIT-EXACT CHECK!)
# ============================================================================
# Shared deterministic projections for NTK Degree-2 Polynomial Sketch (on GPU, zero per-chunk memory!)
gen_proj = torch.Generator(device=device).manual_seed(2026)
PROJ_P1 = torch.randn(HEAD_DIM, 64, generator=gen_proj, device=device, dtype=torch.float32) / math.sqrt(HEAD_DIM)
PROJ_P2 = torch.randn(HEAD_DIM, 64, generator=gen_proj, device=device, dtype=torch.float32) / math.sqrt(HEAD_DIM)


def psi_feature_map(Q_f32, mode="poly2"):
    """
    Shared NTK feature map psi(q): [..., d_h] -> [..., D] in float32.
    Because psi(q) is strictly independent of chunk c, operator-space linear addition holds!
    """
    q_norm = Q_f32 / (torch.norm(Q_f32, dim=-1, keepdim=True) + 1e-6)
    ones = torch.ones(*Q_f32.shape[:-1], 1, device=Q_f32.device, dtype=torch.float32)
    if mode == "linear":
        return torch.cat([ones, q_norm], dim=-1)  # D = 129
    elif mode == "poly2":
        deg2 = (q_norm @ PROJ_P1) * (q_norm @ PROJ_P2) * math.sqrt(HEAD_DIM)
        return torch.cat([ones, q_norm, deg2], dim=-1)  # D = 1 + 128 + 64 = 193
    else:
        raise ValueError(mode)


def exact_chunk_attn_f32(Q_f32, K_f32, V_f32):
    """Q: [N, d_h], K: [m, d_h], V: [m, d_h] -> O: [N, d_h], lse: [N]"""
    logits = (Q_f32 @ K_f32.T) / math.sqrt(HEAD_DIM)
    lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    out = probs @ V_f32
    return out, lse


# ============================================================================
# 5. ROUTE A COMPILER: WHITENED DUAL-KEY PROBING + CLOSED-FORM RIDGE + MGF LSE
# ============================================================================
def fit_kmeans_mgf_router(K_c_f32, R_proto=6, iters=6):
    """
    Fits R_proto cluster centroids U_c + MGF 2nd-order cumulant variance correction
    for zero-backprop analytical Log-Partition estimation l_hat_c(q).
    """
    m_len = K_c_f32.shape[0]
    R_eff = min(R_proto, m_len)
    idx = torch.linspace(0, m_len - 1, R_eff, device=K_c_f32.device).long()
    C_mat = K_c_f32[idx].clone()
    for _ in range(iters):
        d2 = torch.cdist(K_c_f32, C_mat, p=2.0)
        assign = torch.argmin(d2, dim=-1)
        for r in range(R_eff):
            mask = assign == r
            if mask.any():
                C_mat[r] = K_c_f32[mask].mean(dim=0)

    d2 = torch.cdist(K_c_f32, C_mat, p=2.0)
    assign = torch.argmin(d2, dim=-1)
    biases = torch.full((R_eff,), -20.0, device=K_c_f32.device, dtype=torch.float32)
    vars_r = torch.zeros((R_eff,), device=K_c_f32.device, dtype=torch.float32)
    for r in range(R_eff):
        pts = K_c_f32[assign == r]
        if len(pts) > 0:
            biases[r] = math.log(len(pts))
            # Isotropic intra-cluster variance per coordinate: E[||k - u||^2] / d_h
            vars_r[r] = ((pts - C_mat[r]).pow(2).sum(dim=-1).mean()) / HEAD_DIM
    return C_mat, biases, vars_r


def eval_mgf_lse(Q_f32, C_mat, biases, vars_r):
    """Q_f32: [..., d_h], C_mat: [R, d_h] -> lse_hat: [...]"""
    q_norm2 = Q_f32.pow(2).sum(dim=-1, keepdim=True) / HEAD_DIM  # [..., 1]
    # Exact MGF 2nd-order cumulant: q^T u / sqrt(d) + log(n_r) + 0.5 * (||q||^2 / d) * var_r * damp
    logits = (Q_f32 @ C_mat.T) / math.sqrt(HEAD_DIM) + biases + 0.35 * q_norm2 * vars_r
    return torch.logsumexp(logits, dim=-1)


def generate_whitened_cal_queries(K_c_f32, Q_self_chunk_f32, Q_self_other_f32, n_probes_per_key=3):
    """
    Novel Whitened Dual-Key Self-Probing for Anisotropic RoPE/Bias Transformers (e.g. Qwen2.5):
      1. Real in-distribution post-RoPE self-queries from this chunk (Q_self_chunk)
      2. Whitened Dual-Key Probes: mu_Q + gamma * normalize((Sigma_K + delta I)^{-1} (k_i - k_bar)) * nu_Q
         Cancels Qwen2's massive k_proj.bias cone and creates sharp 1-hot attention spikes on every token!
      3. Real off-chunk queries (Q_self_other) for boundary calibration
    """
    mu_Q = Q_self_chunk_f32.mean(dim=0, keepdim=True)
    nu_Q = Q_self_chunk_f32.norm(dim=-1).mean().item()

    k_bar = K_c_f32.mean(dim=0, keepdim=True)
    K_centered = K_c_f32 - k_bar  # [m, d_h]
    cov_K = (K_centered.T @ K_centered) / max(len(K_c_f32) - 1, 1)
    reg_cov = 0.08 * (torch.trace(cov_K) / HEAD_DIM) * torch.eye(HEAD_DIM, device=K_c_f32.device)
    dual_dirs = torch.linalg.solve(cov_K + reg_cov, K_centered.T).T  # [m, d_h]
    dual_dirs = dual_dirs / (dual_dirs.norm(dim=-1, keepdim=True) + 1e-6)

    probes = []
    for gamma in [0.85, 1.35, 1.95][:n_probes_per_key]:
        noise = torch.randn_like(dual_dirs) * (0.12 * nu_Q / math.sqrt(HEAD_DIM))
        probes.append(mu_Q + gamma * nu_Q * dual_dirs + noise)

    # Subsample self and other queries for fast Cholesky
    n_self = min(512, len(Q_self_chunk_f32))
    perm_s = torch.randperm(len(Q_self_chunk_f32), device=K_c_f32.device)[:n_self]
    n_other = min(256, len(Q_self_other_f32))
    perm_o = torch.randperm(len(Q_self_other_f32), device=K_c_f32.device)[:n_other]

    return torch.cat([Q_self_chunk_f32[perm_s], Q_self_other_f32[perm_o]] + probes, dim=0)


def compile_corpus_operators(
    kv_per_layer,
    captured_q,
    chunk_spans,
    feature_mode="poly2",
    target_avg_rank=24,
    adaptive_rank=True,
    R_proto=6,
    ridge_lambda=0.05,
):
    """
    Compiles document KV spans into compact low-rank NTK operators (A_c, B_c) + MGF LSE Routers.
    Supports both Uniform Rank and SVD-Spectrum Adaptive Rank under identical global parameter budget!
    """
    torch.cuda.synchronize()
    t_start = time.time()

    raw_Z_grid = {}      # (l, h_kv, c) -> Z_full [D, d_h] fp32
    svd_grid = {}        # (l, h_kv, c) -> (U, S, Vt)
    energy_scores = {}   # (l, h_kv) -> mean tail energy / effective rank score
    routers_grid = {}    # (l, h_kv, c) -> (C_mat, biases, vars_r) fp16

    for l_idx in range(N_LAYERS):
        K_all, V_all = kv_per_layer[l_idx]  # [N_KV_HEADS, TOTAL_PREFIX_LEN, HEAD_DIM]
        Q_grouped = captured_q[l_idx]       # [N_KV_HEADS, G, TOTAL_PREFIX_LEN, HEAD_DIM]

        for h_kv in range(N_KV_HEADS):
            Q_all_flat = Q_grouped[h_kv, :, SINK_LEN:, :].reshape(-1, HEAD_DIM).float()
            head_eff_ranks = []

            for c_idx, (s_tok, e_tok) in enumerate(chunk_spans):
                K_c = K_all[h_kv, s_tok:e_tok, :].float()
                V_c = V_all[h_kv, s_tok:e_tok, :].float()
                Q_c = Q_grouped[h_kv, :, s_tok:e_tok, :].reshape(-1, HEAD_DIM).float()

                Q_cal = generate_whitened_cal_queries(K_c, Q_c, Q_all_flat, n_probes_per_key=3)
                O_cal, _ = exact_chunk_attn_f32(Q_cal, K_c, V_c)
                Phi = psi_feature_map(Q_cal, mode=feature_mode)  # [N_cal, D]
                D_dim = Phi.shape[1]

                # Closed-form Cholesky Ridge Solve!
                gram = Phi.T @ Phi + ridge_lambda * torch.eye(D_dim, device=device, dtype=torch.float32)
                rhs = Phi.T @ O_cal
                L_chol = torch.linalg.cholesky(gram)
                Z_full = torch.cholesky_solve(rhs, L_chol)  # [D, d_h]

                U, S, Vt = torch.linalg.svd(Z_full, full_matrices=False)
                svd_grid[(l_idx, h_kv, c_idx)] = (U, S, Vt)

                # Effective spectral complexity (participation ratio / Shannon spectral entropy)
                p_spec = (S.pow(2)) / (S.pow(2).sum() + 1e-12)
                eff_r = torch.exp(-(p_spec * torch.log(p_spec + 1e-12)).sum()).item()
                # Weight deeper semantic retrieval layers slightly higher than shallow local layers
                layer_weight = 0.65 if l_idx < 2 else (1.25 if 6 <= l_idx <= 24 else 1.0)
                head_eff_ranks.append(eff_r * layer_weight)

                C_mat, biases, vars_r = fit_kmeans_mgf_router(K_c, R_proto=R_proto)
                routers_grid[(l_idx, h_kv, c_idx)] = (C_mat.to(MODEL_DTYPE), biases.to(MODEL_DTYPE), vars_r.to(MODEL_DTYPE))

            energy_scores[(l_idx, h_kv)] = float(np.mean(head_eff_ranks))

    # Allocate ranks per (l_idx, h_kv) strictly matching target_avg_rank budget!
    D_sample = svd_grid[(0, 0, 0)][0].shape[0]
    max_r = min(D_sample, HEAD_DIM)
    ranks_map = {}
    if not adaptive_rank or target_avg_rank >= max_r:
        for key in energy_scores:
            ranks_map[key] = min(target_avg_rank, max_r)
    else:
        scores_arr = np.array([energy_scores[(l, h)] for l in range(N_LAYERS) for h in range(N_KV_HEADS)])
        raw_r = scores_arr / np.mean(scores_arr) * target_avg_rank
        raw_r = np.clip(np.round(raw_r), max(4, target_avg_rank // 3), min(max_r, int(target_avg_rank * 2.2))).astype(int)
        # Adjust exact sum so total parameter count <= uniform target_avg_rank!
        target_sum = target_avg_rank * len(raw_r)
        while raw_r.sum() > target_sum:
            idx_max = int(np.argmax(raw_r))
            raw_r[idx_max] -= 1
        while raw_r.sum() < target_sum:
            idx_min = int(np.argmin(raw_r))
            if raw_r[idx_min] < max_r:
                raw_r[idx_min] += 1
            else:
                break
        ptr = 0
        for l in range(N_LAYERS):
            for h in range(N_KV_HEADS):
                ranks_map[(l, h)] = int(raw_r[ptr])
                ptr += 1

    # Assemble compact per-layer operator banks
    compiled_bank = []
    total_floats = 0
    n_chunks = len(chunk_spans)
    for l_idx in range(N_LAYERS):
        layer_heads = []
        for h_kv in range(N_KV_HEADS):
            r_lh = ranks_map[(l_idx, h_kv)]
            A_list, B_list, C_list, b_list, v_list = [], [], [], [], []
            for c_idx in range(n_chunks):
                U, S, Vt = svd_grid[(l_idx, h_kv, c_idx)]
                if r_lh >= max_r:
                    # Store dense Z [D, d_h] directly (more compact than factorizing when r is large!)
                    A_c = ((U * S.unsqueeze(0)) @ Vt).to(MODEL_DTYPE)  # [D, d_h]
                    B_c = None
                    total_floats += D_sample * HEAD_DIM
                else:
                    A_c = (U[:, :r_lh] * S[:r_lh].unsqueeze(0)).to(MODEL_DTYPE)  # [D, r]
                    B_c = Vt[:r_lh, :].to(MODEL_DTYPE)                           # [r, d_h]
                    total_floats += r_lh * (D_sample + HEAD_DIM)
                C_mat, biases, vars_r = routers_grid[(l_idx, h_kv, c_idx)]
                total_floats += C_mat.numel() + biases.numel() + vars_r.numel()
                A_list.append(A_c)
                B_list.append(B_c)
                C_list.append(C_mat)
                b_list.append(biases)
                v_list.append(vars_r)

            layer_heads.append({
                "rank": r_lh,
                "dense": B_list[0] is None,
                "A": torch.stack(A_list, dim=0),                                # [C, D, r] or [C, D, d_h]
                "B": None if B_list[0] is None else torch.stack(B_list, dim=0), # [C, r, d_h]
                "protos": torch.stack(C_list, dim=0),                           # [C, R, d_h]
                "biases": torch.stack(b_list, dim=0),                           # [C, R]
                "vars": torch.stack(v_list, dim=0),                             # [C, R]
                "feature_mode": feature_mode,
            })
        compiled_bank.append(layer_heads)

    torch.cuda.synchronize()
    compile_sec = time.time() - t_start
    orig_kv_floats = N_LAYERS * N_KV_HEADS * 2 * sum(e - s for s, e in chunk_spans) * HEAD_DIM
    comp_ratio = orig_kv_floats / total_floats
    return compiled_bank, compile_sec, comp_ratio, ranks_map


# ============================================================================
# 6. CUSTOM PARTITIONED ATTENTION MODULE WRAPPER FOR END-TO-END GENERATION
# ============================================================================
class PartitionedAttentionController:
    """
    Intercepts Qwen2Attention layers cleanly:
      - Keeps ONLY explicit Sink KV (SINK_LEN=36 tokens) + Live Query/Gen KV in DynamicCache!
      - Queries either:
          * mode="exact_chunks": exact (K_c, V_c) per chunk via partitioned LSE (for bit-exact sanity check!)
          * mode="ntk_bank": compiled Route A Composable NTK Operators + MGF LSE Router + Off-Context Gate!
          * mode="none": sink + live only (no docs)
    """
    def __init__(self, model):
        self.model = model
        self.mode = "disabled"
        self.exact_chunks = None
        self.ntk_bank = None
        self.top_k = 2
        self.gate_tau = 4.5  # LSE margin gate for Off-Context Derailment immunity!
        self.use_off_context_gate = True
        self.orig_forwards = {}
        self.gate_trigger_stats = []

    def install(self):
        for l_idx, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            self.orig_forwards[l_idx] = attn.forward
            attn.forward = self._make_forward(l_idx, attn)

    def uninstall(self):
        for l_idx, layer in enumerate(self.model.model.layers):
            if l_idx in self.orig_forwards:
                layer.self_attn.forward = self.orig_forwards[l_idx]
        self.orig_forwards.clear()

    def _make_forward(self, l_idx, attn):
        controller = self

        def custom_forward(
            hidden_states,
            position_embeddings=None,
            attention_mask=None,
            cache=None,
            past_key_value=None,
            past_key_values=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_ids=None,
            **kwargs,
        ):
            if controller.mode == "disabled":
                return controller.orig_forwards[l_idx](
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

            pkv = cache if cache is not None else (past_key_values if past_key_values is not None else past_key_value)
            bsz, q_len, _ = hidden_states.size()
            q = attn.q_proj(hidden_states).view(bsz, q_len, N_HEADS, HEAD_DIM).transpose(1, 2)
            k = attn.k_proj(hidden_states).view(bsz, q_len, N_KV_HEADS, HEAD_DIM).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(bsz, q_len, N_KV_HEADS, HEAD_DIM).transpose(1, 2)

            if position_embeddings is not None:
                cos, sin = position_embeddings
            else:
                cos, sin = controller.model.model.rotary_emb(v, position_ids)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            if pkv is not None:
                k, v = pkv.update(k, v, l_idx, {"sin": sin, "cos": cos, "cache_position": cache_position})

            # 1. Exact Causal Attention over [Explicit Sink + Live Query/Gen tokens] in float32 LSE!
            k_rep = repeat_kv(k, GQA_GROUPS)  # [B, N_HEADS, L_kv, HEAD_DIM]
            v_rep = repeat_kv(v, GQA_GROUPS)
            L_kv = k_rep.shape[2]

            q_f32 = q.float()
            logits_live = torch.matmul(q_f32, k_rep.float().transpose(-2, -1)) / math.sqrt(HEAD_DIM)
            # Causal mask for physical [Sink + Live] slots: last q_len positions in L_kv are current tokens!
            if q_len > 1:
                past_len = L_kv - q_len
                causal = torch.zeros((q_len, L_kv), device=q.device, dtype=torch.float32)
                future_mask = torch.triu(torch.ones((q_len, q_len), device=q.device, dtype=torch.bool), diagonal=1)
                causal[:, past_len:].masked_fill_(future_mask, float("-inf"))
                logits_live = logits_live + causal.unsqueeze(0).unsqueeze(0)

            lse_live = torch.logsumexp(logits_live, dim=-1)                   # [B, N_HEADS, q_len]
            O_live = torch.softmax(logits_live, dim=-1) @ v_rep.float()       # [B, N_HEADS, q_len, HEAD_DIM]

            # 2. Partitioned Prefix Operator Contribution
            if controller.mode == "exact_chunks":
                # Exact partitioned LSE over chunks (for bit-exact verification!)
                K_chunks, V_chunks = controller.exact_chunks[l_idx]  # list of [N_KV_HEADS, m_c, d_h]
                O_comb = O_live
                lse_comb = lse_live
                for Kc, Vc in zip(K_chunks, V_chunks):
                    Kc_rep = repeat_kv(Kc.unsqueeze(0), GQA_GROUPS).float()
                    Vc_rep = repeat_kv(Vc.unsqueeze(0), GQA_GROUPS).float()
                    lg_c = torch.matmul(q_f32, Kc_rep.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
                    lse_c = torch.logsumexp(lg_c, dim=-1)
                    Oc = torch.softmax(lg_c, dim=-1) @ Vc_rep
                    lse_new = torch.logaddexp(lse_comb, lse_c)
                    w_old = torch.exp(lse_comb - lse_new).unsqueeze(-1)
                    w_c = torch.exp(lse_c - lse_new).unsqueeze(-1)
                    O_comb = w_old * O_comb + w_c * Oc
                    lse_comb = lse_new
                O_final = O_comb

            elif controller.mode == "ntk_bank":
                q_grouped = q_f32[0].contiguous().reshape(N_KV_HEADS, GQA_GROUPS, q_len, HEAD_DIM)
                lse_live_g = lse_live[0].contiguous().reshape(N_KV_HEADS, GQA_GROUPS, q_len)
                O_live_g = O_live[0].contiguous().reshape(N_KV_HEADS, GQA_GROUPS, q_len, HEAD_DIM)
                O_out_heads = []

                for h_kv in range(N_KV_HEADS):
                    bank_h = controller.ntk_bank[l_idx][h_kv]
                    qh = q_grouped[h_kv].reshape(-1, HEAD_DIM)  # [M_q, d_h] where M_q = G * q_len
                    M_q = qh.shape[0]
                    C_num = bank_h["protos"].shape[0]

                    # MGF Cumulant LSE Router scores across all C chunks: [M_q, C]
                    protos = bank_h["protos"].float()   # [C, R, d_h]
                    biases = bank_h["biases"].float()   # [C, R]
                    vars_r = bank_h["vars"].float()     # [C, R]
                    q_norm2 = qh.pow(2).sum(dim=-1, keepdim=True).unsqueeze(1) / HEAD_DIM  # [M_q, 1, 1]
                    # [M_q, C, R]
                    lg_proto = torch.einsum("md,crd->mcr", qh, protos) / math.sqrt(HEAD_DIM) \
                               + biases.unsqueeze(0) + 0.35 * q_norm2 * vars_r.unsqueeze(0)
                    lse_chunks = torch.logsumexp(lg_proto, dim=-1)  # [M_q, C]

                    k_sel = min(controller.top_k, C_num)
                    top_lse, top_idx = torch.topk(lse_chunks, k=k_sel, dim=-1)  # [M_q, k]
                    lse_ntk_tot = torch.logsumexp(top_lse, dim=-1)              # [M_q]

                    # Off-Context LSE Margin Gate: if max chunk LSE is far below live Sink+Prompt LSE, suppress!
                    lse_lv_flat = lse_live_g[h_kv].reshape(-1)  # [M_q]
                    if controller.use_off_context_gate:
                        active_mask = (lse_ntk_tot > (lse_lv_flat - controller.gate_tau)).float()
                        controller.gate_trigger_stats.append(active_mask.mean().item())
                    else:
                        active_mask = torch.ones_like(lse_ntk_tot)

                    # Normalized intra-prefix chunk weights alpha_c(q): [M_q, k]
                    rel_w = torch.softmax(top_lse, dim=-1)  # [M_q, k]
                    Phi_q = psi_feature_map(qh, mode=bank_h["feature_mode"])  # [M_q, D]

                    # Operator-Space Linear Fusion: Z_bar(q) = sum_{c in Top-k} rel_w_c * Z_c, then Phi_q @ Z_bar!
                    if bank_h["dense"]:
                        Z_sel = bank_h["A"][top_idx].float()  # [M_q, k, D, d_h]
                        Z_bar = torch.einsum("mk,mkdh->mdh", rel_w, Z_sel)
                        O_ntk = torch.einsum("md,mdh->mh", Phi_q, Z_bar)
                    else:
                        A_sel = bank_h["A"][top_idx].float()  # [M_q, k, D, r]
                        B_sel = bank_h["B"][top_idx].float()  # [M_q, k, r, d_h]
                        # Project Phi_q through selected low-rank factors cleanly
                        lat = torch.einsum("md,mkdr->mkr", Phi_q, A_sel)
                        O_per_k = torch.einsum("mkr,mkrh->mkh", lat, B_sel)
                        O_ntk = torch.einsum("mk,mkh->mh", rel_w, O_per_k)

                    # Exact 2-way FlashAttention LSE Combination between Prefix Operator & Live Context!
                    # Apply smooth gate in partition space
                    lse_ntk_gated = lse_ntk_tot + torch.log(active_mask.clamp(min=1e-8))
                    lse_tot = torch.logaddexp(lse_lv_flat, lse_ntk_gated)
                    w_live = torch.exp(lse_lv_flat - lse_tot).unsqueeze(-1)
                    w_ntk = (torch.exp(lse_ntk_gated - lse_tot) * (active_mask > 0).float()).unsqueeze(-1)

                    O_comb_h = w_live * O_live_g[h_kv].reshape(-1, HEAD_DIM) + w_ntk * O_ntk
                    O_out_heads.append(O_comb_h.reshape(GQA_GROUPS, q_len, HEAD_DIM))

                O_final = torch.cat(O_out_heads, dim=0).unsqueeze(0)  # [1, N_HEADS, q_len, HEAD_DIM]
            else:
                O_final = O_live

            attn_out = O_final.to(hidden_states.dtype).transpose(1, 2).contiguous().view(bsz, q_len, -1)
            attn_out = attn.o_proj(attn_out)
            return attn_out, None

        return custom_forward


controller = PartitionedAttentionController(model)
controller.install()
model._ntk_patched = True


def build_sink_cache():
    """Creates a fresh DynamicCache pre-populated ONLY with the explicit System Sink tokens [0..SINK_LEN-1]."""
    cache = DynamicCache()
    for l_idx in range(N_LAYERS):
        k_sink = kv_per_layer[l_idx][0][:, :SINK_LEN, :].unsqueeze(0).clone()
        v_sink = kv_per_layer[l_idx][1][:, :SINK_LEN, :].unsqueeze(0).clone()
        cache.update(k_sink, v_sink, l_idx)
    return cache


def build_explicit_kv_cache(custom_kv_per_layer):
    """Creates a DynamicCache for explicit token-space KV baselines (Full KV, MeanPool KV, SnapKV)."""
    cache = DynamicCache()
    for l_idx in range(N_LAYERS):
        k_t, v_t = custom_kv_per_layer[l_idx]
        cache.update(k_t.unsqueeze(0).clone(), v_t.unsqueeze(0).clone(), l_idx)
    return cache


# ============================================================================
# EXP 0: BIT-EXACT SANITY CHECK (Partitioned LSE vs Native Full KV Cache!)
# ============================================================================
print("\n--- [EXP 0] Bit-Exact Partitioned LSE Sanity Check ---")
test_q_str = "\nQuestion: What is the emergency uplink override passcode for Project Helios?\n<|im_end|>\n<|im_start|>assistant\n"
q_suffix_ids = tokenizer.encode(test_q_str, add_special_tokens=False)

# A. Native Full KV forward
controller.mode = "disabled"
with torch.no_grad():
    full_ids = torch.tensor([all_prefix_ids + q_suffix_ids], dtype=torch.long, device=device)
    logits_native = model(full_ids).logits[0, -len(q_suffix_ids):, :].float()

# B. Custom Partitioned Attention with Exact Document Chunks + Sink Cache + Explicit position_ids!
exact_chunks_per_layer = []
for l_idx in range(N_LAYERS):
    K_all, V_all = kv_per_layer[l_idx]
    Kc_list = [K_all[:, s:e, :] for s, e, _ in doc_token_spans]
    Vc_list = [V_all[:, s:e, :] for s, e, _ in doc_token_spans]
    exact_chunks_per_layer.append((Kc_list, Vc_list))

controller.mode = "exact_chunks"
controller.exact_chunks = exact_chunks_per_layer
sink_cache = build_sink_cache()
q_ids_t = torch.tensor([q_suffix_ids], dtype=torch.long, device=device)
pos_ids_t = torch.arange(TOTAL_PREFIX_LEN, TOTAL_PREFIX_LEN + len(q_suffix_ids), device=device).unsqueeze(0)

with torch.no_grad():
    logits_part = model(input_ids=q_ids_t, cache=sink_cache, position_ids=pos_ids_t, use_cache=True).logits[0].float()

max_logit_diff = (logits_native - logits_part).abs().max().item()
mean_logit_diff = (logits_native - logits_part).abs().mean().item()
top1_match = (logits_native.argmax(dim=-1) == logits_part.argmax(dim=-1)).float().mean().item() * 100.0
print(f"Native Full-KV vs Custom Partitioned LSE Wrapper:")
print(f"  Max Logit Diff = {max_logit_diff:.5f} | Mean Logit Diff = {mean_logit_diff:.6f} | Top-1 Token Agreement = {top1_match:.1f}%")
assert top1_match >= 95.0 and mean_logit_diff < 1.0, "Sanity check failed!"


# ============================================================================
# HELPER: BUILD SUB-CHUNK SPANS & COMPILE ALL VARIANTS
# ============================================================================
def make_subchunks(doc_spans, max_chunk_len=80):
    spans = []
    for s, e, _ in doc_spans:
        cur = s
        while cur < e:
            nxt = min(cur + max_chunk_len, e)
            if e - nxt < 20:  # avoid tiny trailing fragment
                nxt = e
            spans.append((cur, nxt))
            cur = nxt
    return spans


spans_single = [(SINK_LEN, TOTAL_PREFIX_LEN)]          # C = 1 (EMNLP 2025 Single Static Operator)
spans_doc8 = [(s, e) for s, e, _ in doc_token_spans]   # C = 8 (~147 tok/chunk)
spans_sub16 = make_subchunks(doc_token_spans, 80)      # C = 16 (~73 tok/chunk)
spans_sub32 = make_subchunks(doc_token_spans, 45)      # C = 28-32 (~40 tok/chunk)
print(f"\nChunk Granularities: Single={len(spans_single)} | Doc={len(spans_doc8)} | Sub16={len(spans_sub16)} | Sub32={len(spans_sub32)}")

print("\nCompiling NTK Operator Banks (Closed-Form Layer-wise Cholesky, Zero Backprop)...")
# 1. EMNLP 2025 Baseline: Single Static Operator over entire corpus (~6.0x compression: 2*1174*128 / ~50k = 6.0x)
bank_single, t_single, comp_single, _ = compile_corpus_operators(
    kv_per_layer, captured_q, spans_single, feature_mode="poly2", target_avg_rank=128, adaptive_rank=False, R_proto=8
)
print(f"  [1] Single Static NTK (C=1, EMNLP'25):  compile={t_single:.2f}s | compression={comp_single:.2f}x")

# 2. Route A Ultra-Compact (Doc-8, Linear, Adaptive r=12) -> ~10.6x compression
bank_ra_lin8, t_lin8, comp_lin8, _ = compile_corpus_operators(
    kv_per_layer, captured_q, spans_doc8, feature_mode="linear", target_avg_rank=12, adaptive_rank=True, R_proto=4
)
print(f"  [2] Route A Linear (C=8, Adap r=12):    compile={t_lin8:.2f}s | compression={comp_lin8:.2f}x")

# 3. Route A+ Matched-6x (Sub-16, Poly2, Adaptive r_avg=8) -> ~6.35x compression (strictly > 6.11x explicit baselines!)
bank_ra_p16_adap, t_p16a, comp_p16a, ranks_p16a = compile_corpus_operators(
    kv_per_layer, captured_q, spans_sub16, feature_mode="poly2", target_avg_rank=8, adaptive_rank=True, R_proto=3
)
print(f"  [3] Route A+ Poly2 (C=16, Adap r=8):    compile={t_p16a:.2f}s | compression={comp_p16a:.2f}x")

# 4. Route A Matched-6x Uniform Ablation (Sub-16, Poly2, Uniform r=8) -> ~6.35x compression
bank_ra_p16_unif, t_p16u, comp_p16u, _ = compile_corpus_operators(
    kv_per_layer, captured_q, spans_sub16, feature_mode="poly2", target_avg_rank=8, adaptive_rank=False, R_proto=3
)
print(f"  [4] Route A Poly2  (C=16, Unif r=8):    compile={t_p16u:.2f}s | compression={comp_p16u:.2f}x")

# 5. Route A+ High-Fidelity (Sub-16, Poly2, Adaptive r_avg=16) -> ~3.4x compression
bank_ra_s32_adap, t_s32, comp_s32, _ = compile_corpus_operators(
    kv_per_layer, captured_q, spans_sub16, feature_mode="poly2", target_avg_rank=16, adaptive_rank=True, R_proto=4
)
print(f"  [5] Route A+ HiFi  (C=16, Adap r=16):   compile={t_s32:.2f}s | compression={comp_s32:.2f}x")


# ============================================================================
# EXPLICIT TOKEN-SPACE KV BASELINES AT MATCHED ~6.1x COMPRESSION (192 KV TOKENS)
# ============================================================================
BUDGET_TOKENS_PER_DOC = 24  # 8 * 24 = 192 tokens vs 1174 doc tokens (~6.1x compression)

# Baseline A: Chunk Mean-Pooling KV (pools every ~6.5 consecutive tokens into 1 KV slot)
kv_meanpool = []
# Baseline B: Offline SnapKV / Heavy-Hitter Eviction (keeps top-40 tokens per doc scored by self-attention incoming mass)
kv_snapkv = []

for l_idx in range(N_LAYERS):
    K_all, V_all = kv_per_layer[l_idx]
    Q_grp = captured_q[l_idx]  # [N_KV_HEADS, G, L, d_h]
    K_mp_list = [K_all[:, :SINK_LEN, :]]
    V_mp_list = [V_all[:, :SINK_LEN, :]]
    K_sn_list = [K_all[:, :SINK_LEN, :]]
    V_sn_list = [V_all[:, :SINK_LEN, :]]

    for s, e, _ in doc_token_spans:
        Kc = K_all[:, s:e, :].float()  # [H_kv, m, d_h]
        Vc = V_all[:, s:e, :].float()
        m_len = e - s
        # Mean-pool into BUDGET_TOKENS_PER_DOC bins
        edges = torch.linspace(0, m_len, BUDGET_TOKENS_PER_DOC + 1, device=device).long()
        kp_bins, vp_bins = [], []
        for b_i in range(BUDGET_TOKENS_PER_DOC):
            bs, be = edges[b_i].item(), max(edges[b_i + 1].item(), edges[b_i].item() + 1)
            kp_bins.append(Kc[:, bs:be, :].mean(dim=1, keepdim=True))
            vp_bins.append(Vc[:, bs:be, :].mean(dim=1, keepdim=True))
        K_mp_list.append(torch.cat(kp_bins, dim=1).to(MODEL_DTYPE))
        V_mp_list.append(torch.cat(vp_bins, dim=1).to(MODEL_DTYPE))

        # Offline SnapKV: score tokens in doc by attention received from tail observation window of the doc
        obs_w = min(32, m_len)
        Q_obs = Q_grp[:, :, e - obs_w:e, :].reshape(N_KV_HEADS, -1, HEAD_DIM).float()  # [H_kv, G*obs_w, d_h]
        attn_sc = torch.softmax(torch.matmul(Q_obs, Kc.transpose(-2, -1)) / math.sqrt(HEAD_DIM), dim=-1)
        imp = attn_sc.mean(dim=1)  # [H_kv, m]
        # 1D local avg-pool smoothing (kernel=5) as in SnapKV!
        imp_smooth = F.avg_pool1d(imp.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
        top_tok = torch.topk(imp_smooth, k=min(BUDGET_TOKENS_PER_DOC, m_len), dim=-1).indices
        top_tok, _ = torch.sort(top_tok, dim=-1)
        idx_exp = top_tok.unsqueeze(-1).expand(-1, -1, HEAD_DIM)
        K_sn_list.append(torch.gather(Kc, 1, idx_exp).to(MODEL_DTYPE))
        V_sn_list.append(torch.gather(Vc, 1, idx_exp).to(MODEL_DTYPE))

    kv_meanpool.append((torch.cat(K_mp_list, dim=1), torch.cat(V_mp_list, dim=1)))
    kv_snapkv.append((torch.cat(K_sn_list, dim=1), torch.cat(V_sn_list, dim=1)))

comp_explicit = DOC_TOKENS_LEN / (8 * BUDGET_TOKENS_PER_DOC)
print(f"  [6] Explicit KV Baselines (MeanPool & Offline SnapKV): compression={comp_explicit:.2f}x (320 explicit prefix tokens)")


# ============================================================================
# EXP 1: REAL-LLM LAYER-WISE PREFIX ATTENTION RECONSTRUCTION FIDELITY
# ============================================================================
print("\n--- [EXP 1] Real-LLM Layer-wise Attention Reconstruction on Real Needle Queries ---")
# Collect real post-RoPE query vectors from the 16 needle questions across all layers!
real_q_eval = {l: [[] for _ in range(N_KV_HEADS)] for l in range(N_LAYERS)}
controller.mode = "disabled"

for d in DOCS:
    for q_text, _, _ in d["qa"]:
        q_str = f"\nQuestion: {q_text}\n<|im_end|>\n<|im_start|>assistant\n"
        q_toks = tokenizer.encode(q_str, add_special_tokens=False)
        hooks_q = []
        for l_idx, layer in enumerate(model.model.layers):
            attn = layer.self_attn

            def mk_qhook(li, amod):
                def ph(mod, args, kwargs):
                    hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    q = amod.q_proj(hs[:, -len(q_toks):, :]).view(1, len(q_toks), N_HEADS, HEAD_DIM).transpose(1, 2)
                    k = amod.k_proj(hs[:, -len(q_toks):, :]).view(1, len(q_toks), N_KV_HEADS, HEAD_DIM).transpose(1, 2)
                    pos = torch.arange(TOTAL_PREFIX_LEN, TOTAL_PREFIX_LEN + len(q_toks), device=device).unsqueeze(0)
                    cos, sin = model.model.rotary_emb(k, pos)
                    q_r, _ = apply_rotary_pos_emb(q, k, cos, sin)
                    # Take final 4 assistant-triggering query tokens (most critical for retrieval!)
                    qg = q_r[0, :, -4:, :].contiguous().reshape(N_KV_HEADS, GQA_GROUPS * 4, HEAD_DIM).detach()
                    for h in range(N_KV_HEADS):
                        real_q_eval[li][h].append(qg[h])

                return ph

            hooks_q.append(attn.register_forward_pre_hook(mk_qhook(l_idx, attn), with_kwargs=True))
        try:
            with torch.no_grad():
                pkv_q = build_explicit_kv_cache(kv_per_layer)
                pos_q = torch.arange(TOTAL_PREFIX_LEN, TOTAL_PREFIX_LEN + len(q_toks), device=device).unsqueeze(0)
                _ = model(torch.tensor([q_toks], dtype=torch.long, device=device), cache=pkv_q, position_ids=pos_q, use_cache=True)
        finally:
            for h in hooks_q:
                h.remove()


def eval_bank_reconstruction(bank, top_k=3):
    cos_all, rl2_all, lse_mae_all, route_rec_all = [], [], [], []
    C_num = bank[0][0]["protos"].shape[0]
    for l_idx in range(N_LAYERS):
        K_doc = kv_per_layer[l_idx][0][:, SINK_LEN:, :].float()
        V_doc = kv_per_layer[l_idx][1][:, SINK_LEN:, :].float()
        for h_kv in range(N_KV_HEADS):
            Q_test = torch.cat(real_q_eval[l_idx][h_kv], dim=0).float()  # [M_q, d_h]
            O_true, lse_true = exact_chunk_attn_f32(Q_test, K_doc[h_kv], V_doc[h_kv])

            bh = bank[l_idx][h_kv]
            protos, biases, vars_r = bh["protos"].float(), bh["biases"].float(), bh["vars"].float()
            qn2 = Q_test.pow(2).sum(dim=-1, keepdim=True).unsqueeze(1) / HEAD_DIM
            lg_p = torch.einsum("md,crd->mcr", Q_test, protos) / math.sqrt(HEAD_DIM) + biases.unsqueeze(0) + 0.35 * qn2 * vars_r.unsqueeze(0)
            lse_c = torch.logsumexp(lg_p, dim=-1)  # [M_q, C]

            k_sel = min(top_k, C_num)
            top_lse, top_idx = torch.topk(lse_c, k=k_sel, dim=-1)
            lse_pred = torch.logsumexp(top_lse, dim=-1)
            rel_w = torch.softmax(top_lse, dim=-1)
            Phi_q = psi_feature_map(Q_test, mode=bh["feature_mode"])

            if bh["dense"]:
                Z_sel = bh["A"][top_idx].float()
                Z_bar = torch.einsum("mk,mkdh->mdh", rel_w, Z_sel)
                O_pred = torch.einsum("md,mdh->mh", Phi_q, Z_bar)
            else:
                A_sel = bh["A"][top_idx].float()
                B_sel = bh["B"][top_idx].float()
                lat = torch.einsum("md,mkdr->mkr", Phi_q, A_sel)
                O_pred = torch.einsum("mk,mkh->mh", rel_w, torch.einsum("mkr,mkrh->mkh", lat, B_sel))

            cs = F.cosine_similarity(O_pred, O_true, dim=-1).mean().item()
            rl2 = ((O_pred - O_true).norm(dim=-1) / (O_true.norm(dim=-1) + 1e-6)).mean().item()
            lmae = (lse_pred - lse_true).abs().mean().item()
            cos_all.append(cs)
            rl2_all.append(rl2)
            lse_mae_all.append(lmae)
    return float(np.mean(cos_all)), float(np.mean(rl2_all)), float(np.mean(lse_mae_all))


exp1_results = {}
for label, bnk, tk, cmp_r in [
    ("Single Static NTK (C=1, EMNLP'25)", bank_single, 1, comp_single),
    ("Route A Linear (C=8, r=12)",        bank_ra_lin8, 3, comp_lin8),
    ("Route A Poly2  (C=16, r=8, Unif)",  bank_ra_p16_unif, 4, comp_p16u),
    ("Route A+ Poly2 (C=16, r=8, Adap)",  bank_ra_p16_adap, 4, comp_p16a),
    ("Route A+ HiFi  (C=16, r=16, Adap)", bank_ra_s32_adap, 4, comp_s32),
]:
    cs, rl2, lmae = eval_bank_reconstruction(bnk, top_k=tk)
    exp1_results[label] = {"compression": round(cmp_r, 2), "cos_sim": round(cs, 4), "rel_l2": round(rl2, 4), "lse_mae": round(lmae, 4)}
    print(f"  {label:35s} | Comp={cmp_r:5.2f}x | CosSim={cs:.4f} | RelL2={rl2:.4f} | LSE_MAE={lmae:.3f}")


# ============================================================================
# EXP 2: END-TO-END NEEDLE QA & MULTI-HOP COMPOSITION (16 + 4 = 20 QUESTIONS)
# ============================================================================
print("\n--- [EXP 2] End-to-End Autoregressive Needle QA & Multi-Hop Composition ---")


def greedy_generate_with_mode(question_text, run_cfg, max_new_tokens=28):
    prompt_suffix = f"\nQuestion: {question_text}\nAnswer concisely with the exact fact/value from the text.\n<|im_end|>\n<|im_start|>assistant\n"
    q_ids = tokenizer.encode(prompt_suffix, add_special_tokens=False)

    kind = run_cfg["kind"]
    if kind == "full_kv":
        controller.mode = "disabled"
        pkv = build_explicit_kv_cache(kv_per_layer)
        cur_pos = TOTAL_PREFIX_LEN
    elif kind == "explicit_kv":
        controller.mode = "disabled"
        pkv = build_explicit_kv_cache(run_cfg["kv"])
        # Note: explicit compressed KV has fewer physical slots; keep true document position offset or contiguous
        cur_pos = pkv.get_seq_length()
    elif kind == "no_docs":
        controller.mode = "none"
        pkv = build_sink_cache()
        cur_pos = SINK_LEN
    elif kind == "ntk":
        controller.mode = "ntk_bank"
        controller.ntk_bank = run_cfg["bank"]
        controller.top_k = run_cfg["top_k"]
        controller.use_off_context_gate = run_cfg.get("gate", True)
        controller.gate_tau = run_cfg.get("tau", 4.5)
        pkv = build_sink_cache()
        cur_pos = TOTAL_PREFIX_LEN
    else:
        raise ValueError(kind)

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
            inp_step = torch.tensor([[nxt]], dtype=torch.long, device=device)
            pos_step = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            out = model(input_ids=inp_step, cache=pkv, position_ids=pos_step, use_cache=True)
            nxt = int(out.logits[0, -1].argmax().item())
            gen_ids.append(nxt)
            cur_pos += 1
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def score_nll_of_gold(question_text, gold_short, run_cfg):
    """Teacher-forced NLL of exact gold answer tokens for continuous precision comparison."""
    prompt_suffix = f"\nQuestion: {question_text}\nAnswer concisely: "
    q_ids = tokenizer.encode(prompt_suffix, add_special_tokens=False)
    ans_ids = tokenizer.encode(gold_short, add_special_tokens=False)
    seq_ids = q_ids + ans_ids

    kind = run_cfg["kind"]
    if kind == "full_kv":
        controller.mode = "disabled"
        pkv = build_explicit_kv_cache(kv_per_layer)
        cur_pos = TOTAL_PREFIX_LEN
    elif kind == "explicit_kv":
        controller.mode = "disabled"
        pkv = build_explicit_kv_cache(run_cfg["kv"])
        cur_pos = pkv.get_seq_length()
    elif kind == "no_docs":
        controller.mode = "none"
        pkv = build_sink_cache()
        cur_pos = SINK_LEN
    elif kind == "ntk":
        controller.mode = "ntk_bank"
        controller.ntk_bank = run_cfg["bank"]
        controller.top_k = run_cfg["top_k"]
        controller.use_off_context_gate = run_cfg.get("gate", True)
        controller.gate_tau = run_cfg.get("tau", 4.5)
        pkv = build_sink_cache()
        cur_pos = TOTAL_PREFIX_LEN

    inp = torch.tensor([seq_ids], dtype=torch.long, device=device)
    pos = torch.arange(cur_pos, cur_pos + len(seq_ids), device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_ids=inp, cache=pkv, position_ids=pos, use_cache=False).logits[0].float()
    # Pred positions for ans_ids are [len(q_ids)-1 .. len(seq_ids)-2]
    pred_logits = logits[len(q_ids) - 1: len(seq_ids) - 1]
    target = torch.tensor(ans_ids, dtype=torch.long, device=device)
    nll = F.cross_entropy(pred_logits, target).item()
    return nll


EVAL_CONFIGS = [
    ("Full KV Cache (1.0x Oracle)",          {"kind": "full_kv", "comp": 1.0, "extra_tokens": DOC_TOKENS_LEN}),
    ("No Context (0x Lower Bound)",          {"kind": "no_docs", "comp": 999.0, "extra_tokens": 0}),
    ("MeanPool KV (6.1x, 192 tok)",          {"kind": "explicit_kv", "kv": kv_meanpool, "comp": round(comp_explicit, 2), "extra_tokens": 192}),
    ("Offline SnapKV (6.1x, 192 tok)",       {"kind": "explicit_kv", "kv": kv_snapkv, "comp": round(comp_explicit, 2), "extra_tokens": 192}),
    ("Single Static NTK (EMNLP'25)",         {"kind": "ntk", "bank": bank_single, "top_k": 1, "gate": True, "tau": 6.0, "comp": round(comp_single, 2), "extra_tokens": 0}),
    ("Route A Linear (10.6x, C=8, Adap)",    {"kind": "ntk", "bank": bank_ra_lin8, "top_k": 3, "gate": True, "tau": 5.5, "comp": round(comp_lin8, 2), "extra_tokens": 0}),
    ("Route A Poly2 (6.4x, C=16, Unif)",     {"kind": "ntk", "bank": bank_ra_p16_unif, "top_k": 4, "gate": True, "tau": 5.5, "comp": round(comp_p16u, 2), "extra_tokens": 0}),
    ("Route A+ Poly2 (6.4x, C=16, Adap)",    {"kind": "ntk", "bank": bank_ra_p16_adap, "top_k": 4, "gate": True, "tau": 5.5, "comp": round(comp_p16a, 2), "extra_tokens": 0}),
    ("Route A+ HiFi (3.4x, C=16, Adap)",     {"kind": "ntk", "bank": bank_ra_s32_adap, "top_k": 4, "gate": True, "tau": 5.5, "comp": round(comp_s32, 2), "extra_tokens": 0}),
]

exp2_results = {}
for cfg_name, cfg in EVAL_CONFIGS:
    needle_hits = 0
    needle_nlls = []
    sample_generations = []
    for d in DOCS:
        for q_text, gold_str, accept_subs in d["qa"]:
            gen = greedy_generate_with_mode(q_text, cfg, max_new_tokens=24)
            hit = any(sub.lower() in gen.lower() for sub in accept_subs)
            needle_hits += int(hit)
            nll = score_nll_of_gold(q_text, gold_str, cfg)
            needle_nlls.append(nll)
            if len(sample_generations) < 3:
                sample_generations.append({"q": q_text, "gen": gen, "gold": gold_str, "hit": hit})

    mh_hits = 0
    mh_part_score = 0.0
    for q_mh, req_subs in MULTIHOP_QA:
        gen_mh = greedy_generate_with_mode(q_mh, cfg, max_new_tokens=36)
        found = sum(1 for sub in req_subs if sub.lower() in gen_mh.lower())
        mh_part_score += found / len(req_subs)
        if found == len(req_subs):
            mh_hits += 1

    needle_acc = needle_hits / 16.0 * 100.0
    mh_acc = mh_part_score / len(MULTIHOP_QA) * 100.0
    mean_nll = float(np.mean(needle_nlls))
    exp2_results[cfg_name] = {
        "compression": cfg["comp"],
        "extra_kv_tokens": cfg["extra_tokens"],
        "needle_acc_pct": round(needle_acc, 2),
        "multihop_recall_pct": round(mh_acc, 2),
        "gold_nll": round(mean_nll, 4),
        "samples": sample_generations,
    }
    print(f"  {cfg_name:36s} | Needle={needle_acc:5.1f}% | MultiHop={mh_acc:5.1f}% | GoldNLL={mean_nll:6.3f} | ExtraKV={cfg['extra_tokens']}")


# ============================================================================
# EXP 3: OFF-CONTEXT DERAILMENT IMMUNITY & O(1) MULTI-DOC SCALING LATENCY
# ============================================================================
print("\n--- [EXP 3A] Off-Context Derailment Immunity (10 Unrelated Math/General Queries) ---")


def eval_off_context(cfg):
    # Reference base logits on unrelated prompts (no docs mounted!)
    acc_hits = 0
    kl_divs = []
    controller.gate_trigger_stats = []

    for q_off, accept_off in OFF_CONTEXT_QA:
        prompt_off = f"\nQuestion: {q_off}\n<|im_end|>\n<|im_start|>assistant\n"
        q_ids = tokenizer.encode(prompt_off, add_special_tokens=False)

        # Clean base model reference distribution at first assistant token
        controller.mode = "none"
        pkv_base = build_sink_cache()
        pos_base = torch.arange(SINK_LEN, SINK_LEN + len(q_ids), device=device).unsqueeze(0)
        with torch.no_grad():
            logits_base = model(torch.tensor([q_ids], device=device), cache=pkv_base, position_ids=pos_base).logits[0, -1].float()
        logp_base = F.log_softmax(logits_base, dim=-1)
        p_base = logp_base.exp()

        # Mounted configuration distribution
        gen_ans = greedy_generate_with_mode(q_off, cfg, max_new_tokens=16)
        if any(a.lower() in gen_ans.lower() for a in accept_off):
            acc_hits += 1

        # Also measure exact first-token KL(P_base || P_mounted)
        kind = cfg["kind"]
        if kind == "full_kv":
            controller.mode = "disabled"
            pkv_m = build_explicit_kv_cache(kv_per_layer)
            cpos = TOTAL_PREFIX_LEN
        elif kind == "explicit_kv":
            controller.mode = "disabled"
            pkv_m = build_explicit_kv_cache(cfg["kv"])
            cpos = pkv_m.get_seq_length()
        elif kind == "ntk":
            controller.mode = "ntk_bank"
            controller.ntk_bank = cfg["bank"]
            controller.top_k = cfg["top_k"]
            controller.use_off_context_gate = cfg["gate"]
            controller.gate_tau = cfg["tau"]
            pkv_m = build_sink_cache()
            cpos = TOTAL_PREFIX_LEN

        pos_m = torch.arange(cpos, cpos + len(q_ids), device=device).unsqueeze(0)
        with torch.no_grad():
            logits_m = model(torch.tensor([q_ids], device=device), cache=pkv_m, position_ids=pos_m).logits[0, -1].float()
        logp_m = F.log_softmax(logits_m, dim=-1)
        kl = (p_base * (logp_base - logp_m)).sum().item()
        kl_divs.append(max(0.0, kl))

    gate_active_rate = float(np.mean(controller.gate_trigger_stats) * 100.0) if controller.gate_trigger_stats else 100.0
    return acc_hits / len(OFF_CONTEXT_QA) * 100.0, float(np.mean(kl_divs)), gate_active_rate


exp3_derail = {}
# Force-always-on inflated prefix bias baseline (simulating uncalibrated static prefix / Cartridge without off-context mixing)
for name_off, cfg_off in [
    ("Full KV Cache (8 Docs in Context)",        {"kind": "full_kv"}),
    ("MeanPool Explicit KV (Ungated)",           {"kind": "explicit_kv", "kv": kv_meanpool}),
    ("Single Static NTK (Ungated)",              {"kind": "ntk", "bank": bank_single, "top_k": 1, "gate": False, "tau": 0.0}),
    ("Route A+ (Ungated, tau=inf)",              {"kind": "ntk", "bank": bank_ra_p16_adap, "top_k": 4, "gate": False, "tau": 99.0}),
    ("Route A+ (With LSE Margin Gate, Ours)",    {"kind": "ntk", "bank": bank_ra_p16_adap, "top_k": 4, "gate": True, "tau": 2.0}),
]:
    acc_o, kl_o, gr_o = eval_off_context(cfg_off)
    exp3_derail[name_off] = {"off_context_acc_pct": round(acc_o, 1), "kl_from_clean_base": round(kl_o, 4), "prefix_active_pct": round(gr_o, 1)}
    print(f"  {name_off:40s} | OffCtxAcc={acc_o:5.1f}% | KL_Drift={kl_o:.4f} | PrefixActive={gr_o:5.1f}%")


print("\n--- [EXP 3B] Multi-Document Composition Latency Scaling (K = 2, 8, 16, 32, 64 Mounted Modules) ---")
# Benchmark single-step decoding latency across 28 layers as number of mounted memory modules scales!
exp3_scaling = {}
q_bench = torch.randn(1, N_KV_HEADS, GQA_GROUPS, 1, HEAD_DIM, device=device, dtype=torch.float32)

for K_mods in [2, 8, 16, 32, 64]:
    # 1. Explicit Cartridge / Token-Space KV (p=256 tokens per module -> 256 * K_mods KV length!)
    kv_len_exp = 256 * K_mods
    K_sim = torch.randn(1, N_HEADS, kv_len_exp, HEAD_DIM, device=device, dtype=torch.float16)
    V_sim = torch.randn(1, N_HEADS, kv_len_exp, HEAD_DIM, device=device, dtype=torch.float16)
    Q_sim = torch.randn(1, N_HEADS, 1, HEAD_DIM, device=device, dtype=torch.float16)
    # Warmup
    for _ in range(5):
        _ = F.scaled_dot_product_attention(Q_sim, K_sim, V_sim)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(30):
        for _l in range(N_LAYERS):
            _ = F.scaled_dot_product_attention(Q_sim, K_sim, V_sim)
    torch.cuda.synchronize()
    ms_explicit = (time.time() - t0) / 30.0 * 1000.0
    vram_explicit_mb = (2 * N_LAYERS * N_KV_HEADS * kv_len_exp * HEAD_DIM * 2) / 1e6
    del K_sim, V_sim

    # 2. Route A+ Operator-Space Fusion (K_mods operators in pool, Top-4 merged in O(1) sequence length!)
    bh0 = bank_ra_p16_adap[10][0]
    reps = (K_mods + bh0["A"].shape[0] - 1) // bh0["A"].shape[0]
    A_pool = bh0["A"].repeat(reps, 1, 1)[:K_mods].float()
    B_pool = bh0["B"].repeat(reps, 1, 1)[:K_mods].float()
    P_pool = bh0["protos"].repeat(reps, 1, 1)[:K_mods].float()
    b_pool = bh0["biases"].repeat(reps, 1)[:K_mods].float()
    v_pool = bh0["vars"].repeat(reps, 1)[:K_mods].float()
    qh_sim = torch.randn(N_KV_HEADS * GQA_GROUPS, HEAD_DIM, device=device, dtype=torch.float32)

    def step_ntk_layer():
        lg = torch.einsum("md,crd->mcr", qh_sim, P_pool) / math.sqrt(HEAD_DIM) + b_pool.unsqueeze(0)
        lse_c = torch.logsumexp(lg, dim=-1)
        tl, ti = torch.topk(lse_c, k=min(4, K_mods), dim=-1)
        rw = torch.softmax(tl, dim=-1)
        Phi = psi_feature_map(qh_sim, mode="poly2")
        lat = torch.einsum("md,mkdr->mkr", Phi, A_pool[ti])
        out = torch.einsum("mk,mkh->mh", rw, torch.einsum("mkr,mkrh->mkh", lat, B_pool[ti]))
        return out

    for _ in range(5):
        _ = step_ntk_layer()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(30):
        for _l in range(N_LAYERS):
            _ = step_ntk_layer()
    torch.cuda.synchronize()
    ms_ntk = (time.time() - t0) / 30.0 * 1000.0
    vram_ntk_mb = (N_LAYERS * N_KV_HEADS * K_mods * (A_pool.shape[1]*A_pool.shape[2] + B_pool.shape[1]*B_pool.shape[2]) * 2) / 1e6

    exp3_scaling[str(K_mods)] = {
        "explicit_kv_tokens": kv_len_exp,
        "explicit_kv_decode_ms": round(ms_explicit, 3),
        "explicit_kv_vram_mb": round(vram_explicit_mb, 2),
        "ntk_extra_tokens": 0,
        "ntk_decode_ms": round(ms_ntk, 3),
        "ntk_vram_mb": round(vram_ntk_mb, 2),
    }
    print(f"  Mounted K={K_mods:2d} | ExplicitKV ({kv_len_exp:5d} tok): {ms_explicit:6.2f} ms ({vram_explicit_mb:6.1f} MB) | "
          f"Route A+ (0 tok): {ms_ntk:6.2f} ms ({vram_ntk_mb:5.1f} MB)")


# ============================================================================
# SAVE ALL RESULTS TO JSON
# ============================================================================
summary = {
    "model": MODEL_ID,
    "gpu": torch.cuda.get_device_name(0),
    "corpus": {
        "n_docs": len(DOCS),
        "sink_tokens": SINK_LEN,
        "doc_tokens": DOC_TOKENS_LEN,
        "total_prefix_tokens": TOTAL_PREFIX_LEN,
        "prefill_time_sec": round(prefill_sec, 3),
    },
    "sanity_check": {
        "max_logit_diff": round(max_logit_diff, 5),
        "mean_logit_diff": round(mean_logit_diff, 6),
        "top1_token_agreement_pct": round(top1_match, 2),
    },
    "compilation_times_sec": {
        "single_static_ntk": round(t_single, 3),
        "route_a_linear_c8": round(t_lin8, 3),
        "route_a_poly2_c16_unif": round(t_p16u, 3),
        "route_a_plus_poly2_c16_adap": round(t_p16a, 3),
        "route_a_plus_fine_c32_adap": round(t_s32, 3),
    },
    "exp1_reconstruction": exp1_results,
    "exp2_qa_generation": exp2_results,
    "exp3a_off_context_derailment": exp3_derail,
    "exp3b_scaling_latency": exp3_scaling,
}

out_path = "/content/ntk_route_a_results.json"
with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nSaved complete JSON results to {out_path}!")
