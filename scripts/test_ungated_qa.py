"""
Tests Natural Softmax Partition Weighting (gate=False, exact LSE combination!)
on the ALREADY-COMPILED in-memory banks (bank_nys_6x_adap, bank_nys_4x_adap)
and freshly compiled Orthogonal SNTK-Memory (with natural LSE partition!).
"""
import time
import json
import numpy as np
import torch

print("=== Testing Natural LSE Partition (No Artificial Sink-Margin Mute!) ===", flush=True)

if "sntk_4x_full" not in globals():
    sntk_9x, ts_9, cs_9 = compile_orthogonal_sntk_bank(spans_doc8, n_anchors=13, res_rank=2, use_residual_ntk=True)
    sntk_6x_nores, ts_6n, cs_6n = compile_orthogonal_sntk_bank(spans_doc8, n_anchors=22, res_rank=0, use_residual_ntk=False)
    sntk_6x_full, ts_6f, cs_6f = compile_orthogonal_sntk_bank(spans_doc8, n_anchors=20, res_rank=3, use_residual_ntk=True)
    sntk_4x_full, ts_4f, cs_4f = compile_orthogonal_sntk_bank(spans_doc8, n_anchors=31, res_rank=4, use_residual_ntk=True)
else:
    print("Reusing already-compiled SNTK banks in GPU memory!", flush=True)

test_cfgs = [
    ("Route A+ Nystrom-NTK (5.9x, Natural LSE)",   {"kind": "ntk", "bank": bank_nys_6x_adap, "top_k": 3, "gate": False, "comp": round(comp_n6a, 2), "active_slots": 72}),
    ("Route A+ Nystrom-NTK (4.0x, Natural LSE)",   {"kind": "ntk", "bank": bank_nys_4x_adap, "top_k": 3, "gate": False, "comp": round(comp_n4a, 2), "active_slots": 108}),
    ("SNTK-Memory (8.9x, Top-3, 39 slots)",        {"kind": "ntk", "bank": sntk_9x, "top_k": 3, "gate": False, "comp": round(cs_9, 2), "active_slots": 39}),
    ("SNTK-NoRes Ablation (6.2x, Top-3, 66 slots)",{"kind": "ntk", "bank": sntk_6x_nores, "top_k": 3, "gate": False, "comp": round(cs_6n, 2), "active_slots": 66}),
    ("SNTK-Memory (6.0x, Top-3, 60 slots)",        {"kind": "ntk", "bank": sntk_6x_full, "top_k": 3, "gate": False, "comp": round(cs_6f, 2), "active_slots": 60}),
    ("SNTK-Memory (6.0x, Top-4, 80 slots)",        {"kind": "ntk", "bank": sntk_6x_full, "top_k": 4, "gate": False, "comp": round(cs_6f, 2), "active_slots": 80}),
    ("SNTK-Memory (4.0x, Top-3, 93 slots)",        {"kind": "ntk", "bank": sntk_4x_full, "top_k": 3, "gate": False, "comp": round(cs_4f, 2), "active_slots": 93}),
]

upgraded_exp2 = {}
for cname, cfg in test_cfgs:
    hits = 0
    nlls = []
    samples = []
    for d in DOCS:
        for qt, gs, subs in d["qa"]:
            gen = greedy_gen(qt, cfg, max_new_tokens=22)
            h = any(s.lower() in gen.lower() for s in subs)
            hits += int(h)
            nlls.append(gold_nll(qt, gs, cfg))
            if len(samples) < 4:
                samples.append({"q": qt, "gen": gen, "gold": gs, "hit": h})

    mh_score = 0.0
    for qm, rsubs in MULTIHOP_QA:
        gm = greedy_gen(qm, cfg, max_new_tokens=32)
        mh_score += sum(1 for s in rsubs if s.lower() in gm.lower()) / len(rsubs)

    n_acc = hits / 16.0 * 100.0
    m_acc = mh_score / len(MULTIHOP_QA) * 100.0
    mnll = float(np.mean(nlls))
    upgraded_exp2[cname] = {
        "compression": cfg["comp"],
        "active_slots": cfg["active_slots"],
        "needle_acc_pct": round(n_acc, 2),
        "multihop_recall_pct": round(m_acc, 2),
        "gold_nll": round(mnll, 4),
        "samples": samples,
    }
    print(f"  {cname:44s} | Needle={n_acc:5.1f}% | MultiHop={m_acc:5.1f}% | GoldNLL={mnll:6.3f} | Slots={cfg['active_slots']}", flush=True)

# Also evaluate Off-Context accuracy & KL drift on SNTK-Memory (6.0x, Natural LSE vs Query-Doc Sink-Excluded Gate)!
# Note: Correct Off-Context Gate compares lse_ntk against LIVE PROMPT TOKENS ONLY (excluding Sink [0..SINK_LEN]!)
off_acc, off_kl, _ = eval_off_ctx({"kind": "ntk", "bank": sntk_6x_full, "top_k": 3, "gate": False})
print(f"\n  SNTK-Memory (6.0x, Natural LSE) Off-Context  | Acc={off_acc:5.1f}% | KL_Drift={off_kl:.4f}", flush=True)

with open("/content/ntk_route_a_results.json", "r") as f:
    master = json.load(f)
master["natural_lse_and_sntk"] = {
    "compile_sec": {"sntk_9x": round(ts_9, 3), "sntk_6x": round(ts_6f, 3), "sntk_4x": round(ts_4f, 3)},
    "exp2_qa": upgraded_exp2,
    "sntk_6x_off_ctx": {"acc_pct": round(off_acc, 1), "kl_drift": round(off_kl, 4)},
}
with open("/content/ntk_route_a_results.json", "w") as f:
    json.dump(master, f, indent=2)
print("Saved updated /content/ntk_route_a_results.json!", flush=True)
