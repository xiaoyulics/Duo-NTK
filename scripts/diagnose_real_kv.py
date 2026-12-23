import torch
import torch.nn.functional as F
import math
import numpy as np
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

# 1. Capture PRE-RoPE queries during prefill so we can rotate them to TARGET user query positions [TOTAL_PREFIX_LEN + offset]!
pre_rope_q = {}
controller.mode = "disabled"
hooks = []
for l_idx, layer in enumerate(model.model.layers):
    attn = layer.self_attn
    def mk_h(li, amod):
        def ph(mod, args, kwargs):
            hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
            bsz, q_len, _ = hs.shape
            q = amod.q_proj(hs).reshape(bsz, q_len, N_HEADS, HEAD_DIM).transpose(1, 2)
            pre_rope_q[li] = q[0].detach()  # [N_HEADS, TOTAL_PREFIX_LEN, HEAD_DIM] pre-RoPE!
        return ph
    hooks.append(attn.register_forward_pre_hook(mk_h(l_idx, attn), with_kwargs=True))

try:
    with torch.no_grad():
        _ = model(torch.tensor([all_prefix_ids], dtype=torch.long, device=device), use_cache=False)
finally:
    for h in hooks:
        h.remove()

def rotate_queries_to_target_window(q_pre_heads, window_len=32):
    """
    q_pre_heads: [N_HEADS, N_q, HEAD_DIM] (unrotated semantic queries from corpus tokens!)
    Rotates each query to a random target user-query position in [TOTAL_PREFIX_LEN .. TOTAL_PREFIX_LEN + window_len]!
    """
    N_q = q_pre_heads.shape[1]
    offsets = torch.randint(0, window_len, (1, N_q), device=device)
    target_pos = TOTAL_PREFIX_LEN + offsets  # [1, N_q]
    dummy = q_pre_heads.unsqueeze(0)         # [1, N_HEADS, N_q, HEAD_DIM]
    cos, sin = model.model.rotary_emb(dummy, target_pos)
    q_rot, _ = apply_rotary_pos_emb(dummy, dummy, cos, sin)
    return q_rot[0].reshape(N_KV_HEADS, GQA_GROUPS, N_q, HEAD_DIM)

# Test on 6 representative layers [0, 4, 10, 15, 20, 26] across real_q_eval!
test_layers = [0, 4, 10, 15, 20, 26]

# Compare LSE routers first:
# Router A: Old K-means centroid (suffers RoPE sinusoid cancellation!)
# Router B: Real-Key Strided Landmarks (no averaging -> zero RoPE sinusoid cancellation!)
# Router C: Cholesky-fitted NTK LSE Predictor w_lse trained on Target-RoPE-Aligned corpus queries!
for r_name in ["Old_KMeans_MGF", "RealKey_Landmarks_R8", "TargetRoPE_NTK_LSE_w"]:
    errs = []
    top4_mass_rec = []
    for l_idx in test_layers:
        K_all, _ = kv_per_layer[l_idx]
        q_rot_all = rotate_queries_to_target_window(pre_rope_q[l_idx], window_len=24)  # [H_kv, G, L, d_h]
        for h_kv in range(N_KV_HEADS):
            Q_test = torch.cat(real_q_eval[l_idx][h_kv], dim=0).float()  # [M_q, d_h]
            true_lse_c = []
            pred_lse_c = []
            Q_cal_all = q_rot_all[h_kv, :, SINK_LEN:, :].reshape(-1, HEAD_DIM).float()
            # Subsample 1500 target-RoPE-aligned queries across whole corpus
            perm = torch.randperm(len(Q_cal_all), device=device)[:1500]
            Q_cal_sub = Q_cal_all[perm]
            Phi_cal = psi_feature_map(Q_cal_sub, mode="poly2")
            L_chol = torch.linalg.cholesky(Phi_cal.T @ Phi_cal + 0.1 * torch.eye(Phi_cal.shape[1], device=device))
            Phi_test = psi_feature_map(Q_test, mode="poly2")

            for (s, e) in spans_sub16:
                Kc = K_all[h_kv, s:e, :].float()
                _, l_true = exact_chunk_attn_f32(Q_test, Kc, Kc)
                true_lse_c.append(l_true)
                if r_name == "Old_KMeans_MGF":
                    C_m, b_m, v_m = fit_kmeans_mgf_router(Kc, R_proto=4)
                    pred_lse_c.append(eval_mgf_lse(Q_test, C_m, b_m, v_m))
                elif r_name == "RealKey_Landmarks_R8":
                    R_l = min(8, len(Kc))
                    idx_l = torch.linspace(0, len(Kc) - 1, R_l, device=device).long()
                    K_land = Kc[idx_l]  # REAL un-averaged keys!
                    lg = (Q_test @ K_land.T) / math.sqrt(HEAD_DIM) + math.log(len(Kc) / R_l)
                    pred_lse_c.append(torch.logsumexp(lg, dim=-1))
                elif r_name == "TargetRoPE_NTK_LSE_w":
                    _, l_cal = exact_chunk_attn_f32(Q_cal_sub, Kc, Kc)
                    w_l = torch.cholesky_solve((Phi_cal.T @ l_cal.unsqueeze(-1)), L_chol).squeeze(-1)
                    pred_lse_c.append(Phi_test @ w_l)

            T_mat = torch.stack(true_lse_c, dim=1)  # [M_q, 16]
            P_mat = torch.stack(pred_lse_c, dim=1)
            errs.append((torch.logsumexp(P_mat, dim=1) - torch.logsumexp(T_mat, dim=1)).abs().mean().item())
            # Oracle attention mass captured by Top-4 predicted chunks!
            true_probs = torch.softmax(T_mat, dim=1)
            top4_idx = torch.topk(P_mat, k=4, dim=1).indices
            captured_mass = torch.gather(true_probs, 1, top4_idx).sum(dim=1).mean().item()
            top4_mass_rec.append(captured_mass)
    print(f"Router {r_name:24s} | Total_LSE_MAE={np.mean(errs):.4f} | Top4_Attention_Mass_Captured={np.mean(top4_mass_rec)*100:.2f}%")

# Now test Value Reconstruction CosSim with Target-RoPE-Aligned Queries + Whitened Dual Probes!
for v_name, c_spans, rnk, tk, fmode in [
    ("1. Old Historical-RoPE Cal (C=16, r=12)", spans_sub16, 12, 4, "poly2"),
    ("2. Target-RoPE Cal + NTK-LSE (C=16, r=12)", spans_sub16, 12, 4, "poly2"),
    ("3. Target-RoPE Cal + NTK-LSE (C=16, r=24)", spans_sub16, 24, 6, "poly2"),
    ("4. Target-RoPE Cal + NTK-LSE (C=32, r=16)", spans_sub32, 16, 8, "poly2"),
]:
    cos_list, rl2_list = [], []
    for l_idx in test_layers:
        K_all, V_all = kv_per_layer[l_idx]
        K_doc, V_doc = K_all[:, SINK_LEN:, :].float(), V_all[:, SINK_LEN:, :].float()
        q_rot_all = rotate_queries_to_target_window(pre_rope_q[l_idx], window_len=24)
        for h_kv in range(N_KV_HEADS):
            Q_test = torch.cat(real_q_eval[l_idx][h_kv], dim=0).float()
            O_true, _ = exact_chunk_attn_f32(Q_test, K_doc[h_kv], V_doc[h_kv])
            Phi_test = psi_feature_map(Q_test, mode=fmode)

            Q_pool = q_rot_all[h_kv, :, SINK_LEN:, :].reshape(-1, HEAD_DIM).float()
            perm_g = torch.randperm(len(Q_pool), device=device)[:1200]
            Q_glob = Q_pool[perm_g]

            Z_list, lse_preds = [], []
            for (s, e) in c_spans:
                Kc = K_all[h_kv, s:e, :].float()
                Vc = V_all[h_kv, s:e, :].float()
                if "Old" in v_name:
                    Qc_local = captured_q[l_idx][h_kv, :, s:e, :].reshape(-1, HEAD_DIM).float()
                    Q_cal = generate_whitened_cal_queries(Kc, Qc_local, Qc_local, n_probes_per_key=2)
                    C_m, b_m, v_m = fit_kmeans_mgf_router(Kc, R_proto=4)
                    lse_preds.append(eval_mgf_lse(Q_test, C_m, b_m, v_m))
                else:
                    Qc_target = q_rot_all[h_kv, :, s:e, :].reshape(-1, HEAD_DIM).float()
                    Q_cal = generate_whitened_cal_queries(Kc, Qc_target, Q_glob, n_probes_per_key=3)
                    # Fit LSE router on Q_cal (which contains both local target-RoPE and global queries!)
                Oc_cal, l_cal = exact_chunk_attn_f32(Q_cal, Kc, Vc)
                Phi_cal = psi_feature_map(Q_cal, mode=fmode)
                L_ch = torch.linalg.cholesky(Phi_cal.T @ Phi_cal + 0.05 * torch.eye(Phi_cal.shape[1], device=device))
                Z_full = torch.cholesky_solve(Phi_cal.T @ Oc_cal, L_ch)
                U, S, Vt = torch.linalg.svd(Z_full, full_matrices=False)
                r_use = min(rnk, min(Z_full.shape))
                Z_lr = (U[:, :r_use] * S[:r_use].unsqueeze(0)) @ Vt[:r_use, :]
                Z_list.append(Z_lr)
                if "Old" not in v_name:
                    w_l = torch.cholesky_solve(Phi_cal.T @ l_cal.unsqueeze(-1), L_ch).squeeze(-1)
                    lse_preds.append(Phi_test @ w_l)

            P_lse = torch.stack(lse_preds, dim=1)
            Z_stack = torch.stack(Z_list, dim=0)
            tl, ti = torch.topk(P_lse, k=min(tk, len(c_spans)), dim=1)
            rw = torch.softmax(tl, dim=1)
            Z_bar = torch.einsum("mk,kdh->mdh", torch.zeros_like(P_lse).scatter_(1, ti, rw), Z_stack)
            O_pred = torch.einsum("md,mdh->mh", Phi_test, Z_bar)
            cos_list.append(F.cosine_similarity(O_pred, O_true, dim=-1).mean().item())
            rl2_list.append(((O_pred - O_true).norm(dim=-1) / (O_true.norm(dim=-1) + 1e-6)).mean().item())
    print(f"{v_name:44s} | CosSim={np.mean(cos_list):.4f} | RelL2={np.mean(rl2_list):.4f}")
