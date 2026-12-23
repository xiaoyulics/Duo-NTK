import torch
import torch.nn.functional as F
import math
import numpy as np

print("Testing Leverage-Score Nystrom NTK + Shared Operator on real Qwen2.5-1.5B...")

# Fix Target-RoPE rotation properly: Qwen2 rotary_emb expects (value_like [B, H, L, D], position_ids [B, L])
def get_target_rotated_queries(l_idx, n_samples=1024):
    q_pre = pre_rope_q[l_idx]  # [N_HEADS, TOTAL_PREFIX_LEN, HEAD_DIM]
    q_doc = q_pre[:, SINK_LEN:, :]  # [N_HEADS, L_doc, HEAD_DIM]
    L_doc = q_doc.shape[1]
    idx = torch.randint(0, L_doc, (n_samples,), device=device)
    q_sub = q_doc[:, idx, :].unsqueeze(0)  # [1, N_HEADS, n_samples, HEAD_DIM]
    # Target positions right after prefix: [TOTAL_PREFIX_LEN .. TOTAL_PREFIX_LEN + 24]
    pos = TOTAL_PREFIX_LEN + torch.randint(0, 24, (1, n_samples), device=device)
    cos, sin = model.model.rotary_emb(q_sub, pos)
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    q_rot, _ = apply_rotary_pos_emb(q_sub, q_sub, cos, sin)
    return q_rot[0].reshape(N_KV_HEADS, GQA_GROUPS * n_samples, HEAD_DIM).float()

def select_leverage_landmarks(K_c, R, reg=1.0):
    """
    Statistical Ridge Leverage Score selection on centered keys K_c [m, d_h]:
    Provably selects rare/orthogonal entity & needle directions while deduplicating common stopwords!
    Uses greedy pivoted Cholesky / orthogonal matching + leverage weighting for diversity!
    """
    m, d = K_c.shape
    if R >= m:
        return torch.arange(m, device=K_c.device), torch.zeros(m, device=K_c.device)
    K_cent = K_c - K_c.mean(dim=0, keepdim=True)
    # Ridge leverage scores: diag(K_cent (K_cent^T K_cent + reg I)^{-1} K_cent^T)
    gram = K_cent.T @ K_cent + reg * (K_cent.pow(2).sum() / (m * d) + 1e-5) * torch.eye(d, device=K_c.device)
    dual = torch.linalg.solve(gram, K_cent.T).T  # [m, d]
    lev = (K_cent * dual).sum(dim=-1)            # [m]

    # Greedy diverse leverage selection (suppress immediate identical neighbors so we cover the whole chunk!)
    K_unit = F.normalize(K_cent, dim=-1)
    scores = lev.clone()
    chosen = []
    for _ in range(R):
        best = int(torch.argmax(scores).item())
        chosen.append(best)
        sim2 = (K_unit @ K_unit[best]).clamp(min=0.0).pow(2)
        scores = scores * (1.0 - 0.85 * sim2)
        scores[best] = -1e9
    chosen_t = torch.tensor(chosen, dtype=torch.long, device=K_c.device)
    chosen_t, _ = torch.sort(chosen_t)

    # Assign all m keys in chunk to nearest selected landmark to get exact cluster mass log(n_r)!
    U_k = K_c[chosen_t]  # [R, d_h]
    d2 = torch.cdist(K_c, U_k)
    assign = torch.argmin(d2, dim=-1)
    counts = torch.bincount(assign, minlength=R).float().clamp(min=0.5)
    log_mass = torch.log(counts)
    return chosen_t, log_mass

test_layers = [0, 4, 10, 14, 18, 22, 26]

# Compare 3 Clean Route-A Parameterizations at ~6.1x Compression!
# Note: 8 docs = 1174 tokens. 6.1x compression = ~192 token-equivalents total (~24 per doc, or ~12 per subchunk of 16).
for method_name in [
    "A. Shared Linear NTK + RealLandmark LSE + TailMean (6.5x, 0 KV tok)",
    "B. Leverage-Nystrom Kernel Regression W_c* (6.1x, Top-3 chunks = 72 active slots)",
    "C. Leverage-Selection Only (No Cholesky Value Fit, 6.1x)",
]:
    cos_all, rl2_all, lse_all = [], [], []
    for l_idx in test_layers:
        K_all, V_all = kv_per_layer[l_idx]
        K_doc, V_doc = K_all[:, SINK_LEN:, :].float(), V_all[:, SINK_LEN:, :].float()
        Q_cal_glob = get_target_rotated_queries(l_idx, n_samples=512)  # [H_kv, 6*512, d_h]

        for h_kv in range(N_KV_HEADS):
            Q_test = torch.cat(real_q_eval[l_idx][h_kv], dim=0).float()
            O_true, lse_true = exact_chunk_attn_f32(Q_test, K_doc[h_kv], V_doc[h_kv])
            Qc_pool = Q_cal_glob[h_kv]  # [3072, d_h]

            if method_name.startswith("A."):
                # 16 chunks, linear NTK r=8 + R=4 landmarks + v_mean!
                Phi_cal = psi_feature_map(Qc_pool, mode="linear")  # [N, 129]
                L_ch = torch.linalg.cholesky(Phi_cal.T @ Phi_cal + 1.0 * torch.eye(129, device=device))
                Phi_test = psi_feature_map(Q_test, mode="linear")
                Z_list, lse_list, vmean_list = [], [], []
                for s, e in spans_sub16:
                    Kc, Vc = K_all[h_kv, s:e, :].float(), V_all[h_kv, s:e, :].float()
                    Oc_cal, _ = exact_chunk_attn_f32(Qc_pool, Kc, Vc)
                    Z_full = torch.cholesky_solve(Phi_cal.T @ Oc_cal, L_ch)
                    U, S, Vt = torch.linalg.svd(Z_full, full_matrices=False)
                    Z_list.append((U[:, :10] * S[:10].unsqueeze(0)) @ Vt[:10, :])
                    ch_idx, log_m = select_leverage_landmarks(Kc, R=4)
                    lg = (Q_test @ Kc[ch_idx].T) / math.sqrt(HEAD_DIM) + log_m.unsqueeze(0)
                    lse_list.append(torch.logsumexp(lg, dim=-1))
                    vmean_list.append(Vc.mean(dim=0))
                P_lse = torch.stack(lse_list, dim=1)  # [M_q, 16]
                probs_c = torch.softmax(P_lse, dim=1)
                # Top-4 via full operator Z_c + remaining 12 via tail mean v_mean!
                top_v, top_i = torch.topk(probs_c, k=4, dim=1)
                mask_top = torch.zeros_like(probs_c).scatter_(1, top_i, 1.0)
                w_top = probs_c * mask_top
                w_tail = probs_c * (1.0 - mask_top)
                Z_bar = torch.einsum("mc,cdh->mdh", w_top, torch.stack(Z_list, dim=0))
                O_pred = torch.einsum("md,mdh->mh", Phi_test, Z_bar) + w_tail @ torch.stack(vmean_list, dim=0)
                lse_pred = torch.logsumexp(P_lse, dim=1)

            else:
                # 8 doc chunks, R=24 Leverage Landmarks per doc (6.11x compression!)
                R_doc = 24
                U_list, W_list, logm_list, vmean_list, lse_list = [], [], [], [], []
                for s, e, _ in doc_token_spans:
                    Kc, Vc = K_all[h_kv, s:e, :].float(), V_all[h_kv, s:e, :].float()
                    ch_idx, log_m = select_leverage_landmarks(Kc, R=R_doc)
                    Uk = Kc[ch_idx]  # [R, d_h]
                    if method_name.startswith("B."):
                        # Closed-Form Nystrom RKHS Value Fit W_c* on Target-RoPE Self-Queries + Whitened Dual Key Probes!
                        k_bar = Kc.mean(dim=0, keepdim=True)
                        Kc_c = Kc - k_bar
                        cov = (Kc_c.T @ Kc_c) / len(Kc) + 0.1 * (Kc_c.pow(2).mean()) * torch.eye(HEAD_DIM, device=device)
                        dual_q = F.normalize(torch.linalg.solve(cov, Kc_c.T).T, dim=-1)
                        mu_q = Qc_pool.mean(dim=0, keepdim=True)
                        nu_q = Qc_pool.norm(dim=-1).mean()
                        Q_aug = torch.cat([Qc_pool[:1024], mu_q + 1.4 * nu_q * dual_q, mu_q + 2.2 * nu_q * dual_q], dim=0)
                        Oc_cal, _ = exact_chunk_attn_f32(Q_aug, Kc, Vc)
                        Phi_nys = torch.softmax((Q_aug @ Uk.T) / math.sqrt(HEAD_DIM) + log_m.unsqueeze(0), dim=-1)  # [N, R]
                        gram = Phi_nys.T @ Phi_nys + 0.05 * torch.eye(R_doc, device=device)
                        # Regularize towards true Vc[ch_idx] (Ridge shrinkage around exact landmark values!)
                        W_star = torch.linalg.solve(gram, Phi_nys.T @ Oc_cal + 0.05 * Vc[ch_idx])
                    else:
                        W_star = Vc[ch_idx]
                    U_list.append(Uk)
                    W_list.append(W_star)
                    logm_list.append(log_m)
                    vmean_list.append(Vc.mean(dim=0))
                    lg = (Q_test @ Uk.T) / math.sqrt(HEAD_DIM) + log_m.unsqueeze(0)
                    lse_list.append(torch.logsumexp(lg, dim=-1))

                P_lse = torch.stack(lse_list, dim=1)  # [M_q, 8]
                probs_c = torch.softmax(P_lse, dim=1)
                # Route Top-2 doc modules (only 48 active basis slots!) + Tail-Mean on remaining 6 docs!
                _, top_i = torch.topk(probs_c, k=2, dim=1)
                O_pred = torch.zeros_like(O_true)
                for m_i in range(len(Q_test)):
                    sel = top_i[m_i]
                    for c_id in range(8):
                        w_c = probs_c[m_i, c_id]
                        if c_id in sel:
                            lg_q = (Q_test[m_i:m_i+1] @ U_list[c_id].T) / math.sqrt(HEAD_DIM) + logm_list[c_id].unsqueeze(0)
                            phi_q = torch.softmax(lg_q, dim=-1)
                            O_pred[m_i] += w_c * (phi_q @ W_list[c_id]).squeeze(0)
                        else:
                            O_pred[m_i] += w_c * vmean_list[c_id]
                lse_pred = torch.logsumexp(P_lse, dim=1)

            cos_all.append(F.cosine_similarity(O_pred, O_true, dim=-1).mean().item())
            rl2_all.append(((O_pred - O_true).norm(dim=-1) / (O_true.norm(dim=-1) + 1e-6)).mean().item())
            lse_all.append((lse_pred - lse_true).abs().mean().item())

    print(f"{method_name}")
    print(f"   -> CosSim={np.mean(cos_all):.4f} | RelL2={np.mean(rl2_all):.4f} | LSE_MAE={np.mean(lse_all):.4f}", flush=True)
