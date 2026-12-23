import numpy as np
np.seterr(all="ignore")

rng = np.random.default_rng(42)
d_h = 128
M = 2048  # total context tokens

# Realistic semantic-chunked KV distribution:
# Each chunk has a topic subspace + token-specific fine directions (mimicking real LLM KV heads)
n_true_chunks = 16
m_true = M // n_true_chunks
K_list, V_list = [], []
for c in range(n_true_chunks):
    topic_k = rng.normal(0, 1.2, size=(1, d_h))
    subspace_U = rng.normal(0, 1.0 / np.sqrt(24), size=(24, d_h))
    coeffs = rng.normal(0, 1.0, size=(m_true, 24))
    Kc = topic_k + coeffs @ subspace_U + rng.normal(0, 0.25, size=(m_true, d_h))
    Kc = Kc / np.linalg.norm(Kc, axis=1, keepdims=True) * (np.sqrt(d_h) * 0.55)
    Vc = (coeffs[:, :16] @ rng.normal(0, 1.0 / np.sqrt(16), size=(16, d_h))) + rng.normal(0, 0.35, size=(m_true, d_h))
    K_list.append(Kc)
    V_list.append(Vc)

K = np.vstack(K_list)
V = np.vstack(V_list)

needle_idx = rng.integers(0, M, size=200)
Q_needle = np.array([K[i] * 2.4 + rng.normal(0, 1.2, size=(d_h,)) for i in needle_idx])

def exact_attn(Q, K_mat, V_mat):
    logits = (Q @ K_mat.T) / np.sqrt(d_h)
    mx = np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits - mx)
    sm = np.sum(ex, axis=1, keepdims=True)
    lse = (mx + np.log(sm)).squeeze(-1)
    out = (ex / sm) @ V_mat
    return out, lse

O_true, lse_true = exact_attn(Q_needle, K, V)

def cos_sim(A, B):
    return np.mean(np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12))

def rel_l2(A, B):
    return np.mean(np.linalg.norm(A - B, axis=1) / (np.linalg.norm(B, axis=1) + 1e-12))

# Feature Map 1: Linear NTK [1, q/sqrt(d)] (D = 129)
def psi_linear(Q):
    qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
    return np.concatenate([np.ones((len(Q), 1)), Q / np.sqrt(d_h), qn], axis=1)

# Feature Map 2: Degree-2 Polynomial / Hadamard NTK Sketch (Taylor 2nd order of exp(q^T k)!)
P1 = rng.normal(0, 1.0 / np.sqrt(d_h), size=(d_h, 384))
P2 = rng.normal(0, 1.0 / np.sqrt(d_h), size=(d_h, 384))
def psi_poly2(Q):
    q_s = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8) * 2.0
    deg2 = (q_s @ P1) * (q_s @ P2)
    return np.concatenate([np.ones((len(Q), 1)), q_s, deg2], axis=1)

# Feature Map 3: Degree-3 Polynomial Sketch (Taylor 1st + 2nd + 3rd order of exp(q^T k)!)
P3a = rng.normal(0, 1.0 / np.sqrt(d_h), size=(d_h, 384))
P3b = rng.normal(0, 1.0 / np.sqrt(d_h), size=(d_h, 384))
P3c = rng.normal(0, 1.0 / np.sqrt(d_h), size=(d_h, 384))
def psi_poly3(Q):
    q_s = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8) * 2.0
    deg2 = (q_s @ P1[:, :256]) * (q_s @ P2[:, :256])
    deg3 = (q_s @ P3a[:, :256]) * (q_s @ P3b[:, :256]) * (q_s @ P3c[:, :256])
    return np.concatenate([np.ones((len(Q), 1)), q_s, deg2, deg3], axis=1)

def fit_kmeans_protos(K_c, R=8, iters=6):
    idx = rng.choice(len(K_c), size=min(R, len(K_c)), replace=False)
    C_mat = K_c[idx].copy()
    for _ in range(iters):
        d2 = np.sum((K_c[:, None, :] - C_mat[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(d2, axis=1)
        for r in range(len(C_mat)):
            if np.any(assign == r):
                C_mat[r] = np.mean(K_c[assign == r], axis=0)
    biases = np.zeros(len(C_mat))
    d2 = np.sum((K_c[:, None, :] - C_mat[None, :, :]) ** 2, axis=-1)
    assign = np.argmin(d2, axis=1)
    # Variance compensation inside cluster (2nd-order Laplace / cumulant correction for LSE!)
    vars_r = np.zeros(len(C_mat))
    for r in range(len(C_mat)):
        pts = K_c[assign == r]
        if len(pts) > 0:
            biases[r] = np.log(len(pts))
            vars_r[r] = np.mean(np.sum((pts - C_mat[r]) ** 2, axis=1)) / (2.0 * d_h)
        else:
            biases[r] = -20.0
    return C_mat, biases, vars_r

def pred_proto_lse(Q, protos, biases, vars_r):
    q_norm2 = np.sum(Q ** 2, axis=1, keepdims=True) / d_h
    logits = (Q @ protos.T) / np.sqrt(d_h) + biases[None, :] + 0.5 * q_norm2 * vars_r[None, :]
    mx = np.max(logits, axis=1, keepdims=True)
    return (mx + np.log(np.sum(np.exp(logits - mx), axis=1, keepdims=True))).squeeze(-1)

def sample_cal(K_c, K_other_pool):
    probes = [K_c * rng.uniform(1.8, 2.8, size=(len(K_c), 1)) + rng.normal(0, 1.2, size=K_c.shape) for _ in range(3)]
    i1 = rng.integers(0, len(K_c), size=256)
    i2 = rng.integers(0, len(K_c), size=256)
    mix = 1.2 * K_c[i1] + 1.0 * K_c[i2] + rng.normal(0, 1.5, size=(256, d_h))
    neg_idx = rng.integers(0, len(K_other_pool), size=128)
    neg = K_other_pool[neg_idx] * 2.2 + rng.normal(0, 1.5, size=(128, d_h))
    return np.vstack(probes + [mix, neg])

def run_eval(name, chunk_size, psi_fn, rank=None, top_k=2, R_proto=8):
    n_chunks = M // chunk_size
    ops = []
    total_params = 0
    for c in range(n_chunks):
        Kc = K[c*chunk_size:(c+1)*chunk_size]
        Vc = V[c*chunk_size:(c+1)*chunk_size]
        Qc = sample_cal(Kc, K)
        Oc, _ = exact_attn(Qc, Kc, Vc)
        Phi = psi_fn(Qc)
        D_dim = Phi.shape[1]
        Z = np.linalg.solve(Phi.T @ Phi + 1e-1 * np.eye(D_dim), Phi.T @ Oc)
        if rank is not None and rank < min(Z.shape):
            U, S, Vt = np.linalg.svd(Z, full_matrices=False)
            Z = (U[:, :rank] * S[:rank]) @ Vt[:rank, :]
            z_p = rank * (D_dim + d_h)
        else:
            z_p = D_dim * d_h
        protos, biases, vars_r = fit_kmeans_protos(Kc, R=R_proto)
        ops.append((Z, protos, biases, vars_r))
        total_params += z_p + R_proto * (d_h + 2)

    Phi_Q = psi_fn(Q_needle)
    lse_mat = np.stack([pred_proto_lse(Q_needle, op[1], op[2], op[3]) for op in ops], axis=1)
    O_pred = np.zeros_like(O_true)
    top1_hit = 0
    for b in range(len(Q_needle)):
        true_c = needle_idx[b] // chunk_size
        top_idx = np.argsort(lse_mat[b])[::-1][:min(top_k, n_chunks)]
        if top_idx[0] == true_c:
            top1_hit += 1
        sc = lse_mat[b, top_idx]
        w = np.exp(sc - np.max(sc))
        w /= np.sum(w)
        # Operator-space fusion!
        Z_bar = sum(wi * ops[idx][0] for wi, idx in zip(w, top_idx))
        O_pred[b] = Phi_Q[b] @ Z_bar

    lse_err = np.mean(np.abs(np.logaddexp.reduce(lse_mat, axis=1) - lse_true))
    comp = (2 * M * d_h) / total_params
    print(f"{name:36s} | m={chunk_size:4d} | r={str(rank):4s} | Hit@1={top1_hit/len(Q_needle)*100:5.1f}% | Cos={cos_sim(O_pred, O_true):.4f} | LSE_MAE={lse_err:.3f} | Comp={comp:5.2f}x")

run_eval("1. Orig Single Linear NTK", 2048, psi_linear, rank=None, top_k=1, R_proto=4)
run_eval("2. Orig Single Poly2 NTK",  2048, psi_poly2,  rank=32,   top_k=1, R_proto=4)
run_eval("3. RouteA Linear (m=128)",   128, psi_linear, rank=16,   top_k=2, R_proto=4)
run_eval("4. RouteA Linear (m=256)",   256, psi_linear, rank=24,   top_k=2, R_proto=8)
run_eval("5. RouteA Poly2  (m=256)",   256, psi_poly2,  rank=24,   top_k=2, R_proto=8)
run_eval("6. RouteA Poly3  (m=256)",   256, psi_poly3,  rank=24,   top_k=2, R_proto=8)
run_eval("7. RouteA Linear (m=512)",   512, psi_linear, rank=24,   top_k=2, R_proto=8)
run_eval("8. RouteA Poly2  (m=512)",   512, psi_poly2,  rank=24,   top_k=2, R_proto=8)
