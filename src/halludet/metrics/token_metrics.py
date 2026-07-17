import numpy as np
import torch
from halludet.config import DEVICE, EPS

def metric_entropy(P_ctx: torch.Tensor) -> np.ndarray:
    p = P_ctx.numpy().clip(EPS, 1)
    return -(p * np.log(p)).sum(axis=-1)

def metric_information_gain(P_ctx: torch.Tensor, P_no_ctx: torch.Tensor) -> np.ndarray:
    H_ctx    = metric_entropy(P_ctx)
    H_no_ctx = metric_entropy(P_no_ctx)
    return H_no_ctx - H_ctx

def metric_kl_divergence(P_ctx: torch.Tensor, P_no_ctx: torch.Tensor) -> np.ndarray:
    p = P_ctx.numpy().clip(EPS, 1)
    q = P_no_ctx.numpy().clip(EPS, 1)
    return (p * np.log(p / q)).sum(axis=-1)

def metric_confidence_drop(P_ctx: torch.Tensor) -> np.ndarray:
    max_probs = P_ctx.numpy().max(axis=-1)
    cd = np.zeros_like(max_probs)
    cd[1:] = max_probs[:-1] - max_probs[1:]
    return cd

def metric_semantic_entropy(
    P_ctx: torch.Tensor,
    token_emb_norm: np.ndarray,
    top_k: int = 50,
    sim_threshold: float = 0.90,
) -> np.ndarray:
    probs    = P_ctx.numpy()
    T, V     = probs.shape
    actual_k = min(top_k, V)
    se       = np.zeros(T)

    with torch.no_grad():
        probs_gpu = P_ctx.to(DEVICE)
        topk_out  = torch.topk(probs_gpu, actual_k, dim=-1)
        top_idx_gpu   = topk_out.indices
        top_probs_gpu = topk_out.values

        if isinstance(token_emb_norm, torch.Tensor):
            emb_gpu = token_emb_norm
        else:
            emb_gpu = torch.from_numpy(token_emb_norm).to(DEVICE)

        top_emb_gpu = emb_gpu[top_idx_gpu]
        sim_matrices_gpu = torch.bmm(top_emb_gpu, top_emb_gpu.transpose(1, 2))

    top_idx_np    = top_idx_gpu.cpu().numpy()
    top_probs_np  = top_probs_gpu.cpu().numpy()
    sim_matrices  = sim_matrices_gpu.cpu().numpy()

    for t in range(T):
        top_probs = top_probs_np[t]
        top_probs = top_probs / (top_probs.sum() + EPS)

        sim_mat       = sim_matrices[t]
        cluster_ids   = np.full(actual_k, -1, dtype=int)
        centroids     = []

        for i in range(actual_k):
            if cluster_ids[i] != -1:
                continue
            cid = len(centroids)
            cluster_ids[i] = cid
            centroids.append(i)
            if i + 1 < actual_k:
                sims = sim_mat[i, i + 1:]
                for j_rel, sim in enumerate(sims):
                    j = i + 1 + j_rel
                    if cluster_ids[j] == -1 and sim >= sim_threshold:
                        cluster_ids[j] = cid

        unassigned = cluster_ids == -1
        if unassigned.any():
            for i in np.where(unassigned)[0]:
                sims = np.array([sim_mat[i, c] for c in centroids])
                cluster_ids[i] = int(np.argmax(sims))

        n_clusters    = len(centroids)
        cluster_mass  = np.zeros(n_clusters)
        for i in range(actual_k):
            cluster_mass[cluster_ids[i]] += top_probs[i]

        cluster_mass  = cluster_mass.clip(EPS)
        cluster_mass /= cluster_mass.sum()
        se[t] = -(cluster_mass * np.log(cluster_mass)).sum()

    return se
