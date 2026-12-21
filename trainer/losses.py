"""Layer-wise relation retention, moment alignment and spectral affinity."""

import torch
import torch.nn.functional as F


def covariance(features, eps=1e-08):
    if features.shape[0] <= 1:
        dim = features.shape[-1]
        return torch.zeros(dim, dim, device=features.device, dtype=features.dtype)
    centered = features - features.mean(dim=0, keepdim=True)
    cov = centered.transpose(0, 1) @ centered
    cov = cov / max(features.shape[0] - 1, 1)
    return cov.clamp_min(-1000000.0).clamp_max(1000000.0)


def offdiag(matrix):
    if matrix.shape[-1] <= 1:
        return matrix.new_zeros((0,))
    size = matrix.shape[-1]
    mask = ~torch.eye(size, dtype=torch.bool, device=matrix.device)
    return matrix[mask]


def relation_matrix(features, eps=1e-08):
    normalized = F.normalize(features, p=2, dim=-1, eps=eps)
    return normalized @ normalized.transpose(0, 1)


def _as_layer_tensor(layer_features):
    if layer_features.dim() == 2:
        return layer_features.unsqueeze(0)
    return layer_features


def relation_retain_loss(student_layers, teacher_layers, eps=1e-08):
    student_layers = _as_layer_tensor(student_layers)
    teacher_layers = _as_layer_tensor(teacher_layers)
    layer_count = min(student_layers.shape[0], teacher_layers.shape[0])
    loss = student_layers.new_tensor(0.0)
    valid_layers = 0
    for layer_idx in range(layer_count):
        student_rel = relation_matrix(student_layers[layer_idx], eps=eps)
        teacher_rel = relation_matrix(teacher_layers[layer_idx], eps=eps)
        diff = offdiag(student_rel - teacher_rel)
        if diff.numel() == 0:
            continue
        loss = loss + diff.pow(2).mean()
        valid_layers += 1
    if valid_layers == 0:
        return loss
    return loss / valid_layers


def transfer_alignment_loss(current_layers, replay_teacher_layers, cov_weight=0.1, eps=1e-08):
    current_layers = _as_layer_tensor(current_layers)
    replay_teacher_layers = _as_layer_tensor(replay_teacher_layers)
    layer_count = min(current_layers.shape[0], replay_teacher_layers.shape[0])
    loss = current_layers.new_tensor(0.0)
    for layer_idx in range(layer_count):
        current = current_layers[layer_idx]
        replay_teacher = replay_teacher_layers[layer_idx]
        mean_loss = F.mse_loss(current.mean(dim=0), replay_teacher.mean(dim=0))
        std_loss = F.mse_loss(
            current.std(dim=0, unbiased=False), replay_teacher.std(dim=0, unbiased=False)
        )
        cov_loss = F.mse_loss(covariance(current, eps=eps), covariance(replay_teacher, eps=eps))
        loss = loss + mean_loss + std_loss + cov_weight * cov_loss
    if layer_count == 0:
        return loss
    return loss / layer_count


def _safe_cosine(a, b, eps=1e-08):
    if a.norm(p=2) <= eps or b.norm(p=2) <= eps:
        return a.new_tensor(0.0)
    return F.cosine_similarity(a, b, dim=0, eps=eps)


def gate_affinity(paradigm_prototypes, current_idx, replay_id, eps=1e-08):
    if not hasattr(paradigm_prototypes, "band_gate_per_paradigm"):
        return paradigm_prototypes.gamma_per_paradigm.new_tensor(0.0)
    g_t = torch.tanh(paradigm_prototypes.band_gate_per_paradigm[current_idx])
    g_i = torch.tanh(paradigm_prototypes.band_gate_per_paradigm[replay_id])
    if g_t.norm(p=2) <= eps or g_i.norm(p=2) <= eps:
        return g_t.new_tensor(0.0)
    g_t_pos = F.relu(g_t)
    g_i_pos = F.relu(g_i)
    g_t_neg = F.relu(-g_t)
    g_i_neg = F.relu(-g_i)
    sim_pos = _safe_cosine(g_t_pos, g_i_pos, eps=eps)
    sim_neg = _safe_cosine(g_t_neg, g_i_neg, eps=eps)
    affinity = 0.5 * (sim_pos + sim_neg)
    return torch.relu(affinity)
