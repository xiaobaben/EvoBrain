import torch
import torch.nn as nn


class ParadigmPrototypes(nn.Module):
    def __init__(self, params, backbone_input_dim=200, max_paradigms=10, ema_decay=0.9):
        super().__init__()
        self.params = params
        self.max_paradigms = max_paradigms
        self.ema_decay = ema_decay
        self.current_paradigm_idx = -1
        self.backbone_input_dim = backbone_input_dim
        self.sample_rate = float(getattr(params, "sampling_rate", 200))
        self.std_eps = 1e-06
        self.mask_eps = 1e-12
        self.spectral_strength = float(getattr(params, "spectral_strength", 1))
        self.band_names = ("delta", "theta", "alpha", "sigma", "beta", "gamma")
        self.band_ranges = (
            (0.5, 4.0),
            (4.0, 8.0),
            (8.0, 13.0),
            (12.0, 16.0),
            (16.0, 30.0),
            (30.0, 45.0),
        )
        self.num_bands = len(self.band_ranges)
        self.prototypes = nn.Parameter(
            torch.zeros(max_paradigms, backbone_input_dim), requires_grad=False
        )
        self.register_buffer("prototype_initialized", torch.zeros(max_paradigms, dtype=torch.bool))
        self.gamma_per_paradigm = nn.Parameter(
            torch.full((max_paradigms, 1), float(getattr(params, "NS_initial", 5.0)))
        )
        self.beta_per_paradigm = nn.Parameter(
            torch.full((max_paradigms, 1), float(getattr(params, "NS_initial", 5.0)))
        )
        self.band_gate_per_paradigm = nn.Parameter(torch.zeros(max_paradigms, self.num_bands))
        (freqs, band_masks) = self._build_soft_band_masks(backbone_input_dim)
        self.register_buffer("freqs", freqs)
        self.register_buffer("band_masks", band_masks)
        self.register_buffer("freq_band_weights", self._normalize_frequency_weights(band_masks))
        self.is_norm = False

    def _build_soft_band_masks(self, time_dim):
        freqs = torch.fft.rfftfreq(time_dim, d=1.0 / self.sample_rate)
        masks = []
        transition_hz = 1.0
        for (low, high) in self.band_ranges:
            mask = torch.zeros_like(freqs)
            plateau = (freqs >= low) & (freqs <= high)
            mask = torch.where(plateau, torch.ones_like(mask), mask)
            left = (freqs >= low - transition_hz) & (freqs < low)
            if left.any():
                left_phase = (freqs[left] - (low - transition_hz)) / transition_hz
                mask[left] = 0.5 - 0.5 * torch.cos(torch.pi * left_phase)
            right = (freqs > high) & (freqs <= high + transition_hz)
            if right.any():
                right_phase = (freqs[right] - high) / transition_hz
                mask[right] = 0.5 + 0.5 * torch.cos(torch.pi * right_phase)
            masks.append(mask)
        return (freqs, torch.stack(masks, dim=0))

    def _normalize_frequency_weights(self, masks):
        coverage = masks.sum(dim=0, keepdim=True)
        weights = masks / coverage.clamp_min(self.mask_eps)
        return torch.where(coverage > self.mask_eps, weights, torch.zeros_like(weights))

    def _reshape_sleep_if_needed(self, x, sleep_staging_replay=False):
        orig_shape = x.shape
        if orig_shape[-1] == 6000:
            if sleep_staging_replay:
                x = x.contiguous().view(orig_shape[0], orig_shape[1], 30, 200)
            else:
                x = x.contiguous().view(orig_shape[0] * orig_shape[1], orig_shape[2], 30, 200)
        return (x, orig_shape)

    def _resolve_forward_args(self, sleep_staging_replay=False, para_id=None):
        if (
            para_id is None
            and isinstance(sleep_staging_replay, int)
            and (not isinstance(sleep_staging_replay, bool))
        ):
            para_id = sleep_staging_replay
            sleep_staging_replay = False
        return (sleep_staging_replay, para_id)

    def _paradigm_index(self, para_id=None):
        if para_id is None:
            return int(self.current_paradigm_idx)
        if isinstance(para_id, torch.Tensor):
            if para_id.numel() == 0:
                return int(self.current_paradigm_idx)
            return int(para_id.detach().flatten()[0].item())
        if isinstance(para_id, (list, tuple)):
            if len(para_id) == 0:
                return int(self.current_paradigm_idx)
            return int(para_id[0])
        return int(para_id)

    def update_prototype(self, data):
        idx = int(self.current_paradigm_idx)
        if idx < 0 or idx >= self.max_paradigms:
            return
        (data, _) = self._reshape_sleep_if_needed(data.detach(), sleep_staging_replay=False)
        batch_mean = data.mean(dim=(0, 1, 2))
        with torch.no_grad():
            if not self.prototype_initialized[idx]:
                self.prototypes.data[idx].copy_(batch_mean)
                self.prototype_initialized[idx] = True
            else:
                current_proto = self.prototypes.data[idx]
                new_proto = self.ema_decay * current_proto + (1 - self.ema_decay) * batch_mean
                self.prototypes.data[idx].copy_(new_proto)

    def get_previous_prototypes(self, index):
        if index <= 0:
            return None
        return self.prototypes[:index]

    def get_global_stats(self, past_prototypes):
        if past_prototypes is None:
            return (None, None)
        past_protos = past_prototypes.view(-1)
        global_mean = past_protos.mean()
        global_std = past_protos.std()
        global_std = torch.clamp(global_std, min=self.std_eps)
        return (global_mean, global_std)

    def _time_domain_tan(self, x, paradigm_idx):
        past_prototypes = self.get_previous_prototypes(paradigm_idx)
        x_flat = x.contiguous().view(-1, self.backbone_input_dim)
        (global_mean, global_std) = self.get_global_stats(past_prototypes)
        if global_mean is None or global_std is None:
            return x_flat.view_as(x)
        new_mean_vec = x_flat.mean()
        new_std_vec = torch.clamp(x_flat.std(), min=self.std_eps)
        raw_gamma = self.gamma_per_paradigm[paradigm_idx]
        raw_beta = self.beta_per_paradigm[paradigm_idx]
        lambda_mean = torch.sigmoid(raw_gamma)
        lambda_std = torch.sigmoid(raw_beta)
        target_mean_vec = lambda_mean * global_mean + (1 - lambda_mean) * new_mean_vec
        target_std_vec = lambda_std * global_std + (1 - lambda_std) * new_std_vec
        target_std_vec = torch.clamp(target_std_vec, min=self.std_eps)
        current_mean = new_mean_vec
        current_std = torch.clamp(new_std_vec, min=self.std_eps)
        scale = target_std_vec / current_std
        shift = target_mean_vec - scale * current_mean
        x_norm = scale * x_flat + shift
        return x_norm.view_as(x)

    def _spectral_band_modulation(self, x, paradigm_idx):
        work_x = x.float()
        spectrum = torch.fft.rfft(work_x, n=self.backbone_input_dim, dim=-1)
        band_weights = self.freq_band_weights.to(device=x.device, dtype=work_x.dtype)
        band_gates = torch.tanh(self.band_gate_per_paradigm[paradigm_idx]).to(dtype=work_x.dtype)
        bin_gate = torch.einsum("b,bf->f", band_gates, band_weights)
        view_shape = (1,) * (spectrum.dim() - 1) + (spectrum.shape[-1],)
        residual_spectrum = spectrum * bin_gate.view(view_shape)
        residual = torch.fft.irfft(residual_spectrum, n=self.backbone_input_dim, dim=-1)
        strength = torch.tensor(self.spectral_strength, device=x.device, dtype=work_x.dtype)
        return (work_x + strength * residual).to(dtype=x.dtype)

    def forward(self, x, sleep_staging_replay=False, para_id=None):
        (sleep_staging_replay, para_id) = self._resolve_forward_args(sleep_staging_replay, para_id)
        paradigm_idx = self._paradigm_index(para_id)
        (x_view, orig_shape) = self._reshape_sleep_if_needed(
            x, sleep_staging_replay=sleep_staging_replay
        )
        x_norm = x_view
        x_norm = self._time_domain_tan(x_norm, paradigm_idx)
        x_norm = self._spectral_band_modulation(x_norm, paradigm_idx)
        return x_norm.contiguous().view(orig_shape)
