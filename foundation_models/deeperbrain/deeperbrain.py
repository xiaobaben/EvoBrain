import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from foundation_models.deeperbrain.deeperbrain_encoder import TransformerEncoder


class PatchEmbedding(nn.Module):
    def __init__(self, patch_length=200, d_model=200):
        super().__init__()
        self.patch_length = patch_length
        self.d_model = d_model
        self.mask_encoding = torch.zeros(patch_length)
        self.time_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=25,
                kernel_size=(1, 49),
                stride=(1, 25),
                padding=(0, 24),
                bias=False,
            ),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            nn.Conv2d(
                in_channels=25,
                out_channels=25,
                kernel_size=(1, 3),
                stride=(1, 1),
                padding=(0, 1),
                bias=False,
            ),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            nn.Conv2d(
                in_channels=25,
                out_channels=25,
                kernel_size=(1, 3),
                stride=(1, 1),
                padding=(0, 1),
                bias=False,
            ),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        (B, C, S, P) = x.shape
        assert P == self.patch_length, f"Expected patch length {self.patch_length}, got {P}"
        if mask is not None:
            x_masked = x.clone()
            x_masked[mask.bool()] = self.mask_encoding.to(x.device)
        else:
            x_masked = x
        x_flat = x_masked.view(B, 1, C * S, P)
        x_time = self.time_conv(x_flat)
        x_time = x_time.permute(0, 2, 1, 3).contiguous()
        x = x_time.view(B, C, S, -1)
        return x


class ChannelPositionEncoding(nn.Module):
    def __init__(self, d_model: int = 200):
        super().__init__()
        self.d_model = d_model
        self.distance_scale = nn.Parameter(torch.tensor(0.05))
        self.feature_proj = nn.Linear(3, d_model)

    def forward(self, x: torch.Tensor, ch_pos: torch.Tensor) -> torch.Tensor:
        (B, C, S, D) = x.shape
        diff = ch_pos.unsqueeze(2) - ch_pos.unsqueeze(1)
        distances = torch.norm(diff, dim=-1)
        scale = F.softplus(self.distance_scale) + 1e-06
        kernel = torch.exp(-distances / scale)
        kernel = kernel / (kernel.sum(dim=-1, keepdim=True) + 1e-08)
        smoothed_pos = torch.bmm(kernel, ch_pos)
        spatial_enc = self.feature_proj(smoothed_pos)
        return x + spatial_enc.unsqueeze(2)


class TimePositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 200, num_freqs: int = 16, num_decays: int = 16):
        super().__init__()
        self.d_model = d_model
        log_min = torch.log10(torch.tensor(0.01))
        log_max = torch.log10(torch.tensor(0.5))
        freqs = torch.logspace(log_min, log_max, steps=num_freqs)
        self.register_buffer("freqs", freqs)
        decays = torch.logspace(-2, 0, steps=num_decays)
        self.register_buffer("decays", decays)
        feature_dim = num_freqs * 2 + num_decays
        self.proj = nn.Linear(feature_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (B, C, S, D) = x.shape
        device = x.device
        t = torch.arange(1, S + 1, device=device).float()
        osc_components = []
        for f in self.freqs:
            phase = 2 * torch.pi * f * t
            osc_components.append(torch.sin(phase))
            osc_components.append(torch.cos(phase))
        osc = torch.stack(osc_components, dim=-1)
        dec_components = []
        for d in self.decays:
            dec_components.append(torch.exp(-d * t))
        dec = torch.stack(dec_components, dim=-1)
        temporal_features = torch.cat([osc, dec], dim=-1)
        pos_embedding = self.proj(temporal_features)
        pos_embedding = pos_embedding.view(1, 1, S, D).expand(B, C, S, D)
        return x + pos_embedding


class DeeperBrain(nn.Module):
    def __init__(self, patch_length=200, d_model=200, nhead=8, num_layers=12, dim_feedforward=800):
        super().__init__()
        self.patch_embedding = PatchEmbedding(patch_length, d_model)
        self.channel_pos_emb = ChannelPositionEncoding(d_model)
        self.time_pos_emb = TimePositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            norm_first=True,
            activation=F.gelu,
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.reconstruction = nn.Linear(d_model, patch_length)
        self.ns_predictor = nn.Linear(d_model, 19)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            init.xavier_uniform_(m.weight)
            if m.bias is not None:
                init.constant_(m.bias, 0)
        elif isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                init.constant_(m.bias, 0)
        elif isinstance(m, nn.MultiheadAttention):
            for param in [m.in_proj_weight, m.out_proj.weight]:
                if param is not None:
                    init.xavier_uniform_(param)
            for param in [m.in_proj_bias, m.out_proj.bias]:
                if param is not None:
                    init.constant_(param, 0)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            init.constant_(m.weight, 1.0)
            if m.bias is not None:
                init.constant_(m.bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        ch_pos: torch.Tensor = None,
        mask: torch.Tensor = None,
        pretrain: bool = False,
        is_replay: bool = False,
        is_val: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (B, C, S, P) = x.shape
        x = self.patch_embedding(x, mask)
        x = self.time_pos_emb(x)
        x = x.contiguous().view(B, C * S, -1)
        if not is_replay:
            x = self.transformer(x)
            return x
        else:
            (x, layer_feats) = self.transformer(x, is_replay=is_replay)
            return (x, layer_feats)
