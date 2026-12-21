import torch
import torch.nn as nn
import torch.nn.functional as F
from foundation_models.eegmamba.mixer_seq_simple import MixerModel
from torch.nn.modules import TransformerEncoderLayer, TransformerEncoder
from einops import rearrange
from dataclasses import dataclass, field


@dataclass
class MambaConfig:
    d_model: int = 200
    d_intermediate: int = 0
    n_layer: int = 12
    ssm_cfg: dict = field(default_factory=dict)
    attn_layer_idx: list = field(default_factory=list)
    attn_cfg: dict = field(default_factory=dict)
    rms_norm: bool = True
    residual_in_fp32: bool = True
    fused_add_norm: bool = True


class EEGMamba(nn.Module):
    def __init__(self, in_dim, out_dim, d_model, dim_feedforward, seq_len, n_layer, nhead):
        super().__init__()
        self.patch_embedding = PatchEmbedding(in_dim, out_dim, d_model, seq_len)
        config = MambaConfig()
        config.ssm_cfg = {"layer": "Mamba2", "headdim": 50, "d_state": 64}
        self.encoder = MixerModel(
            d_model=config.d_model,
            n_layer=config.n_layer,
            d_intermediate=config.d_intermediate,
            ssm_cfg=config.ssm_cfg,
            attn_layer_idx=config.attn_layer_idx,
            attn_cfg=config.attn_cfg,
            rms_norm=config.rms_norm,
            initializer_cfg=None,
            fused_add_norm=config.fused_add_norm,
            residual_in_fp32=config.residual_in_fp32,
        )
        self.proj_out = nn.Sequential(nn.Linear(d_model, out_dim))
        self.apply(_weights_init)

    def forward(self, x, is_replay=False, is_val=False, mask=None):
        (bz, ch_num, seq_len, patch_size) = x.shape
        hidden_states = self.patch_embedding(x, mask=mask)
        if is_val:
            return hidden_states
        if not is_replay:
            hidden_states = rearrange(hidden_states, "b c l d -> b (c l) d")
            hidden_states = self.encoder(hidden_states)
            hidden_states = rearrange(hidden_states, "b (c l) d -> b c l d", l=seq_len)
            out = self.proj_out(hidden_states)
            return out
        else:
            hidden_states = rearrange(hidden_states, "b c l d -> b (c l) d")
            (hidden_states, layer_feats) = self.encoder(hidden_states, is_replay=is_replay)
            hidden_states = rearrange(hidden_states, "b (c l) d -> b c l d", l=seq_len)
            layer_feats = rearrange(layer_feats, "l b (c d) t -> l b c d t", c=ch_num)
            out = self.proj_out(hidden_states)
            return (out, layer_feats)


class PatchEmbedding(nn.Module):
    def __init__(self, in_dim, out_dim, d_model, seq_len):
        super().__init__()
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=(7, 7),
                stride=(1, 1),
                padding=(3, 3),
                groups=d_model,
                bias=False,
            )
        )
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)
        self.proj_in = nn.Sequential(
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
        )
        self.spectral_proj = nn.Sequential(nn.Linear(101, d_model, bias=False), nn.Dropout(0.1))

    def forward(self, x, mask=None):
        (bz, ch_num, patch_num, patch_size) = x.shape
        if mask == None:
            mask_x = x
        else:
            mask_x = x.clone()
            mask_x[mask == 1] = self.mask_encoding
        mask_x = rearrange(mask_x, "b c l d -> b d c l")
        time_x = rearrange(mask_x, "b d c l -> b (c l) d").unsqueeze(1)
        time_emb = self.proj_in(time_x)
        time_emb = (
            time_emb.permute(0, 2, 1, 3).contiguous().view(bz, ch_num, patch_num, self.d_model)
        )
        freq_x = rearrange(mask_x, "b d c l -> b c l d")
        spectral = torch.fft.rfft(freq_x, dim=-1, norm="forward")
        spectral = torch.abs(spectral)
        spectral_emb = self.spectral_proj(spectral)
        patch_emb = time_emb + spectral_emb
        positional_embedding = self.positional_encoding(patch_emb.permute(0, 3, 1, 2))
        positional_embedding = positional_embedding.permute(0, 2, 3, 1)
        patch_emb = patch_emb + positional_embedding
        return patch_emb


def _weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
