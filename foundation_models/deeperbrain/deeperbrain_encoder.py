from typing import Optional
import torch
import torch.nn as nn
from torch import Tensor
import copy


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src: Tensor,
        is_replay: bool = False,
        mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: Optional[bool] = None,
    ):
        output = src
        if not is_replay:
            for mod in self.layers:
                output = mod(output, src_mask=mask)
            if self.norm is not None:
                output = self.norm(output)
            return output
        else:
            layer_outputs = []
            for mod in self.layers:
                output = mod(output, src_mask=mask)
                layer_outputs.append(output)
            if self.norm is not None:
                output = self.norm(output)
            layer_outputs = torch.stack(layer_outputs, dim=0)
            return (output, layer_outputs)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])
