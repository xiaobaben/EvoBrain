import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from foundation_models.deeperbrain import deeperbrain


class Classifier(nn.Module):
    def __init__(self, param, n_channels, duration, n_classes, classifier_type="all_patch_reps"):
        super().__init__()
        self.param = param
        self.n_channels = n_channels
        self.duration = duration
        self.n_classes = n_classes
        self.classifier_type = classifier_type
        self.classifier = self.initial_classifier(self.param.paradigm)

    def initial_classifier(self, paradigm):
        if paradigm == "sleep staging":
            classifier = nn.Sequential(
                nn.Linear(self.n_channels * self.duration * 200, 512),
                nn.GELU(),
                nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        d_model=512,
                        nhead=4,
                        dim_feedforward=2048,
                        batch_first=True,
                        activation=F.gelu,
                        norm_first=True,
                    ),
                    num_layers=1,
                ),
                nn.Linear(512, 256),
                nn.ELU(),
                nn.Dropout(self.param.dropout),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Dropout(self.param.dropout),
                nn.Linear(128, self.n_classes),
            )
            return classifier
        else:
            if self.n_classes != 2:
                classifier = nn.Sequential(
                    Rearrange("b c d -> b (c d)"),
                    nn.Linear(self.n_channels * self.duration * 200, self.duration * 200),
                    nn.ELU(),
                    nn.Dropout(self.param.dropout),
                    nn.Linear(self.duration * 200, 200),
                    nn.ELU(),
                    nn.Dropout(self.param.dropout),
                    nn.Linear(200, self.n_classes),
                )
            else:
                classifier = nn.Sequential(
                    Rearrange("b c d -> b (c d)"),
                    nn.Linear(self.n_channels * self.duration * 200, self.duration * 200),
                    nn.ELU(),
                    nn.Dropout(self.param.dropout),
                    nn.Linear(self.duration * 200, 200),
                    nn.ELU(),
                    nn.Dropout(self.param.dropout),
                    nn.Linear(200, self.n_classes - 1),
                    Rearrange("b 1 -> (b 1)"),
                )
            return classifier

    def forward(self, src):
        value = self.classifier(src)
        return value.reshape(-1, 1) if self.n_classes == 2 else value


class Model(nn.Module):
    def __init__(self, param, para_id, paradigm_prototypes):
        super().__init__()
        self.param = param
        self.paradigm_idx = para_id
        self.add_module("paradigm_prototypes", paradigm_prototypes)
        self.backbone = deeperbrain.DeeperBrain()
        if para_id == 0:
            map_location = next(paradigm_prototypes.parameters()).device
            self.backbone.load_state_dict(
                torch.load(param.weights_path, map_location=map_location, weights_only=True)
            )

    def update_prototype(self, data):
        self.paradigm_prototypes.update_prototype(data)

    def predict(self, src, channel_location=None, is_val=True, para_id=None):
        if para_id is not None:
            return self.forward(
                src, channel_location=channel_location, is_val=is_val, para_id=para_id
            )
        return self.forward(src, channel_location=channel_location, is_val=is_val)

    def _normalize_source(self, src, para_id=None, sleep_staging_replay=False, is_val=False):
        if is_val and (self.paradigm_idx if para_id is None else int(para_id)) == 0:
            return src
        if sleep_staging_replay:
            src_normalized = self.paradigm_prototypes(
                src, sleep_staging_replay=True, para_id=para_id
            )
        elif para_id is not None:
            src_normalized = self.paradigm_prototypes(src, para_id=para_id)
        else:
            src_normalized = self.paradigm_prototypes(src)
        if (
            is_val
            and para_id is None
            and (not sleep_staging_replay)
            and (self.param.dataset == self.param.unseen_paradigm_flow[0])
        ):
            src_normalized = src
        return src_normalized

    def _forward_backbone(self, src, channel_location, is_replay=False, sleep_staging_replay=False):
        if sleep_staging_replay:
            (batch_size, channels, _) = src.shape
            src = src.contiguous().view(batch_size, channels, 30, 200)
            if is_replay:
                return self.backbone(src, channel_location, is_replay=True)
            return self.backbone(src, channel_location)
        if self.param.paradigm == "sleep staging" and src.dim() == 4 and (src.shape[-1] == 6000):
            (batch_size, seq_len, channels, _) = src.shape
            src = src.contiguous().view(batch_size * seq_len, channels, 30, 200)
            repeated_channel_location = channel_location.repeat(seq_len, 1, 1)
            if is_replay:
                (feats, layer_feats) = self.backbone(src, repeated_channel_location, is_replay=True)
                feats = feats.contiguous().view(batch_size, seq_len, -1)
                return (feats, layer_feats)
            feats = self.backbone(src, repeated_channel_location)
            feats = feats.contiguous().view(batch_size, seq_len, -1)
            return feats
        if is_replay:
            return self.backbone(src, channel_location, is_replay=True)
        return self.backbone(src, channel_location)

    def extract_features(
        self,
        src,
        channel_location,
        is_val=False,
        is_replay=False,
        para_id=None,
        sleep_staging_replay=False,
    ):
        src_normalized = self._normalize_source(
            src, para_id=para_id, sleep_staging_replay=sleep_staging_replay, is_val=is_val
        )
        return self._forward_backbone(
            src_normalized,
            channel_location,
            is_replay=is_replay,
            sleep_staging_replay=sleep_staging_replay,
        )

    def forward(
        self,
        src,
        channel_location=None,
        replayed_channel_location=None,
        epoch=None,
        is_val=False,
        is_replay=False,
        replay_x=None,
        replay_paradigm=None,
        replay_id=None,
        para_id=None,
    ):
        if not is_replay:
            return self.extract_features(
                src, channel_location, is_val=is_val, is_replay=False, para_id=para_id
            )
        (current_features, current_layer_features) = self.extract_features(
            src, channel_location, is_val=False, is_replay=True, para_id=para_id
        )
        replay_is_sleep = replay_paradigm == "sleep staging"
        (replay_student_features, replay_student_layer_features) = self.extract_features(
            replay_x,
            replayed_channel_location,
            is_val=False,
            is_replay=True,
            para_id=replay_id,
            sleep_staging_replay=replay_is_sleep,
        )
        return (
            current_features,
            current_layer_features,
            replay_student_features,
            replay_student_layer_features,
        )
