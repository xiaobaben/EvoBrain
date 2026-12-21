"""One optimizer and one cache of frozen historical teachers per stage."""

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from datasets.loader import channel_locations
from trainer.losses import gate_affinity, relation_retain_loss, transfer_alignment_loss
from trainer.replay_loader import sample_replay
from utils.evaluator import Evaluator
from utils.util import channel_duration_pooling, dataset_info


def checkpoint(params, index, component):
    name = params.unseen_paradigm_flow[index]
    return Path(params.model_dir) / f"{index + 1:02d}_{name}_{component}.pth"


def evaluate(params, loader, model, head, index=None):
    evaluator = Evaluator(params, loader)
    if dataset_info[params.dataset]["num_classes"] == 2:
        return evaluator.get_metrics_for_binaryclass(model, head, para_id=index)
    return evaluator.get_metrics_for_multiclass(model, head, para_id=index)


class Trainer:
    def __init__(self, params, model, head):
        self.params = params
        self.model = model
        self.head = head
        self.device = next(model.parameters()).device
        self.prototypes = model.paradigm_prototypes
        self.teachers = {}
        self.binary = dataset_info[params.dataset]["num_classes"] == 2
        self.criterion = (
            nn.BCEWithLogitsLoss()
            if self.binary
            else nn.CrossEntropyLoss(label_smoothing=params.label_smoothing)
        )
        model.backbone.requires_grad_(True)
        # Pretrained backbones differ in their sensitivity to the learning rate.
        # We recommend 2e-6 for most backbones and tasks. When tuning, try 1e-6 to 5e-5.
        # Too high a rate can increase forgetting, while too low a rate can limit
        # adaptation to new tasks.
        backbone_lr = params.backbone_lr
        if params.foundation_model == "deeperbrain" and params.dataset == "ISRUC":
            backbone_lr = params.isruc_backbone_lr
        self.optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": backbone_lr},
                {"params": self.prototypes.parameters(), "lr": params.prototype_lr},
                {"params": head.parameters(), "lr": params.classifier_lr},
            ],
            weight_decay=params.weight_decay,
            betas=tuple(params.betas),
        )
        self.frozen = [i for i in range(self.prototypes.max_paradigms) if i != params.current_idx]

    def teacher(self, index):
        if index not in self.teachers:
            teacher = type(self.model)(self.params, index, copy.deepcopy(self.prototypes)).to(
                self.device
            )
            state = torch.load(
                checkpoint(self.params, index, "model"), map_location=self.device, weights_only=True
            )
            teacher.load_state_dict(state)
            self.teachers[index] = teacher.eval().requires_grad_(False)
        return self.teachers[index]

    def replay_forward(self, x, history, inputs):
        params = self.params
        replay, index = sample_replay(history, x.shape[0])
        replay = replay.to(self.device)
        name = params.unseen_paradigm_flow[index]
        paradigm = dataset_info[name]["paradigm"]
        teacher_inputs = {}
        if params.foundation_model == "csbrain":
            inputs["replay_dataset"] = name
            teacher_inputs["dataset"] = name
        else:
            inputs["replay_paradigm"] = paradigm
        if params.foundation_model == "deeperbrain":
            coords = channel_locations(name, x.shape[0]).to(self.device)
            inputs["replayed_channel_location"] = coords
            teacher_inputs["channel_location"] = coords

        features, current, _, student = self.model(
            x, is_replay=True, replay_x=replay, replay_id=index, **inputs
        )
        teacher = self.teacher(index)
        with torch.no_grad():
            _, target = teacher.extract_features(
                replay,
                is_replay=True,
                para_id=index,
                sleep_staging_replay=paradigm == "sleep staging",
                **teacher_inputs,
            )

        current = channel_duration_pooling(current, params.paradigm)
        student = channel_duration_pooling(student)
        target = channel_duration_pooling(target)
        retain = relation_retain_loss(student, target)
        transfer = transfer_alignment_loss(current, target, cov_weight=params.transfer_cov_w)
        affinity = gate_affinity(self.prototypes, params.current_idx, index)
        loss = params.lambda_retain * retain + (1 - params.lambda_retain) * affinity * transfer
        return features, loss

    def train_batch(self, data, history, epoch):
        params = self.params
        self.optimizer.zero_grad()
        x, y = data[0].to(self.device), data[1].to(self.device)
        inputs = {"epoch": epoch}
        if params.foundation_model == "deeperbrain":
            inputs["channel_location"] = data[2].to(self.device)
        if epoch == 0:
            # Use the first four examples of each shuffled batch in the first epoch.
            self.prototypes.update_prototype(x[:4].detach())
        if history:
            features, replay_loss = self.replay_forward(x, history, inputs)
        else:
            features = self.model(x, **inputs)

        pred = self.head(features)
        if self.binary:
            y = y.float().reshape_as(pred)
        elif params.paradigm == "sleep staging":
            pred = pred.transpose(1, 2)
        loss = self.criterion(pred, y)
        if history:
            loss = params.lambda_ce * loss + (1 - params.lambda_ce) * replay_loss
        loss.backward()
        if params.clip_value > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), params.clip_value)
            nn.utils.clip_grad_norm_(self.head.parameters(), params.clip_value)

        # AdamW can update inactive rows through weight decay. Restore them after the step.
        gates = (
            self.prototypes.gamma_per_paradigm,
            self.prototypes.beta_per_paradigm,
            self.prototypes.band_gate_per_paradigm,
        )
        saved = [gate[self.frozen].detach().clone() for gate in gates]
        self.optimizer.step()
        with torch.no_grad():
            for gate, value in zip(gates, saved):
                gate[self.frozen] = value
        return loss.detach().cpu().numpy()

    def fit(self, loaders, history):
        params = self.params
        best_acc = float("-inf")
        best_epoch = params.epochs
        best = None
        for epoch in range(params.epochs):
            self.model.train()
            self.head.train()
            batches = tqdm(
                loaders["train"],
                desc=f"{params.dataset} {epoch + 1}/{params.epochs}",
                mininterval=10,
            )
            losses = [self.train_batch(batch, history, epoch) for batch in batches]
            acc = evaluate(params, loaders["val"], self.model, self.head)[0]
            print(f"Epoch {epoch + 1}  loss {np.mean(losses):.5f}  validation B-ACC {acc:.5f}")
            if acc > best_acc:
                best_acc = acc
                best_epoch = epoch + 1
                best = copy.deepcopy((self.model.state_dict(), self.head.state_dict()))

        if best is not None:
            self.model.load_state_dict(best[0])
            self.head.load_state_dict(best[1])
        metrics = evaluate(params, loaders["test"], self.model, self.head)
        torch.save(self.model.state_dict(), checkpoint(params, params.current_idx, "model"))
        torch.save(self.head.state_dict(), checkpoint(params, params.current_idx, "head"))
        print(f"{params.dataset}  selected epoch {best_epoch}  test B-ACC {metrics[0]:.5f}")
        return metrics
