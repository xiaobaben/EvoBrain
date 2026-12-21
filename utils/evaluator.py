import numpy as np
import torch
from sklearn.metrics import (
    auc,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


class Evaluator:
    def __init__(self, params, data_loader):
        self.params = params
        self.data_loader = data_loader

    def _logits(self, model, classifier, data, para_id):
        device = next(model.parameters()).device
        x = data[0].to(device)
        kwargs = {"para_id": para_id} if para_id is not None else {}
        if self.params.foundation_model == "deeperbrain":
            kwargs["channel_location"] = data[2].to(device)
        logits = classifier(model.predict(x, **kwargs))
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite evaluation logits")
        return logits, data[1].reshape(-1).cpu().numpy()

    @torch.no_grad()
    def get_metrics_for_multiclass(self, model, classifier, para_id=None):
        model.eval()
        classifier.eval()
        truths, predictions = [], []
        for data in self.data_loader:
            logits, labels = self._logits(model, classifier, data, para_id)
            truths.append(labels)
            predictions.append(logits.argmax(dim=-1).reshape(-1).cpu().numpy())
        truths = np.concatenate(truths)
        predictions = np.concatenate(predictions)
        return (
            balanced_accuracy_score(truths, predictions),
            cohen_kappa_score(truths, predictions),
            f1_score(truths, predictions, average="weighted"),
            confusion_matrix(truths, predictions),
        )

    @torch.no_grad()
    def get_metrics_for_binaryclass(self, model, classifier, para_id=None):
        model.eval()
        classifier.eval()
        truths, scores = [], []
        for data in self.data_loader:
            logits, labels = self._logits(model, classifier, data, para_id)
            truths.append(labels)
            scores.append(torch.sigmoid(logits.reshape(-1)).cpu().numpy())
        truths = np.concatenate(truths)
        scores = np.concatenate(scores)
        predictions = (scores > 0.5).astype(int)
        precision, recall, _ = precision_recall_curve(truths, scores, pos_label=1)
        return (
            balanced_accuracy_score(truths, predictions),
            auc(recall, precision),
            roc_auc_score(truths, scores),
            confusion_matrix(truths, predictions),
        )
