"""Train EvoBrain on a six-task sequence from the main paper."""

import argparse
import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"
BACKBONES = ("cbramod", "eegmamba", "csbrain", "deeperbrain")
ORDERS = {
    1: ["ISRUC", "Physionet-MI", "FACED", "BCIC2020-3", "Mumtaz", "BCIC-IV-2a"],
    2: ["ISRUC", "BCIC-IV-2a", "Mumtaz", "Physionet-MI", "FACED", "BCIC2020-3"],
    3: ["ISRUC", "Physionet-MI", "BCIC-IV-2a", "BCIC2020-3", "FACED", "Mumtaz"],
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BACKBONES, default="cbramod")
    parser.add_argument("--order", type=int, choices=ORDERS, default=1)
    parser.add_argument("--seed", type=int, default=432)
    parser.add_argument("--cuda", type=int, default=0, help="Visible CUDA device index")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--weights-dir", default=str(ROOT / "pretrained_weights"))
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--dry-run", action="store_true", help="Print configuration and exit")
    args = parser.parse_args(argv)
    settings = json.loads((CONFIGS / "training.json").read_text(encoding="utf-8"))
    settings.update(json.loads((CONFIGS / f"{args.backbone}.json").read_text(encoding="utf-8")))
    params = argparse.Namespace(**vars(args), **settings)
    params.foundation_model = args.backbone
    params.unseen_paradigm_flow = ORDERS[args.order]
    params.weights_path = str(Path(args.weights_dir) / params.checkpoint)
    name = f"{args.backbone}_order{args.order}_seed{args.seed}"
    params.model_dir = str(Path(args.output_dir) / name / "checkpoints")
    return params


def record(metrics, dataset, after):
    names = (
        ("bacc", "pr_auc", "roc_auc") if dataset == "Mumtaz" else ("bacc", "kappa", "weighted_f1")
    )
    values = {name: float(value) for name, value in zip(names, metrics[:3])}
    values["confusion_matrix"] = metrics[3].tolist()
    return {"after_task": after, "metrics": values}


def relative_drop(initial, final):
    return (initial - final) / initial if initial else None


def summarize(evaluations):
    tasks = {}
    for name, rows in evaluations.items():
        initial, final = rows[0]["metrics"], rows[-1]["metrics"]
        tasks[name] = {
            "initial": initial,
            "final": final,
            "evaluations": rows,
            "rfr": relative_drop(initial["bacc"], final["bacc"]),
        }
    initial = sum(t["initial"]["bacc"] for t in tasks.values()) / len(tasks)
    final = sum(t["final"]["bacc"] for t in tasks.values()) / len(tasks)
    return {
        "tasks": tasks,
        "mean_initial_bacc": initial,
        "mean_final_bacc": final,
        "rfr": relative_drop(initial, final),
        "rfr_definition": "(mean_initial_bacc - mean_final_bacc) / mean_initial_bacc",
    }


def run(params, device):
    import torch
    from datasets.loader import make_loaders
    from paradigm_model.prototype import ParadigmPrototypes
    from trainer.continual import Trainer, checkpoint, evaluate
    from utils.util import dataset_info, fix_randomness

    fix_randomness(params.seed)
    adapter = importlib.import_module(
        f"foundation_models.{params.backbone}.{params.backbone}_paradigm_model"
    )
    run_dir = Path(params.model_dir).parent
    run_dir.mkdir(parents=True, exist_ok=False)
    Path(params.model_dir).mkdir()
    (run_dir / "run_config.json").write_text(json.dumps(vars(params), indent=2), encoding="utf-8")
    prototypes = ParadigmPrototypes(params).to(device)
    evaluations, test_loaders, history = {}, {}, []

    def make_head():
        info = dataset_info[params.dataset]
        return adapter.Classifier(
            params, info["num_channels"], info["duration"], info["num_classes"]
        ).to(device)

    for stage, name in enumerate(params.unseen_paradigm_flow):
        params.current_idx = stage
        params.dataset = name
        params.paradigm = dataset_info[name]["paradigm"]
        params.batch_size = params.batch_sizes.get(name, params.batch_sizes["other"])
        prototypes.current_paradigm_idx = stage
        loaders = make_loaders(params)
        if not len(loaders["train"]):
            raise ValueError(f"{name} needs at least one full training batch")
        model = adapter.Model(params, stage, prototypes).to(device)
        if stage:
            model.load_state_dict(
                torch.load(
                    checkpoint(params, stage - 1, "model"), map_location=device, weights_only=True
                )
            )
        metrics = Trainer(params, model, make_head()).fit(loaders, history)
        evaluations[name] = [record(metrics, name, name)]
        history.append(loaders["train"].dataset)
        test_loaders[name] = loaders["test"]

        for index, previous in enumerate(params.unseen_paradigm_flow[:stage]):
            params.dataset = previous
            params.paradigm = dataset_info[previous]["paradigm"]
            prototypes.current_paradigm_idx = index
            head = make_head()
            head.load_state_dict(
                torch.load(
                    checkpoint(params, index, "head"), map_location=device, weights_only=True
                )
            )
            metrics = evaluate(params, test_loaders[previous], model, head, index)
            evaluations[previous].append(record(metrics, previous, name))
            del head
        params.dataset = name
        params.paradigm = dataset_info[name]["paradigm"]
        prototypes.current_paradigm_idx = stage
        results = summarize(evaluations)
        (run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        del model
    return results


def main():
    params = parse_args()
    if params.dry_run:
        print(json.dumps(vars(params), indent=2))
        return

    import torch

    required = [Path(params.weights_path)]
    for name in params.unseen_paradigm_flow:
        root = Path(params.data_dir) / name
        if name == "ISRUC" and not (root / "data.mdb").is_file() and (root / "seq").is_dir():
            required.append(root / "labels")
        else:
            required.append(root / "data.mdb")
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit("Missing inputs\n  " + "\n  ".join(missing))
    if not torch.cuda.is_available():
        raise SystemExit("Training requires a CUDA-enabled PyTorch environment.")
    torch.cuda.set_device(params.cuda)
    results = run(params, torch.device(f"cuda:{params.cuda}"))
    print(f"Final mean B-ACC {results['mean_final_bacc']:.5f}  RFR {results['rfr']}")


if __name__ == "__main__":
    main()
