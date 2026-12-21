<p align="center">
  <img src="assets/evobrain_wordmark.svg" width="394" alt="EvoBrain">
</p>

<h2 align="center">Continual Learning of EEG Foundation Models<br>Across Heterogeneous BCI Tasks</h2>

<p align="center">
  <a href="https://openreview.net/forum?id=n6UYUuQcyI"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-087D72?style=for-the-badge&amp;labelColor=1E386B" alt="ICLR 2027 Accepted"></a>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=n6UYUuQcyI"><b>📄 Paper</b></a>
  &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2606.01767">arXiv</a>
  &nbsp;·&nbsp; <a href="#quickstart">🚀 Quickstart</a>
  &nbsp;·&nbsp; <a href="#weights">Weights</a>
  &nbsp;·&nbsp; <a href="#datasets">Datasets</a>
  &nbsp;·&nbsp; <a href="#training">Training</a>
  &nbsp;·&nbsp; <a href="#citation">📚 Citation</a>
</p>

<p align="center">
  <img src="assets/intro.png" width="94%" alt="Separate fine-tuning produces one EEG model per task. EvoBrain updates a shared backbone as tasks arrive and retains a classifier for each task.">
</p>

<p align="center">
  <b>EvoBrain</b> adapts a single pretrained EEG backbone to six BCI tasks in sequence. After learning each new task, the model revisits the earlier tasks to measure how well it retains what it learned.
</p>

## 🧠 Overview

EvoBrain starts with sleep staging and continues across motor imagery, emotion recognition, imagined speech and depression classification. The six datasets differ in channel layout, recording length and label space. Each task has its own classifier, while two components guide updates to the shared backbone.

- **Neuro-Spectral Task Normalization (NSN)** uses task prototypes and frequency-band gates to adapt to changes in EEG signal statistics.
- **Response-Affinity Distillation (RAD)** compares the current model with frozen earlier models on replayed EEG samples to preserve relationships between responses and transfer information across tasks.

| Backbones | Datasets | Task orders | Evaluations per order |
|:---:|:---:|:---:|:---:|
| [4](#weights) | [6](#datasets) | [3](#training) | [21](#evaluation) |

<h2 id="quickstart">🚀 Quickstart</h2>

### 1. Set up the environment

Use Python 3.10 on Linux with a CUDA-enabled installation of PyTorch. Install PyTorch for your GPU first.

```bash
git clone https://github.com/xiaobaben/EvoBrain.git
cd EvoBrain
python -m pip install -r requirements.txt
mkdir -p pretrained_weights
python main.py --backbone cbramod --order 1 --dry-run
```

The dry run prints the resolved configuration, including the data and checkpoint paths. You can run it before downloading any files. Training uses one CUDA device.

<details>
<summary>Reference environment and optional EEGMamba dependencies</summary>

The reference environment for CBraMod, CSBrain and DeeperBrain used Python 3.10.20 and PyTorch `2.12.0.dev20260311+cu128`.

EEGMamba also requires Mamba2, causal-conv1d and Triton with compatible PyTorch and CUDA builds. Install the compiled extensions in a separate environment and check that the adapter imports.

```bash
python -m pip install --no-build-isolation -r requirements-eegmamba.txt
python -c "from foundation_models.eegmamba.eegmamba import EEGMamba"
```

</details>

<h3 id="weights">2. Download a pretrained backbone</h3>

Save the selected checkpoint under `pretrained_weights/` at the repository root using the exact filename below. The files are not included in this repository.

| Backbone | Download | Local path |
|---|---|---|
| CBraMod | [Hugging Face](https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth) | `pretrained_weights/cbramod_pretrained_weights.pth` |
| CSBrain | [Google Drive](https://drive.google.com/file/d/1Z67je1HQhClyG9XER_zJzFMAKSVNmnF0/view?usp=sharing) | `pretrained_weights/CSBrain.pth` |
| EEGMamba | [Hugging Face](https://huggingface.co/weighting666/EEGMamba/resolve/main/pretrained_EEGMamba.pth) | `pretrained_weights/pretrained_EEGMamba.pth` |
| DeeperBrain | Local checkpoint only | `pretrained_weights/DeeperBrain.pth` |

- **CBraMod** — Rename the downloaded `pretrained_weights.pth` to `cbramod_pretrained_weights.pth`.
- **CSBrain** — Choose the pretrained file from the [authors' `pth/` folder](https://github.com/yuchen2199/CSBrain).

Use `--weights-dir` to change the parent directory. Each [backbone config](configs/) specifies the filename in `checkpoint`. The dry run prints the resolved `weights_path`.

CSBrain strips the `module.` prefix and loads entries with matching names and shapes. Inspect the reported match count. The other adapters load their pretrained state dictionaries strictly.

<h3 id="datasets">3. Prepare the six datasets</h3>

Run the following commands from the repository root. Replace each example input path with your local copy. Use trusted sources for the pickle and LMDB files.

```bash
python datasets/isruc_processing.py        --raw-dir /path/to/ISRUC/group1
python datasets/physionet_mi_processing.py --raw-dir /path/to/EEGMMIDB/files
python datasets/faced_processing.py        --raw-dir /path/to/FACED/Processed_data
python datasets/bcic2020_3_processing.py   --raw-dir /path/to/imagined_speech/mat
python datasets/mumtaz_processing.py       --raw-dir /path/to/Mumtaz2016/files
python datasets/bcic_iv_2a_processing.py   --raw-dir /path/to/BCICIV2a/data_mat
```

Each script writes `data/<dataset>/data.mdb`. The training entry point uses the same directory by default. Pass the same `--data-dir` to both commands to use another location. Choose a fresh destination when rebuilding a dataset.

| Dataset | Expected input under `--raw-dir` |
|---|---|
| [ISRUC](datasets/isruc_processing.py) | Subjects 1–100, e.g. `1/1.rec` or `1/1.edf` and first-scorer labels `1/1_1.txt` |
| [Physionet-MI](datasets/physionet_mi_processing.py) | `S001/S001R04.edf` through subject 109, runs 04, 06, 08, 10, 12 and 14 |
| [FACED](datasets/faced_processing.py) | `sub000.pkl` through `sub122.pkl` from the provider's processed release |
| [BCIC2020-3](datasets/bcic2020_3_processing.py) | `Training set/`, `Validation set/` and `Test set/` with `Data_Sample01.mat` through `Data_Sample15.mat`, plus `Track3_Answer Sheet_Test.xlsx` |
| [Mumtaz](datasets/mumtaz_processing.py) | 58 control and 62 MDD resting-state `.edf` files (eyes open and eyes closed) |
| [BCIC-IV-2a](datasets/bcic_iv_2a_processing.py) | MATLAB sessions `A01E.mat`, `A01T.mat` through `A09E.mat`, `A09T.mat` with trial labels |

<details>
<summary>Data layout, signal shapes and reference split sizes</summary>

```text
data/
  ISRUC/data.mdb
  Physionet-MI/data.mdb
  FACED/data.mdb
  BCIC2020-3/data.mdb
  Mumtaz/data.mdb
  BCIC-IV-2a/data.mdb
```

Each store contains a pickled `__keys__` dictionary with `train`, `val` and `test` lists. Keys such as `train-000000` identify records with `sample` and `label` fields. All signals use 200 Hz. The reference splits have the following sizes.

| Directory | Signal shape | Labels | Train | Validation | Test |
|---|---|---|---:|---:|---:|
| ISRUC | `(20, 6, 6000)` | 0–4 | 3,559 | 468 | 435 |
| Physionet-MI | `(64, 4, 200)` | 0–3 | 6,300 | 1,734 | 1,803 |
| FACED | `(32, 10, 200)` | 0–8 | 6,720 | 1,680 | 1,932 |
| BCIC2020-3 | `(64, 3, 200)` | 0–4 | 4,500 | 750 | 750 |
| Mumtaz | `(19, 5, 200)` | 0 (control), 1 (MDD) | 4,891 | 1,041 | 1,211 |
| BCIC-IV-2a | `(22, 4, 200)` | 0–3 | 2,784 | 1,152 | 1,152 |

ISRUC uses 20 consecutive 30-second epochs per sequence and a label vector of shape `(20,)`. Subjects 1–80, 81–90 and 91–100 form the training, validation and test splits. The script uses channels at positions 3–8, a 0.3–35 Hz band-pass and a 50 Hz notch. Raw recordings produce chronological sequences within each subject. To convert existing paired `seq/` and `labels/` folders in their original directory order, point `--raw-dir` to their parent. The loader also reads the paired format directly.

The [loader](datasets/loader.py) preserves the ISRUC signal scale and divides other signals by 100. CSBrain takes the first 30 FACED channels. For BCIC-IV-2a the subject splits are 1–5, 6–7 and 8–9. Training shuffles records and drops the last incomplete batch. Evaluation keeps partial batches and follows split order except for Mumtaz, where it shuffles records.

</details>

<h3 id="training">4. Train and evaluate</h3>

```bash
python main.py --backbone cbramod --order 1 --seed 432 --cuda 0 \
  --data-dir data --weights-dir pretrained_weights --output-dir runs
```

The Order 1 runs used seeds `432` for CBraMod, `963` for CSBrain and `4321` for DeeperBrain.

The order numbers follow the main paper. The directory spelling of PhysioNet-MI is `Physionet-MI`.

| Order | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 1 | ISRUC | Physionet-MI | FACED | BCIC2020-3 | Mumtaz | BCIC-IV-2a |
| 2 | ISRUC | BCIC-IV-2a | Mumtaz | Physionet-MI | FACED | BCIC2020-3 |
| 3 | ISRUC | Physionet-MI | BCIC-IV-2a | BCIC2020-3 | FACED | Mumtaz |

[Shared settings](configs/training.json) specify 20 epochs per task, training batches of 16 ISRUC sequences or 32 examples for the other tasks, and AdamW with separate learning rates for the backbone, NSN parameters (1e-3) and classifier (5e-4).

### Backbone learning rates

Pretrained backbones differ in their sensitivity to the learning rate. We recommend `2e-6` as a starting point for most backbones and tasks. When tuning, try rates from `1e-6` to `5e-5`. A rate that is too high can increase forgetting on earlier tasks, while a rate that is too low can limit adaptation to new tasks.

| Backbone argument | Default base rate | Default ISRUC rate | Config |
|---|---:|---:|---|
| `cbramod` | 2e-6 | 2e-6 | [CBraMod](configs/cbramod.json) |
| `eegmamba` | 2e-6 | 2e-6 | [EEGMamba](configs/eegmamba.json) |
| `csbrain` | 1e-5 | 1e-5 | [CSBrain](configs/csbrain.json) |
| `deeperbrain` | 2e-6 | 5e-5 | [DeeperBrain](configs/deeperbrain.json) |

The supplied configs apply these rates automatically. Set `backbone_lr` in each backbone's JSON file to change the base rate. DeeperBrain uses `isruc_backbone_lr` only for ISRUC and `backbone_lr` for the other five tasks.

<h2 id="evaluation">📊 Evaluation and outputs</h2>

The run directory is `runs/<backbone>_order<order>_seed<seed>/`. Use a fresh output directory to repeat the same run. Existing runs are protected against overwrite.

- `run_config.json` records the resolved settings and dataset order.
- `checkpoints/` contains a backbone with its normalization state and a separate classifier for each stage.
- `results.json` is updated after each stage. A complete run contains six immediate evaluations and fifteen evaluations of earlier tasks.

Validation balanced accuracy (B-ACC) selects each stage checkpoint. The selected model is tested and passed to the next task.

Multiclass metrics are B-ACC, Cohen's kappa and weighted F1. Binary metrics are B-ACC, area under the precision-recall curve and ROC AUC. Each task's relative forgetting rate (RFR) is the drop from its immediate to its latest B-ACC divided by its immediate B-ACC. Aggregate RFR uses the ratio of the mean drop to mean immediate B-ACC. RFR is stored as a fraction. Multiply it by 100 for percentages.

<details>
<summary>Implementation details</summary>

- [Normalization](paradigm_model/prototype.py) uses a per-task exponential moving average with decay 0.9. During the first epoch of each task, the first four examples of each shuffled training batch contribute to the prototype. For ISRUC, each example is a full sleep sequence. Training uses spectral modulation on the first task. Evaluation on that task uses the raw input.
- [Replay](trainer/replay_loader.py) samples one earlier training pool per batch. The most recent task has age 1. The unnormalized weight is `1 - exp(-0.8 * age)`. Sleep replay samples sequences, then subsamples individual epochs.
- [Losses](trainer/losses.py) use off-diagonal sample relations and elementwise mean squared errors for the mean, standard deviation and covariance terms. The same frozen teacher response supplies both replay objectives.
- [Training](trainer/continual.py) uses smoothed cross-entropy for multiclass tasks and binary cross-entropy with logits for Mumtaz. Historical classifiers and normalization gates stay fixed.

</details>

## 📁 Project structure

```text
EvoBrain/
├── main.py                      # Training and evaluation entry point
├── configs/                     # Shared settings and per-backbone configurations
├── datasets/                    # Six preprocessing scripts, LMDB writer and loader
├── foundation_models/           # CBraMod, CSBrain, EEGMamba and DeeperBrain
├── paradigm_model/              # NSN and prototype updates
├── trainer/                     # Continual training, replay and RAD losses
├── utils/                       # Channel layouts, evaluation and reproducibility
├── assets/                      # Project artwork and paper figure
├── licenses/                    # Third-party license texts
├── requirements.txt
└── requirements-eegmamba.txt
```

<h2 id="citation">📚 Citation</h2>

If you use EvoBrain in your research, please cite the [ICLR 2027 paper](https://openreview.net/forum?id=n6UYUuQcyI).

```bibtex
@inproceedings{zhou2027evobrain,
  title     = {{EvoBrain}: Continual Learning of {EEG} Foundation Models Across Heterogeneous {BCI} Tasks},
  author    = {Zhou, Yangxuan and Zhao, Sha and Wang, Jiquan and Liu, Chenyu and Li, Shijian and Pan, Gang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=n6UYUuQcyI}
}
```

## Third-party code

[Third-party license texts](licenses/third-party.txt) cover the [CBraMod](https://github.com/wjq-learning/CBraMod) and [EEGMamba](https://github.com/wjq-learning/EEGMamba) sources, the [Mamba mixer](foundation_models/eegmamba/mixer_seq_simple.py) and the [LUNA coordinate lookup](utils/coordinates.py).
