# Neurogenesis for Continual Relation Extraction

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3](https://img.shields.io/badge/Python-3.15-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-FFD21F.svg)](https://huggingface.co/docs/transformers/)
[![Status](https://img.shields.io/badge/Status-Research%20Project-orange.svg)](README.md)

This repository studies continual relation extraction with a BERT-based backbone, neurogenesis-inspired attention, and a mixture-of-tasks / mixture-of-experts classification layer. The goal is to support incremental learning across multiple relation-extraction tasks while preserving useful knowledge transfer and reducing destructive weight overwriting.

## Overview

The project combines:
- BERT-based relation classification
- neurogenesis-style random-feature attention adjustments
- dynamic task routing across continual tasks
- task-specific expert heads to encourage modular specialization
- parameter freezing for the shared encoder when training new tasks to reduce catastrophic forgetting

This is designed for continual or multi-task learning over TACRED-style relation extraction datasets.

## Repository structure

```bash
.
├── LICENSE
├── README.md
├── config.ini
├── data/
│   └── README.md
├── docs/
│   └── README.md
├── results/
│   └── README.md
├── src/
│   ├── data-preparation/
│   │   ├── datasplit_tacred.py
│   │   └── sampler.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── main.py
│   │   ├── model_transfer.py
│   │   ├── neuro_genesis.py
│   │   ├── re_dataset.py
│   │   ├── README.md
│   │   ├── test_bert.py
│   │   ├── train_bert.py
│   │   └── utils.py
│   ├── notebook/
│   │   ├── MixofTasks.ipynb
│   │   └── neurogenesis.ipynb
│   ├── significance_test/
│   │   └── T_Test_neurogenesis.ipynb
│   ├── text_entailment/
│   │   └── text_entailment.py
│   └── viz/
│       ├── README.md
│       └── plots.py
├── tests/
│   └── test_reproducibility.py
├── requirements.txt
└── requirements-lock.txt
```

## Main implementation

The core model logic lives in:
- [src/models/baseline.py](src/models/baseline.py)
- [src/models/train_bert.py](src/models/train_bert.py)
- [src/models/test_bert.py](src/models/test_bert.py)
- [src/models/main.py](src/models/main.py)

The exploratory notebook for the continual mixture-of-tasks design is in:
- [src/notebook/MixofTasks.ipynb](src/notebook/MixofTasks.ipynb)

## Reproducing the experiments

### 1. Environment

Verified with Python 3.15.2 and the pinned versions in [requirements.txt](requirements.txt); the full verified environment is in [requirements-lock.txt](requirements-lock.txt).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt        # or: -r requirements-lock.txt for the exact environment
```

### 2. Check that the pipeline is deterministic (no data or GPU needed)

```bash
python -m unittest discover -s tests -v
```

This trains a tiny, locally created BERT on synthetic TACRED-style data twice and asserts the results are identical.

### 3. Data

TACRED is distributed by the LDC ([LDC2018T24](https://catalog.ldc.upenn.edu/LDC2018T24)) and cannot be redistributed. See [data/README.md](data/README.md) for the expected layout:

```
data/tacred/data/{train,dev,test}.json        # TACRED in JSON format (from LDC)
data/tacred/final/tacred_tasks.json           # relation -> task assignment for 5 runs x 10 tasks
```

Generate the per-task splits (paths are read from [config.ini](config.ini)):

```bash
python src/data-preparation/datasplit_tacred.py --seed 42
```

### 4. Train and evaluate

```bash
python src/models/main.py \
  --dataset-path ./data/tacred/final \
  --output-dir ./results/neurogenesis_performer \
  --phi performer \
  --epochs 1 --batch-sizes 16 --learning-rate 5e-5 \
  --seed 42
```

Main options (`python src/models/main.py --help` for all):
- `--phi`: random-feature map (`performer`, `cosine`, `linear`, `truncated_performer`, `positive_cosine`, `dima_sin`)
- `--no-neuro-genesis`: use standard scaled dot-product attention in the custom encoder block (ablation)
- `--num-runs`, `--num-tasks`: number of task orderings and tasks per run (default 5 x 10)
- `--model-name`: Hugging Face model id or local path (default `bert-large-uncased`)
- `--save-checkpoints`: save a checkpoint per (run, task); about 1.3 GB each for `bert-large`

Each output directory contains:
- `run_config.json`: all arguments, git commit and dirty flag, library versions, CUDA/cuDNN and GPU
- `results_<run>.json`: test accuracy per task
- `train_hist_<run>_<task>.json`: per-epoch losses, validation accuracy and learning rate

### Determinism notes

- All RNGs (Python, NumPy, torch, CUDA, DataLoader shuffling, random feature maps) are seeded, and every (run, task) is re-seeded, so a single task can be rerun on its own.
- `torch.use_deterministic_algorithms(True, warn_only=True)` and `CUBLAS_WORKSPACE_CONFIG` are set. On GPU, results are reproducible on the same hardware, driver and library versions. Different GPUs or CUDA versions can still produce small numerical differences.
- The notebooks in `src/notebook/` are earlier exploratory versions. The scripts in `src/models/` are the reference implementation, and their numbers are not expected to match the notebook outputs exactly.

## Notes on the approach

- The shared BERT encoder is intentionally reused across tasks to support transfer.
- Task-specific heads and routing layers are kept relatively isolated to reduce uncontrolled overwriting of earlier task knowledge.
- The MoE-style output head is designed to selectively combine expert decisions rather than using a single flat classifier for all tasks.
- The notebook version contains the more experimental continual multi-task setup, while the model scripts provide the core training and evaluation flow.

## Citation / related work

The neurogenesis idea follows the work by Draelos et al.:

```bibtex
@inproceedings{draelos2017neurogenesis,
  author={Timothy J. Draelos and Nadine E. Miner and Christopher C. Lamb and Jonathan A. Cox and Craig M. Vineyard and Kristofor D. Carlson and William M. Severa and Conrad D. James and James B. Aimone},
  title={Neurogenesis Deep Learning: Extending Deep Networks to Accommodate New Classes},
  booktitle={2017 International Joint Conference on Neural Networks (IJCNN)},
  year={2017},
  pages={526--533},
  url={https://doi.org/10.1109/IJCNN.2017.7965898}
}
```

## License

This project is distributed under the MIT license in [LICENSE](LICENSE).

> The code is intended for research and experimentation. Please cite the relevant work and acknowledge the repository appropriately when reusing or extending the implementation.
