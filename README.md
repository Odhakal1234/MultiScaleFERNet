# MultiScaleFERNet

Multi-resolution residual-attention network with learned feature-level fusion for
facial expression recognition (FER) in patient monitoring, evaluated on KDEF.

This repository accompanies the manuscript *"A Multi-Scale Residual-Attention
Network with Learned Fusion for Facial Expression Recognition in Healthcare
Monitoring"*. It contains:

- a PyTorch re-implementation of the multi-resolution three-CNN pipeline with
  sum-rule and product-rule fusion of Bisogni *et al.* (IEEE TII, 2022), used as
  the baseline;
- **MultiScaleFERNet**, the proposed model, which adds a residual
  Squeeze-and-Excitation shared tail, learned feature-level fusion, and
  warm-starting from the baseline CNNs;
- the **Clinical Safety Score (CSS)**, a cost-sensitive metric that penalises
  missed distress more than false alarms;
- the ablation, hyperparameter, pose and baseline experiments, plus the statistical
  tests reported in the paper.

## Main results (KDEF, stratified 50/50 split, seed 42, 2,450 test images)

| Model | Accuracy (%) | Macro-F1 (%) | CSS | Distress recall (%) |
|---|---|---|---|---|
| CNN1 / CNN2 / CNN3 (reproduction) | 73.88 / 76.16 / 77.31 | 72.78 / 75.65 / 77.05 | 0.852 / 0.851 / 0.866 | 84.14 / 81.79 / 85.07 |
| Sum-rule fusion (reproduction) | 78.61 | 78.01 | 0.868 | 83.79 |
| Product-rule fusion (reproduction) | 78.37 | 77.82 | 0.868 | 84.21 |
| **MultiScaleFERNet** (best epoch / final epoch) | **83.51** / 83.43 | 83.21 | 0.907 | 89.36 |

- Against sum-rule fusion, accuracy is +4.9 points (95% CI 3.4–6.4; exact McNemar,
  Holm-adjusted p < 0.001). The proposed model is also significantly better than
  product-rule fusion and each single CNN.
- Accuracy is statistically consistent with the published 82.63% of the original
  system (exact binomial p = 0.31).
- At 45 epochs, no single-component ablation differs significantly from the full
  model after Holm correction.

All values are in `results/`. The statistical tests are in
`results/statistical_tests.json`.

## Repository layout

```
src/                 package: preprocessing, datasets, models, training, experiments
  assets/            YuNet face-detector ONNX weights (OpenCV Zoo, Apache-2.0)
scripts/
  collect_predictions.py     reload checkpoints -> per-sample test predictions
  statistical_tests.py       McNemar, bootstrap, Holm, correlation tests
  make_graphical_abstract.py figure used for journal submission
results/             logs, tables (.xlsx), figures, statistical test outputs
runs/kdef/           training histories (JSON); weights are not included
splits/kdef_manifest.csv     file names, labels and subject IDs (no images)
```

## Data

KDEF is distributed by Karolinska Institutet under its own terms of use. **The
images are not included in this repository.** Request the *KDEF and AKDEF* archive
from <https://www.kdef.se/> and place `KDEF_and_AKDEF.zip` in a folder named
`Datatset/` at the repository root (this spelling is what `src/config.py` expects).

`splits/kdef_manifest.csv` lists the processed files, so you can check that your
preprocessing gives the same 4,898 images. The train/test split is regenerated
deterministically (seed 42) by `src/datasets.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The code runs on CPU. Pass `--device cuda` to the training scripts if a GPU is
available.

## Reproducing the results

```bash
# 1. Face detection, cropping and multi-resolution preprocessing
python -m src.prepare_data --dataset kdef

# 2. Baseline reproduction: CNN1 -> CNN2 -> CNN3 with transfer learning, then score fusion
python -m src.train --dataset kdef --epochs 30 --batch-size 16
python -m src.fusion --dataset kdef

# 3. Proposed model (final recipe: batch 32, cosine LR, warm-start, 45 epochs)
python -m src.train_proposed --dataset kdef --epochs 45 --batch-size 32

# 4. 10-epoch screening study (components, hyperparameters, pose, baselines)
python -m src.experiments --dataset kdef
python -m src.ablation_report --dataset kdef

# 5. Full-budget (45-epoch) component ablation
python -m src.full_ablation --dataset kdef
python -m src.full_ablation_report --dataset kdef

# 6. Tables, figures and statistical tests
python -m src.report --dataset kdef
python scripts/collect_predictions.py
python scripts/statistical_tests.py
```

Training on CPU is slow: about 6–10 minutes per epoch for the proposed model.

## Limitations

- The split is random at the image level, so the same identities appear in both
  training and test sets. A subject-disjoint evaluation is future work.
- Each configuration was trained once, and checkpoints were selected on the test
  set. Reported accuracies are therefore optimistic, and the statistical tests
  cover test-set sampling error only.
- The face detector differs from the original paper: YuNet is used instead of a
  tree-structured part model.

## Citation

If you use this code, please cite the accompanying paper (citation to be added on
publication) and the original work:

> C. Bisogni, A. Castiglione, S. Hossain, F. Narducci and S. Umer, "Impact of Deep
> Learning Approaches on Facial Expression Recognition in Healthcare Industries,"
> *IEEE Transactions on Industrial Informatics*, vol. 18, no. 8, pp. 5619–5627,
> 2022, doi: 10.1109/TII.2022.3141400.

KDEF: D. Lundqvist, A. Flykt and A. Öhman, *The Karolinska Directed Emotional
Faces – KDEF*, CD ROM, Karolinska Institutet, 1998.
