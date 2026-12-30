# Image Domain Adaptation: MNIST → USPS

> **Status:** full real-dataset experiment completed (seed 42); independent student interpretation and additional-seed replication pending. AI-assisted educational research prototype.

## Research question

A classifier trained on handwritten digits from one dataset may fail on digits from another dataset. Can augmentation and feature covariance alignment reduce that domain gap without using target-domain training labels?

## Methods

| Method | Training data and objective |
|---|---|
| Source-only | MNIST labels, cross entropy |
| Augmentation | Same MNIST split; affine and brightness/contrast augmentation |
| Deep CORAL | Same MNIST split; cross entropy + covariance alignment with unlabeled USPS training images |

The CORAL loss compares source and target feature covariance matrices:

`L_C = ||C_s - C_t||_F^2 / (4 d^2)`, where d is the feature dimension and `C = (X - mean(X))^T (X - mean(X)) / (n-1)`.

Total loss: `L = cross_entropy + lambda * L_C`. Both domains share encoder weights; target labels are never used in training or checkpoint selection.

- MNIST: fixed 55,000 train / 5,000 validation split from official train set; official test held out.
- USPS: official train set used only for images; official test set used only after model training.
- Both datasets are resized to 28×28 grayscale and identically normalized.
- Identical network initialization, source split, epochs, optimizer and batch size. Methods differ in augmentation or auxiliary alignment. CORAL accesses extra target images; this is not domain generalization.
- Select checkpoints by source validation accuracy only. No target labels are used to tune the CORAL weight. Default lambda=100 is a preliminary fixed setting, not optimized or guaranteed.
- Report source test accuracy, target test accuracy, source-target gap in percentage points, and test loss. Repeat across seeds.

## Run

[Open in Colab](https://colab.research.google.com/github/sjdud49/image-domain-adaptation/blob/main/experiment.ipynb)

```bash
pip install -r requirements.txt
python -m unittest -v test_smoke
python experiment.py --synthetic --epochs 1 --batch-size 8 --out results_smoke
python experiment.py --epochs 10 --batch-size 64 --lr 0.001 --coral-weight 100 --seed 42 --out results_repro_seed42
```

GPU is optional and selected automatically. `--quick --epochs 1` uses small real subsets for a code check only. Use different output directories with seeds 43 and 44 for independent trials.


### Re-run provenance

The archived full-data result reports `torch 2.14.1+cu130` and a Tesla T4 training runtime; the exact torchvision version and original executable commit were not recovered. The updated notebook pins the audited source snapshot [`2138144`](https://github.com/sjdud49/image-domain-adaptation/commit/2138144d6cd3f96a7b015741b010b8de3a5590b5), records the active torch/torchvision/device and exact command in `run_environment.json`, and explicitly matches the archived experiment settings. It writes into `results_repro_seed42` so the archived `results_seed42` evidence stays unchanged. A re-run on another environment is a replication attempt rather than a guarantee of identical results. The revised notebook has not been run on the full datasets again as part of this documentation correction.

## Outputs

- `metrics.csv`: source/target accuracy, losses and gap
- `history.csv`: source classification loss, CORAL loss and source validation metrics per epoch
- `comparison.png`: source versus target test accuracy across methods
- `config.json`: settings, dataset split sizes, device and PyTorch version
- `*.pt`: learned model weights

## Results and limitations

### Full MNIST–USPS experiment (2026-12-30)

AI-assisted Colab Tesla T4 run, 10 epochs per method, seed 42, 55,000 labeled source training and 7,291 unlabeled target training examples; 10,000 MNIST and 2,007 USPS held-out test examples.

| Method | MNIST accuracy | USPS accuracy | Source-target gap |
|---|---:|---:|---:|
| Source-only | 99.13% | 75.44% | 23.69 pp |
| Augmentation | 99.28% | 93.57% | 5.71 pp |
| Deep CORAL | 99.24% | 79.37% | 19.87 pp |

Compared with source-only, augmentation improved USPS accuracy by 18.14 percentage points; Deep CORAL improved it by 3.94 points. Augmentation was strongest in this single-seed experiment. See [full results, raw outputs and limitations](RESULTS_FULL.md).

### Real-data pilot (2026-12-30)

AI-assisted Colab run (1,024 source training and 1,024 unlabeled target training examples, 256 test examples per domain, 1 epoch, seed 42, CPU).

| Method | MNIST accuracy | USPS accuracy | Source-target gap |
|---|---:|---:|---:|
| Source-only | 61.72% | 43.75% | 17.97 pp |
| Augmentation | 32.42% | 32.42% | 0.00 pp |
| Deep CORAL | 62.89% | 43.75% | 19.14 pp |

CORAL did not improve target accuracy in this pilot. Augmentation's zero gap did not indicate successful adaptation, because both accuracies were low. See [pilot results, settings and reproducibility notes](RESULTS_PILOT.md). The later full-data run is documented above; independent student analysis remains pending.

Synthetic end-to-end run executed on 2026-12-28 with PyTorch 2.5.1+cpu. All three methods trained and generated outputs; synthetic augmentation uses the same input only to verify flow. Random inputs/labels are not a real accuracy result. The full MNIST–USPS results are documented above. Report mean and standard deviation across seeds before drawing conclusions.

Domain shift here is between two small digit datasets. CORAL aligns second-order global feature statistics, not class-conditional distributions; alignment can harm class separation (negative transfer). Source-only checkpoint selection may not identify the best target checkpoint. The default weight may need a principled unlabeled validation strategy. No general performance claims or paper novelty are claimed. The baseline is a small CNN, not a state-of-the-art method.

## Study notes

- Difference between source domain, target domain, domain adaptation, and domain generalization.
- Why a high source accuracy does not imply high target accuracy.
- Covariance: relation between feature dimensions, not the class label. CORAL uses the squared Frobenius norm of differences.
- Why using target test labels in training or tuning is data leakage.
- Complexity: computing covariance costs O(n d²) time and O(d²) storage per domain; classification also includes CNN forward/backward costs.

Reference: Sun and Saenko, *Deep CORAL: Correlation Alignment for Deep Domain Adaptation* (2016), [arXiv:1607.01719](https://arxiv.org/abs/1607.01719). This repository is a small educational implementation of the loss, not the authors' original implementation or exact reproduction.

Datasets: MNIST and USPS via torchvision. Data and model weights are not committed.

**Contribution:** Initial code and documentation generated with AI assistance. The full Colab training and documented results were AI-assisted; independent student review and interpretation remain pending.

Korean walkthrough: [STUDY.md](STUDY.md). Three unit tests passed in the local PyTorch 2.5.1 CPU environment on 2026-12-28.
