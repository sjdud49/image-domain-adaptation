# Full MNIST → USPS experiment (seed 42)

AI-assisted Colab GPU (Tesla T4) execution on December 30, 2026 (KST), using 10 epochs per method, batch size 64, Adam learning rate 0.001, and CORAL weight 100. The saved notebook output explicitly reported successful completion of all three methods. Raw CSV/JSON text was recovered from that output; the original PNG and trained weights were not recovered from the disconnected runtime.

| Method | MNIST test accuracy | USPS test accuracy | Source-target gap |
|---|---:|---:|---:|
| Source-only | 99.13% | 75.44% | 23.69 pp |
| Augmentation | 99.28% | 93.57% | 5.71 pp |
| Deep CORAL | 99.24% | 79.37% | 19.87 pp |

- MNIST: 55,000 training, 5,000 validation, 10,000 independent test examples.
- USPS: 7,291 unlabeled training images (CORAL only), 2,007 independent test examples.
- Augmentation improved target accuracy by 18.14 percentage points and reduced the domain gap by 17.99 points versus source-only.
- Deep CORAL improved target accuracy by 3.94 percentage points versus source-only, but trailed augmentation by 14.20 points.
- High source accuracy alone did not imply good target accuracy. The strong augmentation result suggests that simple transformations can be effective for this particular shift; it does not establish a universally superior adaptation method.
- Checkpoints were selected using source validation accuracy (source-only epoch 6, augmentation epoch 9, CORAL epoch 6); target labels were used only for final evaluation. The CORAL weight was fixed, not tuned on target test data.
- These results are one seed, one CNN, and one dataset pair. Replication and independent student interpretation are pending.

Recovered outputs: [metrics](results_seed42/metrics.csv), [history](results_seed42/history.csv), [config](results_seed42/config.json).

AI-assisted code, execution and interpretation; independent student code review and analysis remain pending.


## Reproduction note (2026-12-30)

The raw archived CSV/JSON results above are unchanged. The revised Colab notebook pins the audited source snapshot `2138144d6cd3f96a7b015741b010b8de3a5590b5` (the exact original execution commit was not recovered), uses the recorded hyperparameters, captures active environment information, and writes to a separate output folder. The original torchvision version was not recovered; PyTorch 2.5.1/torchvision 0.20.1 pinned in requirements are for local smoke testing, not the reported full GPU run. No new full-data result is claimed.
