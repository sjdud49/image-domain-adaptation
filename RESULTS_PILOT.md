# Real-data pilot — Colab, 2026-12-30 (KST)

AI-assisted execution; not the full study or evidence of independent student research. Source: observed Colab cell output and configuration.

- MNIST source 1,024 train / 256 validation / 256 test; USPS 1,024 unlabeled train / 256 test.
- Seed 42, 1 epoch, batch 64, learning rate 0.001, CORAL weight 100. PyTorch 2.14.1+cpu.

```csv
method,source_accuracy_pct,target_accuracy_pct,source_loss,target_loss,gap_pp
source_only,61.71875,43.75,1.6026440560817719,1.9352291226387024,17.96875
augmentation,32.421875,32.421875,2.0996641516685486,2.101261794567108,0.0
coral,62.890625,43.75,1.6703441441059113,1.9529215097427368,19.140625
```

CORAL did not improve USPS accuracy versus source-only (43.75% in both), and the gap increased from 17.97 to 19.14 pp. Augmentation's zero gap reflects equally low accuracy, not a successful adaptation result. This one-epoch small-subset result does not establish general method effectiveness. Full study and independent student review remain incomplete.

Reproduction: `python experiment.py --quick --epochs 1 --out results_pilot` (using native Colab PyTorch/torchvision).
