# Experiments

- `pilot.json`: EuroSAT, one shot/class, one seed, two CoOp epochs; integration check only.
- `baselines.json`: 93 baseline jobs across three datasets, five budgets and three seeds.
- `resnet50.json`: 45 supervised ResNet-50 jobs on the same three datasets and few-shot support lists; outputs are kept separate from the CLIP audit.
- `coop_sensitivity.json`: 12 EuroSAT 16-shot jobs controlling context length and initialization.
- `reproduction_clip_dtd.json`: standalone CLIP zero-shot validation on DTD. Run `.\run.ps1 scripts/reproduce_clip_dtd.py --download`; see [BASELINE_REPRODUCTION.md](../docs/BASELINE_REPRODUCTION.md).

Use `run.ps1 scripts/sweep.py --config configs/baselines.json --dry-run` to inspect the full plan. Extra runner flags are forwarded, for example `--device cpu` or `--download`. EuroSAT always imports the teammate's manifests (split seed 2026, full validation partition); JSON `split_seed` and `val_shots` options apply to other datasets. See `docs/PROTOCOL.md` before changing settings.

## Supervised ResNet-50

This baseline starts from torchvision ImageNet-1K V2 weights and updates the final residual stage plus a new dataset-specific classifier. The earlier stages and all BatchNorm running statistics stay fixed. The runner uses the weights' deterministic preprocessing, SGD with momentum 0.9 and weight decay 0.0001, cosine decay, and the earliest checkpoint with the highest validation accuracy. Default settings are 20 epochs, learning rate 0.001, and batch size 32. This is distinct from CLIP RN50.

Use the existing CLIP run manifests and the original teammate EuroSAT lists. After preparation, inspect the grid, run it, and aggregate the output separately:

```powershell
.\run.ps1 scripts/sweep.py --config configs/resnet50.json --dry-run
.\run.ps1 scripts/sweep.py --config configs/resnet50.json --download
.\run.ps1 scripts/summarize.py --root results/resnet50-raw --output results/resnet50-summary.csv
```

Metrics include trainable parameters, validation selection, and adaptation time (training and validation passes, excluding model load and test inference). Compare timing only on matched hardware. The runner skips complete settings; use a different output root to repeat a setting intentionally.
