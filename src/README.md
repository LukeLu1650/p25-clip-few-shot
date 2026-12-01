# Implementation

- **Shared data.** [make_eurosat_splits.py](make_eurosat_splits.py) generates
  the EuroSAT index lists. [p25/data.py](p25/data.py) validates and imports
  those lists, loads DTD and Flowers102, and exports portable manifests.
- **CLIP baselines.** [p25/methods.py](p25/methods.py) implements CoOp and
  the original gradient-free Tip-Adapter. [run_experiment.py](../scripts/run_experiment.py)
  runs those methods and zero-shot CLIP.
- **Pixel prompts.** [p25/pixel_prompt.py](p25/pixel_prompt.py) implements the
  learnable RGB border. [train_resolution_prompts.py](../scripts/train_resolution_prompts.py)
  trains the matched single- and multi-resolution conditions.
  [eval_resolution_prompts.py](../scripts/eval_resolution_prompts.py)
  evaluates their frozen checkpoints on the held-out EuroSAT split.
- **Supervised ResNet-50.** [train_resnet50.py](../scripts/train_resnet50.py)
  provides the supervised runner. A DTD pilot verified the pipeline, and the full
  multi-seed benchmark is pending. See the [sweep configuration](../configs/README.md#supervised-resnet-50).

Run commands from the repository root. See the [experimental protocol](../docs/PROTOCOL.md)
for the data splits, model selection and evaluation rules.
