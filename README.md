# P25: CLIP-Based Efficient Few-Shot Transfer to Specialised Image Domains

**CISC 473 Deep Learning Capstone · Fall 2026 · Group 17**

This project studies efficient few-shot adaptation of **CLIP ViT-B/32** on
**EuroSAT**, **DTD**, and **Oxford Flowers102**. Following proposal feedback,
our main research focus is **resolution robustness of pixel-space visual
prompting on EuroSAT**; the three-dataset CLIP baselines provide supporting
comparisons.

**Research question:** Can one shared pixel-space visual prompt trained across
multiple effective image resolutions improve robustness to resolution
degradation while preserving accuracy at the native resolution?

At 16 shots per class on held-out EuroSAT, multi-resolution training reaches
**56.05 ± 1.02%** mean accuracy across four resolutions and **56.98 ± 1.21%**
at unseen 24×24. At native 64×64, it reaches **62.28 ± 0.76%**, compared with
**71.07 ± 1.80%** for Single-64.

## Experiment status

| Component | Status |
| --- | --- |
| Zero-shot CLIP, CoOp, and Tip-Adapter | 93 baseline runs across EuroSAT, DTD, and Flowers102. CoOp and Tip-Adapter use five shot budgets and three seeds. |
| CoOp sensitivity | 12 EuroSAT 16-shot runs on context length and initialization. The 16-token random condition repeats the main CoOp configuration. |
| Pixel prompting | Three fixed-resolution prompts and one shared multi-resolution prompt evaluated on held-out EuroSAT at five shot budgets with three seeds. |
| Published DTD zero-shot check | Completed on the official first fold with eight CLIP text templates. |
| Supervised ResNet-50 | EuroSAT 16-shot comparison completed over seeds 1, 2, and 3 (`84.23 ± 0.88%`, 14,985,226 trainable parameters). DTD and Flowers102 multi-seed sweeps remain pending. |

## Team

| Member | Role | Contributions |
| --- | --- | --- |
| Miller Gao | Project Lead | Experiment design, pixel-prompt implementation, and evaluation. |
| Wangyi Lu | Research Lead | CLIP, CoOp, and Tip-Adapter baselines, CoOp sensitivity, and baseline methodology and results. |
| Yubo Wu | Engineering Lead | Data preparation, shared splits, pipeline integration, reproduction, and failure analysis. |

## Research context

Nine works inform the choice of baselines and the resolution experiment.

| Work | Connection to this project |
| --- | --- |
| CLIP [1] | Frozen image/text backbone and zero-shot reference |
| CoOp [2] | Learnable text-context baseline |
| Tip-Adapter [3] | Training-free labeled-feature-cache baseline |
| Visual Prompt Tuning [4] | Visual-token adaptation, distinct from our input-pixel prompt |
| Pixel-space visual prompting [5] | Foundation for adapting frozen models through shared image modifications |
| Corley et al. [6] | Motivation for controlling resizing and normalization in remote sensing |
| GDA [7] | Training-free adaptation using class statistics; source of published ViT-B/32 reference values |
| Enhanced Visual Prompting (EVP) [8] | Related work on pixel-prompt placement and optimization |
| LR0.FM / LR-TK0 [9] | Low-resolution robustness and token-based adaptation; related objective with different learnable components |

Our contribution is a controlled empirical comparison of single- versus
multi-resolution **pixel-space border prompts** under matched few-shot samples
and training budgets. We do not claim that multi-resolution training itself is
new. GDA, EVP, and LR0.FM are related-work references rather than additional
implemented baselines.

## Baseline results

Top-1 accuracy (%) from the completed local experiments:

| Dataset | Zero-shot CLIP | CoOp, 16-shot | Tip-Adapter, 16-shot | Supervised ResNet-50, 16-shot |
| --- | ---: | ---: | ---: | ---: |
| EuroSAT | 46.77 | 82.76 ± 0.93 | 72.21 ± 1.34 | 84.23 ± 0.88 |
| DTD | 42.45 | 65.57 ± 0.41 | 58.30 ± 1.20 | — |
| Flowers102 | 66.26 | 92.29 ± 0.15 | 88.62 ± 0.76 | — |

Adapted results are mean ± sample standard deviation over seeds **1, 2, and 3**.
Zero-shot is evaluated once per dataset. Among CLIP-based methods, CoOp has the
highest observed mean at 16-shot on all three datasets; the relative performance
varies at lower budgets. On EuroSAT 16-shot, supervised ResNet-50 reaches
**84.23 ± 0.88%** (seeds 83.68%, 85.25%, 83.77%) while updating 14,985,226
parameters versus CoOp's 8,192.

These are **project baseline results** under the protocols below. CoOp uses
deterministic cached image features and omits the full upstream augmentation and
warmup recipe. Tip-Adapter uses a single-view fixed cache and does not include
Tip-Adapter-F. See [upstream implementation notes](docs/UPSTREAM.md).

### Published reference comparison

We compare our results with the ViT-B/32 entries in Table 9 of
[Wang et al. (2024)](https://arxiv.org/html/2402.04087v1).

| Method | Source | EuroSAT | DTD | Flowers102 |
| --- | --- | ---: | ---: | ---: |
| Zero-shot CLIP | Published | 45.19 | 43.97 | 66.95 |
| Zero-shot CLIP | Ours | 46.77 | 42.45 | 66.26 |
| CoOp, 16-shot | Published | 83.43 | 65.37 | 94.97 |
| CoOp, 16-shot | Ours | 82.76 ± 0.93 | 65.57 ± 0.41 | 92.29 ± 0.15 |
| Tip-Adapter, 16-shot | Published | 69.53 | 61.90 | 91.61 |
| Tip-Adapter, 16-shot | Ours | 72.21 ± 1.34 | 58.30 ± 1.20 | 88.62 ± 0.76 |

Our 16-shot CoOp means differ from the published values by −0.67, +0.20,
and −2.68 percentage points on EuroSAT, DTD, and Flowers102, respectively.
Split and training differences limit direct comparability.

A separate DTD check with eight official CLIP templates scores **44.26%**
(832 of 1,880 test images), 0.24 percentage points below the published 44.5%.
The shared-protocol DTD baseline uses one template and scores **42.45%**.
[DTD reproduction protocol](docs/BASELINE_REPRODUCTION.md)

```powershell
.\run.ps1 scripts/reproduce_clip_dtd.py --download
```

### CoOp sensitivity on EuroSAT

All conditions use 16 training images/class and three seeds.

| Context tokens | Initialization | Accuracy (%) |
| --- | --- | ---: |
| 4 | Random | 82.51 ± 1.02 |
| 8 | Random | 83.26 ± 1.78 |
| 16 | Random | 82.76 ± 0.93 |
| 4 | “a photo of a” | 82.85 ± 0.52 |

The highest observed mean occurs at eight context tokens, while four-token word
initialization has the lowest observed standard deviation. These three-seed
comparisons are descriptive and do not establish statistical significance.

## Experimental protocol

Full details are in [PROTOCOL.md](docs/PROTOCOL.md).

- **Backbone:** official OpenAI CLIP ViT-B/32; CLIP parameters remain frozen.
- **Few-shot budgets:** 1, 2, 4, 8, and 16 labeled training images/class.
- **Repeated experiments:** sampling/training seeds 1, 2, and 3.
- **Comparability:** applicable methods share class ordering, fixed partitions,
  and the exact training sample lists for each seed and budget.
- **Model selection:** validation data only; validation labels are counted
  separately from the k-shot training budget.
- **Reporting:** top-1 accuracy, sample standard deviation, trainable parameters,
  and adaptation time, including feature extraction/cache construction where
  applicable.

| Dataset | Partition | Training pool | Validation pool | Validation used | Test |
| --- | --- | ---: | ---: | ---: | ---: |
| EuroSAT RGB | Shared 60/10/30, split seed 2026 | 16,200 | 2,700 | 2,700 | 8,100 |
| DTD | Official partition 1 | 1,880 | 1,880 | 188 | 1,880 |
| Flowers102 | Custom approximately 50/20/30, split seed 0 | 4,093 | 1,633 | 408 | 2,463 |

Few-shot support images are sampled from the training pools; pool sizes are not
the number of images used to train each few-shot model. DTD and Flowers102 use
four validation images/class. Support sets are class-balanced and nested across
shot counts within each seed. Pixel prompting uses the shared EuroSAT support lists for each budget and seed.

The Flowers102 custom split supports 16-shot experiments and differs from both
the official training split and the exact published Zhou split. DTD uses its
official partition rather than CoOp's random partition. These differences matter
when comparing against published scores.

CoOp uses cross-entropy, SGD with momentum 0.9, learning rate 0.002, cosine
annealing without warmup, batch size 32, and 50 epochs. The main setting learns
16 shared context tokens with normal initialization of standard deviation 0.02.
The earliest best-validation checkpoint is retained. Tip-Adapter selects
`alpha` from `{0, 0.1, 1, 2, 4, 8}` and `beta` from `{0.5, 1, 2, 4, 8, 16}`
using validation accuracy only.

Baseline timing uses `cold_adaptation_seconds`: original feature-extraction
durations plus text encoding and adaptation/validation selection. Model
download/load and test inference are excluded. Cached extraction durations are
reused for accounting; the timings are not independent cold-start replications.

## Setup

Use **Python 3.12**. Clone the repository and run commands from its root:

```powershell
git clone https://github.com/LukeLu1650/p25-clip-few-shot.git
cd p25-clip-few-shot
.\setup.ps1
.\run-check.ps1
```

Windows setup creates `.venv` and installs PyTorch 2.7.1 / torchvision 0.22.1
with CUDA 12.8. If Python is not found, supply its path with
`setup.ps1 -BootstrapPython <path-to-python-3.12>`.

For CPU baseline experiments, use `setup.ps1 -TorchBuild cpu`,
`run-check.ps1 --device cpu`, and `--device cpu` on experiment commands.
The pixel-prompt training scripts require CUDA.

On Linux, use Python 3.12 and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
torch_build=cu128  # Use cpu for CPU-only baselines.
python -m pip install setuptools==80.10.2 wheel==0.48.0
python -m pip install "torch==2.7.1+${torch_build}" "torchvision==0.22.1+${torch_build}" \
  --index-url "https://download.pytorch.org/whl/${torch_build}"
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
```

Use `python` in place of `.\run.ps1`. The common Python dependencies and the
optional plotting dependencies in `requirements-report.txt` are pinned.
The selected PyTorch wheel specifies its platform-specific dependencies.
`requirements.experiment.lock.txt` records the original Windows CUDA environment.

## Reproduce the main results with one command

On Windows with PowerShell, Python 3.12, and an NVIDIA GPU supported by the
CUDA 12.8 PyTorch build, complete [Setup](#setup) and install the plotting
dependency once. The baseline runs used an RTX 5070 Ti Laptop GPU with
12 GB of VRAM. Allow disk space for the datasets, model cache, checkpoints,
and prediction CSVs.

```powershell
.\run.ps1 -m pip install -r requirements-report.txt
.\reproduce.ps1
```

The command downloads EuroSAT RGB, DTD, and Oxford Flowers102 as needed and
generates the shared EuroSAT splits. It runs the three-dataset CLIP baselines,
the CoOp sensitivity grid, the eight-template DTD zero-shot check, and the
EuroSAT 16-shot supervised ResNet-50 three-seed comparison. It
trains all four pixel-prompt strategies at 1, 2, 4, 8, and 16 shots per class
with seeds 1, 2, and 3. Each shot budget then runs held-out EuroSAT evaluation
at 16×16, 24×24, 32×32, and 64×64 and writes its own summary.

Plan for an overnight GPU run. The workload includes 60 pixel-prompt
training jobs and 260 resolution evaluations of the 8,100-image test set.
A rough planning estimate is 8–16 hours on a comparable GPU, plus downloads.
This is based on recorded training times and test-set size. Actual duration
depends on GPU throughput, storage, and download speed.

| Output | Default location under `results/reproduction_full/` |
| --- | --- |
| Baseline and CoOp sensitivity summaries | `results/summary.csv` and `results/coop-sensitivity.csv` |
| Baseline and sensitivity figures and analysis | `results/figures/` and `docs/RESULTS.md` |
| DTD eight-template check | `results/reproduction/clip_dtd_vit_b32/` |
| EuroSAT 16-shot ResNet-50 runs and summary | `results/resnet50-raw/` and `results/resnet50-summary.csv` |
| Pixel-prompt training logs and checkpoints | `results/resolution_prompt_dev/` |
| Held-out results, summaries and predictions by shot budget | `results/resolution_prompt_final/k1/` through `k16/` |

Use `.\reproduce.ps1 -DryRun` to print the command plan without running it.
The default output directory must be new. To rerun while keeping earlier
outputs, choose a fresh path such as
`.\reproduce.ps1 -OutputRoot results/reproduction_second`.

## Run baseline and sensitivity experiments

Prepare the shared EuroSAT lists, then optionally run the pilot:

```powershell
.\run.ps1 src/make_eurosat_splits.py
.\run.ps1 scripts/sweep.py --config configs/pilot.json --download
```

Run the main matrix and aggregate its results:

```powershell
.\run.ps1 scripts/sweep.py --config configs/baselines.json --download --dry-run
.\run.ps1 scripts/sweep.py --config configs/baselines.json --download
.\run.ps1 scripts/summarize.py
```

Run and summarize the CoOp sensitivity study:

```powershell
.\run.ps1 scripts/sweep.py --config configs/coop_sensitivity.json --output-root results/sensitivity-raw
.\run.ps1 scripts/summarize.py --root results/sensitivity-raw --output results/coop-sensitivity.csv
```

Matching completed baseline/sensitivity configurations are skipped. Resume with
the same command; use `--overwrite` only when deliberately replacing a run.

## Pixel-space visual prompting

`src/p25/pixel_prompt.py` implements a shared additive RGB border prompt. Its
default border width is eight pixels, with a tanh-bounded perturbation applied
in RGB space, clipped to [0, 1], and converted back to CLIP-normalized input.
Both CLIP encoders and the text template stay fixed; gradients pass through the
image encoder to update the prompt.

The perturbation is `0.25 * tanh(theta) * border_mask`, with zero initialization.
There are **20,736 effective trainable RGB border parameters**, stored in a
150,528-element tensor whose interior is masked out. The text classifier uses
the fixed template `a satellite image of {class}.` and the pretrained CLIP logit
scale.

The comparison runner uses the same support lists, optimizer, batch size, and
update budget for both conditions. The input is resized to an effective
resolution before standard CLIP preprocessing to 224×224:

- **Single-16 / Single-32 / Single-64:** three separate prompts, each trained at
  its fixed effective resolution.
- **Multi-resolution:** one shared prompt; each training image independently samples 16×16,
  32×32, or 64×64 with equal probability.

### Completed training settings

| Setting | Value |
| --- | --- |
| Dataset and support | EuroSAT, 1, 2, 4, 8, and 16 images per class |
| Seeds | 1, 2, 3 |
| Optimizer | AdamW, learning rate 0.01, weight decay 0 |
| Schedule | Constant learning rate |
| Training / validation batch size | 2 / 8 |
| Training budget | 5 epochs, with 400 updates per run at 16 shots |
| Loss / precision | Cross-entropy / FP32 |
| Selection data | Full 2,700-image validation partition |

All four strategies select checkpoints by the same score: mean validation
accuracy at effective resolutions **16, 32, and 64**, computed within each seed.
Epoch 0 is included, ties select the earliest epoch, and saved checkpoints are
reloaded to verify their selection scores. No random flips, crops, or color
jitter are used; multi-resolution training adds only the specified resolution
sampling.

### Held-out EuroSAT test results

Checkpoints are selected on 2,700 validation images at 16×16, 32×32, and
64×64. Selected prompts are evaluated on 8,100 held-out test images at the
four resolutions below. Training and checkpoint selection exclude 24×24.

| Strategy (16 shots per class) | 16×16 | 24×24 | 32×32 | 64×64 | Four-resolution mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| No Prompt | 10.51 | 19.96 | 29.44 | 46.73 | 26.66 |
| Single-16 | **49.07 ± 11.49** | 50.28 ± 6.05 | 50.60 ± 5.66 | 55.25 ± 3.78 | 51.30 ± 6.71 |
| Single-32 | 34.42 ± 2.42 | 55.77 ± 3.42 | **63.58 ± 2.94** | 64.74 ± 1.01 | 54.63 ± 1.90 |
| Single-64 | 22.35 ± 3.78 | 33.05 ± 2.99 | 48.12 ± 1.46 | **71.07 ± 1.80** | 43.65 ± 2.24 |
| Multi-resolution | 45.15 ± 2.57 | **56.98 ± 1.21** | 59.79 ± 1.14 | 62.28 ± 0.76 | **56.05 ± 1.02** |

Values are top-1 accuracy (%). Adapted results are mean ± sample SD over seeds
1, 2, and 3. No Prompt is one fixed evaluation per resolution. The
four-resolution mean is calculated within each seed before aggregation.

Multi-resolution leads Single-32 by 1.42 percentage points on the four-resolution
mean. Compared with Single-64, it gains 22.80 points at 16×16 and loses 8.79
points at 64×64. Its four-resolution mean increases from 33.04% at 1 shot to
56.05% at 16 shots. Its observed mean leads at 4, 8, and 16 shots, with a
0.03-point margin at 8 shots. All runs use five epochs, so larger support sets
also receive more optimization updates.

### Adaptation efficiency

| Dataset (16 shots per class) | CoOp (s) | Tip-Adapter (s) |
| --- | ---: | ---: |
| EuroSAT | 18.54 ± 0.02 | 10.83 ± 0.05 |
| DTD | 142.33 ± 0.86 | 9.14 ± 0.78 |
| Flowers102 | 660.86 ± 0.26 | 18.48 ± 0.88 |

The table reports estimated cold adaptation time as mean ± sample SD across
three seeds. On the same RTX 5070 Ti GPU, EuroSAT 16-shot supervised ResNet-50
takes **645.00 ± 165.45 seconds** for training and validation selection while
updating 14,985,226 parameters (1,829× CoOp's 8,192). Multi-resolution pixel prompting takes 152.63 ± 1.77 seconds
in total at 16 shots. The single-resolution mean runtimes are 153.03–154.21
seconds. Pixel-prompt runtime includes model loading and validation and
excludes held-out test evaluation. The baseline and pixel-prompt runs used
different hardware and timing protocols, so compare runtimes within each
experiment.

### Run the controlled comparison

To retrain the EuroSAT pixel prompts from a fresh clone, complete
[Setup](#setup) with CUDA and run the steps below from the repository root.
For the full workflow, including the CLIP baselines, use
[`.\reproduce.ps1`](#reproduce-the-main-results-with-one-command).

1. **Download EuroSAT RGB and generate the shared splits.**

   ```powershell
   .\run.ps1 src/make_eurosat_splits.py
   ```

   This creates `data/manifests/eurosat_split.json` and 15 files named
   `eurosat_shot_<shots>_seed_<seed>.json`. The budgets are 1, 2, 4, 8,
   and 16 labeled images per class, each with seeds 1, 2, and 3. Use the
   same RGB dataset and generated manifests for training and evaluation.
   The 2,700-image validation split selects checkpoints. The 8,100-image
   test split is reserved for held-out evaluation.

2. **Train the four strategies from their initial pixel borders.**

   ```powershell
   foreach ($shots in 1, 2, 4, 8, 16) {
       foreach ($seed in 1, 2, 3) {
           foreach ($resolution in 16, 32, 64) {
               .\run.ps1 scripts/train_resolution_prompts.py --mode single --train-resolution $resolution --shots $shots --seed $seed --epochs 5
           }
           .\run.ps1 scripts/train_resolution_prompts.py --mode multi --shots $shots --seed $seed --epochs 5
       }
   }
   ```

   Each run starts with pretrained frozen CLIP and a zero-initialized
   pixel border. It saves the checkpoint selected on the validation
   split as `best_prompt.pt` alongside `training.json` in
   `results/resolution_prompt_dev/k{shots}_s{seed}_*/`. Keep the two files
   together in their original folder. One complete budget contains 12
   checkpoints, covering four strategies and three seeds.

3. **Load the frozen checkpoints and run held-out inference.**

   ```powershell
   foreach ($shots in 1, 2, 4, 8, 16) {
       .\run.ps1 scripts/eval_resolution_prompts.py --shots $shots --mode test
   }
   ```

   The evaluator checks the training metadata and split fingerprints,
   then loads the same CLIP backbone and the saved borders. For each
   budget it scores 12 adapted checkpoints and one fixed no-prompt
   baseline at 16×16, 24×24, 32×32, and 64×64. It writes predictions,
   `per_run.json`, `summary.csv`, `summary.json`, and metadata to
   `results/resolution_prompt_final/k<shots>/`.

For a smaller reproduction, run all four strategies with seeds 1, 2,
and 3 at one budget, then pass that budget to the evaluator. With those
checkpoints available, `--mode smoke` runs a small validation check and
`--mode verify` compares the full validation scores against the training
record. Exact validation counts can depend on the original GPU and software
environment.

Use `--data-root` and `--eurosat-manifests` on both scripts for inputs outside
the default directories. Use the trainer's `--output-root` and the evaluator's
matching `--development-root` to place checkpoints elsewhere. Test mode
requires a new output directory, which can be set with `--output-root`.

## Qualitative findings

The project analysis includes row-normalized CoOp and Tip-Adapter confusion
matrices at 16-shot, pooled over three seeds on the same **8,100 EuroSAT test
images**. Overall accuracy does not imply uniform superiority across classes:

- Herbaceous vegetation accuracy is 81.1% for CoOp and 63.6% for Tip-Adapter;
  confusion with forest is 6.4% and 22.5%, respectively.
- Industrial accuracy is 86.3% for CoOp and 95.4% for Tip-Adapter.
- Selected prediction examples illustrate CoOp-only correct, Tip-Adapter-only
  correct, and shared-error cases. They were deliberately selected and cannot
  be used to estimate the overall error rate.

## Analysis and verification

Local outputs include the baseline and sensitivity CSV summaries, prediction and
retrieval records, confusion matrices, accuracy/efficiency plots, and analysis
checks. To rebuild the baseline analysis after the summaries and raw runs exist:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\run.ps1 scripts/make_report.py
```

The report generator checks the expected run counts, recomputes summary
statistics, and generates figures and a Markdown results report. It does not
train models or summarize the development pixel-prompt runs.

Run the automated checks with:

```powershell
.\run.ps1 -m unittest discover -s tests -v
```

Real-CLIP checks require `P25_TEST_CLIP_CACHE` pointing to the directory containing
`ViT-B-32.pt`; EuroSAT integration checks require `P25_TEST_DATA` pointing to the
prepared data root. Resource-dependent checks skip when those resources are
unavailable.

## Repository layout

```text
configs/                 Pilot, baseline matrix, and sensitivity configurations
docs/                    Protocol, upstream attribution, and Git workflow
scripts/                 Experiments, aggregation, reporting, and prompt training
src/make_eurosat_splits.py  Shared EuroSAT split generator
src/p25/data.py          Data loading, shared manifests, and dataset checks
src/p25/methods.py       CoOp and original Tip-Adapter
src/p25/pixel_prompt.py  Shared additive border prompt
tests/                   Protocol, method, gradient, and data-recovery checks
setup.ps1                Windows dependency installation
run.ps1                  Project Python launcher
verify_clip.py           Environment and model check
```

The current public submission contains code and reproducibility instructions.
Datasets, environments, weights, caches, generated manifests, raw results,
figures, and report materials remain local under the current `.gitignore` rules.
The result tables above summarize completed local experiments; a fresh clone
must generate or separately obtain their underlying artifacts.

## Limitations and future work

The resolution study uses EuroSAT, synthetically resized images, and one frozen
CLIP backbone. Future work could match optimization updates across shot budgets,
evaluate additional datasets, and test resolution sampling schedules and
class-aware objectives to improve native-resolution and class-level accuracy.

The [ResNet-50 runner configuration](configs/README.md) documents the
EuroSAT 16-shot three-seed comparison and the full three-dataset sweep; DTD
and Flowers102 multi-seed sweeps remain pending.

## References

1. Radford et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020). *ICML*. arXiv:2103.00020.
2. Zhou et al. (2022). [Learning to Prompt for Vision-Language Models](https://arxiv.org/abs/2109.01134). *IJCV*. arXiv:2109.01134.
3. Zhang et al. (2022). [Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification](https://arxiv.org/abs/2207.09519). *ECCV*. arXiv:2207.09519.
4. Jia et al. (2022). [Visual Prompt Tuning](https://arxiv.org/abs/2203.12119). *ECCV*. arXiv:2203.12119.
5. Bahng et al. (2022). [Exploring Visual Prompts for Adapting Large-Scale Models](https://arxiv.org/abs/2203.17274). *arXiv preprint*. arXiv:2203.17274.
6. Corley et al. (2023). [Revisiting Pre-trained Remote Sensing Model Benchmarks: Resizing and Normalization Matters](https://arxiv.org/abs/2305.13456). *arXiv preprint*. arXiv:2305.13456.
7. Wang et al. (2024). [A Hard-to-Beat Baseline for Training-free CLIP-based Adaptation](https://arxiv.org/abs/2402.04087). *ICLR*. arXiv:2402.04087.
8. Wu et al. (2024). [Unleashing the Power of Visual Prompting at the Pixel Level](https://arxiv.org/abs/2212.10556). *Transactions on Machine Learning Research (TMLR)*. arXiv:2212.10556.
9. Pathak et al. (2025). [LR0.FM: Low-Res Benchmark and Improving Robustness for Zero-Shot Classification in Foundation Models](https://arxiv.org/abs/2502.03950). *ICLR*. arXiv:2502.03950.

10. Helber et al. (2019). [EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification](https://arxiv.org/abs/1709.00029). *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*.
11. Cimpoi et al. (2014). Describing Textures in the Wild. *CVPR*. [Describable Textures Dataset and paper](https://www.robots.ox.ac.uk/~vgg/data/dtd/).
12. Nilsback and Zisserman (2008). Automated Flower Classification over a Large Number of Classes. *ICVGIP*. [Oxford Flowers102 dataset and paper](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/).
13. He et al. (2016). [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html). *CVPR*. Reference for the ResNet-50 pilot.

Implementation sources are listed in the [upstream attribution notes](docs/UPSTREAM.md).
The frozen ViT-B/32 backbone and pretrained weights come from the
[official OpenAI CLIP repository](https://github.com/openai/CLIP).

## AI assistance

OpenAI ChatGPT/Codex assisted with baseline code generation and integration,
experiment setup and debugging, verification scripts, figures, Excel analysis,
suggested interpretations, and report-text/LaTeX drafting and revision.

Reported numerical results come from executed experiments and saved predictions.
AI-assisted consistency checks compared predictions, confusion matrices,
metrics, sample manifests, and spreadsheet formulas. Qualitative examples use
original EuroSAT images with labels traced to saved predictions. Team members
remain responsible for reviewing the implementation, checking results and
references, and interpreting the findings.
