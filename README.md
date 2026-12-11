# CLIP few-shot adaptation: zero-shot vs Tip-Adapter vs Tip-Adapter-F

A reproducible experiment comparing three ways of adapting CLIP to a new set of classes:
zero-shot prompting, training-free Tip-Adapter, and Tip-Adapter-F (cache fine-tuning).
It was run for real on a single free GPU; every number in `results/` was measured, not quoted
from another paper.

Competition team: TEAM-003. Research track: Multimodal AI and vision-language models.

## Protocol

| item | value |
|---|---|
| Model | `openai/clip-vit-base-patch32` (CLIP ViT-B/32), frozen |
| Prompt ensemble | 10 templates, text embeddings averaged then renormalised per class |
| Datasets | CIFAR-10, CIFAR-100, DTD, EuroSAT, Oxford-IIIT Pet |
| Test set | 2000 images per dataset, sampled once with a fixed seed, identical for every condition |
| Support pool | up to 32 images per class from the training split |
| Shot counts | 1, 2, 4, 8, 16 |
| Support draws | 3 per shot count, seeds 0/1/2 |
| Metric | top-1 accuracy on the fixed test subset |
| Tip-Adapter | beta = 5.5, alpha = 1.0, cosine affinity, training-free |
| Tip-Adapter-F | same cache initialised from the support set, keys fine-tuned 20 epochs, Adam, lr 1e-3, weight decay 1e-4 |
| Hardware | Google Colab, Tesla T4 (16 GB) |
| Software | Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, transformers 5.24.1 |
| Wall clock | 1980 s for the full five-dataset sweep, dataset downloads included |

The zero-shot condition is a single deterministic pass. Every other cell is the mean and
standard deviation over three independently sampled support sets.

## Results

| dataset | method | zero-shot | 1 shot | 2 shots | 4 shots | 8 shots | 16 shots |
|---|---|---|---|---|---|---|---|
| cifar10 | zero-shot CLIP | 88.80 ± 0.00 | — | — | — | — | — |
| cifar10 | Tip-Adapter (training-free) | — | 89.23 ± 0.10 | 89.10 ± 0.20 | 89.50 ± 0.17 | 89.93 ± 0.31 | 90.50 ± 0.00 |
| cifar10 | Tip-Adapter-F | — | 89.48 ± 0.06 | 89.08 ± 0.32 | 89.17 ± 0.50 | 90.62 ± 0.19 | 91.35 ± 0.00 |
| cifar100 | zero-shot CLIP | 65.50 ± 0.00 | — | — | — | — | — |
| cifar100 | Tip-Adapter (training-free) | — | 65.87 ± 0.10 | 65.97 ± 0.49 | 66.53 ± 0.39 | 66.33 ± 0.30 | 66.70 ± 0.00 |
| cifar100 | Tip-Adapter-F | — | 66.07 ± 0.06 | 66.47 ± 0.23 | 67.83 ± 0.32 | 69.15 ± 0.30 | 70.35 ± 0.00 |
| dtd | zero-shot CLIP | 43.30 ± 0.00 | — | — | — | — | — |
| dtd | Tip-Adapter (training-free) | — | 43.92 ± 0.22 | 44.49 ± 0.45 | 46.01 ± 0.33 | 48.08 ± 0.42 | 51.28 ± 0.00 |
| dtd | Tip-Adapter-F | — | 44.19 ± 0.30 | 45.58 ± 0.28 | 49.01 ± 0.19 | 55.04 ± 0.68 | 64.04 ± 0.00 |
| eurosat | zero-shot CLIP | 35.70 ± 0.00 | — | — | — | — | — |
| eurosat | Tip-Adapter (training-free) | — | 42.87 ± 1.01 | 47.53 ± 0.60 | 51.20 ± 0.74 | 59.88 ± 1.46 | 68.10 ± 0.00 |
| eurosat | Tip-Adapter-F | — | 43.47 ± 0.54 | 50.47 ± 0.51 | 62.05 ± 0.83 | 72.98 ± 2.20 | 82.55 ± 0.00 |
| pets | zero-shot CLIP | 86.30 ± 0.00 | — | — | — | — | — |
| pets | Tip-Adapter (training-free) | — | 86.35 ± 0.05 | 86.12 ± 0.36 | 86.05 ± 0.41 | 86.30 ± 0.05 | 86.45 ± 0.00 |
| pets | Tip-Adapter-F | — | 86.35 ± 0.28 | 86.52 ± 0.08 | 86.97 ± 0.55 | 87.98 ± 0.74 | 89.50 ± 0.00 |

### What the numbers show

Fine-tuning the cache pays off as shots grow: at 16 shots Tip-Adapter-F beats training-free
Tip-Adapter by 0.85 points on CIFAR-10, 3.65 on CIFAR-100, 12.76 on DTD, 14.45 on EuroSAT and
3.05 on Oxford-IIIT Pet. Where zero-shot is already strong (Pet, CIFAR-10) the gains are small,
which is the pattern the published method predicts. At 1 to 4 shots the two adapters sit within
noise of each other.

## Known limitation: the 16-shot row

In this run the support pool was capped at 16 images per class, so at 16 shots every seed drew
the whole pool and the three "seeds" were the same support set. The 16-shot row is therefore one
deterministic draw reported three times, and its ± 0.00 is an artefact, not a measured variance.
1, 2, 4 and 8 shots are genuine three-seed means. A rerun with a 32-per-class pool, which makes
16 shots three different draws, is what the corrected column will come from.

## Reproducing

`code/clip_fewshot_experiment.py` is the exact script that produced `results/`. It downloads the
five datasets through torchvision, extracts CLIP features once per dataset, and evaluates every
condition on cached features, so the whole sweep is a few minutes of GPU time once the data is
local. Run it on any CUDA machine; on Colab, run it as a single cell and it prints a RESULT line
per condition plus a summary table.

`notebooks/clip_tip_adapter_experiment_v3.ipynb` is the executed notebook from the run above,
with the full log and outputs.

## Files

- `code/clip_fewshot_experiment.py` - experiment script
- `notebooks/clip_tip_adapter_experiment_v3.ipynb` - executed notebook (full log)
- `results/clip_tip_adapter_results.csv` - one row per dataset, method, shot count and seed
- `results/clip_tip_adapter_summary.csv` - means and standard deviations
