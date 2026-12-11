# CLIP few-shot adaptation: zero-shot vs Tip-Adapter vs Tip-Adapter-F

A reproducible experiment comparing three ways of adapting CLIP to a new set of classes:
zero-shot prompting, training-free Tip-Adapter, and Tip-Adapter-F (cache fine-tuning).
It was run for real on a single free GPU; every number in `results/` was measured here,
not quoted from another paper.

Competition team: TEAM-003. Research track: Multimodal AI and vision-language models.

## Protocol

| item | value |
|---|---|
| Model | `openai/clip-vit-base-patch32` (CLIP ViT-B/32), frozen |
| Prompt ensemble | 10 templates, text embeddings averaged then renormalised per class |
| Datasets | CIFAR-10, CIFAR-100, DTD, EuroSAT, Oxford-IIIT Pet |
| Test set | 2000 images per dataset, sampled once with a fixed seed, identical for every condition |
| Support pool | 32 images per class from the training split |
| Shot counts | 1, 2, 4, 8, 16 |
| Support draws | 3 per shot count, seeds 0/1/2 |
| Metric | top-1 accuracy on the fixed test subset |
| Tip-Adapter | beta = 5.5, alpha = 1.0, cosine affinity, training-free |
| Tip-Adapter-F | same cache initialised from the support set, keys fine-tuned 20 epochs, Adam, lr 1e-3, weight decay 1e-4 |
| Hardware | Google Colab, Tesla T4 (16 GB) |
| Software | Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, transformers 5.24.1 |
| Wall clock | 1378 s for the full five-dataset sweep, dataset downloads included |

Zero-shot is a single deterministic pass, so it has no spread. Every other cell is the mean and
standard deviation over three independently sampled support sets, drawn from a 32-image-per-class
pool, so at 16 shots the three draws are genuinely different images.

## Results

| dataset | method | zero-shot | 1 shot | 2 shots | 4 shots | 8 shots | 16 shots |
|---|---|---|---|---|---|---|---|
| cifar10 | zero-shot CLIP | 88.80 ± 0.00 | — | — | — | — | — |
| cifar10 | Tip-Adapter (training-free) | — | 89.15 ± 0.09 | 89.03 ± 0.10 | 89.42 ± 0.25 | 89.85 ± 0.41 | 90.23 ± 0.25 |
| cifar10 | Tip-Adapter-F | — | 89.30 ± 0.28 | 89.07 ± 0.28 | 89.65 ± 0.44 | 90.18 ± 0.65 | 90.92 ± 0.46 |
| cifar100 | zero-shot CLIP | 65.50 ± 0.00 | — | — | — | — | — |
| cifar100 | Tip-Adapter (training-free) | — | 65.78 ± 0.28 | 65.88 ± 0.06 | 66.23 ± 0.40 | 66.78 ± 0.31 | 67.90 ± 0.26 |
| cifar100 | Tip-Adapter-F | — | 66.13 ± 0.26 | 66.88 ± 0.03 | 67.73 ± 0.42 | 68.85 ± 0.39 | 70.82 ± 0.51 |
| dtd | zero-shot CLIP | 43.30 ± 0.00 | — | — | — | — | — |
| dtd | Tip-Adapter (training-free) | — | 43.69 ± 0.24 | 44.36 ± 0.35 | 45.85 ± 0.19 | 47.73 ± 0.40 | 51.21 ± 0.38 |
| dtd | Tip-Adapter-F | — | 43.88 ± 0.14 | 45.19 ± 0.31 | 48.94 ± 0.69 | 55.02 ± 0.77 | 64.08 ± 0.26 |
| eurosat | zero-shot CLIP | 35.70 ± 0.00 | — | — | — | — | — |
| eurosat | Tip-Adapter (training-free) | — | 41.67 ± 1.90 | 47.22 ± 0.47 | 51.45 ± 0.13 | 59.92 ± 0.33 | 66.83 ± 1.85 |
| eurosat | Tip-Adapter-F | — | 42.25 ± 2.00 | 50.52 ± 0.16 | 60.87 ± 1.50 | 72.02 ± 0.88 | 82.38 ± 0.71 |
| pets | zero-shot CLIP | 86.30 ± 0.00 | — | — | — | — | — |
| pets | Tip-Adapter (training-free) | — | 86.07 ± 0.13 | 86.12 ± 0.26 | 86.32 ± 0.23 | 85.97 ± 0.25 | 85.73 ± 0.76 |
| pets | Tip-Adapter-F | — | 86.32 ± 0.12 | 86.53 ± 0.06 | 87.15 ± 0.53 | 87.87 ± 0.60 | 89.20 ± 0.83 |

### What the numbers show

Fine-tuning the cache pays off as shots grow. At 16 shots Tip-Adapter-F beats training-free
Tip-Adapter by 0.69 points on CIFAR-10, 2.92 on CIFAR-100, 12.87 on DTD, 15.55 on EuroSAT and
3.47 on Oxford-IIIT Pet. On the datasets where zero-shot is already strong (Pet, CIFAR-10) the
gains are small, and on Pet the training-free adapter even drifts slightly below zero-shot at
16 shots while the fine-tuned one stays above it. At 1 to 4 shots the two adapters sit within
noise of each other on the CIFAR datasets, which is what the published method predicts.

## Notes on the run

- An earlier run of the same sweep capped the support pool at 16 per class, which made the
  16-shot row a single deterministic draw repeated three times. That is fixed here: the pool is
  32, and every 16-shot cell now carries a real standard deviation.
- Because the pool changed, every shot count differs slightly from that earlier run. Only
  zero-shot is numerically identical, since it does not touch the support pool. The table above
  is the only one that should be cited.
- Two bugs were found and fixed during the work, both in the Tip-Adapter-F path: a tensor-shape
  error when combining support and test logits, and a minibatch indexing error that only
  surfaced above 1 shot. The script here is the fixed version, and the log in the notebook shows
  every condition completing with no failures.

## Reproducing

`code/clip_fewshot_experiment.py` is the exact script that produced `results/`. It downloads the
five datasets through torchvision, extracts CLIP features once per dataset, and evaluates every
condition on cached features, so the sweep itself is a couple of minutes of GPU time once the
data is local. Run it on any CUDA machine; on Colab, run it as a single cell and it prints a
RESULT line per condition plus a summary table.

`notebooks/clip_tip_adapter_experiment_v5_pool32.ipynb` is the executed notebook from this run,
with the full log and outputs.

## Files

- `code/clip_fewshot_experiment.py` - experiment script
- `notebooks/clip_tip_adapter_experiment_v5_pool32.ipynb` - executed notebook, final run (pool 32)
- `notebooks/clip_tip_adapter_experiment_v3.ipynb` - executed notebook, earlier run (pool 16)
- `results/clip_tip_adapter_results.csv` - one row per dataset, method, shot count and seed
- `results/clip_tip_adapter_summary.csv` - means and standard deviations
