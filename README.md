# CLIP few-shot adaptation: zero-shot vs Tip-Adapter vs Tip-Adapter-F

A reproducible study of how CLIP adapts to new classes from very few examples: zero-shot
prompting, training-free Tip-Adapter, Tip-Adapter-F (cache fine-tuning), and four reference
baselines (linear probe, kNN, CoOp, single-template zero-shot). Everything in `results/stage2/`
was measured on a single GPU in one run on 12 December 2026. No number here is quoted from
another paper or filled in by hand.

Competition team: TEAM-003. Research track: Multimodal AI and vision-language models.

**Sections up to "Stage 3" describe the stage-2 study, and those are the numbers to cite for CLIP.
Stage 3 adds a second encoder (SigLIP) under the same protocol, and it is the section to cite for
that claim. The earlier pool-16 and pool-32 runs that this repository used to report are superseded.**
They are kept under `results/stage1_superseded/` for the record only: their support pool was
capped at 16 or 32 images per class, which forced the 16-shot cells to be a single deterministic
draw, and they covered five datasets and one backbone. Do not mix their numbers with these.

## Protocol

| item | value |
|---|---|
| Backbones | `openai/clip-vit-base-patch32`, `openai/clip-vit-base-patch16` on all datasets; `openai/clip-vit-large-patch14` on CIFAR-100 and EuroSAT only, frozen |
| Prompt ensemble | 10 templates, text embeddings averaged then renormalised per class; a single-template variant is also reported |
| Datasets | CIFAR-10, CIFAR-100, DTD, EuroSAT, Oxford-IIIT Pet, Oxford Flowers-102, Caltech-101, GTSRB, ImageNette |
| Test set | up to 2000 images per dataset, drawn once with a fixed seed, identical for every method, seed and shot count |
| Support pool | up to 64 images per class from the training split (Flowers-102 has 10, Caltech-101 has fewer than 64 in its smallest class) |
| Shot counts | 1, 2, 4, 8, 16, 32 where the dataset can supply them |
| Support draws | 6 per shot count. Seeds 0-2 are the primary analysis, seeds 3-5 are an independent replication with different support images |
| Metric | top-1 accuracy on the fixed test subset |
| Tip-Adapter | beta = 5.5, alpha = 1.0, cosine affinity, training-free |
| Tip-Adapter-F | cache initialised from the support set, keys fine-tuned 20 epochs, Adam, lr 1e-3, weight decay 1e-4 |
| CoOp | prompt learning over the same frozen image features, 6 seeds |
| Statistics | exact McNemar on paired per-image predictions, class-clustered paired bootstrap (10000 resamples), Holm correction within each (backbone, comparison) family |
| Hardware | one Tesla T4 (16 GB), Kaggle notebook `mohamedaymanelzoka/clip-fewshot-stage2-v9` |
| Software | Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130, transformers 5.20.2 |
| Wall clock | 8462 s (141 min) for all 9 datasets x 2 backbones plus 2 ViT-L/14 cells, dataset downloads included |

Per-image predictions for every condition are saved under `results/stage2/predictions/`, so every
test in `results/stage2/stats/` can be recomputed without a GPU.

## Datasets and coverage

| dataset | test images used | shots supported |
|---|---|---|
| cifar10 | 2000 | 1, 2, 4, 8, 16, 32 |
| cifar100 | 2000 | 1, 2, 4, 8, 16, 32 |
| dtd | 1880 | 1, 2, 4, 8, 16, 32 |
| eurosat | 2000 | 1, 2, 4, 8, 16, 32 |
| pets | 2000 | 1, 2, 4, 8, 16, 32 |
| flowers102 | 2000 | 1, 2, 4, 8 |
| caltech101 | 2000 | 1, 2, 4, 8, 16 |
| gtsrb | 2000 | 1, 2, 4, 8, 16, 32 |
| imagenette | 2000 | 1, 2, 4, 8, 16, 32 |

Flowers-102's official train split has exactly 10 images per class, so 16 and 32 shots are
impossible there. Caltech-101's smallest class has 31 images in total, which leaves fewer than 32
for support after the 70/30 split. Both cases are skipped with an explicit `SKIP` line in the run
log rather than filled with a smaller class set, because dropping classes from the support set
while keeping them in the test set silently changes what the number means.

## Results, ViT-B/32

Mean ± standard deviation over all six support draws (primary and replication together).
`n/a` means the dataset cannot support that shot count.

| dataset | zero-shot | Tip-Adapter 1 | Tip-Adapter 16 | Tip-Adapter 32 | Tip-Adapter-F 1 | Tip-Adapter-F 16 | Tip-Adapter-F 32 |
|---|---|---|---|---|---|---|---|
| cifar10 | 88.80 ± 0.00 | 89.16 ± 0.09 | 90.39 ± 0.29 | 90.65 ± 0.12 | 89.35 ± 0.18 | 90.95 ± 0.41 | 91.52 ± 0.37 |
| cifar100 | 65.50 ± 0.00 | 65.83 ± 0.12 | 67.60 ± 0.23 | 67.88 ± 0.47 | 65.92 ± 0.22 | 70.79 ± 0.40 | 72.34 ± 0.66 |
| dtd | 43.30 ± 0.00 | 43.63 ± 0.23 | 51.57 ± 0.20 | 55.06 ± 0.28 | 43.95 ± 0.13 | 63.64 ± 0.73 | 70.68 ± 0.28 |
| eurosat | 35.70 ± 0.00 | 42.56 ± 0.73 | 67.22 ± 1.11 | 73.03 ± 1.15 | 42.83 ± 0.72 | 82.24 ± 0.47 | 86.38 ± 0.53 |
| pets | 86.30 ± 0.00 | 86.12 ± 0.14 | 86.06 ± 0.36 | 85.35 ± 0.55 | 86.44 ± 0.17 | 88.99 ± 0.42 | 90.53 ± 0.35 |
| flowers102 | 64.35 ± 0.00 | 65.47 ± 0.29 | n/a | n/a | 66.16 ± 0.29 | n/a | n/a |
| caltech101 | 87.05 ± 0.00 | 87.21 ± 0.13 | 90.03 ± 0.24 | n/a | 87.27 ± 0.13 | 92.47 ± 0.58 | n/a |
| gtsrb | 25.05 ± 0.00 | 24.48 ± 1.38 | 28.27 ± 1.28 | 33.27 ± 0.98 | 25.33 ± 1.44 | 53.92 ± 0.57 | 66.85 ± 0.63 |
| imagenette | 98.95 ± 0.00 | 99.00 ± 0.00 | 99.03 ± 0.03 | 99.11 ± 0.04 | 99.03 ± 0.03 | 99.03 ± 0.04 | 99.04 ± 0.05 |

The other baselines, same backbone and same seeds:

| dataset | zero-shot | linear probe 1 | linear probe 16 | kNN 16 | CoOp 16 |
|---|---|---|---|---|---|
| cifar10 | 88.80 ± 0.00 | 68.79 ± 3.75 | 89.47 ± 0.52 | 85.76 ± 1.23 | 90.56 ± 0.68 |
| cifar100 | 65.50 ± 0.00 | 31.88 ± 2.28 | 57.23 ± 1.06 | 54.73 ± 0.72 | 68.42 ± 0.78 |
| dtd | 43.30 ± 0.00 | 31.41 ± 3.64 | 60.05 ± 0.56 | 56.85 ± 1.20 | 62.60 ± 1.15 |
| eurosat | 35.70 ± 0.00 | 48.39 ± 4.62 | 76.12 ± 0.87 | 73.35 ± 2.15 | 82.97 ± 1.14 |
| pets | 86.30 ± 0.00 | 34.91 ± 3.95 | 74.33 ± 1.17 | 65.95 ± 1.14 | 90.91 ± 0.76 |
| flowers102 | 64.35 ± 0.00 | 61.79 ± 2.25 | n/a | n/a | n/a |
| caltech101 | 87.05 ± 0.00 | 74.97 ± 0.94 | 89.58 ± 0.90 | 87.32 ± 0.27 | 91.35 ± 0.48 |
| gtsrb | 25.05 ± 0.00 | 22.93 ± 3.12 | 45.20 ± 1.88 | 44.74 ± 1.27 | 51.38 ± 4.16 |
| imagenette | 98.95 ± 0.00 | 88.78 ± 2.59 | 97.62 ± 0.47 | 96.78 ± 0.37 | 98.82 ± 0.24 |

Average over the eight datasets that support 32 shots, to show the shot-count trend in one place:

| method | 1 shot | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| tip_adapter | 67.25 | 68.18 | 69.01 | 70.55 | 72.52 | 72.05 |
| tip_adapter_f | 67.52 | 68.88 | 71.45 | 75.32 | 80.26 | 82.48 |
| linear_probe | 50.26 | 58.21 | 64.26 | 69.48 | 73.70 | 75.32 |
| knn_cosine | 48.50 | 53.53 | 56.74 | 65.00 | 70.69 | 72.62 |
| coop | 70.05 | 73.28 | 75.98 | 78.26 | 79.63 | 79.25 |

## Backbones

Mean over all six seeds, 16 shots for the adapters:

| dataset | B/32 zero-shot | B/16 zero-shot | L/14 zero-shot | B/32 TAF 16 | B/16 TAF 16 | L/14 TAF 16 |
|---|---|---|---|---|---|---|
| cifar10 | 88.80 | 89.90 | n/a | 90.95 | 92.55 | n/a |
| cifar100 | 65.50 | 69.55 | 78.40 | 70.79 | 74.45 | 81.79 |
| dtd | 43.30 | 44.47 | n/a | 63.64 | 64.28 | n/a |
| eurosat | 35.70 | 45.75 | 48.70 | 82.24 | 86.42 | 86.58 |
| pets | 86.30 | 89.05 | n/a | 88.99 | 92.53 | n/a |
| flowers102 | 64.35 | 69.65 | n/a | n/a | n/a | n/a |
| caltech101 | 87.05 | 88.60 | n/a | 92.47 | 93.75 | n/a |
| gtsrb | 25.05 | 32.80 | n/a | 53.92 | 59.26 | n/a |
| imagenette | 98.95 | 99.50 | n/a | 99.03 | 99.58 | n/a |

## Statistics

798 paired comparisons, 556 significant after Holm correction at 0.05. Each comparison
is paired on identical test images and identical support seed.

| backbone | comparison | significant after Holm | total |
|---|---|---|---|
| vit-b16 | coop vs tip_adapter_f | 29 | 51 |
| vit-b16 | coop vs zeroshot_t10 | 38 | 51 |
| vit-b16 | knn_cosine vs tip_adapter | 41 | 51 |
| vit-b16 | linear_probe vs tip_adapter_f | 42 | 51 |
| vit-b16 | linear_probe vs zeroshot_t10 | 42 | 51 |
| vit-b16 | tip_adapter vs zeroshot_t10 | 24 | 51 |
| vit-b16 | tip_adapter_f vs tip_adapter | 24 | 51 |
| vit-b32 | coop vs tip_adapter_f | 24 | 51 |
| vit-b32 | coop vs zeroshot_t10 | 39 | 51 |
| vit-b32 | knn_cosine vs tip_adapter | 43 | 51 |
| vit-b32 | linear_probe vs tip_adapter_f | 43 | 51 |
| vit-b32 | linear_probe vs zeroshot_t10 | 43 | 51 |
| vit-b32 | tip_adapter vs zeroshot_t10 | 27 | 51 |
| vit-b32 | tip_adapter_f vs tip_adapter | 27 | 51 |
| vit-l14 | coop vs tip_adapter_f | 9 | 12 |
| vit-l14 | coop vs zeroshot_t10 | 10 | 12 |
| vit-l14 | knn_cosine vs tip_adapter | 12 | 12 |
| vit-l14 | linear_probe vs tip_adapter_f | 11 | 12 |
| vit-l14 | linear_probe vs zeroshot_t10 | 11 | 12 |
| vit-l14 | tip_adapter vs zeroshot_t10 | 7 | 12 |
| vit-l14 | tip_adapter_f vs tip_adapter | 10 | 12 |

- The replication agrees with the primary analysis: the mean absolute difference between the
  seeds 0-2 and seeds 3-5 means is 0.69 points over 786 conditions
  (median 0.32, 95th percentile 2.58,
  max 5.80).
- Leave-one-dataset-out regression of the 16-shot Tip-Adapter-F gain on zero-shot accuracy:
  out-of-sample R2 = 0.5468, in-sample r = -0.8759, over 8 datasets. The gain is
  larger where zero-shot is weaker. With eight datasets that slope is descriptive, not a law.
- Bootstrap intervals resample classes, not images. CIFAR-10 has only ten clusters, so its
  intervals are wide; the exact McNemar test on 2000 paired images is the stronger test there.

## Ablations, ViT-B/32 at 16 shots

Mean over the eight datasets that support 16 shots.

| knob | setting | mean over datasets | per-dataset spread |
|---|---|---|---|
| (default) | beta 5.5, alpha 1.0, 20 epochs, pool 64 | 72.52 | 28.3 to 99.0 |
| beta | 1.0 | 70.13 | 26.2 to 99.1 |
| beta | 10.0 | 72.46 | 29.3 to 99.0 |
| beta | 20.0 | 70.99 | 28.4 to 99.0 |
| beta | 3.0 | 71.99 | 27.4 to 99.1 |
| alpha | 0.5 | 70.83 | 27.2 to 99.0 |
| alpha | 2.0 | 74.01 | 32.8 to 99.1 |
| alpha | 5.0 | 74.19 | 36.2 to 99.2 |
| ft_epochs | 10 | 78.65 | 49.0 to 99.0 |
| ft_epochs | 40 | 81.14 | 56.8 to 99.0 |
| ft_epochs | 5 | 76.54 | 40.9 to 99.0 |
| pool | 16 | 72.63 | 27.4 to 99.0 |
| pool | 32 | 72.65 | 29.4 to 99.0 |

## Cost

| backbone | encoder ms/image (median, range) | adapter ms/image (median) |
|---|---|---|
| vit-b32 | 9.0 (6.4 to 10.3) | 0.0735 |
| vit-b16 | 17.3 (16.9 to 19.3) | 0.0723 |
| vit-l14 | 71.5 (68.7 to 74.3) | 0.1196 |

Feature extraction is a small part of the total: 190 s for B/32, 270 s for B/16 and 188 s for
L/14 across all datasets. The sweep and the fine-tuning epochs dominate.

## Stage 3: the same protocol on a second encoder (SigLIP)

The stage-2 conclusions are about CLIP. To test whether they survive a different pre-training
family, the same protocol was run on `google/siglip-base-patch16-224` (ViT-B/16, 768-dim joint
embedding, SigLIP's own preprocessing and 64-token text length), on five datasets, six seeds,
shots 1 to 32, with no CoOp and no ablations. CoOp was left out because the crossover claim is
already made on CLIP; the question here is the ordering of the cheap rules and the
zero-shot-to-gain relationship.

| dataset | zero-shot | Tip-Adapter 16 | Tip-Adapter-F 1 | Tip-Adapter-F 16 | Tip-Adapter-F 32 | linear probe 16 | kNN 16 |
|---|---|---|---|---|---|---|---|
| eurosat | 41.10 ± 0.00 | 66.10 ± 1.09 | 44.26 ± 0.94 | 84.83 ± 0.97 | 89.41 ± 0.54 | 81.17 ± 1.40 | 78.62 ± 2.08 |
| dtd | 64.26 ± 0.00 | 68.73 ± 0.33 | 64.70 ± 0.17 | 76.05 ± 0.43 | 81.89 ± 0.33 | 72.50 ± 0.56 | 68.16 ± 0.51 |
| pets | 91.80 ± 0.00 | 94.23 ± 0.33 | 92.51 ± 0.25 | 94.56 ± 0.30 | 94.65 ± 0.23 | 90.46 ± 0.90 | 86.47 ± 1.10 |
| cifar100 | 72.70 ± 0.00 | 75.09 ± 0.34 | 73.08 ± 0.12 | 77.84 ± 0.39 | 78.93 ± 0.21 | 68.62 ± 0.69 | 64.08 ± 0.65 |
| gtsrb | 42.05 ± 0.00 | 58.94 ± 1.35 | 43.99 ± 0.66 | 71.39 ± 0.98 | 79.29 ± 0.26 | 61.78 ± 1.53 | 60.46 ± 1.25 |

Means over the five datasets, all six seeds: Tip-Adapter 72.62 at 16 shots and 76.19 at 32,
Tip-Adapter-F 80.93 and 84.83, linear probe 74.91 and 79.23, kNN 71.56 and 76.56.

What replicates and what does not:

- The ordering replicates: Tip-Adapter-F is the best of the four cheap rules on 5 of 5 datasets
  at 8, 16 and 32 shots, and on 4 of 5 at 2 and 4 shots.
- On SigLIP the training-free cache does **not** beat a linear probe (74.91 against 72.62 at 16
  shots), while the fitted cache does at both 16 and 32 shots. That is a difference from CLIP and
  it is reported as one.
- The zero-shot-to-gain relationship holds in direction. Gain from zero-shot to Tip-Adapter-F at
  16 shots: EuroSAT +43.73, GTSRB +29.34, DTD +11.79, CIFAR-100 +5.14, Pet +2.76. In-sample
  correlation r = -0.9125, leave-one-dataset-out out-of-sample R2 = 0.3571 on five datasets, against
  0.547 on eight with CLIP. The shape replicates, the predictive fit is weaker and rests on five
  points.
- 119 of 150 paired comparisons are significant after Holm correction.

The test split is not assumed to match: the saved per-image labels of this run were compared
against the CLIP stage-2 run for all five datasets and are identical, so both families were
scored on exactly the same images in the same order.

### Temperature sensitivity

The main sweep applies a fixed cosine temperature of 100 to both families, so the adapters are
compared under identical settings. SigLIP has its own learned logit scale, exp(logit_scale) =
117.33, and the sensitivity run repeats CIFAR-100 and EuroSAT with that value instead, three
seeds, shots 1/4/16/32.

| dataset | method | shots | fixed T=100 | learned T=117.33 | delta |
|---|---|---|---|---|---|
| cifar100 | tip_adapter | 1 | 73.18 | 73.15 | -0.03 |
| cifar100 | tip_adapter | 4 | 73.77 | 73.60 | -0.17 |
| cifar100 | tip_adapter | 16 | 75.08 | 75.17 | +0.08 |
| cifar100 | tip_adapter | 32 | 75.35 | 75.50 | +0.15 |
| cifar100 | tip_adapter_f | 1 | 73.15 | 73.08 | -0.07 |
| cifar100 | tip_adapter_f | 4 | 75.32 | 75.25 | -0.07 |
| cifar100 | tip_adapter_f | 16 | 77.87 | 77.75 | -0.12 |
| cifar100 | tip_adapter_f | 32 | 78.90 | 79.05 | +0.15 |
| eurosat | tip_adapter | 1 | 43.43 | 42.97 | -0.47 |
| eurosat | tip_adapter | 4 | 50.70 | 49.65 | -1.05 |
| eurosat | tip_adapter | 16 | 66.37 | 64.33 | -2.03 |
| eurosat | tip_adapter | 32 | 73.28 | 72.28 | -1.00 |
| eurosat | tip_adapter_f | 1 | 44.28 | 43.73 | -0.55 |
| eurosat | tip_adapter_f | 4 | 57.18 | 55.02 | -2.17 |
| eurosat | tip_adapter_f | 16 | 84.75 | 84.10 | -0.65 |
| eurosat | tip_adapter_f | 32 | 89.43 | 89.22 | -0.22 |

Zero-shot, linear probe and kNN are identical to the last digit between the two runs, which is
what should happen: argmax is invariant to a positive temperature and the probe and kNN never see
the text logits. The adapters move by at most 2.17 points and the ordering does not change, so
the fixed-100 choice is not load-bearing for the paper's conclusions. The learned scale is close
to 100, so this is a mild check, not a test of a very different temperature regime.

## Two defects found and fixed during this stage

Both were caught by comparing the run against itself, not by trusting it:

1. The 16-shot ablation block sampled 16 support images per class without checking that the class
   had 16 to give. Flowers-102 has 10 per class, so the first stage-2 run died there and aborted
   the rest of that backbone's dataset list. The sampler now refuses a condition it cannot fill
   and logs `SKIP`.
2. The same sampler silently dropped classes that could not supply the requested shot count, which
   shrank the class set while the test set stayed full. Caltech-101 at 32 shots read 27.6 for a
   linear probe that scores 89.6 at 16 shots. Every condition now requires every class to supply
   the full shot count, or it is skipped. That is why Caltech-101 stops at 16 shots above.

The run that produced `results/stage2/` is the third run of the stage-2 script; the first two were
discarded whole rather than patched cell by cell. Their numbers are not in this repository.

## Reproducing

```bash
python3 code/experiment_stage2.py       # writes summary_all.csv, timing.csv, env.json and per-image predictions
python3 code/stats_pipeline.py --pred-dir results/stage2/predictions --out-dir results/stage2/stats --boot 10000
```

The experiment script downloads the nine datasets through torchvision (and ImageNette over HTTPS),
extracts CLIP features once per dataset, then evaluates every condition on cached features. It is
written to run on a single CUDA GPU; on CPU it will finish but slowly. `results/stage2/env.json`
records the exact library versions, GPU and start time of the reported run.

## Files

- `code/experiment_stage2.py` - the experiment script that produced `results/stage2/`
- `code/stats_pipeline.py` - the statistics pipeline (McNemar, clustered bootstrap, Holm, LODO)
- `results/stage2/summary_all.csv` - one row per dataset, backbone, method, shot count and seed
- `results/stage2/timing.csv` - encoder and adapter cost per dataset
- `results/stage2/env.json`, `results/stage2/done.json` - run environment and completion record
- `results/stage2/run.log` - full log of the reported run
- `results/stage2/stats/table_main.csv` - mean and sd per condition, split primary / replication / all
- `results/stage2/stats/headline.csv` - the same, primary and replication side by side
- `results/stage2/stats/tests_mcnemar.csv`, `tests_bootstrap.csv`, `tests_holm.csv` - paired tests
- `results/stage2/stats/lodo_vit-b32.csv`, `lodo_vit-b16.csv` - leave-one-dataset-out regressions
- `results/stage2/predictions/` - per-image predictions, gzipped, one file per backbone and dataset
- `code/experiment_siglip.py` - the stage-3 SigLIP script
- `results/stage3_siglip/` - stage-3 summary, timing, env, run log, `stats/`, `predictions/`,
  and `temperature_sensitivity/` with its own predictions and statistics
- `code/stage1/clip_fewshot_experiment.py`, `results/stage1_superseded/`, `notebooks/stage1/` -
  the superseded earlier runs, kept for the record
