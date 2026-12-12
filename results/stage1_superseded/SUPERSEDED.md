# Superseded results

These files are from the earlier stage-1 runs (5 datasets, CLIP ViT-B/32 only, support pool
capped at 16 then at 32 images per class). They are kept so the work history is honest, and they
are **not** the results of this study.

Why they are superseded:

- the support pool cap forced the 16-shot cells to be a single deterministic draw, so their
  standard deviation was zero and meant nothing;
- they cover five datasets and one backbone, with no linear probe, kNN or CoOp baseline and no
  paired significance tests;
- the stage-2 study re-measures every shot count with a 64-image pool, six seeds, nine datasets,
  three backbones and per-image predictions.

Cite `results/stage2/` only. The README at the repository root describes the stage-2 protocol.
