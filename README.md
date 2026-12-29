# Higher Learning Rates for a Small Language Model

MiniPLE Challenge, Track A (quality at equal tokens). Group LowLoss.
Beemnet Adem Yihdego, Roza Tesfa Tilahun, Benhur Genanew Admassu, Mahider Wondmagen Getu.

## Summary
We raised the peak learning rates of the course recipe by 25% (Muon 8e-4 -> 1.0e-3,
AdamW 6e-4 -> 7.5e-4) and trained a 146,496,016-parameter model on exactly
2,999,910,400 tokens (seed 1337, one RTX 3090).

| Run | Official fixed CE | vs supplied control |
|---|---|---|
| Control (supplied by the course, not run by us) | 3.008244 | n/a |
| Candidate (both rates up) | 2.999703 | -0.0085 |
| Ablation (Muon only up) | 3.005873 | -0.0024 |

The pre-set target (CE <= 2.9982) was not met. Results are preliminary: one seed,
development set only. See `LowLoss_report.pdf`.

## Files
- `lr125_main.patch`: one-line change to `scripts/train.sh` (candidate), commit 628f7cb
- `lr125_ablation.patch`: ablation (AdamW unchanged), commit 4169b39
- `lr125_main_logs.tgz`, `lr125_ablation_logs.tgz`: train.log, metrics.jsonl, validation.json,
  evaluation.json, losses.png (main logs also contain environment.txt)
- `data_check_output.txt`: SHA256 check of the training data against the course manifest
- `LowLoss_report.pdf`: final report; `LowLoss_progress_presentation.pptx`: slides

## Reproduce
Base: https://github.com/spindro/miniple-challenge at commit 99aa2da.
```
git clone https://github.com/spindro/miniple-challenge.git && cd miniple-challenge
git checkout 99aa2da && git apply /path/to/lr125_main.patch
bash scripts/install.sh && source .venv/bin/activate
python scripts/download_data.py
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
GPU_ID=0 OUT_DIR=runs/lr125_main bash scripts/train.sh
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_loss.py --checkpoint runs/lr125_main/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 --out runs/lr125_main/validation.json
```
For the ablation apply `lr125_ablation.patch` instead and use `OUT_DIR=runs/lr125_ablation_muon`.

Environment: Ubuntu 24.04, Python 3.12.16, PyTorch 2.8.0+cu128. Hardware: 1x RTX 3090 24 GB on Vast.ai.

## Checkpoints (not stored in Git, about 1.4 GB each)
- Candidate `lr125_main_final.pt`: SHA256 770a879d194df3313a1146a664f1d75dac2cb96ade6e3d238bd7bff2e3a3c9ee
- Ablation `lr125_ablation_final.pt`: SHA256 6cc5d93cc4ff8fe44bd4bc03777abb89cdc9a2b533ac4b7a25bffbcc23a9781b
- Supplied control (course): SHA256 c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a

Checkpoints are full training checkpoints loaded with pickle: only load files whose hash matches.
