# More Web Text in the Cooldown

MiniPLE Challenge, Track D. Fundamentals of Data Science 2026.

Team Rocket: Giovanni Rullo (2080373), Stefano Lorusso (2085279), Luca De Vecchis (1406883)

Report: `teamRocket_trackD_report.pdf`. Slides: `TrackD_TeamRocket.pdf`.

## Experiment

Track D with the Track A objective: lower validation cross-entropy (CE) at the fixed budget of 2,999,910,400 training tokens.

Model, optimizer and learning-rate schedule are the ones of the MiniPLE reference (release v1.1.0). We change only the data mixture of the last phase (the cooldown, last 0.9B tokens), from 50/25/25 to 2/3, 1/6, 1/6 (web / QA / style). Phases 1 and 2 see exactly the same data as the reference.

Hypothesis, fixed before training: the new cooldown mixture lowers the validation CE by at least 0.01 nat, and no benchmark drops by more than two standard errors of the reference score.

| Phase (tokens) | Model | L2 / QA / style (M tokens) | Share (%) |
|---|---|---|---|
| 1: 0-1.5B | both | 1500.0 / 0 / 0 | 100/0/0 |
| 2: 1.5-2.1B | both | 450.0 / 75.0 / 75.0 | 75/12.5/12.5 |
| 3: 2.1-3.0B | reference | 450.0 / 225.0 / 225.0 | 50/25/25 |
| 3: 2.1-3.0B | ours | 600.0 / 150.0 / 150.0 | 66.7/16.7/16.7 |

## Results

| Run | CE | Gain |
|---|---|---|
| Reference | 3.008244 | - |
| Seed 1337 (main) | 2.999236 | 0.0090 |
| Seed 1338 | 2.995729 | 0.0125 |
| Seed 1339 | 2.996467 | 0.0118 |
| Mean, 3 seeds | 2.997144 | 0.0111 |

The main run misses the 0.01 threshold by 0.0010, so the hypothesis is not supported. All three seeds improve on the reference (SD 0.0018, 95% t-interval 0.0065-0.0157). Benchmark differences (HellaSwag, PIQA, ARC-Easy, ARC-Challenge) stay inside the allowed range for every seed.

## Repository

- `patch/track_d_cooldown.patch`: changes to `train.py` and `prepare_data.py` (cooldown pattern l2, l2, l2, l2, qa, style and token budgets), against v1.1.0
- `colab/`: notebooks used to prepare the data on Google Colab
- `data/metadata.json`: metadata of the prepared data (sources, revisions, mixture, token counts)
- `data/data.sha256`: SHA256 of the data files
- `scripts/`: data preparation, training, evaluation and summary scripts
- `results/seed1337`, `seed1338`, `seed1339`: training logs, `metrics.jsonl`, validation and benchmark outputs, hardware and package versions for each run
- `results/reference_3b_validation.json`: reference checkpoint re-evaluated on our setup (3.008244)

## Data

Sources: Ultra-FineWeb (L2, revision 02c85641) and Ultra-FineWeb-L3 QA and Multi-Style synthetic (revision bc3b1ba9), Apache 2.0. Same tokenizer and frozen validation set as the challenge.

`stage1_l2.bin`, `tokenizer.json` and `val_l2.bin` match `baselines/3b/data.sha256` of the challenge. The three `decay_*` files differ because they were prepared again with the new cooldown budgets.

## Reproduction

All runs used one RTX 3090 on Vast.ai, PyTorch 2.8.0 + CUDA 12.8. One run takes about 10 hours.

Copy the `scripts/` folder of this repository to `~/scripts` on the machine, then:

```bash
# clone v1.1.0, apply the patch, prepare data/candidate_3b and check the hashes
bash ~/scripts/rebuild_candidate.sh

cd ~/miniple-challenge
bash scripts/install.sh
bash ~/scripts/setup_machine.sh
bash ~/scripts/preflight.sh

# training + evaluation, one run after the other
bash ~/scripts/run_queue.sh 1337 1338 1339

# reference check
python scripts/download_checkpoints.py --checkpoint 3b
python scripts/evaluate_loss.py --checkpoint baselines/3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 --out runs/reference_3b_validation.json

# summary over the three seeds
python ~/scripts/summarize_replicates.py runs/candidate_seed1337 runs/candidate_seed1338 runs/candidate_seed1339
```

`scripts/mixture_check.py` checks on CPU that the cooldown pattern gives exactly 2/3, 1/6, 1/6 and divides the 21,972 cooldown micro-batches.

## Checkpoints

The final checkpoints (about 1.4 GB each) are not in the repository. They can be downloaded from [Google Drive](https://drive.google.com/drive/folders/1vljgoTLGWWzDYE5Fm4RjsRSMhZdG86vk?usp=sharing).

| File | SHA256 |
|---|---|
| `seed1337_final_l3_mix.pt` | 6c91b62f06f33d70bfa47723b12acd6bead6f9824c68b0352a611bfe0463716e |
| `seed1338_final_l3_mix.pt` | c5fbb36711ddc01652ae4b3fafd9b79f8954c82fe23d10e1fba699982a30db5a |
| `seed1339_final_l3_mix.pt` | f7e9df2fbb4e2148b85b547c18ae3f9cdd6da6c0c1146863e3193e796d258629 |

They load with the code of the challenge, for example:

```bash
python scripts/evaluate_loss.py --checkpoint seed1337_final_l3_mix.pt --data-dir baselines/validation --batch-size 20 --out validation.json
```

## References

MiniPLE Challenge, https://github.com/spindro/miniple-challenge, release v1.1.0.
