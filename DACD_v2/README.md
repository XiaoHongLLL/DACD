# DACD

This repository provides the DACD source code, training and evaluation scripts, and preprocessed datasets for five public log datasets and the controlled Train-Ticket benchmark.

## Usage

Run the scripts with Bash from this directory (a CUDA GPU is recommended; tested with Python 3.9, PyTorch, NumPy, torchdiffeq, tqdm, and pandas):

```bash
bash script/run_hdfs.sh
bash script/run_bgl.sh
bash script/run_thunderbird.sh
bash script/run_spirit.sh
bash script/run_liberty.sh
bash script/run_train_ticket.sh
```

Each entry defaults to training then evaluation; append `train` or `eval` for one stage (e.g., `bash script/run_bgl.sh eval`).
Parameters are embedded. `DEVICE`, `PYTHON_BIN`, `NUM_WORKERS`, `DATA_DIR`, `CHECKPOINT`, and `RESULT_DIR` may be set in the environment.
Checkpoints and generated outputs go to `checkpoints/` and `results/`.
Existing checkpoints are never overwritten by a training entry.

## Evaluation Outputs

- **Public datasets (`results/<dataset>/`)**: `model/evaluate_public.py` automatically exports `metrics.csv` (Tables 3–4, using `target_only_label` where the first event provides history context, plus `full_sequence_label`), `table7.csv` (`DACD` vs. `DACD w/o A`), and `predictions.csv`. In Phase I, HDFS, BGL, Thunderbird, and Spirit use the lightweight non-parametric `profile_only` normal scoring calibrated at $\ge 0.9995$ empirical quantiles of normal data, while Liberty uses parametric joint probability scoring (Eqs. 10–11); Phase II retains velocity discrepancy refinement.
- **Train-Ticket (`results/train_ticket/`)**: Thresholds are calibrated on the training split, and `model/evaluate_train_ticket.py` automatically aggregates scored positions by `run_id` to export `metrics.csv` (Table 6: Expected, Unexpected, and Overall Macro Precision/Recall/F1) and `metrics_predictions.csv`.

## Datasets

| Dataset | Event occurrences | Normal / Expected | Anomaly / Unexpected |
|---|---:|---:|---:|
| HDFS | 2,300,683 | 2,012,433 | 288,250 |
| BGL | 4,713,450 | 4,364,998 | 348,452 |
| Thunderbird | 2,000,000 | 1,993,381 | 6,619 |
| Spirit | 2,000,000 | 1,538,203 | 461,797 |
| Liberty | 2,000,000 | 1,169,860 | 830,140 |
| Train-Ticket (scored positions) | 584,320 | 158,746 | 425,574 |
