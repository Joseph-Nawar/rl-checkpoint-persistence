# Reproducing the results

There are two levels. **Only the first has been tested end to end.**

| Level | What it does | Status |
|---|---|---|
| **1. Analysis** | Recomputes every table and figure from the saved scores | Tested in a fresh environment on the original laptop |
| **2. Training** | Trains the agents again from the listed seeds | **Not independently reproduced** |

## Level 1: analysis
Python 3.12, no GPU, no downloads beyond the packages. About three minutes on a recent laptop.

```bash
git clone https://github.com/Joseph-Nawar/rl-checkpoint-persistence.git
cd rl-checkpoint-persistence
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt

python analysis/reproduce.py         # re-runs the study's own analysis scripts
python analysis/compute_results.py   # recomputes the main results with separately written estimators
python analysis/make_figures.py      # redraws the figures
python analysis/check_report.py      # checks the report's numbers against all of the above
python analysis/check_frozen.py      # checks frozen protocols, code and data against their recorded hashes
```

`python analysis/reproduce.py --full` also repeats the audit simulations. These start several worker processes each and take roughly 20 to 40 minutes. Their saved output is already in `analysis/outputs/`.

**What to expect.** The confirmatory output should match `experiments/persistence/conf/analysis_output.txt` exactly with the pinned versions. Other library versions or processors may change the last digit of some bootstrap limits and cross-validated predictors.

To rebuild the PDF: `pip install -r requirements-pdf.txt`, then `python report/build_pdf.py`.

## Level 2: training
Training took about 7 hours for the final study alone, on an Apple M5 with 16 GB of memory. [EXPERIMENTS.md](EXPERIMENTS.md) lists every command and seed.

```bash
pip install -r requirements-experiments.txt     # in a separate environment
cd experiments/persistence
mkdir new
TASK=minatar-breakout LR=5e-3 CH=10 SCHED=const UPD=360 LR2F=1 python cont.py new/breakout_full.npz 9201
```

- Write to a new folder, as above. The original outputs are in `conf/`.
- `launch.sh` is kept exactly as it was run and expects an environment at `../env`.
- Exact numbers can differ on other hardware, because floating-point rounding is amplified during training. Compare conclusions, not digits.
