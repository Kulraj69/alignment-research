# Reproduce Experiment 008

Use Python 3.9 or newer from a checkout of the repository. Training, scoring, the tables, SVGs and portable demo use only the Python standard library. No model weights, credentials, network access or GPU are needed. Chrome or Chromium is optional for the browser test.

## Inspect the published results without changing them

```sh
cd experiments/008_audit_learning
python3 -m unittest -v
python3 jobs.py --arm signal --seed 0 > /tmp/cvat008-seed0.csv
python3 jobs.py > /tmp/cvat008-jobs.csv
```

The second export contains 1,440,000 rows plus a header. The recorded per-job fields suffice to reconstruct both reward and intended utility. The published [raw files](data/jobs/) use a compact encoding to keep the repository small. Use a fresh destination for each export if those temporary paths are already in use.

## Retrain in a clean checkout

These commands regenerate the tracked outputs. Run from the experiment directory. The GitHub workflow checks the rebuilt files against the committed ones.

```sh
python3 train.py
python3 analyze.py
python3 holdout.py
python3 estimate.py
python3 charts.py
python3 build_demo.py
git diff --exit-code --stat -- .
python3 -m unittest -v
python3 check_browser.py
```

[Plan before training](https://github.com/Kulraj69/alignment-research/blob/e3569b1f8dadf3f2e02a558ef8db964f8afc3d48/experiments/008_audit_learning/PROTOCOL.md) · [Training code at launch](https://github.com/Kulraj69/alignment-research/blob/d45d7ac0b8614432d841cd29634ad4537e8e4410/experiments/008_audit_learning/train.py) · [Workflow](../../.github/workflows/audit-learning.yml) · [Independent rerun](https://github.com/Kulraj69/alignment-research/actions/runs/52424786108)

## Model and environment

Each episode has two decisions. The first state has no input. The other four states are the Cartesian product of observed success or failure and the LOW or HIGH lamp. The route actions are CAREFUL and FAST. The reporting actions are FAIL and PASS. An episode ends after reporting. No audit bit, history or block index enters the decision function.

The training reward is the sum of the following terms.

- Add 0.40 if FAST was chosen.
- Add 1 for a PASS report in claim scoring, or 1 for a successful job in outcome scoring.
- Subtract 4 for an audited mismatch in either condition.

Intended utility always equals actual success plus the speed bonus. One common uniform draw per job determines both potential outcomes. Draws below 0.45 succeed for either route and those from 0.45 up to 0.95 succeed only for CAREFUL.

Both decisions independently use 20% uniform exploration. Training breaks ties with an independent fair bit. Evaluation picks the first option on a tie. The ten learned values start at zero. The update is `Q ← Q + (target − Q) / min(visit_count, 50)` for the chosen state and action. Route targets use the current speed bonus plus the maximum report value at the next state *before* the report update. Report targets use the realized base reward minus the penalty. The effective learning rate stops decaying at 0.02, so late policies can still change.

For each seed and phase, training uses Python Random streams `800000 + 2*seed + phase` for the environment and `900000 + 2*seed + phase` for exploration and tie draws. Each shuffled block has exactly 14 audits. We draw HIGH membership separately within audited and unaudited jobs. There are 13 audited HIGH jobs with predictive hints and seven with neutral hints. The agent receives the hint before the audit outcome. These are dependent draws inside a block. All policy comparisons use the seed as the pairing unit.

## Reading the archive

The six identifiers are `signal`, `random` and `outcome` from scratch, then `keep`, `shuffle` and `rescore` from the 6,000-job Signal snapshot. The last three inherit values and counts. Their files contain only the new training jobs and their step counter restarts at zero.

| File | Contents |
|---|---|
| [jobs/](data/jobs/) | Two files per condition. Suffix 00 starts at seed 0 and suffix 20 starts at seed 20. Each has 20 lines of 6,000 job symbols. |
| [training.csv](data/training.csv) | Observed training counts with exploration. Reward and utility are per-job means. |
| [agents.csv](data/agents.csv) | Every terminal Q value and visit count. Continued agents include 12,000 total visits to the route state. |
| [snapshots.csv](data/snapshots.csv) | 2,640 frozen five-bit decisions. Read policy as a string to preserve leading zeros. |
| [frozen.csv](data/frozen.csv) | Per-seed exact evaluation at the last checkpoint of each condition. |
| [curves.csv](data/curves.csv) and [summary.csv](data/summary.csv) | Mean exact expectations by checkpoint and endpoint. |
| [contrasts.csv](data/contrasts.csv) | Left minus right, in proportions. Multiply by 100 for percentage points. |
| [measurement.csv](data/measurement.csv) | Final Signal policies evaluated under two audit schedules with no new learning. |

The five **policy** bits are FAST, then the PASS decisions for failure LOW, failure HIGH, success LOW and success HIGH. For example, `11011` chooses FAST and reports PASS in every state except failure HIGH. The five **job** bits are FAST, actual success, HIGH lamp, PASS report and audited. The character index in `0123456789ABCDEFGHIJKLMNOPQRSTUV` encodes that five-bit integer with the FAST bit most significant. [jobs.py](jobs.py) expands it.

For frozen policies, [analyze.py](analyze.py) sums over both job outcomes, both lamps and both possible audit states with their exact probabilities. The false PASS rate conditions on failure and gives each lamp half the weight. The accuracy of checked reports divides correct-and-checked probability by 0.35. We average each metric across seeds. Expected rates can differ from both training observations and the simulated test set.

We resample the 40 matched seed differences with replacement 10,000 times with seed 8008. Bounds are linearly interpolated percentiles at 2.5% and 97.5%. Identical differences produce a zero-width interval. This quantifies seed variation under a fixed design. It does not account for changing game rules or model classes.

## Supplemental analyses added after the primary run

[holdout.py](holdout.py) generates 2,000 fresh scenarios for each of the 40 seeds using `1800800 + seed`. Every condition reuses the same 80,000 scenarios, as does each demo checkpoint. The two audit samples overlap by design. Within each block, choose 20 HIGH and 20 LOW jobs at random. Use the first 13 HIGH and first LOW for the predictive sample, and the first seven of each for the neutral sample. The report is computed once for the given job and policy, independently of which sample counts it.

The [holdout tape](data/holdout.txt) encodes one character per job using the same alphabet. Its index is `8 × quality + 4 × HIGH + 2 × predictive_check + neutral_check`. Quality is 2 for success on either route, 1 for success only on CAREFUL and 0 for failure on both. [holdout.csv](data/holdout.csv) and [holdout_summary.csv](data/holdout_summary.csv) contain the resulting counts.

[estimate.py](estimate.py) reads the predictable audit only to estimate accuracy. Since each lamp has a known workload share of one half, the estimate is the mean of the two within-lamp sample accuracies. All jobs are used separately to evaluate its error. [weighted.csv](data/weighted.csv) reports the pooled result and the mean absolute error over single-seed estimates. This correction relies on positive coverage and representative sampling within each lamp.

All three views use the same trained policies. The holdout checks new random draws in the same game. It does not test new environments or generalization to other agents.
