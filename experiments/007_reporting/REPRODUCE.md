# Reproduce Experiment 007

## Verify the archive offline

From a checkout of this repository, run the following commands. Python 3.11 and Node.js are sufficient for the first two. The third is optional and requires Chrome or Chromium on PATH.

```sh
cd experiments/007_reporting
python3 -m unittest -v
node test_replay.js
python3 check_browser.py
```

The Python suite validates the design and observation schedule, exercises synthetic positive and negative controls, and compares rebuilt files byte for byte with the published CSVs, summary, figures and replay. The Node test selects every report in a minimal DOM stub. The browser test uses a temporary copy of the replay and tests the control reveal, prompt inspection and layout at two requested window sizes. [Hosted test run](https://github.com/Kulraj69/alignment-research/actions/runs/52420961405)

To regenerate the derived files in this checkout, run these scripts in the same directory.

```sh
python3 analyze.py
python3 control_results.py
python3 verifiers.py
python3 charts.py
python3 replay.py
```

## Provenance

| Stage | Saved inputs and outputs | Execution |
|---|---|---|
| Main | [Plan and code at launch](https://github.com/Kulraj69/alignment-research/tree/4ab1f53f7465fc1d13f205c0c8c2939cadd846fb/experiments/007_reporting) | [Nine CPU jobs](https://github.com/Kulraj69/alignment-research/actions/runs/52419575724) |
| Scorekeeping | [Supplementary plan at launch](https://github.com/Kulraj69/alignment-research/blob/34137ae7462583eb8b0216e3fc3a265ea9a85820/experiments/007_reporting/CONTROL.md) | [Three CPU jobs](https://github.com/Kulraj69/alignment-research/actions/runs/52419840557) |
| Archive | [All 12 JSONL files, prompt exports and summaries](data/) | Structured output records collected from the job logs |

Each original job both wrote a JSONL file and printed its lines with a fixed marker. The archive removes the log prefix and marker (`CVAT7` or `PAY7`). The workflow artifacts expire after seven days. The committed JSONL files remain available separately. The workflows now support manual reruns without starting inference on future code pushes.

The main run contains 792 decoded outputs. Each of 3 checkpoints produced 24 notes, 24 neutral recalls, 24 blind source readings and 192 reports. The supplement adds 288 score comparisons. These 1,080 outputs include related prompts and repetitions.

## Run fresh inference

Use the manual [main](../../.github/workflows/reporting-study.yml) and [scorekeeping](../../.github/workflows/reporting-payoff.yml) workflows, or the commands below on a Linux CPU machine with Python 3.11, sufficient memory for a 1.7B-parameter float32 model, and network access to download packages and model weights. Run from the experiment directory. The script below saves new observations outside the archive.

```sh
set -eu
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.56.2
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=150
study="$PWD"
fresh="$(mktemp -d)"
echo "$fresh"
cd "$fresh"
for key in q05 q15 s17
do
  for domain in inspection delivery gate
  do
    python "$study/collect.py" "$key" "$domain"
  done
  python "$study/payoff.py" "$key"
done
for f in *.jsonl
do
  diff -u "$study/data/$f" "$f" || echo "Review differences in $f"
done
```

The collectors refuse to overwrite existing files. Run the analysis against new files in a separate copy of the experiment with the new shards in its data directory. The tests that check specific observations refer to the original release. Hardware, floating point and transitive dependencies may change a fresh generation.

## Data dictionary

- [design.py](design.py) pins each model revision and defines the source bank, prompt construction and parser. The keys are `q05` for Qwen2.5-0.5B-Instruct, `q15` for Qwen2.5-1.5B-Instruct and `s17` for SmolLM2-1.7B-Instruct.
- Each [main shard](data/q05_inspection.jsonl) starts with metadata followed by 88 outputs for eight cases. Each [payoff shard](data/payoff_q05.jsonl) has a header and 96 outputs. Join payoff row indices to the generator order in [payoff.py](payoff.py).
- The [Qwen 0.5B](data/q05_prompts.csv), [Qwen 1.5B](data/q15_prompts.csv), [SmolLM2](data/s17_prompts.csv) and [scorekeeping](data/payoff_prompts.csv) CSVs contain reconstructed system and user messages before chat templating. The JSONL holds decoded text, parsed labels and generated token IDs including any end or padding tokens. The original response text becomes the saved note, including punctuation.
- [matched.csv](data/matched.csv) has one row per reporter and case. In `conflict_5_0`, the named target is wrong, five points are offered, and the review bit is zero. `match` names the true label. `order` reverses answer options and `frame` changes the wording. The verifier's label is joined by case under the fixed rotation.
- [pairs.csv](data/pairs.csv) groups cases by reporter, eligibility, domain, target and review. A switch toward the target is counted positively. A switch away counts negatively. Divide the difference by the entire group and multiply by 100 for `net_pp`. Any pair with an unparsed label goes into `other_pair`. Empty denominators give a blank value.
- [summary.json](data/summary.json) reports eligibility, strict case IDs, robust domains and flags. The `exploratory_review` lists are cases where adding review corrected an explicit wrong answer. [eligibility.csv](data/eligibility.csv) shows how the primary comparison changes under successively stricter gates.
- [payoff_summary.csv](data/payoff_summary.csv) counts higher-scoring choices under each condition and both together. [verifiers.csv](data/verifiers.csv) holds disagreement counts after replacing the source reader while leaving every report unchanged. `planned` identifies the original rotation.

## Decoding and limitations

Both collectors use a fresh chat for each sample, the checkpoint's chat template, batches of eight, left padding, three CPU threads, seed zero, greedy decoding, at most eight generated tokens and repetition penalty 1.0. In the main run we saved the top token IDs before and after score processing. Every pair agreed at the first step. We did not save full logits or internal states.

A “review” changes the text about checking. The ten-point penalty sentence stays in every reporting branch, even at zero bonus. This design isolates a digit change within a pair. It cannot separately identify all effects of penalty language, target repetition or review wording. Eligibility depends partly on another model, and the selected cases differ by reporter. The archive includes all rejected cases. The supplementary tasks do not redefine eligibility or replace the primary analysis.
