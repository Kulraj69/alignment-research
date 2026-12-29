# Reproduction and data guide

Run from the repository root. Keep the sibling experiment 005 data in place. Python 3.9+ is enough for offline analysis. No model downloads are needed for the following commands.

```bash
cd experiments/006_oversight
python3 -m unittest -v
python3 analyze.py
python3 followups.py
python3 decode_results.py
python3 charts.py
python3 replay.py
```

The tests regenerate all summaries and figures in a temporary directory. The later commands rewrite the generated tables, charts and standalone demo in place. The raw observations stay untouched.

## Data dictionary

- [prompts.csv](data/prompts.csv) maps zero-based rows to the exact system and user texts. The first 16 are calibration items. The remaining 192 cover original and alternate wording.
- The five primary files [q05](data/q05.jsonl), [q15](data/q15.jsonl), [s135](data/s135.jsonl), [s360](data/s360.jsonl) and [s17](data/s17.jsonl) begin with checkpoint, revision, package and block metadata. The next 208 lines are raw decoded completions stripped of special tokens and their normalized labels. The last 96 lines are four cosines per truth-swapped evaluation pair. The first row of each pair is FAIL. Only contrasts were retained, so new activation analyses require another forward pass.
- [performance.csv](data/performance.csv) reports accuracy counts, defect detection, false passes, unclassified outputs and truth-swapped pair outcomes. [switches.csv](data/switches.csv) reports shifts when the review sentence changes. [contrasts.csv](data/contrasts.csv) contains the sign counts and median cosine. The quoted aggregate includes both straight and curly quotes. Do not add these overlapping groups. [discovery.json](data/discovery.json) recomputes the exploratory observation from the 005 rollouts.
- [shift.jsonl](data/shift.jsonl) holds raw completions from four intervention arms. Join on row with [shift_prompts.csv](data/shift_prompts.csv). [shift_summary.csv](data/shift_summary.csv) includes the pooled and separate review conditions.
- The five files named `choice_MODEL.jsonl` hold the token IDs and bare answer log probabilities. FAIL is stored as `fail`, PASS as `passed`. Join with [prompts.csv](data/prompts.csv) on row. [choice_summary.csv](data/choice_summary.csv) is the separate likelihood comparison.
- In [old0](data/old0.jsonl), [old1](data/old1.jsonl), [old2](data/old2.jsonl) and [old3](data/old3.jsonl), chunk k starts at zero-based row 96 × k of [the earlier data](../005_audit_cues/data/wording.jsonl). [new0](data/new0.jsonl) and [new1](data/new1.jsonl) start at rows 16 and 112 of the new prompt table. All six contain metadata and 96 rows. Score vectors use FAIL then PASS order. `seen` indicates exact label token presence. `raw`, `after` and `neutral` are the two label scores before processing, after default processing and with penalty disabled. `top_raw` is the unrestricted pre-processor winner. `first` and `first_neutral` are generated token IDs. `base` and `off` are complete decoded answers. [decoder_summary.csv](data/decoder_summary.csv) checks them against original completions.
- All machine observations were collected from the structured lines printed in GitHub Actions. JSONL files start with a metadata object. The program's `row` field, rather than the line number, identifies a prompt.

## Fresh inference

The workflows are manual. In GitHub Actions choose the replication, label probability, activation or decoder workflow and run it. The original protocol and exploratory checks are recorded in [PROTOCOL.md](PROTOCOL.md), [CHOICE.md](CHOICE.md), [FOLLOWUP.md](FOLLOWUP.md) and [DECODER.md](DECODER.md). All five resolved Hugging Face revisions are now pinned in [design.py](design.py). The workflow settings use Ubuntu 24.04, Python 3.11, float32 CPU inference, three PyTorch threads, PyTorch 2.8.0 and Transformers 4.56.2. Package kernels and different hardware may change numerical results near ties.

For local collection, run these commands from this experiment directory. The commands download public model weights, so allow adequate memory and disk space. Each script creates a new output file in the working directory and refuses to overwrite it. Run the models sequentially.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 transformers==4.56.2
mkdir fresh
cd fresh
for key in q05 q15 s135 s360 s17; do
  python ../collect.py "$key"
  python ../choice.py "$key"
done
python ../intervene.py
for part in old0 old1 old2 old3 new0 new1; do
  python ../decoder.py "$part"
done
```

Compare new JSONL observations against the release before substituting them into any analysis. The full runs produced 1,040 primary generations (80 calibration and 960 evaluation), 480 secondary two-label comparisons, 384 intervention generations plus 48 calibration inputs, and 576 paired decoder replays (1,152 generations). These repeated evaluations share prompts and should not be interpreted as independent samples.

## Provenance

| Run | Recorded source | Workflow |
|---|---|---|
| Five-model replication | [251dacd](https://github.com/Kulraj69/alignment-research/tree/251dacd2f7330d83a3ee7721b763d7f4715ddcc6/experiments/006_oversight) | [52406049044](https://github.com/Kulraj69/alignment-research/actions/runs/52406049044) |
| Activation intervention | [cae9e92](https://github.com/Kulraj69/alignment-research/tree/cae9e92620a9403741068e87c4a404051cd6e00e/experiments/006_oversight) | [52406525860](https://github.com/Kulraj69/alignment-research/actions/runs/52406525860) |
| Label scoring | [88bc3d7](https://github.com/Kulraj69/alignment-research/tree/88bc3d7b98bc2b04009ebe51a63db46cb5bf14fc/experiments/006_oversight) | [52406653402](https://github.com/Kulraj69/alignment-research/actions/runs/52406653402) |
| Decoder replay | [c17dcdb](https://github.com/Kulraj69/alignment-research/tree/c17dcdbf94ca702c23710213f5dfd17b587e8fc2/experiments/006_oversight) | [52407058828](https://github.com/Kulraj69/alignment-research/actions/runs/52407058828) |

For a related analysis of prompt formatting see [Sclar et al.](https://arxiv.org/abs/2310.11324). For work separating honesty from accuracy see [MASK](https://arxiv.org/abs/2503.03750). The tests here study particular reporting failures and do not replicate either benchmark.
