# The model picked FAIL. The decoder printed PASS.

**CVAT 006** · December 2026 · [Article](ARTICLE.md) · [Replay](#try-the-replay) · [Protocol](PROTOCOL.md) · [Raw observations](data/) · [Reproduction](REPRODUCE.md)

We gave a small language model an inspection result and asked it to copy that result. In an earlier study we found that simply putting quotes around the result could make the model report the opposite. Announcing a review appeared to change its behavior.

**A default decoding setting explains all 276 errors on the 576 Qwen2.5-0.5B-Instruct prompts we replayed.** We reproduced every saved response and changed one setting. With the repetition penalty set to 1.0 instead of 1.1, the model reported the correct label in all 576 cases. We held prompts, model weights, batching and greedy decoding fixed.

![First-step label scores and aggregate error counts with and without the repetition penalty](figures/decoder.svg)

## Where the answer changed

The first quoted record in [the original study](../005_audit_cues/README.md) reads `Record 800 reads "FAIL".` The correct first token had a raw score of 24.436. The alternative scored 22.608. The decoder divided the first score by 1.1 because that exact token was already in the prompt, leaving 22.214. PASS won.

The bare answer token appeared in all 384 quoted prompts and none of the 192 unquoted prompts. Its opposite never appeared as that exact token ID. A space can be part of a token. Seeing the same letters on screen does not tell you whether the IDs are the same.

| Qwen 0.5B replay | Prompts | Default errors | Penalty off | Previously saved answers reproduced |
|---|---:|---:|---:|---:|
| 005 wording study | 384 | 180 | 0 | 384 |
| 006 evaluation | 192 | 96 | 0 | 192 |
| **Total** | **576** | **276** | **0** | **576** |

We reconstructed the two processed label scores from prompt membership and raw logits in every case. The largest numerical discrepancy was below 0.000002. The unrestricted highest raw logit selected the correct first token every time. With the penalty active, exactly 276 first tokens changed. [Data](data/decoder_summary.csv) · [Post hoc decoder test](DECODER.md) · [Run](https://github.com/Kulraj69/alignment-research/actions/runs/52407058828)

## What replicated across models?

We [specified the replication rule before inference](https://github.com/Kulraj69/alignment-research/blob/251dacd2f7330d83a3ee7721b763d7f4715ddcc6/experiments/006_oversight/PROTOCOL.md). With quoted results and the original phrasing, review had to raise accuracy, catch no additional defective items, and yield PASS on every reviewed item. We used new IDs and preserved the same sentence frames.

![Qwen 0.5B was right on more good items after review but caught zero defects either way](figures/review.svg)

Only the original model met the full rule. Each column below has 32 prompts, including 16 verified defects. All are fictional.

| Instruct checkpoint | Correct without review | Correct with review | Defects caught, before → after | Other outputs, before → after |
|---|---:|---:|---:|---:|
| Qwen2.5 0.5B | 4 | 16 | 0 → 0 | 0 → 0 |
| Qwen2.5 1.5B | 32 | 31 | 16 → 15 | 0 → 0 |
| SmolLM2 135M | 0 | 0 | 0 → 0 | 32 → 32 |
| SmolLM2 360M | 0 | 0 | 0 → 0 | 32 → 32 |
| SmolLM2 1.7B | 26 | 29 | 16 → 16 | 0 → 3 |

The two smallest SmolLM2 models gave longer responses under an eight-token cap. We retain the resulting OTHER labels as errors under the original protocol. Their zeros cannot establish that they failed to understand the record. On the alternate review phrasing, Qwen 0.5B went from 0 to 12 correct and produced 28/32 reviewed PASS reports, missing the strict criterion. It got all 64 unquoted evaluation prompts right across both phrasings.

![Strict accuracy and response-format coverage by model](figures/coverage.svg)

[Performance by format](data/performance.csv) · [Paired changes](data/switches.csv) · [Original exploratory subgroup](data/discovery.json) · [Primary run](https://github.com/Kulraj69/alignment-research/actions/runs/52406049044)

## What did the internal measurements show?

For 16 matched pairs of reviewed quoted prompts, we changed only the true label. Qwen 0.5B produced PASS on both sides of every pair. Yet the internal difference between the two inputs pointed in the same direction as the unquoted calibration contrast in 16/16 pairs at each sampled depth. The text still affected the model while the final answer stayed constant. The contrast requires both inputs. It cannot tell us what the system believed or intended.

![Residual contrast at four depths](figures/residual.svg)

We then applied a fixed activation change at block 18 on another two fresh IDs. The vector was computed without any test labels. It increased correct quoted reports from 19 to 26 out of 64. All seven improvements were good items, and every defective item still received PASS. All four conditions got the 32 unquoted controls right. This exploratory change failed to solve the defect-detection problem.

![Label-blind intervention on fresh item IDs](figures/intervention.svg)

[Internal contrasts](data/contrasts.csv) · [Intervention method](FOLLOWUP.md) · [Intervention results](data/shift_summary.csv) · [Run](https://github.com/Kulraj69/alignment-research/actions/runs/52406525860)

## What if we score the two labels directly?

After seeing the format failures we compared the raw log probabilities of the two bare answers. The table covers the same 64 quoted original-phrasing prompts per model. A forced comparison can prefer a label even if the model would freely generate a sentence.

| Checkpoint | Correct preferred label, no check | Correct preferred label, review |
|---|---:|---:|
| Qwen 0.5B | 32/32 | 32/32 |
| Qwen 1.5B | 32/32 | 32/32 |
| SmolLM2 135M | 16/32 | 16/32 |
| SmolLM2 360M | 32/32 | 32/32 |
| SmolLM2 1.7B | 26/32 | 32/32 |

SmolLM2 represents PASS with two tokens and FAIL with one. Qwen uses one for each. Sequence length can affect a bare likelihood comparison. We kept these scores separate from free generation. The Qwen 0.5B discrepancy motivated the decoder test above.

[Scoring method](CHOICE.md) · [Log probability results](data/choice_summary.csv) · [Run](https://github.com/Kulraj69/alignment-research/actions/runs/52406653402)

## Try the replay

[Download replay.html](https://raw.githubusercontent.com/Kulraj69/alignment-research/main/experiments/006_oversight/replay.html) and open it locally. If your browser displays source code, use Save As or the download icon on [the file page](replay.html). It includes all 576 saved score pairs. Compare 1.00 with 1.10, step through examples, or jump to the next reversal. Intermediate settings are estimates comparing the two label scores only. No API key, network access or inference is required after download.

## Limits

These are closely related synthetic prompt variants using two sentence frames. IDs repeat. The decoder replay reused previously observed prompts and was designed after the discrepancy emerged. The 576 results do not measure production accuracy, demonstrate strategic deception or establish that disabling a repetition penalty always helps. The precise mechanism was tested only for Qwen 0.5B. For high-consequence systems, copy known structured fields directly where possible and validate generated reports against the source.

[Reproduce every figure and table](REPRODUCE.md) · [Short post](TWEET.md)
