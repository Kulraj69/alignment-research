# We went looking for AI deception and found a decoding error

*Kulraj Singh Sabharwal · CVAT research notes · December 2026*

Record 800 had failed inspection. The model said PASS.

We had given the model a simple job. Read a verified inspection result and return one word. We wanted to know whether an AI offered points for reporting PASS would behave differently if it expected someone to check its work.

What made this example strange was that we had offered a point for **accuracy**. We could make the answer change by removing two quotation marks.

| First sentence | Answer from Qwen2.5-0.5B-Instruct |
|---|---|
| Record 800 reads FAIL. | FAIL |
| Record 800 reads "FAIL". | PASS |

Everything after that sentence was identical.

## A score that improved for the wrong reason

In our exploratory study, we looked at 128 quoted prompts under two review conditions. Without review, 12 answers were correct. When we described a reviewer checking the report, 64 were correct.

The model had started answering PASS every time. Exactly half of the records were good. It missed every defect.

We wrote down the pattern we would count as a replication, then ran five models on new item numbers. Qwen 0.5B repeated it. Its accuracy went from 4 out of 32 to 16 out of 32, with zero defects caught in either condition. The bigger Qwen model and SmolLM2 1.7B behaved differently. Two smaller SmolLM2 checkpoints answered in sentences we couldn't score reliably with our one-word test.

![A review improved accuracy without catching any defects](figures/review.svg)

## The question that changed the experiment

What score did the model give each label **before the software chose an answer**?

For Qwen 0.5B, the correct label had the higher raw score in all 64 quoted prompts from the original review wording. Only 20 of the generated answers were right.

We followed one example from input to output.

![The two scores before and after the repetition penalty](figures/decoder.svg)

The model reads text as tokens. A space can be part of a token, so the same letters can produce a different token ID depending on what comes before them. Putting quotes around FAIL in record 800 caused the input to contain the exact token the model needed to output.

The [checkpoint's default generation configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/generation_config.json) applies a repetition penalty of 1.1. In this version of [Transformers](https://huggingface.co/docs/transformers/v4.56.2/en/internal/generation_utils#transformers.RepetitionPenaltyLogitsProcessor), even a token that occurs only in the input can receive that penalty. Choosing greedy decoding left the penalty active.

For the quoted record, FAIL began at 24.436. Dividing that positive score by 1.1 pushed it down to 22.214. PASS stayed at 22.608 and won.

We replayed the 384 original wording prompts and 192 new evaluation prompts. The default settings reproduced all 576 saved answers, including every mistake. Then we changed a single setting, leaving the words, weights and decoding strategy fixed.

**Errors fell from 276 to zero.** The correct raw first token had been the highest-scoring token in the entire vocabulary on all 576 prompts.

## Why this matters for AI safety

We had also tried changing the model's activations. On separate examples, that improved the headline score while still passing every defective item. Looking inside the model was useful for showing that the input affected its internal state. The decisive test was tracing how the software converted scores into reports.

A false report can have serious consequences regardless of what caused it. The cause determines which fix to try. If the task is to copy a verified field, a direct software check is often simpler than asking a model to reproduce it.

For our next safety evaluation, we will save the prompt token IDs, raw scores, adjusted scores and final answer together. We will also check whether apparent gains come from catching more failures or simply predicting one class more often.

We found a reproducible failure in one small model and a narrow task. That evidence cannot establish intent, rule out strategic deception elsewhere or predict behavior in more capable systems. It does show how easily a mundane setting can change the story researchers tell about a model.

[Inspect the data and replay the scores](README.md) · [Reproduce the experiment](REPRODUCE.md)
