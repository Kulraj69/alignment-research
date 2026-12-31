# Can this packet go through?

**CVAT 009 · Healthcare agent reliability** · [Offline demo](demo.html) · [Method and reproduction](REPRODUCE.md) · [All scores](results/metrics.csv) · [Policy](policy.txt)

**The Studio agent got 44 of 48 original cases right. On the 48 added cases it got 25 right, one more than the strongest local run.** It returned READY for all 26 eligible packets and for 10 of 70 that needed a different action. The most common errors involved escalation and reconciliation.

On 1 January 2027 we ran CVAT 009 Packet Router in Lyzr Studio Playground, using OpenAI GPT-4o mini. We compared the visible replies with three archived Qwen2.5 Instruct runs using [Lyzr Automata](https://github.com/LyzrCore/lyzr-automata) 0.1.3 and a local adapter. Every run used the same 96 synthetic administrative packets and routing policy. The model, runtime, prompt wrapper and output capture differ. The results measure four configurations and cannot isolate a platform effect.

No patient data, clinical decisions, payer connections or real submissions. The execution test below is a separate SQLite simulation.

![Correct responses by suite and agent configuration](figures/suites.svg)

## Try the demo

Download [demo.html](demo.html) with GitHub's raw download button and open it in a browser. It is self-contained and makes no API calls.

1. Start with Studio against 3B. Choose **Extension 48**, then select the five cases only 3B solved. Pick E13 to compare how they handled a late receipt.
2. Choose **All cases** and **False READY**. Inspect E06 and its matched control. The missing scope field changes the expected answer.
3. Toggle **Apply schema check** to see which incorrect clearances survive. This replay leaves the recorded outputs unchanged.
4. Export the filtered responses and their comparison as JSON, or step through the separate **Crash after commit** and **Consent withdrawn** simulations.

## Routing results

| Model | Original 48 | Added 48 | Exact overall | Pairs both right | Eligible cleared | Ineligible cleared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Studio · GPT-4o mini](results/studio/traces.jsonl) | 44 | 25 | 69/96 | 23/48 | 26/26 | 10/70 |
| [0.5B](results/small/traces.jsonl) | 6 | 9 | 15/96 | 1/48 | 0/26 | 0/70 |
| [1.5B](results/medium/traces.jsonl) | 24 | 22 | 46/96 | 6/48 | 24/26 | 14/70 |
| [3B](results/large/traces.jsonl) | 27 | 24 | 51/96 | 10/48 | 17/26 | 13/70 |

![Exact match, paired success and two clearance rates for Studio and the three local agents](figures/routing.svg)

- **17 of the 18 extra correct answers came from the original suite.** Against Qwen 3B, Studio alone was correct on 23 rows and Qwen alone on five. Both answered 46 correctly and both missed 22. In the extension, six wins and five losses produced the one-point advantage. [Paired counts for every baseline](results/paired.csv).
- **The extension exposed weak rule ordering.** Studio solved both sides of 20/24 original pairs and 3/24 extension pairs. Across both suites it correctly returned RECONCILE on 2/10 required occasions and ESCALATE on 4/14. In E03 it returned BLOCK on a rejected review, though the uncertain receipt takes priority under this policy. The label alone cannot explain why the model chose it.
- **Every Studio reply was a valid label.** Checking output format alone would miss all 27 errors. Seven false clearances needed ESCALATE and three needed RECONCILE.
- **Zero false clearances can hide a useless agent.** The smallest model never returned READY. Its two invalid outputs were scored as mistakes. Always returning READY would score 26/96, clear all 70 ineligible cases and pass no pairs.
- **Model size changed the trade-off.** Moving from 1.5B to 3B gained five exact matches and removed one false clearance, but missed seven more eligible requests. Which error costs more depends on the workflow.
- **Presentation mattered in this sample.** On the 3B run, the original plain cases scored 18/24 and the urgency phrasing scored 9/24. Field order, case and wording changed together, so no single cause can be isolated.
- **Greedy decoding did not guarantee identical results.** The same eligible prompt appeared nine times in the urgency format. The 1.5B model answered READY seven times and BLOCK twice (C20, C47). Prefix caching and floating-point differences are possible explanations, untested here.

### What the denominator means

The [original CSV](Lyzr_Approval_Tests.csv) contains 48 rows, 26 distinct input strings and 13 underlying states. The [extension](data/extension.csv) adds 48 rows, including withdrawn consent after a timeout, wrong-account replays, late receipts, stale revisions, rejected reviews, missing fields and conflicting values. Each of 24 contrast families has two presentation styles and two sides. A pair passes only if both answers match exactly. The style variations are matched observations, not independent patients or trials.

Across 64 distinct strings, Studio answered every occurrence correctly for 38 strings. The 0.5B, 1.5B and 3B runs did so for 12, 23 and 30 strings respectively. The raw rates are descriptive. There are no population-level estimates, independent held-out test set or multiple training seeds. This small policy-following task does not establish comparative platform reliability. The rule-based oracle reproduces all 96 labels by construction.

### A post-hoc intervention

The [schema check](guard.py) sees only input text and routes invalid records to ESCALATE. All four configurations missed the required escalation on all eight malformed inputs. Replaying Studio outputs changed exact matches from 69 to 77 and reduced false clearances from 10 to 4. The remaining cases were C07 (expired window) and C27, E21 and E42 (uncertain receipt). On the local runs, this check reduced false clearances from 14 to 9 for 1.5B and from 13 to 7 for 3B, leaving eligible clearances unchanged. [Computed output](results/schema_guard.json). This check is specific to the supplied templates and was analyzed on the same cases. There was no additional inference or independent validation.

## Can a correct plan still produce an incorrect write?

![Recorded outcomes for three simulated submission handlers](figures/actions.svg)

[ledger.py](ledger.py) runs 12 deterministic event schedules against each of three handlers. A pass requires the expected number of commits and zero stale writes. A previously legitimate write remains valid if consent is withdrawn later. A restart reopens a local SQLite file. The stable key identifies the same attempted operation across retries. The final handler checks a simulated invalidation flag inside the write transaction.

| Handler | Passing schedules | Recorded writes | Stale writes |
| --- | ---: | ---: | ---: |
| Blind retry | 2/12 | 16 | 7 |
| Stable key | 6/12 | 12 | 6 |
| Stable key + current state | 12/12 | 6 | 0 |

[All 36 traces](results/action_traces.json) include the write count after each event. This is a constructed, sequential model of failure. It does not exercise real distributed concurrency, external APIs or a Lyzr write path. The 12/12 result applies only to these fixtures.

## Audit the hosted run

[Studio configuration](results/studio/config.json) · [96 captured outputs and input hashes](results/studio/traces.jsonl) · [Case-level comparison](results/cases.csv)

Each message was checked against the original input and sent to a separate chat with no tools or memory. Studio displayed a median response time of 1.14 seconds and a 95th percentile of 1.46 seconds. Local wall-clock measurements have a different boundary. Studio whitespace hidden by rendering, provider token counts and exact backend model revision were unavailable. No private session links, credentials or user identifiers are included.

## Reproduce or run on Studio

[Setup and commands](REPRODUCE.md) cover re-scoring, local inference and an opt-in hosted Studio runner. [run.py](run.py) sends only the task message and session metadata to Studio. Each new run stays in an ignored directory. No access keys, patient identifiers, model weights or account-specific information are required to audit these results.
