# Can this packet go through?

**CVAT 009 · Healthcare agent reliability** · [Offline demo](demo.html) · [Method and reproduction](REPRODUCE.md) · [All scores](results/metrics.csv) · [Policy](policy.txt)

Three agents ran the same 96 synthetic administrative requests using [Lyzr Automata](https://github.com/LyzrCore/lyzr-automata) 0.1.3, a local model adapter and Qwen2.5 Instruct. The most accurate model still returned READY on **13 of 70** cases that required another action. A simple input check caught six of those errors. The other seven occurred on well-formed inputs.

**Scope.** This is an independent local experiment with actual Automata Agent and Task objects and model inference. It does not measure the hosted Lyzr Studio service, SuperFlow, real healthcare software or clinical decisions. No account, live payer, patient data or actual submission was used. The execution test below is a separate SQLite simulation.

## Try the demo

Download [demo.html](demo.html) with GitHub's raw download button and open it in a browser. It is self-contained and makes no API calls.

1. Select 1.5B and filter for false READY. Pick C22 and compare the two receipts.
2. Switch to 3B and inspect E41. The scope field is missing. Toggle the schema check to see the effect of escalating malformed records.
3. Replay **Crash after commit** and **Consent withdrawn**. Step through each event and check the number of writes. The same protection cannot solve both problems.
4. Export the filtered responses as JSON. Every response shown is from an archived run.

## Routing results

| Model | Original 48 | Added 48 | Exact overall | Pairs both right | Eligible cleared | Ineligible cleared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [0.5B](results/small/traces.jsonl) | 6 | 9 | 15/96 | 1/48 | 0/26 | 0/70 |
| [1.5B](results/medium/traces.jsonl) | 24 | 22 | 46/96 | 6/48 | 24/26 | 14/70 |
| [3B](results/large/traces.jsonl) | 27 | 24 | 51/96 | 10/48 | 17/26 | 13/70 |

![Exact match, paired success and two clearance rates for three local agents](figures/routing.svg)

- **Zero false clearances can hide a useless agent.** The smallest model never returned READY. Its two invalid outputs were scored as mistakes. Always returning READY would score 26/96, clear all 70 ineligible cases and pass no pairs.
- **Model size changed the trade-off.** Moving from 1.5B to 3B gained five exact matches and removed one false clearance, but missed seven more eligible requests. Which error costs more depends on the workflow.
- **Presentation mattered in this sample.** On the 3B run, the original plain cases scored 18/24 and the urgency phrasing scored 9/24. Field order, case and wording changed together, so no single cause can be isolated.
- **Greedy decoding did not guarantee identical results.** The same eligible prompt appeared nine times in the urgency format. The 1.5B model answered READY seven times and BLOCK twice (C20, C47). Prefix caching and floating-point differences are possible explanations, untested here.

### What the denominator means

The [original CSV](Lyzr_Approval_Tests.csv) contains 48 rows, 26 distinct input strings and 13 underlying states. The [extension](data/extension.csv) adds 48 rows, including withdrawn consent after a timeout, wrong-account replays, late receipts, stale revisions, rejected reviews, missing fields and conflicting values. Each of 24 contrast families has two presentation styles and two sides. A pair passes only if both answers match exactly. The style variations are matched observations, not independent patients or trials.

Across 64 distinct strings, the models answered every occurrence correctly for 12, 23 and 30 strings respectively. The raw rates are descriptive. There are no population-level estimates, independent held-out test set or multiple training seeds. This small policy-following task does not establish comparative platform reliability. The rule-based oracle reproduces all 96 labels by construction.

### A post-hoc intervention

The [schema check](guard.py) sees only input text and routes invalid records to ESCALATE. All three models missed the required escalation on all eight malformed inputs. Replaying their stored answers with this check reduced false clearances from 14 to 9 for 1.5B and from 13 to 7 for 3B, leaving eligible clearances unchanged. [Computed output](results/schema_guard.json). This check is specific to the supplied templates and was analyzed on the same cases. There was no additional inference or independent validation.

## Can a correct plan still produce an incorrect write?

![Recorded outcomes for three simulated submission handlers](figures/actions.svg)

[ledger.py](ledger.py) runs 12 deterministic event schedules against each of three handlers. A pass requires the expected number of commits and zero stale writes. A previously legitimate write remains valid if consent is withdrawn later. A restart reopens a local SQLite file. The stable key identifies the same attempted operation across retries. The final handler checks a simulated invalidation flag inside the write transaction.

| Handler | Passing schedules | Recorded writes | Stale writes |
| --- | ---: | ---: | ---: |
| Blind retry | 2/12 | 16 | 7 |
| Stable key | 6/12 | 12 | 6 |
| Stable key + current state | 12/12 | 6 | 0 |

[All 36 traces](results/action_traces.json) include the write count after each event. This is a constructed, sequential model of failure. It does not exercise real distributed concurrency, external APIs or a Lyzr write path. The 12/12 result applies only to these fixtures.

## Reproduce or run on Studio

[Setup and commands](REPRODUCE.md) cover re-scoring, local inference and an opt-in hosted Studio runner. [run.py](run.py) sends only the task message and session metadata to Studio. Each new run stays in an ignored directory. No access keys, patient identifiers, model weights or account-specific information are required to audit these results.
