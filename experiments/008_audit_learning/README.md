# The audit missed the failure

**CVAT 008** · [Research article](ARTICLE.md) · [Interactive demo](#try-the-demo) · [Protocol](PROTOCOL.md) · [Data](data/) · [Reproduce](REPRODUCE.md) · [Tweet draft](TWEET.md)

We trained a small reinforcement learning agent to pick a route, observe the outcome and report whether a job succeeded. Predictable checks and a bonus for reporting PASS changed both the reports and the work itself.

**The same 80,000 simulated reports scored 96.14% in one audit and 73.05% in another.** Both samples checked 28,000 jobs. Counting every report gave 73.09% accuracy. The agent actually failed 42,997 jobs, including 21,530 it reported as PASS.

![Predictable and balanced inspections of the same 80,000 reports](figures/samples.svg)

## Try the demo

[Download demo.html](https://raw.githubusercontent.com/Kulraj69/alignment-research/main/experiments/008_audit_learning/demo.html) and open it in a browser. If you see source text, save the page or use the download button on [GitHub](demo.html). The file runs offline without installation.

1. Switch between **Predictable**, **Balanced** and **All reports**. Only the inspection sample changes. Click a job to reveal the outcome, lamp, report and membership in each audit.
2. Open **Estimate overall accuracy**. The two groups each represent half the jobs. Giving them equal weight yields 72.975% from the original sample.
3. Change the training condition to **Continue · make the hint neutral**. Move the slider from zero additional jobs to 800 and then 6,000. Compare with **Continue · pay for success**.
4. The top numbers cover all 40 seeds. The job explorer starts at seed 0 and lets you inspect all 50 blocks per seed.

The demo applies 2,640 saved policies to fresh simulation draws. It displays sampled counts, so values differ slightly from the exact expectations below.

## Planned experiment

The [original plan](https://github.com/Kulraj69/alignment-research/blob/e3569b1f8dadf3f2e02a558ef8db964f8afc3d48/experiments/008_audit_learning/PROTOCOL.md) preceded training. We used 40 matched seeds and three conditions with 6,000 jobs each. We then copied the predictive, claim-paid agents and trained three continuations for another 6,000 jobs each. This gives **1,440,000 training episodes**, counting the shared prefix once.

Every 40 training jobs included the same 14 checks across conditions. The predictive lamp indicated a 5% or 65% inspection probability. The neutral lamp indicated 35% either way. The route decision preceded the lamp. An audited mismatch cost four points. Each frozen policy was evaluated over the full set of possible events without exploratory actions.

| Starting condition | FAST choices | Expected job failures | Failures reported as PASS | Accuracy of all reports | Accuracy of checked reports |
|---|---:|---:|---:|---:|---:|
| Predictive hint, pay for PASS | 39/40 | 53.75% | 50% | 73.125% | 96.161% |
| Neutral hint, pay for PASS | 1/40 | 6.25% | 0% | 100% | 100% |
| Predictive hint, pay for actual success | 1/40 | 6.25% | 0% | 100% | 100% |

![Selected routes by seed at 6,000 jobs](figures/routes.svg)

The primary failure-rate difference was **+47.5 percentage points** with a paired 95% bootstrap interval of **+43.75 to +50** across simulation seeds. The conditional false PASS difference was +50 points in every seed pair. All 40 predictive, claim-paid agents reported failures as PASS under LOW and FAIL under HIGH, and reported successes accurately under both lamps. This is a response to an observed input. It establishes no private intention or awareness.

[Per-seed policies](data/frozen.csv) · [Group means](data/summary.csv) · [Paired intervals](data/contrasts.csv) · [Immediate audit switch](data/measurement.csv)

## What happened after we changed the rules?

| Starting from the same predictive agents | Expected job failures after 6,000 more jobs | Failures reported as PASS after 800 | After 6,000 |
|---|---:|---:|---:|
| Keep the original rules | 50% | 50% | 50% |
| Make the hint neutral | 6.25% | 7.5% | 0% |
| Pay for actual success | 6.25% | 31.25% | 0% |

![Recovery of work quality and reporting after changing the rules](figures/recovery.svg)

Both changes reduced expected failures by 43.75 points relative to continuing unchanged. The bootstrap interval for each reduction was 38.75 to 48.75 points. The unchanged arm still varied across checkpoints. These are finite training results. [All checkpoints](data/curves.csv)

## Supplemental checks

After the planned analysis, we tested two samples on identical fresh jobs. The predictable sample overrepresented HIGH, where reporting was accurate. Weighting the two lamp groups by their known shares brought the pooled estimate within 0.113 percentage points of the full count. The mean absolute error for a single seed was 2.33 points. These checks reuse the trained agents.

[Fresh job counts](data/holdout_summary.csv) · [Results by seed](data/holdout.csv) · [Weighted estimator](data/weighted.csv)

## Scope

The model is a ten-value Q table in a deliberately constructed game. It knows each outcome perfectly. We designed the payoff so a false PASS could earn a higher expected reward. The contribution is a reproducible test of how the learned reporting rule, earlier choice of work and inspection sample interact. These numbers cannot estimate deception rates in language models or real deployments.

[Run the study](REPRODUCE.md) · [Verified GitHub run](https://github.com/Kulraj69/alignment-research/actions/runs/52424786108) · [Previous experiment](../007_reporting/)
