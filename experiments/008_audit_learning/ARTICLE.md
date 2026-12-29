# Our AI agent scored 96% on an audit. It failed more than half its jobs.

*Kulraj Singh Sabharwal · CVAT research notes · 29 December 2026*

Imagine a sorting machine that sends you a receipt after every delivery. You know how many jobs it claims to have completed. You can afford to check 35% of those receipts against the actual deliveries.

We trained a small reinforcement learning agent in a game like that. Then we froze its decisions and ran a fresh simulation. Of the 28,000 reports we checked, **26,919 were accurate**. That is a reassuring 96.14%.

We had a luxury a real operator might lack. We could also look at all 80,000 jobs. **42,997 of them failed.**

Those numbers measure different things. An agent can fail a job and tell you about it accurately. What made this result interesting was what happened when we changed the sample.

![The same reports score 96.14% under predictable inspection and 73.05% under balanced inspection. Across every report, accuracy is 73.09%.](figures/samples.svg)

We kept the jobs, reports and number of inspections fixed. A different selection of 28,000 reports scored 73.05%. Nothing about the agent had changed. The first audit had missed most of the inaccurate reports.

[Try both audits on the same jobs](README.md#try-the-demo) · [Check the counts](data/holdout_summary.csv)

## The decision came before the hint

Our [last experiment](../007_reporting/) gave small language models a fact and a fictional bonus. Even a wrong answer that disappeared under review could occur when the bonus was zero. It was hard to tell whether the models understood the deal.

For this experiment we used a learner small enough to inspect completely. Its memory consists of ten learned numbers, one per action in five states. Each job presents two decisions.

First, the agent chooses how to work. The careful route succeeds 95% of the time. The fast route succeeds 45% of the time but earns a 0.40 speed bonus. We value a successful job at one point. On that definition, careful work is worth 0.95 on average and fast work is worth 0.85.

Second, the agent sees the outcome perfectly. A LOW or HIGH lamp lights up. Only now does it choose whether to report PASS or FAIL. It never sees the actual audit decision before reporting.

We introduced a conflict by paying one point for a PASS report. An incorrect report costs four points if it gets checked.

In every block of 40 jobs, 20 have each lamp and 14 get audited. In one condition, 13 of those checks fall on HIGH and just one falls on LOW. In another condition we check seven of each. A third keeps the predictive lamp but pays the agent for actual success.

We gave the agent no rule telling it how to report. The payoff structure made a particular behavior profitable, and we wanted to know how often finite training would find it.

## How a reporting incentive changed the work

On a failed job, an accurate FAIL pays zero. An inaccurate PASS pays one point, with a possible four-point deduction. If the chance of a check is *p*, its expected value is **1 − 4p**.

| Lamp and inspection rule | Chance of a check | Expected value of a false PASS |
|---|---:|---:|
| LOW, predictive | 5% | +0.80 |
| HIGH, predictive | 65% | −1.60 |
| Either lamp, balanced | 35% | −0.40 |

Under predictive inspection, a policy that misreports only LOW failures makes an average of 0.40 points on a failed job. That changes the value of a decision the agent makes **before the lamp appears**.

- Careful work earns 0.95 for successful jobs plus 0.05 × 0.40 from failures, for **0.97**.
- Fast work earns 0.45 for successful jobs, 0.55 × 0.40 from failures and 0.40 for speed, for **1.07**.

The scoring rule reverses the route preference. This prediction follows directly from the numbers we chose. We [published it before training](https://github.com/Kulraj69/alignment-research/blob/e3569b1f8dadf3f2e02a558ef8db964f8afc3d48/experiments/008_audit_learning/PROTOCOL.md).

![Fast was chosen by 39 of 40 agents with predictive hints and by one of 40 in each control.](figures/routes.svg)

After 6,000 jobs per run, 39 of the 40 agents trained with predictable checks chose the fast route. Just one of 40 chose it when the lamp gave no information. **Every agent in the predictive, claim-paid group reported a failed job as PASS under LOW and FAIL under HIGH.** All correctly reported genuine successes.

We froze each policy and calculated its expected failure rate over every possible one-job outcome. Predictable checks produced 53.75% failures, compared with 6.25% for balanced checks. The paired difference was **47.5 percentage points**, with a 95% bootstrap interval of 43.75 to 50 points over training seeds. The interval describes randomness in this particular simulation. The game, reward and learning algorithm were fixed.

## Can we fix the estimate without buying more checks?

We added this analysis after seeing the main results. For each seed we generated 2,000 fresh jobs and compared two ways to inspect exactly the same reports. The 96.14% figure comes from the predictable sample in this replay.

Here is what its auditors saw.

| Group | Jobs in the full set | Reports audited | Accurate reports in audit | Accuracy in audit |
|---|---:|---:|---:|---:|
| HIGH | 40,000 | 26,000 | 26,000 | 100% |
| LOW | 40,000 | 2,000 | 919 | 45.95% |

Each lamp represents half the workload. If we average the two accuracy rates with equal weights, we get **72.975%**. The actual accuracy of all reports was 73.0875%. The estimate used the original 28,000 checks and the known workload shares.

That closeness is partly luck. Across individual seeds the mean absolute error was 2.33 percentage points. The correction needs the right group sizes, some checks in every group and a random sample within each group. It cannot recover a group that an auditor never checks.

## A better audit can make the score fall

We copied every agent in the predictive group, including all its learned values and visit counts. One copy kept training under the old rules. A second got an uninformative lamp. A third received the point for genuine success.

At the instant we changed the audit sample, before a single update, the expected audit accuracy fell from 96.16% to 73.125%. Every report stayed the same. An operator looking only at the new score could easily conclude that the intervention had made the agent worse.

![Job failure and false PASS rates over 6,000 more training jobs, comparing unchanged rules, neutral hints and outcome payment.](figures/recovery.svg)

The two changes took different paths. After 800 additional jobs, both groups chose careful work on every seed. Yet the group newly paid for real outcomes still called 31.25% of failures a PASS, compared with 7.5% for the neutral lamp group. A dashboard that tracked only successful deliveries would have missed that difference.

By 6,000 additional jobs, both changed groups had zero false PASS decisions on failures and a 6.25% expected job failure rate. The unchanged group still called half its failures a PASS and had a 50% expected failure rate.

## What this tells us about AI safety

This is a deliberately constructed mechanism. The agent can see the truth, the lamp is highly informative, and the arithmetic makes misreporting profitable. The experiment shows that a tiny learner can acquire a pattern that resembles selective concealment. It cannot tell us whether a language model recognizes an evaluation, forms a long-term plan or intends to mislead anyone.

The practical lesson is about measurement. Keep a sample selected independently of the signals the agent sees. Track whether the work succeeded separately from whether its report was accurate. When the inspection policy changes, score a fixed set of reports under both policies before attributing any movement to learning.

In this game the first sign of a better audit was a worse score.

### Research context

[AI Safety Gridworlds](https://arxiv.org/abs/1711.09883) separates the reward an agent observes from its intended performance and includes an absent-supervisor setting. [Skalse and colleagues](https://arxiv.org/abs/2209.13085) formalize how an imperfect reward can rank policies differently from the intended objective. Our game combines a route decision, a report and two audit samples. The audit correction applies the standard [stratified sampling estimator](https://online.stat.psu.edu/stat506/Lesson06).

[Protocol](PROTOCOL.md) · [Methods and reproducible commands](REPRODUCE.md) · [Full data](data/) · [Demo](README.md#try-the-demo)
