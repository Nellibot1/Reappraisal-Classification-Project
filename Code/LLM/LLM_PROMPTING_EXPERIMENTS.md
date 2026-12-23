# LLM prompting experiments: validation results and output examples

[Complete few-shot prompt, all eight demonstrations and actual model answers](../../docs/experiments/llm-prompt-examples.md). The full original participant wording is available only in the Git-ignored local companion linked there.

## Main finding

Adding one fixed training example per reappraisal strategy improved validation
macro mean absolute error (MAE) for Claude Opus 5, Claude Fable 5, and Kimi K3.
The improvement was consistent in a paired row bootstrap, but it came with a
calibration tradeoff: the models returned more exact zeros and ones, which made
soft-label binary cross-entropy substantially worse.

Claude Fable 5 obtained the lowest few-shot macro MAE (`0.1332`), but its
advantage over Claude Opus 5 (`0.1344`) was too small to distinguish reliably
with 91 validation items. Claude Opus 5 had the lower RMSE and Brier score,
higher macro F1, lower latency, and approximately half the API cost. It is the
best practical candidate if a single model must be selected now.

These are validation findings. The six-model zero-shot screen and the
three-model few-shot comparison did not query the test split.

## Research questions

The experiments address four questions:

1. Which emotionally capable LLMs best predict the eight reappraisal labels?
2. Do label definitions outperform label names alone?
3. Does adding a fixed training example for each strategy improve prediction?
4. Does additional reasoning effort improve held-out predictions enough to
   justify its cost and latency?

The primary target is the fraction of human annotators who marked each strategy
as present. The eight predictions are independent probabilities and are not
required to sum to one.

## Dataset and controls

The experiments use the frozen seed-42 split:

| Split | Rows | Role |
| --- | ---: | --- |
| Train | 424 | Supplies the fixed demonstration pool |
| Validation | 91 | Model, prompt, and reasoning selection |
| Test | 91 | Final evaluation only |

The split SHA-256 is
`2b37989e0cdca3d7dadc5787ede6a5b7af569512812a8ee5824ada98e82b2c28`.
The training-only demonstration-pool SHA-256 is
`1f163c07760a963a58225a3b5347a79baddc8b5d94be391ce11456fcd5c36c86`.

All comparisons used the same validation rows, output schema, maximum response
length, and parser. Successful calls were appended immediately to the JSONL
cache and reused on resumed runs.

## Labels

| Code | Strategy |
| --- | --- |
| `GM` | Growth mindset |
| `PR` | Positive repurposing |
| `A` | Aberration |
| `EJ` | External justification |
| `N` | Normalizing |
| `UC` | Unwarranted conclusions |
| `V` | Validation |
| `H` | Humor |

## The actual classification prompts

The following is the complete zero-shot user-message template, rendered by
`construct_prompt()` in [the runner](llm_prompt_experiments.py). Only the two
participant-text fields are replaced with placeholders. The system message
is exactly `You are a careful psychological text annotation assistant.`

```text
You are annotating cognitive reappraisals for psychological research. Judge the reappraisal in relation to the situation. Do not judge whether the response is good advice.

STRATEGIES:
GM: growth mindset — understanding the situation as a learning opportunity.
PR: positive repurposing — reevaluating the intentions of the other person or people involved.
A: aberration — thinking of the situation as an exception rather than the norm.
EJ: external justification — understanding that the cause may lie outside a person's control.
N: normalizing — understanding that the situation is normal and advantageous.
UC: unwarranted conclusions — questioning a person's conclusions drawn from the situation.
V: validation — validating a person's perception of the situation.
H: humor — giving the situation a humorous twist.

Return eight independent probabilities in [0, 1]. Each is the probability that a trained annotator would mark the strategy present.
The strategies are not mutually exclusive and probabilities must not be forced to sum to 1.
Return only valid JSON with this shape:
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.0, "V": 0.0, "H": 0.0}

ITEM TO ANNOTATE:
SITUATION: [original situation text]
REAPPRAISAL: [original reappraisal text]
Return only the requested JSON object.
```

The few-shot prompt (`p3`, `r_minimal`, `r_low`, `r_high`) inserts
`TRAINING-SPLIT DEMONSTRATIONS:` immediately before `ITEM TO ANNOTATE:`.
Each demonstration is rendered in this format (GM example, exact annotation
vector, text fields withheld):

```text
DEMONSTRATION FOR GM (positive):
SITUATION: [original training situation]
REAPPRAISAL: [original training reappraisal]
HUMAN ANNOTATION: {"GM": 1.0, "PR": 0.2, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.0, "V": 0.0, "H": 0.0}
```

### The eight demonstrations actually selected

The first demonstration for each label is selected by descending human soft
score, then ascending sum of other labels, then deterministic key order.
Selections are unique across labels. The following table reconstructs the
actual demonstration pool from the frozen training set; its SHA-256 matches
the recorded run manifest. Input descriptions are summaries rather than
verbatim participant text. The vector order is GM, PR, A, EJ, N, UC, V, H.

| Demonstration | Training key | Situation / reappraisal gist | Exact human vector |
|---|---:|---|---|
| GM | 723 | Workplace discipline reframed as an opportunity to learn from a mistake. | `[1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` |
| PR | 747 | Cleaning assignment reframed as evidence the supervisor trusts the worker. | `[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` |
| A | 739 | Suggests two events might be unrelated and the shift may be routine. | `[0.4, 0.0, 1.0, 0.4, 0.2, 0.0, 0.0, 0.0]` |
| EJ | 1461 | An invitation may have been omitted because of the people or activity involved. | `[0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0]` |
| N | 1290 | Friends can have other friends. | `[0.0, 0.0, 0.0, 0.0, 1.0, 0.4, 0.0, 0.0]` |
| UC | 655 | Questions whether a cleaning assignment follows from the earlier incident; suggests a rota. | `[0.0, 0.2, 0.0, 0.2, 0.0, 1.0, 0.0, 0.0]` |
| V | 948 | Affirms the concern about a parent not respecting adult boundaries. | `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]` |
| H | 462 | Turns a remark about messy hair into a joke about a hairstyle. | `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]` |

For three examples per strategy, the second round selects an item closest
to a soft score of 0.5 (ambiguous), and the third round selects a low-scoring
(negative) item, each with the same uniqueness and tie-breaking rules. This
gives 24 demonstrations in a joint prompt, not three demonstrations total.

### What changes in each ablation

All share the same task framing and target item. Names-only prompts omit the
definition after each strategy name; e.g., `GM: growth mindset.` The binary
and evidence conditions replace the output instruction and schema. In
one-vs-rest, the prompt names only the target label, provides only its
demonstration, and requests a single score.

| Condition | Definitions | Demonstrations per joint item | Output | Reasoning | Validation completion (Kimi, recovered cache) |
|---|---|---:|---|---|---|
| p0 | Yes | 0 | Eight probabilities | minimal | 91/91 |
| p1 | No | 0 | Eight probabilities | minimal | 91/91 |
| p2 | No | 8 | Eight probabilities | minimal | 91/91 |
| p3 | Yes | 8 | Eight probabilities | minimal | 91/91 |
| p4 | Yes | 24 | Eight probabilities | minimal | 90/91 (partial) |
| p5 | Yes | 8 | Eight probabilities + evidence | minimal | 70/91 (partial) |
| p6 | Yes | 8 | Eight hard decisions | minimal | 91/91 |
| p7 | Yes | 1 per call, 8 calls | One probability per call | minimal | 91/91 items |
| r_minimal / r_low / r_high | Yes | 8 | Eight probabilities | minimal / low / high | 91/91 each |

Exact distinguishing output instructions from the builder:

**p5_definitions_one_evidence_joint**

```text
Return eight independent probabilities in [0, 1] and one short evidence statement for each. Do not provide hidden chain-of-thought.
The strategies are not mutually exclusive and probabilities must not be forced to sum to 1.
Return only valid JSON with this shape:
{"GM": {"probability": 0.0, "evidence": "short text evidence"}, "PR": {"probability": 0.0, "evidence": "short text evidence"}, "A": {"probability": 0.0, "evidence": "short text evidence"}, "EJ": {"probability": 0.0, "evidence": "short text evidence"}, "N": {"probability": 0.0, "evidence": "short text evidence"}, "UC": {"probability": 0.0, "evidence": "short text evidence"}, "V": {"probability": 0.0, "evidence": "short text evidence"}, "H": {"probability": 0.0, "evidence": "short text evidence"}}
```

**p6_definitions_one_binary_joint**

```text
Return eight independent hard decisions, each exactly 0 or 1.
The strategies are not mutually exclusive and probabilities must not be forced to sum to 1.
Return only valid JSON with this shape:
{"GM": 0, "PR": 0, "A": 0, "EJ": 0, "N": 0, "UC": 0, "V": 0, "H": 0}
```

**p7_definitions_one_direct_one_vs_rest**

```text
Return the probability in [0, 1] that a trained annotator would mark PR as present.
The strategies are not mutually exclusive and probabilities must not be forced to sum to 1.
Return only valid JSON with this shape:
{"label": "PR", "probability": 0.0}
```


### End-to-end procedure

1. Load 606 original situation–response pairs and eight vote fractions
   (positive votes divided by total votes); reuse the frozen 424/91/91 split.
2. Select the fixed demonstration pool exclusively from the 424 training rows.
3. For each of the 91 validation items, construct the condition-specific
   prompt and call the OpenRouter chat completion endpoint. Joint conditions
   require 91 successful calls per model/condition; one-vs-rest requires 728.
4. Save the raw response, model ID, prompt hash, score vector, latency and usage
   immediately. The parser checks numeric scores are finite and in [0,1] and
   requires the requested strategy schema. Completed calls can be reused.
5. Average absolute prediction error over items and labels for macro MAE;
   compare with human vote fractions rather than treating every label as
   unanimously true or false. For majority F1, the human target is strictly
   more than half of the annotators; compare a fixed 0.5 score threshold or
   separately validation-selected per-label thresholds.
6. Select model and prompt using validation. The historical Kimi p3 test run
   uses the selected prompt and fixed validation thresholds; the newer Claude
   comparisons are validation-only. Incomplete conditions are not ranked.

Reasoning is configured in the API, not inserted into the user message:
`"reasoning": {"effort": "low", "exclude": true}` (or minimal/high).
The request also uses JSON-object response format and disables provider
fallback. Temperature is 0 where supported; see the plan for omitted
parameters. Short evidence in p5 is an explicitly requested output, not
hidden reasoning.

## Prompt conditions

### Zero-shot model screen

Condition: `screen_eqbench_low`

- Strategy definitions were included.
- No demonstrations were included.
- All eight probabilities were requested in one JSON object.
- Reasoning effort was `low` and hidden reasoning was excluded.
- One sample was collected per item.
- Temperature was `0.0` for Kimi K3 and Muse Wonder. It was omitted for the
  Claude and GPT models because those model APIs did not support the parameter.
- Provider fallback was disabled, and the resolved model identifier was saved.

The six models were shortlisted from the EQ-Bench 4 leaderboard on
2026-12-20. EQ-Bench was used only for candidate selection; the models were
ranked here using the reappraisal validation data.

### One-example prompt comparison

Condition: `r_low`

The zero-shot prompt was extended with one fixed training example for each of
the eight strategies. In joint mode, this produced eight demonstrations in the
same prompt. Reasoning remained `low`, so the comparison isolates the addition
of demonstrations rather than changing both prompting and reasoning.

The three models taken forward were Claude Opus 5, Claude Fable 5, and Kimi K3.

### Output schema

Every model was instructed to return only this object:

```json
{
  "GM": 0.0,
  "PR": 0.0,
  "A": 0.0,
  "EJ": 0.0,
  "N": 0.0,
  "UC": 0.0,
  "V": 0.0,
  "H": 0.0
}
```

The probabilities were described as the probability that a trained annotator
would mark the strategy as present. The prompt explicitly stated that labels
were not mutually exclusive and that probabilities must not be normalized to
sum to one.

## Evaluation

The primary metric is macro MAE against human vote fractions. It measures the
average absolute probability error for each label and then averages across the
eight labels. Lower values are better.

Secondary metrics include:

- macro RMSE against human vote fractions;
- mean Pearson and Spearman correlation;
- mean average precision;
- Brier score against strict-majority labels;
- binary cross-entropy against the soft human vote fractions;
- macro and micro F1 against strict-majority labels at a `0.5` threshold;
- hamming loss;
- latency, token usage, API cost, parse failures, and resolved model ID.

The runner does not inspect or grade hidden chain-of-thought. Reasoning effort
is an API control, and only the final probability object is evaluated.

## Six-model zero-shot results

All six models completed 91 validation items with the same zero-shot prompt and
low reasoning condition.

| Rank | Model | Macro MAE ↓ | Brier ↓ | Soft BCE ↓ | Macro F1 ↑ | Median latency (s) | Cost (USD) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Claude Opus 5 | **0.1469** | **0.0880** | 0.4279 | **0.7079** | **1.49** | 0.4275 |
| 2 | Claude Fable 5 | 0.1535 | 0.0896 | 0.4201 | 0.6604 | 2.22 | 0.8636 |
| 3 | Kimi K3 | 0.1538 | 0.0938 | 0.4565 | 0.6835 | 2.24 | 0.4420 |
| 4 | Claude Opus 5.5 | 0.1611 | 0.0950 | **0.4200** | 0.6681 | 1.64 | **0.3464** |
| 5 | GPT-5.5 | 0.1694 | 0.1096 | 0.4963 | 0.6789 | 2.88 | 0.6387 |
| 6 | Muse Wonder | 0.1712 | 0.1091 | 0.4586 | 0.6229 | 2.97 | 1.2324 |

Claude Opus 5 led the primary metric and most operational criteria. Claude
Fable 5 and Kimi K3 were close enough to justify carrying both into the targeted
prompt comparison.

## One-example, low-reasoning results

| Rank | Model | Macro MAE ↓ | RMSE ↓ | Brier ↓ | Soft BCE ↓ | Macro F1 ↑ | Median latency (s) | Cost (USD) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Claude Fable 5 | **0.1332** | 0.2044 | 0.0836 | 0.8831 | 0.6988 | 2.88 | 2.3147 |
| 2 | Claude Opus 5 | 0.1344 | **0.1998** | **0.0821** | **0.7546** | **0.7292** | **1.41** | 1.1573 |
| 3 | Kimi K3 | 0.1413 | 0.2146 | 0.0852 | 0.8604 | 0.6822 | 1.95 | **0.3807** |

The bold soft-BCE value is the best among these three few-shot conditions, not
an improvement over zero-shot. All three soft-BCE values became worse after
demonstrations were added.

### Prompt effect within each model

| Model | Zero-shot MAE | One-example MAE | Absolute change | Relative change | Paired bootstrap 95% CI for change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5 | 0.1469 | 0.1344 | **−0.0125** | **−8.5%** | [−0.0191, −0.0058] |
| Claude Fable 5 | 0.1535 | 0.1332 | **−0.0203** | **−13.2%** | [−0.0284, −0.0122] |
| Kimi K3 | 0.1538 | 0.1413 | **−0.0124** | **−8.1%** | [−0.0217, −0.0031] |

The intervals come from 50,000 paired bootstrap resamples of the 91 validation
rows, preserving all eight labels within each resampled row. They are
descriptive uncertainty estimates, not preregistered hypothesis tests.

Claude Fable 5's MAE advantage over Claude Opus 5 was `0.0013`; the paired
bootstrap interval for Opus minus Fable was `[−0.0057, 0.0083]`. The data do not
establish a reliable difference between them on macro MAE.

### Interpretation of the calibration tradeoff

The one-example prompt improved MAE, Brier score, and hamming loss for all three
models. RMSE improved for both Claude models but became slightly worse for Kimi.
The prompt also encouraged coarse, confident probabilities such as `0.0`,
`0.1`, `0.9`, and `1.0`. Exact or near-exact endpoints are heavily penalized by
soft-label cross-entropy when even a minority of annotators chose the opposite
label.

The result therefore supports two conclusions:

1. Demonstrations helped the models approximate the average annotation pattern
   under the primary MAE criterion.
2. The resulting probabilities should not be described as uniformly better
   calibrated without a separate calibration analysis.

## Earlier Kimi K3 prompt and reasoning ablations

These completed Kimi conditions help explain why the targeted follow-up used
definitions, joint probabilities, and one example per strategy.

| Condition | Prompt summary | Macro MAE ↓ | Brier ↓ | Soft BCE ↓ | Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: |
| `p3` / `r_minimal` | Definitions, one example per strategy, minimal reasoning | **0.1364** | 0.0867 | 0.9441 | 0.2489 |
| `r_high` | Same prompt, high reasoning | 0.1405 | 0.0852 | 0.9011 | 0.7861 |
| `r_low` | Same prompt, low reasoning | 0.1413 | **0.0852** | 0.8604 | 0.3807 |
| `p0` / screen baseline | Definitions, zero-shot, minimal reasoning | 0.1579 | 0.0966 | 0.4735 | 0.4838 |
| `p6` | Definitions, one example, hard binary outputs | 0.1832 | 0.1168 | 2.9520 | 0.3867 |
| `p2` | Label names only, one example | 0.1883 | 0.1290 | 0.8547 | 0.4823 |
| `p1` | Label names only, zero-shot | 0.1940 | 0.1348 | 0.4956 | 0.5468 |
| `p7` | One-vs-rest probabilities, eight calls per item | 0.2892 | 0.2379 | 1.3136 | 1.2842 |

`p3` and `r_minimal` are prompt-equivalent and reuse the same cached calls; they
are not independent experiments. The reasoning results do not show a monotonic
benefit from greater effort: minimal reasoning had the best Kimi macro MAE,
while low and high reasoning had slightly better majority-label Brier scores.

## Real model-output examples

The following JSON values are copied from the cached OpenRouter response
contents. Only whitespace was reformatted, and model-name comments were added.
Input descriptions are summarized to respect the [data-sharing policy](../../data/README.md).
Examples were selected without using model performance: item `1434` is the
first validation item in the frozen row order, and item `1143` has the highest
mean human-label entropy in the validation split.

### Example 1: first frozen validation item

**Key:** `1434`

**Situation (summary):** Someone fears losing a friendship after seeing photos of a gathering they did not attend.

**Reappraisal (summary):** The friend's willingness to post the photos publicly suggests confidence in the friendship rather than secrecy.

Human vote fractions:

```json
{"GM": 0.0, "PR": 0.6, "A": 0.0, "EJ": 0.0, "N": 0.2, "UC": 0.0, "V": 0.4, "H": 0.0}
```

Zero-shot, low-reasoning outputs:

```jsonc
// Claude Opus 5
{"GM": 0.05, "PR": 0.85, "A": 0.05, "EJ": 0.1, "N": 0.2, "UC": 0.6, "V": 0.05, "H": 0.0}

// Claude Fable 5
{"GM": 0.03, "PR": 0.85, "A": 0.05, "EJ": 0.1, "N": 0.2, "UC": 0.6, "V": 0.05, "H": 0.02}

// Kimi K3
{"GM": 0.05, "PR": 0.88, "A": 0.05, "EJ": 0.08, "N": 0.12, "UC": 0.42, "V": 0.05, "H": 0.0}
```

One-example, low-reasoning outputs:

```jsonc
// Claude Opus 5
{"GM": 0.0, "PR": 0.8, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.5, "V": 0.0, "H": 0.0}

// Claude Fable 5
{"GM": 0.0, "PR": 0.9, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.4, "V": 0.0, "H": 0.0}

// Kimi K3
{"GM": 0.0, "PR": 0.9, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.4, "V": 0.0, "H": 0.0}
```

All three models recognized positive repurposing and normalizing, but they
overestimated unwarranted conclusions and underestimated validation. The
few-shot outputs became visibly more discrete.

### Example 2: highest human-label entropy

**Key:** `1143`

**Situation (summary):** A new friend declines a thank-you gift, prompting a worry about being perceived negatively.

**Reappraisal (summary):** The response minimizes the importance of the new friend's opinion and questions whether the friendship should continue.

Human vote fractions:

```json
{"GM": 0.0, "PR": 0.2, "A": 0.4, "EJ": 0.2, "N": 0.2, "UC": 0.2, "V": 0.4, "H": 0.4}
```

Zero-shot, low-reasoning outputs:

```jsonc
// Claude Opus 5
{"GM": 0.05, "PR": 0.05, "A": 0.05, "EJ": 0.1, "N": 0.05, "UC": 0.3, "V": 0.1, "H": 0.02}

// Claude Fable 5
{"GM": 0.02, "PR": 0.03, "A": 0.05, "EJ": 0.05, "N": 0.03, "UC": 0.15, "V": 0.1, "H": 0.02}

// Kimi K3
{"GM": 0.02, "PR": 0.03, "A": 0.02, "EJ": 0.05, "N": 0.02, "UC": 0.25, "V": 0.03, "H": 0.01}
```

One-example, low-reasoning outputs:

```jsonc
// Claude Opus 5
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.05, "N": 0.05, "UC": 0.2, "V": 0.6, "H": 0.0}

// Claude Fable 5
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.2, "V": 0.3, "H": 0.0}

// Kimi K3
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.3, "V": 0.0, "H": 0.0}
```

This example shows the main calibration limitation. Human annotators spread
their votes across seven strategies, but the models—especially after seeing
demonstrations—concentrated probability on one or two labels and assigned exact
zeros to several minority interpretations.

### Example 3: what different output modes actually returned

For the same validation key 1434 (friend's public photos reframed as security
in the friendship), the following are actual Kimi response contents from the
[recovered cache](downloaded_results/opus_fable_reasoning_followup_20261221_partial/raw_responses.jsonl),
formatted as JSON for readability. These demonstrate the format even where
the run did not finish.

**p1_names_zero_direct_joint**

```json
{
  "GM": 0.05,
  "PR": 0.85,
  "A": 0.05,
  "EJ": 0.55,
  "N": 0.15,
  "UC": 0.75,
  "V": 0.1,
  "H": 0.02
}
```

**p4_definitions_three_direct_joint**

```json
{
  "GM": 0.0,
  "PR": 0.8,
  "A": 0.0,
  "EJ": 0.0,
  "N": 0.2,
  "UC": 0.4,
  "V": 0.0,
  "H": 0.0
}
```

**p5_definitions_one_evidence_joint**

```json
{
  "GM": {
    "probability": 0.0,
    "evidence": "No learning or growth framing present."
  },
  "PR": {
    "probability": 0.9,
    "evidence": "Reframes friend's motive positively: she posts openly because she feels secure, not to exclude."
  },
  "A": {
    "probability": 0.1,
    "evidence": "No claim that this is an exception to the norm."
  },
  "EJ": {
    "probability": 0.1,
    "evidence": "Does not attribute cause to external circumstances beyond anyone's control."
  },
  "N": {
    "probability": 0.2,
    "evidence": "Slight implication that open posting among friends is normal, but not central."
  },
  "UC": {
    "probability": 0.4,
    "evidence": "Challenges the abandonment conclusion by noting she didn't hide it, which would be different."
  },
  "V": {
    "probability": 0.0,
    "evidence": "Does not validate the worry; it counters it."
  },
  "H": {
    "probability": 0.0,
    "evidence": "No humorous twist."
  }
}
```

**p6_definitions_one_binary_joint**

```json
{
  "GM": 0,
  "PR": 1,
  "A": 0,
  "EJ": 0,
  "N": 0,
  "UC": 0,
  "V": 0,
  "H": 0
}
```

**p7_definitions_one_direct_one_vs_rest** (PR question only; there are seven other calls)

```json
{
  "label": "PR",
  "probability": 1.0
}
```

**r_high**

```json
{
  "GM": 0.0,
  "PR": 0.9,
  "A": 0.0,
  "EJ": 0.1,
  "N": 0.1,
  "UC": 0.4,
  "V": 0.0,
  "H": 0.0
}
```

In the evidence run, the explanation explicitly recognizes a reframing of
intentions and challenges the conclusion of abandonment. That is the model's
returned evidence, not a researcher-verified explanation. The binary output
loses the minority human judgments (N=0.2, V=0.4). The three-demo and evidence
conditions are partial, so these excerpts do not establish overall performance.

## Claude high-reasoning follow-up: updated cache audit

The original progress CSV is stale. An offline re-evaluation of the raw cache verifies all 91 Opus high-reasoning responses and 30 Fable responses. Opus has MAE 0.1378 versus 0.1344 under low reasoning; the paired 95% interval for high minus low is -0.0009 to +0.0078. Both settings have F1 approximately 0.729. The [full reasoning report](../../docs/experiments/llm-reasoning-followup.md) includes actual low/high output JSON, costs, and the recomputed aggregate CSVs. No new test or API evaluation was performed.

## Model selection and next step

Claude Fable 5 has the lowest observed few-shot MAE, but Claude Opus 5 is the
more balanced candidate:

- the MAE difference is not reliably distinguishable in the paired bootstrap;
- Opus has lower RMSE and Brier score and higher macro F1;
- Opus is about twice as fast and cost half as much in this run;
- Opus has the least-bad few-shot soft BCE of the three, although it is still
  substantially worse than its zero-shot soft BCE.

If reasoning effort is a required research question, the next controlled run
should compare `r_low` with `r_high` for Claude Opus 5 only. Otherwise, freeze
Claude Opus 5 with the one-example prompt and conduct one final test evaluation.
Do not use the test result to select another prompt.

If calibrated human-vote probabilities are a primary scientific objective,
prespecify one calibration-oriented change before the final test, such as
explicitly discouraging exact `0` and `1` unless annotator unanimity is
expected. Adding many more validation-selected prompts would increase the risk
of overfitting the 91 validation examples.

## Test-set status

The new `screen_eqbench_low` and `r_low` conditions have `0/91` cached test
rows. The shared output directory also contains two complete historical Kimi
test-condition entries (`p3` and the prompt-equivalent `r_minimal`). Those old
test responses must not be used to tune the new model or prompt selection.

## Reproducibility and source files

The principal evidence files are:

- [`validation_summary.csv`](downloaded_results/prompt_comparison_r_low_20261221_final/validation_summary.csv)
- [`validation_per_label.csv`](downloaded_results/prompt_comparison_r_low_20261221_final/validation_per_label.csv)
- [`raw_responses.jsonl`](downloaded_results/prompt_comparison_r_low_20261221_final/raw_responses.jsonl)
- [`run_manifest.json`](downloaded_results/prompt_comparison_r_low_20261221_final/run_manifest.json)
- [`progress.csv`](downloaded_results/prompt_comparison_r_low_20261221_final/progress.csv)
- [`prompt_experiment_plan.json`](prompt_experiment_plan.json)
- [`llm_prompt_experiments.py`](llm_prompt_experiments.py)

The final validation snapshot was generated on 2026-12-21. Its manifest records
prompt template version `reappraisal-prompt-experiments-v1`, plan SHA-256
`40cc2bfdd6ecbd2f595a1d80271a9f910d4dc6c8bd5edfb288b6296a58b4a50d`,
and the exact resolved model identifiers.

## Limitations

- Model and prompt selection used one validation split of 91 items.
- The bootstrap describes uncertainty for these validation rows; it does not
  account for all possible datasets, prompts, model-version changes, or API
  providers.
- EQ-Bench is an external shortlist signal, not a ground-truth measure for this
  reappraisal task.
- API prices, provider implementations, and model aliases can change.
- Temperature could not be controlled identically for every provider.
- The fixed examples improved the primary metric while worsening soft-label
  cross-entropy, so “better prompting” depends on the intended use of the
  probabilities.
