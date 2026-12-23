# How the LLM prompts actually look

## What the model receives

The LLM is not fine-tuned. It receives a situation, a response, and instructions to estimate how many human annotators would select each of eight strategies. A score of 0.6 means about 60% of annotators, not 60% confidence in one mutually exclusive category. Several strategies may apply together.

**Zero-shot** means no examples. **Few-shot** means giving the model already annotated examples before asking it to classify a new response. In the actual one-example-per-strategy experiment, there are eight demonstrations, not one. Each shows all eight human scores. A training response is never selected from validation or test.

## Complete few-shot message, with all eight demonstrations

Below is the exact prompt structure reconstructed with the original prompt builder. The instruction text, labels, order, and numerical annotation vectors are unchanged. Only the original situation and reappraisal text have been replaced with concise summaries for sharing; these summaries were NOT what was sent to the models. The exact local-only version is in [llm-exact-prompts-and-answers.md](../../data/private_experiment_examples/llm-exact-prompts-and-answers.md) (excluded from Git; requires the local research workspace).

System message:

```text
You are a careful psychological text annotation assistant.
```

User message:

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

TRAINING-SPLIT DEMONSTRATIONS:
DEMONSTRATION FOR GM (positive):
SITUATION: Workplace discipline after an error.
REAPPRAISAL: Treat the incident as a chance to learn from the mistake.
HUMAN ANNOTATION: {"GM": 1.0, "PR": 0.2, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.0, "V": 0.0, "H": 0.0}

DEMONSTRATION FOR PR (positive):
SITUATION: A supervisor assigns cleaning duties.
REAPPRAISAL: The assignment may show that the supervisor trusts the worker.
HUMAN ANNOTATION: {"GM": 0.0, "PR": 1.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.0, "V": 0.0, "H": 0.0}

DEMONSTRATION FOR A (positive):
SITUATION: An earlier work incident is followed by a cleaning shift.
REAPPRAISAL: The two events may be unrelated; the shift could simply be routine.
HUMAN ANNOTATION: {"GM": 0.4, "PR": 0.0, "A": 1.0, "EJ": 0.4, "N": 0.2, "UC": 0.0, "V": 0.0, "H": 0.0}

DEMONSTRATION FOR EJ (positive):
SITUATION: Someone was not invited to a social activity.
REAPPRAISAL: The omission may have been due to the people or the type of activity.
HUMAN ANNOTATION: {"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 1.0, "N": 0.0, "UC": 0.2, "V": 0.0, "H": 0.0}

DEMONSTRATION FOR N (positive):
SITUATION: A friend spends time with other people.
REAPPRAISAL: It is normal for friends to have other friends.
HUMAN ANNOTATION: {"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 1.0, "UC": 0.4, "V": 0.0, "H": 0.0}

DEMONSTRATION FOR UC (positive):
SITUATION: Someone connects a cleaning duty to an earlier incident.
REAPPRAISAL: Question whether the incident caused the assignment; it may be a routine rota.
HUMAN ANNOTATION: {"GM": 0.0, "PR": 0.2, "A": 0.0, "EJ": 0.2, "N": 0.0, "UC": 1.0, "V": 0.0, "H": 0.0}

DEMONSTRATION FOR V (positive):
SITUATION: A parent visits without respecting adult boundaries.
REAPPRAISAL: The person is justified in being concerned about those boundaries.
HUMAN ANNOTATION: {"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.0, "V": 1.0, "H": 0.0}

DEMONSTRATION FOR H (positive):
SITUATION: Someone receives a comment about messy hair.
REAPPRAISAL: Turn the remark into a joke about the hairstyle.
HUMAN ANNOTATION: {"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.0, "V": 0.0, "H": 1.0}

ITEM TO ANNOTATE:
SITUATION: A friend posts photos of a gathering the person did not attend.
REAPPRAISAL: Posting the photos openly may indicate that the friend feels secure in the friendship, rather than trying to hide the gathering.
Return only the requested JSON object.
```

The zero-shot prompt uses precisely the same instructions and target item, but omits the entire TRAINING-SPLIT DEMONSTRATIONS section. Reasoning effort is an API setting, not a change to the user prompt. The model was asked for only the final JSON.

## Actual saved answers from every completed model

The following JSON is copied from the cached model response content. No answers have been invented. The two examples are the first validation item and the item with highest mean human-label entropy, chosen without selecting for model performance. The second example illustrates why disagreement between annotators matters.

### Validation item 1434

**Input summary:** A friend openly posts gathering photos; the response suggests this means security in the friendship.

**Human annotation:**

```json
{"GM": 0.0, "PR": 0.6, "A": 0.0, "EJ": 0.0, "N": 0.2, "UC": 0.0, "V": 0.4, "H": 0.0}
```

**Zero-shot (low reasoning)**

```jsonc
// Claude Opus 5
{"GM": 0.05, "PR": 0.85, "A": 0.05, "EJ": 0.1, "N": 0.2, "UC": 0.6, "V": 0.05, "H": 0.0}

// Claude Fable 5
{"GM": 0.03, "PR": 0.85, "A": 0.05, "EJ": 0.1, "N": 0.2, "UC": 0.6, "V": 0.05, "H": 0.02}

// Kimi K3
{"GM": 0.05, "PR": 0.88, "A": 0.05, "EJ": 0.08, "N": 0.12, "UC": 0.42, "V": 0.05, "H": 0.0}

// Claude Opus 5.5
{"GM": 0.03, "PR": 0.85, "A": 0.05, "EJ": 0.1, "N": 0.25, "UC": 0.7, "V": 0.05, "H": 0.03}

// GPT-5.5
{"GM": 0.02, "PR": 0.85, "A": 0.05, "EJ": 0.35, "N": 0.15, "UC": 0.75, "V": 0.05, "H": 0.0}

// Muse Wonder
{"GM": 0.02, "PR": 0.88, "A": 0.04, "EJ": 0.08, "N": 0.28, "UC": 0.58, "V": 0.06, "H": 0.01}
```

**Few-shot (low reasoning)**

```jsonc
// Claude Opus 5
{"GM": 0.0, "PR": 0.8, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.5, "V": 0.0, "H": 0.0}

// Claude Fable 5
{"GM": 0.0, "PR": 0.9, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.4, "V": 0.0, "H": 0.0}

// Kimi K3
{"GM": 0.0, "PR": 0.9, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.4, "V": 0.0, "H": 0.0}
```

| Model | Zero-shot item MAE ↓ | Few-shot item MAE ↓ |
|---|---:|---:|
| Claude Opus 5 | 0.175 | 0.150 |
| Claude Fable 5 | 0.175 | 0.150 |
| Kimi K3 | 0.164 | 0.150 |
| Claude Opus 5.5 | 0.195 | Not completed |
| GPT-5.5 | 0.228 | Not completed |
| Muse Wonder | 0.179 | Not completed |

### Validation item 1143

**Input summary:** A new friend declines a thank-you gift. The response minimizes the importance of the friend’s opinion and questions whether the friendship should continue.

**Human annotation:**

```json
{"GM": 0.0, "PR": 0.2, "A": 0.4, "EJ": 0.2, "N": 0.2, "UC": 0.2, "V": 0.4, "H": 0.4}
```

**Zero-shot (low reasoning)**

```jsonc
// Claude Opus 5
{"GM": 0.05, "PR": 0.05, "A": 0.05, "EJ": 0.1, "N": 0.05, "UC": 0.3, "V": 0.1, "H": 0.02}

// Claude Fable 5
{"GM": 0.02, "PR": 0.03, "A": 0.05, "EJ": 0.05, "N": 0.03, "UC": 0.15, "V": 0.1, "H": 0.02}

// Kimi K3
{"GM": 0.02, "PR": 0.03, "A": 0.02, "EJ": 0.05, "N": 0.02, "UC": 0.25, "V": 0.03, "H": 0.01}

// Claude Opus 5.5
{"GM": 0.02, "PR": 0.05, "A": 0.08, "EJ": 0.15, "N": 0.05, "UC": 0.35, "V": 0.1, "H": 0.03}

// GPT-5.5
{"GM":0.0,"PR":0.0,"A":0.05,"EJ":0.0,"N":0.0,"UC":0.35,"V":0.0,"H":0.0}

// Muse Wonder
{"GM": 0.02, "PR": 0.04, "A": 0.08, "EJ": 0.06, "N": 0.03, "UC": 0.28, "V": 0.05, "H": 0.01}
```

**Few-shot (low reasoning)**

```jsonc
// Claude Opus 5
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.05, "N": 0.05, "UC": 0.2, "V": 0.6, "H": 0.0}

// Claude Fable 5
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.2, "V": 0.3, "H": 0.0}

// Kimi K3
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.3, "V": 0.0, "H": 0.0}
```

| Model | Zero-shot item MAE ↓ | Few-shot item MAE ↓ |
|---|---:|---:|
| Claude Opus 5 | 0.198 | 0.188 |
| Claude Fable 5 | 0.199 | 0.188 |
| Kimi K3 | 0.214 | 0.238 |
| Claude Opus 5.5 | 0.189 | Not completed |
| GPT-5.5 | 0.238 | Not completed |
| Muse Wonder | 0.204 | Not completed |

On item 1434, every model detects positive repurposing, but zero-shot predictions also overstate unwarranted conclusions. GPT-5.5 adds an especially high external justification score. Few-shot reduces some unwanted scores while pushing validation to zero. On item 1143, the few-shot models differ sharply on validation: Opus scores 0.6, Fable 0.3 and Kimi 0.0. These examples show different mistakes, not a model ranking; the full 91-item metrics determine the ranking.

[Complete six-model comparison](eqbench-model-screen.md) · [Output types, evidence and per-label calls](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md) · [Reasoning follow-up](llm-reasoning-followup.md)
