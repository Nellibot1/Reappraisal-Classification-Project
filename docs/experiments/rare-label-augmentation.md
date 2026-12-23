# Targeted A/H paraphrase augmentation

The first augmentation experiment targeted the two rarest majority-positive
strategies, aberration (A) and humor (H). Only the frozen 424 training originals
were eligible. Exactly one quality-approved paraphrase was retained for each
of 23 sources (8 A, 15 H), producing 447 training rows. The validation and test
sets stayed at 91 original responses each.

## Actual generation prompt

The request below is taken from the saved first-generation request CSV for
source 125, candidate 1. Only participant text fields are replaced by
placeholders; the codebook, instructions and label context are retained.

```text
Create one label-preserving training paraphrase.

Rewrite only the REAPPRAISAL. Return only the rewritten text.

Requirements:
1. Preserve the exact meaning, emotional stance, speaker perspective, uncertainty, and advice.
2. Preserve every psychological strategy and all factual details.
3. Do not add or remove causes, lessons, normalization, conclusions, validation, humor, people, or actions.
4. Keep a similar length and level of detail.
5. Do not copy the original verbatim.
6. Prefer changed sentence structure and clause order while preserving every detail.
7. This is generation round 1; do not repeat wording from earlier attempts.


Strategy codebook:
- GM (growth mindset): understanding the situation as a learning opportunity.
- PR (positive repurposing): reevaluating the intentions of the other person or people involved.
- A (aberration): thinking of the situation as an exception rather than the norm.
- EJ (external justification): understanding that the cause might lie outside a person's control.
- N (normalizing): understanding that the situation is normal or broadly understandable.
- UC (unwarranted conclusions): questioning conclusions drawn from the situation.
- V (validation): validating the person's perception or emotional response.
- H (humor): giving the situation a humorous twist.

Majority labels that must remain present: H (humor)

SITUATION (context only; do not rewrite):
[original situation text]

ORIGINAL REAPPRAISAL:
[original reappraisal text]

PARAPHRASED REAPPRAISAL:
```

The pipeline generated alternatives, rejected duplicates and inadequate lexical
change or length, and evaluated semantic fidelity, added/removed content,
all eight strategy labels and fluency. It selected one passing candidate per
eligible source and inherited every soft label and vote count. The completed
audit has 48 candidates, 40 passing and no unresolved sources. See the
[executed notebook](../../Code/paraphrasing/Final_AH_One_Per_Source_Augmentation_executed.ipynb)
for the earlier evaluator implementation.

## Actual quality evaluator prompt

The notebook's separate evaluator receives this prompt with the candidate
and original. Its system-level instructions are: “You are a conservative
research-dataset quality evaluator. Judge only semantic and label preservation.”

```text
Evaluate whether CANDIDATE is a label-preserving paraphrase of ORIGINAL.
Be strict. Reject changes in facts, causal explanations, emotional stance, certainty, advice, humor, validation, or any psychological reappraisal strategy. Do not reward nicer writing if meaning or labels changed.

For every strategy, report whether it is preserved as present, preserved as absent, added, removed, or uncertain. Any added, removed, or uncertain strategy must make all_labels_preserved false.

Score anchors: 100 = no detectable change; 95-99 = virtually certain preservation with only stylistic differences; 90-94 = minor ambiguity but no plausible strategy change; below 90 = material uncertainty or change.

Strategy codebook:
- GM (growth mindset): understanding the situation as a learning opportunity.
- PR (positive repurposing): reevaluating the intentions of the other person or people involved.
- A (aberration): thinking of the situation as an exception rather than the norm.
- EJ (external justification): understanding that the cause might lie outside a person's control.
- N (normalizing): understanding that the situation is normal or broadly understandable.
- UC (unwarranted conclusions): questioning conclusions drawn from the situation.
- V (validation): validating the person's perception or emotional response.
- H (humor): giving the situation a humorous twist.

Majority labels that must remain present: H
Target rare labels: H

SITUATION:
[original situation text]

ORIGINAL:
[original reappraisal text]

CANDIDATE:
[candidate paraphrase text]

Return the structured evaluation.
```

The OpenAI Responses API enforces a strict JSON schema with the four
boolean flags, eight per-label preservation statuses, three integer scores
and a short reason. The later all-source pipeline changes the evaluator
format to a nested `label_status` object.

## Label distribution

| Label | Original majority-positive | Synthetic majority-positive | Final majority-positive |
|---|---:|---:|---:|
| GM — growth mindset | 79 | 2 | 81 |
| PR — positive repurposing | 215 | 6 | 221 |
| A — aberration | 8 | 8 | 16 |
| EJ — external justification | 107 | 3 | 110 |
| N — normalizing | 85 | 4 | 89 |
| UC — unwarranted conclusions | 65 | 1 | 66 |
| V — validation | 43 | 1 | 44 |
| H — humor | 15 | 15 | 30 |

Labels overlap: the 23 synthetic rows include positive votes for other
strategies, so column totals are not the number of unique rows.

## Actual selected paraphrases

Originals are summarized; synthetic text is copied verbatim from the selected
candidate audit. The numeric scores are from the automatic evaluator, not
independent human ratings.

| Label | Source / candidate | Original gist | Actual generated paraphrase | Fidelity / labels / fluency |
|---|---|---|---|---|
| A | `final_seed42_key376_r1_c2` | A critical hair remark need not reflect other people’s opinions; the speaker could be having a bad day. | Keep in mind, mothers-in-law are always honest, and her not liking your hair doesn’t mean nobody else does. Try not to worry; perhaps she’s simply having a bad hair day herself. | 99 / 99 / 100 |
| H | `final_seed42_key125_r1_c2` | Laughing at a mistake can help; the roommate probably found the mistake funny rather than intending harm. | Sometimes it helps to see the humor in your own mistake. I doubt they were laughing to make you feel bad; the mistake was probably just honestly funny. You could shrug it off and try not to let it get to you so much. | 98 / 100 / 100 |

## Training and results

The paired RoBERTa Large comparison used training seeds 7, 13, 42,
first-token pooling, learning rate 1e-5, linear scheduler, batch size 4,
dropout 0.5, binomial NLL, up to 30 epochs and early-stopping patience 6.

| Metric (mean across three seeds) | Original | A/H augmented |
|---|---:|---:|
| Macro MAE | 0.131 | 0.132 |
| Mean Pearson | 0.667 | 0.669 |
| Majority macro F1 | 0.533 | 0.585 |
| A F1 | 0.253 | 0.453 |
| H F1 | 0.343 | 0.500 |

The improvement on the fixed split did not generalize to unseen situations
in the later BERT Large robustness experiment: five-fold OOF macro F1
increased about 0.015 (uncertain), but LOSO decreased 0.058. These are
within-architecture comparisons; the BERT and RoBERTa absolute scores are not
directly interchangeable. For the later budget-matched 581-row comparison,
see [uniform and balance-aware augmentation](uniform-all-source-augmentation.md).

## Evidence

- [Generation requests](../../Code/paraphrasing/outputs/final_ah_one_per_source/paraphrase_requests.csv)
- [Selected paraphrases](../../Code/paraphrasing/outputs/final_ah_one_per_source/selected_paraphrases.csv)
- [Label impact](../../Code/paraphrasing/outputs/final_ah_one_per_source/augmentation_label_impact.csv)
- [Dataset audit](../../Code/paraphrasing/outputs/final_ah_one_per_source/augmentation_audit.csv)
- [Original results and robustness discussion](../../README.md#rare-label-paraphrase-augmentation)
