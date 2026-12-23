# All-source augmentation: promising, but uniform allocation wins

## In one sentence

This experiment paraphrases every training response and asks whether giving extra paraphrases to rare strategies works better than distributing the same synthetic-data budget uniformly.

## What it does

The frozen seed-42 split contains 424 training, 91 validation, and 91 test responses. The experiment adds exactly 581 accepted paraphrases to each augmented condition:

- **Uniform:** every source gets at least one paraphrase and the remaining budget is spread evenly.
- **Balance-aware:** every source gets at least one paraphrase, while extra rows are directed toward sources containing rarer soft labels.

Both augmented training sets contain 1,005 rows. Validation and test contain only original responses. RoBERTa Large is trained with seeds 7, 13, and 42 under each condition.

## How many synthetic data points were added?

The earlier rare-label experiment and the newer all-source experiment use the
same original split. Their budgets differ, so the rare-only and all-source
model scores are not an isolated comparison of allocation rules.

| Condition | Original training rows | Unique sources paraphrased | Added synthetic rows | Total training rows | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|
| Original | 424 | 0 | 0 | 424 | 91 | 91 |
| A/H-only (one per eligible source) | 424 | 23 | 23 | 447 | 91 | 91 |
| Uniform | 424 | 424 | 581 | 1,005 | 91 | 91 |
| Balance-aware | 424 | 424 | 581 | 1,005 | 91 | 91 |

### Counts by strategy (strict human majority)

The entries below count rows where more than half of the source's human
annotators marked the strategy present. Each synthetic row inherits **all
eight** labels, not just one target label. A row can therefore count for
several strategies or none. Added columns count synthetic rows with that
label; total columns count original plus synthetic rows. Do not sum the
label columns to estimate the unique synthetic dataset size.

| Strategy | Original positive rows | A/H-only added | A/H-only total | Uniform added | Uniform total | Balance-aware added | Balance-aware total |
|---|---:|---:|---:|---:|---:|---:|---:|
| GM — growth mindset | 79 | +2 | 81 | +109 | 188 | +116 | 195 |
| PR — positive repurposing | 215 | +6 | 221 | +299 | 514 | +268 | 483 |
| A — aberration | 8 | +8 | 16 | +10 | 18 | +19 | 27 |
| EJ — external justification | 107 | +3 | 110 | +147 | 254 | +153 | 260 |
| N — normalizing | 85 | +4 | 89 | +114 | 199 | +130 | 215 |
| UC — unwarranted conclusions | 65 | +1 | 66 | +90 | 155 | +93 | 158 |
| V — validation | 43 | +1 | 44 | +59 | 102 | +68 | 111 |
| H — humor | 15 | +15 | 30 | +18 | 33 | +39 | 54 |

The A/H-only condition doubled A and H support but also added several
positive rows for other labels through co-occurrence. Balance-aware allocation
adds 19 A-positive and 39 H-positive synthetic rows, compared with 10 and 18
under uniform allocation, at the same total budget. PR gains fewer rows under
balance-aware allocation. This is redistribution, not additional data.

### Soft-label mass (the actual training targets)

Because the model learns human vote fractions, counts alone miss minority
annotations. Soft positive mass is the sum of those fractions for a given
label across rows (e.g., a row with score 0.4 contributes 0.4).

| Label | Original mass | Uniform synthetic mass added | Uniform total mass | Balance-aware synthetic mass added | Balance-aware total mass |
|---|---:|---:|---:|---:|---:|
| GM | 92.10 | 126.83 | 218.93 | 135.13 | 227.23 |
| PR | 210.40 | 290.70 | 501.10 | 266.97 | 477.37 |
| A | 30.10 | 40.30 | 70.40 | 54.70 | 84.80 |
| EJ | 127.80 | 174.70 | 302.50 | 182.23 | 310.03 |
| N | 99.17 | 133.53 | 232.70 | 147.57 | 246.73 |
| UC | 100.73 | 137.40 | 238.13 | 138.53 | 239.27 |
| V | 70.70 | 99.20 | 169.90 | 106.47 | 177.17 |
| H | 25.67 | 33.67 | 59.33 | 56.53 | 82.20 |

### How the same 581-row budget was distributed

| Paraphrases per source | Uniform: number of sources | Balance-aware: number of sources |
|---:|---:|---:|
| 1 | 267 | 281 |
| 2 | 157 | 129 |
| 3 | 0 | 14 |
| **Unique sources** | **424** | **424** |
| **Synthetic rows** | **581** | **581** |

With uniform allocation every original gets one paraphrase and 157 receive
one more. Balance-aware allocation also guarantees one per original, then
ranks sources by the sum of their eight soft scores divided by respective
training-set label support (rarity power 1). The marginal score decreases as
more paraphrases are allocated to the same source. The pool target per source
is the larger of its uniform and balanced quota, allowing both conditions
to draw from one common quality-filtered pool.

## Actual paraphrase generation and quality-evaluation prompts

Both the generator and evaluator in the all-source run use
`openai/gpt-4.1-mini` (generation temperature 0.2; evaluation temperature 0).
The generation request for source 639, candidate 1, is reproduced below
using the code's own template. Original text fields are replaced with
placeholders but word limits, strategy codebook and human labels are exact.

```text
Create one label-preserving training paraphrase.

Rewrite only the REAPPRAISAL. Return only the rewritten text, with no label or commentary.

Requirements:
1. Preserve exact meaning, emotional stance, speaker perspective, certainty, and advice.
2. Preserve all psychological strategies and factual details.
3. Do not add or remove causes, lessons, normalization, conclusions, validation, humor, people, or actions.
4. Preserve the intensity of praise, criticism, insults, and other evaluative language; do not soften or intensify it.
5. Preserve concrete actions and reactions exactly in meaning (for example, do not change smiling into laughing).
6. Use 13 to 37 words; the original has 23 words.
7. Do not copy verbatim. Change sentence structure and clause order while preserving every detail.

Strategy codebook:
- GM (growth mindset): understanding the situation as a learning opportunity.
- PR (positive repurposing): reevaluating the intentions of the other person or people involved.
- A (aberration): thinking of the situation as an exception rather than the norm.
- EJ (external justification): understanding that the cause might lie outside a person's control.
- N (normalizing): understanding that the situation is normal and advantageous.
- UC (unwarranted conclusions): questioning a person's conclusions from the situation.
- V (validation): validating a person's perception of the situation.
- H (humor): giving the situation a humorous twist.

Human majority-present strategies: GM
Human soft-label vector (context for preservation, not text to reproduce): GM=1.000, PR=0.200, A=0.000, EJ=0.200, N=0.000, UC=0.000, V=0.000, H=0.000

SITUATION (context only; do not rewrite):
[original situation text]

ORIGINAL REAPPRAISAL:
[original reappraisal text]

PARAPHRASED REAPPRAISAL:
```

The evaluator receives original and candidate text plus the strategy codebook.
This is the actual evaluator prompt template rendered for the same selected
candidate. The situation is explicitly background only, because a reappraisal
may deliberately reverse the original negative interpretation.

```text
Evaluate whether CANDIDATE is a label-preserving paraphrase of ORIGINAL.

Reject any changed fact, cause, emotional stance, certainty, advice, humor,
validation, normalization, conclusion, or psychological strategy.  Judge every
strategy, including strategies expected to be absent.

Compare CANDIDATE directly and exclusively with ORIGINAL. The SITUATION is only
background and may state a belief or emotion that ORIGINAL intentionally rejects
or reverses. If SITUATION and ORIGINAL conflict, ORIGINAL is authoritative. Read
polarity and negation in ORIGINAL literally; never import the SITUATION's stance
into ORIGINAL.

Strategy codebook:
- GM (growth mindset): understanding the situation as a learning opportunity.
- PR (positive repurposing): reevaluating the intentions of the other person or people involved.
- A (aberration): thinking of the situation as an exception rather than the norm.
- EJ (external justification): understanding that the cause might lie outside a person's control.
- N (normalizing): understanding that the situation is normal and advantageous.
- UC (unwarranted conclusions): questioning a person's conclusions from the situation.
- V (validation): validating a person's perception of the situation.
- H (humor): giving the situation a humorous twist.

Human majority-present strategies for the original: GM

SITUATION (background only; not the text being paraphrased):
[original situation text]

ORIGINAL:
[original reappraisal text]

CANDIDATE:
[candidate paraphrase text]

Return only one JSON object with exactly these fields:
{
  "meaning_preserved": true,
  "all_labels_preserved": true,
  "no_new_or_removed_content": true,
  "fluent": true,
  "label_status": {
    "GM": "preserved_present or preserved_absent or added or removed or uncertain",
    "PR": "...", "A": "...", "EJ": "...", "N": "...",
    "UC": "...", "V": "...", "H": "..."
  },
  "semantic_fidelity_score": 0,
  "label_preservation_score": 0,
  "fluency_score": 0,
  "explanation": "brief reason"
}

Scores must be integers from 0 to 100.  all_labels_preserved must be false if
any label is added, removed, or uncertain.
```

### How candidate selection worked in practice

1. Freeze the train/validation/test assignment before any generation.
2. Produce an initial 1,114 candidates (pool target + one buffer per source).
   Add targeted rounds for sources without enough passing, diverse paraphrases.
3. Reject blanks, exact or duplicate originals/generations, length ratios
   outside 0.55–1.65, token Jaccard above 0.90 or character similarity above 0.95.
4. Require evaluator approval of meaning, absence of added/removed content,
   fluency, and preservation of all eight labels (present or absent). Require
   fidelity and label-preservation scores at least 90/100 and fluency at least
   80/100. Agreement with the human majority label vector is separately
   audited; the eligibility gate judges whether the original meaning is
   retained rather than requiring the evaluator to reproduce human annotations.
5. Choose the highest-quality combination of mutually diverse passing
   candidates (pairwise token Jaccard at most 0.85 and character similarity at
   most 0.90). Rank candidates within each source and take the required quota.
6. Copy the original situation, all eight vote fractions and vote counts,
   and record source key/candidate ID. Train original, uniform and balanced
   conditions on the paired seeds 7, 13 and 42; select thresholds on unchanged
   validation and evaluate only on original test items.

| Stage | Candidate rows |
|---|---:|
| Initial generation round | 1,114 |
| All five generation rounds (quality audit) | 1,585 |
| Passed automatic and model eligibility gates | 1,343 |
| Rejected by one or more gates | 242 |
| Selected diverse union pool | 690 |
| Used per augmented condition | 581 |

The 690-row common pool is not an extra training condition. Each condition
uses its own quota-ranked subset of 581, so many candidates are used in both.
These counts come from the completed quality and selected-pool audits rather
than the initial planning manifest.

## Read the actual original and generated texts side by side

The [local original-versus-augmented comparison](../../data/private_experiment_examples/original-vs-augmented-reappraisals.md) contains the verbatim source reappraisal, each selected generated variant for the illustrated source keys, exact human target scores, and quality-evaluator scores. It is intentionally excluded from Git because it contains original participant wording. The public examples below show an original-text summary next to the actual generated wording so the experimental method remains understandable even without access to the private dataset.

## Actual augmented data examples

The source column summarizes the original participant text for the repository's
data-sharing policy; generated text is reproduced from the saved selected
paraphrases (generic, non-identifying examples). Keys and candidate IDs permit
the full original and candidate to be inspected in the restricted local
files. These are illustrative cases, not a random quality sample.

| Majority label(s) | Source key | Original reappraisal (summary) | Actual accepted generated reappraisal | Uniform / balanced quota | Evaluator fidelity / labels / fluency |
|---|---:|---|---|---|---|
| GM | 639 | Reinterpret discipline from a supervisor as an experience that builds resilience. | It’s possible your boss intended this as a form of discipline, so try to view this situation as a chance to grow stronger from the experience. | 1 / 1 | 100 / 100 / 100 |
| PR, EJ | 902 | A parent likely came by to check on the family; lack of visits could be more upsetting. | Your father likely hasn’t had the chance to visit his children and grandchildren recently and came by to see how everyone was doing and ensure their well-being. It might actually be more upsetting if he never came around at all, as then the concern would be about his absence instead. | 2 / 1 | 95 / 100 / 100 |
| A | 376 | A critical hair remark need not reflect other people’s opinions; the speaker could be having a bad day. | Keep in mind that mothers-in-law tend to be blunt, and her dislike or mood doesn’t mean others feel the same way. Also, she might simply be having an off day herself. | 1 / 3 | 95 / 100 / 100 |
| EJ | 1461 | There may be a valid reason for exclusion involving unfamiliar people or activities. | There’s likely a valid explanation for why you weren’t included. She’s probably spending time with others you’re unfamiliar with or engaging in activities you wouldn’t like! | 2 / 1 | 100 / 100 / 100 |
| N | 430 | Harsh remarks from a mother-in-law can be ignored. | It’s normal for mothers-in-law to make harsh remarks; disregard them. | 1 / 1 | 95 / 100 / 95 |
| UC | 1398 | Friends spending time with others does not mean they care less; discuss the enjoyable photos. | Your friend spending time with others doesn’t necessarily mean she cares about you any less. Maybe you could talk to her about how enjoyable her outings seemed when you saw the photos? | 1 / 1 | 100 / 100 / 100 |
| H | 125 | Laughing at a mistake can help; the roommate probably found the mistake funny rather than intending harm. | It’s okay to find humor in your own slip-ups now and then. I’m pretty sure their laughter wasn’t meant to mock you, but just a natural reaction to something amusing. You might as well shrug it off and not let it get under your skin. | 1 / 2 | 100 / 100 / 100 |
| PR | 242 | Laughter may have been unrelated or positive; hurtful laughter reflects on the roommate. | It’s possible your roommate’s laughter wasn’t directed at you, or perhaps he actually liked your cooking. If his laughter was meant to be hurtful, that reflects on him, especially since this was your very first try. | 1 / 1 | 100 / 100 / 100 |
| V | 403 | Validates the observation about untidy hair while questioning whether it should have been said publicly. | She wasn’t wrong—your hair really was a bit untidy, so it was kind of her to be truthful. Perhaps she could have said it privately, though. Still, you can be sure the family was noticing the same thing you were. | 1 / 1 | 100 / 100 / 100 |

### Worked example: label inheritance, not new annotation

For the selected source 639 (candidate `balanced_seed42_key639_r1_c1`),
the generator rewrote only the reappraisal, and its complete copied target
vector is:

```json
{"GM": 1.0, "PR": 0.2, "A": 0.0, "EJ": 0.2, "N": 0.0, "UC": 0.0, "V": 0.0, "H": 0.0}
```

It contributes one majority-GM positive row and 0.2 each of PR and EJ soft
positive mass. The evaluator's saved judgments are:

```json
{
  "meaning_preserved": true,
  "all_labels_preserved": true,
  "no_new_or_removed_content": true,
  "fluent": true,
  "label_status": {
    "A": "preserved_absent",
    "EJ": "preserved_absent",
    "GM": "preserved_present",
    "H": "preserved_absent",
    "N": "preserved_absent",
    "PR": "preserved_absent",
    "UC": "preserved_absent",
    "V": "preserved_absent"
  },
  "semantic_fidelity_score": 100,
  "label_preservation_score": 100,
  "fluency_score": 100
}
```

Those 100s are model-based screening scores, not a new human consensus.

### Example of a rejected candidate

For source 1333, the original questioned why someone should infer rejection
when friends can spend time with others. Candidate
`balanced_seed42_key1333_r3_c1` was:

> It's normal for friends to spend time with others sometimes. What makes you believe she wants to leave you behind?

It passed deterministic text checks but the evaluator flagged newly introduced
normalizing and growth-mindset tone. Thus the candidate was ineligible,
despite being fluent. This illustrates both the rationale for screening and
the limitation of relying on an automated interpretation.

Sources: [allocation label impact](../../server-results-2026-12-15/augmentation-data/allocation_label_impact.csv),
[quota plan](../../server-results-2026-12-15/augmentation-data/quota_plan.csv),
[quality audit](../../server-results-2026-12-15/augmentation-data/quality_results.csv),
[selected pool](../../server-results-2026-12-15/augmentation-data/selected_paraphrase_pool.csv),
[A/H impact](../../Code/paraphrasing/outputs/final_ah_one_per_source/augmentation_label_impact.csv).


## Results

| Training data | Macro MAE ↓ | Mean Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Original 424 rows | 0.133 | 0.633 | 0.515 |
| Uniform 1,005 rows | 0.133 | 0.670 | **0.569** |
| Balance-aware 1,005 rows | **0.132** | **0.671** | 0.553 |

Both augmented conditions improve the fixed-split mean F1, but the simpler uniform allocation is better by `0.016`. The evidence therefore supports broad paraphrasing more than the inverse-rarity allocation rule.

## Did the improvement hold across training seeds and strategies?

A training seed changes the random initialization and ordering of batches, not the 424/91/91 split. Pairing seeds means condition differences use a matching random seed. The table shows the actual saved F1 values rather than only the average.

| Seed | Original F1 | Uniform F1 | Balance-aware F1 | Uniform − original |
|---|---:|---:|---:|---:|
| 7 | 0.497 | 0.552 | 0.520 | +0.055 |
| 13 | 0.506 | 0.556 | 0.596 | +0.050 |
| 42 | 0.543 | 0.599 | 0.543 | +0.055 |

The next table averages the saved label-specific F1 scores over the three seeds. The support column is the number of majority-positive human test responses, not the number of paraphrases.

| Strategy | Test support | Original F1 | Uniform F1 | Balance-aware F1 |
|---|---:|---:|---:|---:|
| GM | 17 | 0.733 | 0.760 | 0.750 |
| PR | 46 | 0.840 | 0.887 | 0.887 |
| A | 2 | 0.170 | 0.260 | 0.177 |
| EJ | 23 | 0.630 | 0.687 | 0.647 |
| N | 18 | 0.630 | 0.680 | 0.740 |
| UC | 14 | 0.470 | 0.510 | 0.460 |
| V | 9 | 0.257 | 0.360 | 0.427 |
| H | 3 | 0.387 | 0.420 | 0.333 |

Notice that extra examples do not improve every label. For very rare labels, two or three positive test items are enough for one prediction to change F1 dramatically. Report the full eight-label average and per-label results together.

## Why it is promising

- The improvement is replicated across three training seeds on a controlled split.
- It helps overall majority F1 rather than only the two rarest labels.
- Uniform allocation is easy to explain and avoids a complicated rarity-weighting rule that did not win here.

## Why it is still preliminary

The result uses one 91-item test set. The earlier A/H-only augmentation looked helpful on a fixed split but became harmful under LOSO (`-0.058` macro F1). Adding many paraphrases can reinforce situation-specific language, and 581 synthetic rows may magnify any label-preservation mistakes. The fixed-split result should therefore be treated as a reason to run cross-validation, not as the final winner.

## Best next step

Build the paraphrase pool for all 606 original items, then select training-only sources separately inside each five-fold and LOSO fold. Compare uniform augmentation with the unaugmented conventional RoBERTa reference before spending effort on a more complex allocation rule.

## Evidence

- [Three-seed aggregate metrics](../../server-results-2026-12-15/evaluation/condition_metrics_summary.csv)
- [Per-seed paired changes](../../server-results-2026-12-15/evaluation/paired_deltas_by_seed.csv)
- [Selected paraphrase audit](../../server-results-2026-12-15/augmentation-data/selected_paraphrase_pool.csv)
- [Method and reproduction guide](../../Code/paraphrasing/BALANCED_AUGMENTATION.md)

## December 22 follow-up

Training with uniform augmentation but only six outputs reached majority F1 0.634 when evaluated on those same six labels. The eight-output augmented model reached 0.645 on the six-label comparison. Keeping all eight outputs is still preferable. See the [matched six-label results](reduced-labels.md).

## Comparison with the historical selected Kimi prompt

All four approaches below were evaluated on the same 91 original test responses, averaging three individual training seeds for RoBERTa and using the selected prompt once for Kimi. Majority F1 uses thresholds selected on validation. Lower MAE and higher F1 are better.

| Approach | MAE ↓ | Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Original RoBERTa | 0.133 | 0.633 | 0.515 |
| RoBERTa + uniform paraphrases | 0.133 | 0.670 | 0.569 |
| RoBERTa + balance-aware paraphrases | 0.132 | 0.671 | 0.553 |
| Kimi K3, definitions + one example per label (minimal reasoning) | **0.126** | 0.664 | **0.586** |

Kimi has the strongest observed fixed-split MAE/F1 among these four; conventional RoBERTa remains the stronger **validated full-dataset supervised reference**. No equivalent new test result exists for Opus, Fable or DeBERTa. These results have different training costs and are not an independent final model shoot-out.
