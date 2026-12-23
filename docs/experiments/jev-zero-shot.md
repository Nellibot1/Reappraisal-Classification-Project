# Jev zero-shot decisions: experiment, prompts, and results

## 1. Research question and main finding

Can a general-purpose decision model identify the eight cognitive reappraisal strategies without learning from our annotated training data? Unlike a fine-tuned encoder, Jev receives the label definitions at inference time. Unlike a chat LLM, it returns eight numerical judgments directly rather than writing a classification response.

**Main finding:** Jev achieves majority macro F1 of **0.524** in five-fold analysis and **0.529** in leave-one-situation-out (LOSO) analysis. It is competitive for hard classification, especially across situations, but its raw probability estimates differ substantially from the human vote fractions (macro MAE **0.242**). It is therefore useful as a complementary decision model, not a replacement for supervised soft-label prediction.

## 2. What is Jev, and how does it work?

Jev is TypeSafe AI's first public *System One* model (also called a typed decision model). The term refers to fast intuitive judgments rather than extended reasoning. The model accepts a piece of context, called the **state**, along with a set of questions whose answer types and criteria are supplied by the caller.

According to [TypeSafe's model announcement](https://typesafe.ai/blog/introducing-system-one-models-and-jev), its model stack uses a custom architecture, parallel sampling and **Reinforcement Learning for Calibrated Decisions (RLCD)**, with the aim of predicting decisions and their uncertainty rather than generating preferred conversational responses. This is the provider's description of its training approach, not an independently verified account of the internal model weights, training corpus or architecture. Those details were not available to this experiment.

The [OpenRouter Jev 1.14 documentation](https://openrouter.ai/typesafe/jev-1.14) describes three decision primitives:

| Type | Meaning | Example (illustrative, not experiment output) |
| --- | --- | --- |
| noul | Probability that a binary statement is true, from 0 to 1 | Is humor present? → 0.83 |
| choice | Selection and distribution over specified alternatives | Which topic is discussed? → one of A/B/C |
| score | Position on an ordered set of criteria | How severe is the issue? → mild/moderate/severe |

We use **only `noul`**. A response may contain multiple strategies, so a single mutually exclusive choice would be inappropriate. The eight questions share the same state and are evaluated as separate binary judgments; their scores need not sum to 1. Separate questions do not imply that the model's errors are statistically independent.

| Aspect | Chat LLM prompting | Fine-tuned BERT/RoBERTa | Jev in this experiment |
|---|---|---|---|
| Input | Text instructions, optional demonstrations, item | Text pair | State containing text pair and task, plus typed questions and criteria |
| Output | Generated text or JSON | Fixed eight-output prediction head | Eight typed yes-probabilities |
| Task-specific learning | In-context examples if supplied | Gradient updates on annotated training data | No examples or gradient updates |
| Adding a strategy | Change the prompt | Change/adapt the output head and train | Define another question |
| Explanation | May generate rationale | No native textual rationale | No generated rationale in this API response |

A chat model can be instructed to produce JSON, but it is still generating an answer as text. Jev provides structured decisions instead; there is no need to extract labels or probabilities from prose. The provider describes the outputs as calibrated, but a valid number and a correct judgment are separate things. Calibration must be evaluated against the particular target of this project.

### Why probability of presence is not the same as annotator agreement

For strategy `l` and item `i`:
- The human soft target `y(i,l)` is the number of positive annotator votes divided by the total number of valid votes (e.g. 3/5 = 0.60).
- Jev's score `p(i,l)` is its estimated probability that the criterion is satisfied.

The prompt does **not** ask Jev to simulate five annotators, estimate disagreement, or predict the fraction of humans selecting a label. A Jev score of 0.90 is thus not evidence that 90% of raters would select that label. Comparing the two tests whether semantic decisions also approximate human agreement; they need not.

## 3. Experimental setup

| Setting | Actual run |
|---|---|
| Requested model | `typesafe/jev-1.14` |
| Resolved model | `typesafe/jev-1.14-20261014` (all 606 cached rows) |
| Endpoint | `POST https://openrouter.ai/api/alpha/decisions` |
| Question template | `jev-reappraisal-noul-v1` |
| Dataset | 606 original situation–reappraisal pairs, six situations |
| Fixed seed-42 split | 424 train / 91 validation / 91 test |
| Questions per item | 8 binary probability questions in one request |
| Total cached predictions | 606 × 8 = 4,848 numerical judgments |
| Demonstrations / augmentation / model fine-tuning | None |

The input consists only of the task instruction, situation and reappraisal, plus the eight label criteria. Human annotations, row keys and split labels are not included in the request. They are used locally to evaluate and select thresholds.

```mermaid
flowchart TD
    A["Situation + reappraisal"] --> B["State + 8 typed label questions"]
    B --> C["Jev Decisions API"]
    C --> D["8 scores in [0,1]"]
    D --> E["Compare with human vote fractions"]
    D --> F["Select decision thresholds on validation set"]
    F --> G["Apply frozen thresholds on test rows"]
    G --> H["Compare with human majority labels"]
```

The runner validates that each required answer contains a numeric, finite probability in the expected range, saves each successful result immediately, and associates it with the original item key. Cached results allow interrupted runs to resume without rescoring already completed items. No model is trained locally.

## 4. The actual prompt

Jev does not receive ordinary system/user chat messages. The complete request is built by `build_state()`, `build_questions()` and `build_request()` in [jev_baseline.py](../../Code/Jev/jev_baseline.py). Each question contains its exact instructions, a positive criterion, and a negative criterion.

### Label criteria

These are the actual positive criteria used, not paraphrased definitions.

| Code | Strategy | True criterion |
| --- | --- | --- |
| GM | growth mindset | The reappraisal frames the situation as a learning opportunity. |
| PR | positive repurposing | The reappraisal reevaluates the intentions of the other person or people involved. |
| A | aberration | The reappraisal frames the situation as an exception rather than the norm. |
| EJ | external justification | The reappraisal suggests that the cause of the situation lies outside a person's control. |
| N | normalizing | The reappraisal frames the situation as normal and advantageous. |
| UC | unwarranted conclusions | The reappraisal questions a person's conclusions drawn from the situation. |
| V | validation | The reappraisal validates a person's perception of the situation. |
| H | humor | The reappraisal gives the situation a humorous twist. |

Every negative criterion explicitly excludes mere topical overlap. The definitions matter: for instance, PR concerns other people's intentions, whereas EJ concerns causes beyond personal control. The N criterion specifically includes both normality and advantage. The wording is short, with no labeled examples or additional edge-case guidance.

### Complete request for actual fixed-test item 1449

Below is the exact request reconstructed from the saved item and original request builder. The question-template SHA-256 matches the cached response for this item and all other cached rows. The model version in the request is the requested version, not the dated version returned by the service.

```json
{
  "model": "typesafe/jev-1.14",
  "state": {
    "task": "Identify which cognitive reappraisal strategies are expressed. Judge the wording and meaning of the reappraisal in relation to the situation; do not judge whether the response is good advice.",
    "situation": "My friend hung out with others without me and posted a lot of pictures together on Instagram. I worry she is going to abandon me.",
    "reappraisal": "You don't know these people your friend is with, so they may not have known to invite you. Your friend might have felt awkward about whether to include you or not. Don't feel bad towards her as it may affect the way she treats you when she may have not meant any harm at all."
  },
  "questions": {
    "GM": {
      "type": "noul",
      "instructions": "Does the reappraisal express growth mindset (GM)?",
      "criteria": {
        "true": "The reappraisal frames the situation as a learning opportunity.",
        "false": "The growth mindset strategy is absent: the reappraisal does not meet the true criterion above. Mere topical overlap with the situation is not sufficient."
      }
    },
    "PR": {
      "type": "noul",
      "instructions": "Does the reappraisal express positive repurposing (PR)?",
      "criteria": {
        "true": "The reappraisal reevaluates the intentions of the other person or people involved.",
        "false": "The positive repurposing strategy is absent: the reappraisal does not meet the true criterion above. Mere topical overlap with the situation is not sufficient."
      }
    },
    "A": {
      "type": "noul",
      "instructions": "Does the reappraisal express aberration (A)?",
      "criteria": {
        "true": "The reappraisal frames the situation as an exception rather than the norm.",
        "false": "The aberration strategy is absent: the reappraisal does not meet the true criterion above. Mere topical overlap with the situation is not sufficient."
      }
    },
    "EJ": {
      "type": "noul",
      "instructions": "Does the reappraisal express external justification (EJ)?",
      "criteria": {
        "true": "The reappraisal suggests that the cause of the situation lies outside a person's control.",
        "false": "The external justification strategy is absent: the reappraisal does not meet the true criterion above. Mere topical overlap with the situation is not sufficient."
      }
    },
    "N": {
      "type": "noul",
      "instructions": "Does the reappraisal express normalizing (N)?",
      "criteria": {
        "true": "The reappraisal frames the situation as normal and advantageous.",
        "false": "The normalizing strategy is absent: the reappraisal does not meet the true criterion above. Mere topical overlap with the situation is not sufficient."
      }
    },
    "UC": {
      "type": "noul",
      "instructions": "Does the reappraisal express unwarranted conclusions (UC)?",
      "criteria": {
        "true": "The reappraisal questions a person's conclusions drawn from the situation.",
        "false": "The unwarranted conclusions strategy is absent: the reappraisal does not meet the true criterion above. Mere topical overlap with the situation is not sufficient."
      }
    },
    "V": {
      "type": "noul",
      "instructions": "Does the reappraisal express validation (V)?",
      "criteria": {
        "true": "The reappraisal validates a person's perception of the situation.",
        "false": "The validation strategy is absent: the reappraisal does not meet the true criterion above. Mere topical overlap with the situation is not sufficient."
      }
    },
    "H": {
      "type": "noul",
      "instructions": "Does the reappraisal express humor (H)?",
      "criteria": {
        "true": "The reappraisal gives the situation a humorous twist.",
        "false": "The humor strategy is absent: the reappraisal does not meet the true criterion above. Mere topical overlap with the situation is not sufficient."
      }
    }
  }
}
```

All other items use the identical task and question definitions; only the situation and reappraisal change.

## 5. What Jev actually returned

### Example A: successful threshold correction (fixed-test key 1449)

The following is the actual `model` and `answers` portion of the cached API response for the request above (usage, ID and provider metadata omitted; scores unchanged).

```json
{
  "model": "typesafe/jev-1.14-20261014",
  "answers": {
    "A": {
      "noul": 0.19,
      "type": "noul"
    },
    "EJ": {
      "noul": 0.83,
      "type": "noul"
    },
    "GM": {
      "noul": 0.05,
      "type": "noul"
    },
    "H": {
      "noul": 0.02,
      "type": "noul"
    },
    "N": {
      "noul": 0.53,
      "type": "noul"
    },
    "PR": {
      "noul": 0.89,
      "type": "noul"
    },
    "UC": {
      "noul": 0.59,
      "type": "noul"
    },
    "V": {
      "noul": 0.23,
      "type": "noul"
    }
  }
}
```

There is no explanatory paragraph or reasoning trace in the response. The code extracts the `noul` values directly. Here is how they compare with the human annotators and the two binary decision rules.

| Label | Human votes | Human soft target | Jev score | Human majority | Prediction at 0.5 | Prediction at tuned threshold |
| --- | --- | --- | --- | --- | --- | --- |
| GM | 0/5 | 0.00 | 0.05 | 0 | 0 | 0 |
| PR | 5/5 | 1.00 | 0.89 | 1 | 1 | 1 |
| A | 0/5 | 0.00 | 0.19 | 0 | 0 | 0 |
| EJ | 3/5 | 0.60 | 0.83 | 1 | 1 | 1 |
| N | 0/5 | 0.00 | 0.53 | 0 | 1 | 0 |
| UC | 2/5 | 0.40 | 0.59 | 0 | 1 | 0 |
| V | 1/5 | 0.20 | 0.23 | 0 | 0 | 0 |
| H | 0/5 | 0.00 | 0.02 | 0 | 0 | 0 |

The majority ground truth is PR and EJ. With threshold 0.50, Jev predicts PR, EJ, N and UC. Raising the N threshold to 0.87 and UC to 0.64 removes both false positives and gives all eight binary decisions correctly. Nevertheless, N's 0.53 is far from its human target of 0.00. Thresholding changes the resulting class, not the numerical score.

### Example B: growth mindset detected, but normalizing and humor overpredicted (fixed-test key 236)

**Situation:** My roommate laughed at my first attempt at cooking. I feel incompetent.

**Reappraisal:** You are learning so much about cooking and this minor setback is the first step in understanding the fundamentals of cooking. If you keep practicing, you'll look back at this faux pas and you'll probably chuckle to yourself as well.

| Label | Human votes | Human soft target | Jev score | Human majority | Prediction at 0.5 | Prediction at tuned threshold |
| --- | --- | --- | --- | --- | --- | --- |
| GM | 5/5 | 1.00 | 0.98 | 1 | 1 | 1 |
| PR | 2/5 | 0.40 | 0.13 | 0 | 0 | 0 |
| A | 0/5 | 0.00 | 0.41 | 0 | 0 | 0 |
| EJ | 0/5 | 0.00 | 0.13 | 0 | 0 | 0 |
| N | 0/5 | 0.00 | 0.93 | 0 | 1 | 1 |
| UC | 0/5 | 0.00 | 0.37 | 0 | 0 | 0 |
| V | 0/5 | 0.00 | 0.23 | 0 | 0 | 0 |
| H | 1/5 | 0.20 | 0.61 | 0 | 1 | 1 |

Jev correctly identifies the strong learning framing (GM = 0.98; all five raters agree). It assigns N = 0.93 even though no annotator selected it, and H = 0.61 despite only one positive vote. Both false positives survive validation thresholding. The mention of future amusement may contribute to the humor score, but that is our interpretation, not a rationale returned by Jev.

### Example C: a missed aberration (fixed-test key 686)

**Situation:** My boss made me clean the bathroom all week after I knocked over some cans during my first shift. I feel offended.

**Reappraisal:** Maybe your boss just needed the bathrooms cleaned. This might just be a coincidence that happened.

| Label | Human votes | Human soft target | Jev score | Human majority | Prediction at 0.5 | Prediction at tuned threshold |
| --- | --- | --- | --- | --- | --- | --- |
| GM | 0/5 | 0.00 | 0.04 | 0 | 0 | 0 |
| PR | 1/5 | 0.20 | 0.65 | 0 | 1 | 0 |
| A | 5/5 | 1.00 | 0.25 | 1 | 0 | 0 |
| EJ | 0/5 | 0.00 | 0.70 | 0 | 1 | 1 |
| N | 0/5 | 0.00 | 0.59 | 0 | 1 | 0 |
| UC | 1/5 | 0.20 | 0.63 | 0 | 1 | 0 |
| V | 1/5 | 0.20 | 0.09 | 0 | 0 | 0 |
| H | 0/5 | 0.00 | 0.03 | 0 | 0 | 0 |

All five annotators selected aberration, but Jev gives A only 0.25, below both thresholds. EJ receives 0.70 despite zero votes for that label. This illustrates both a missed strategy and the difficulty of distinguishing overlapping reframing concepts from the brief definitions.

### Example D: successful humor prediction in the full five-fold evaluation (key 216)

**Situation:** My roommate laughed at my first attempt at cooking. I feel incompetent.

**Reappraisal:** That's great that you're cooking now! I was a terrible cook when I started - you can get "revenge" on your roomie by serving them this amazing omelet I'm about to teach you to make.

| Label | Human target | Jev score | Five-fold validation threshold | Human majority | Five-fold prediction |
| --- | --- | --- | --- | --- | --- |
| GM | 0.80 | 0.92 | 0.79 | 1 | 1 |
| PR | 0.00 | 0.28 | 0.80 | 0 | 0 |
| A | 0.00 | 0.36 | 0.46 | 0 | 0 |
| EJ | 0.00 | 0.36 | 0.80 | 0 | 0 |
| N | 0.00 | 0.93 | 0.86 | 0 | 1 |
| UC | 0.00 | 0.44 | 0.46 | 0 | 0 |
| V | 0.20 | 0.31 | 0.60 | 0 | 0 |
| H | 0.80 | 0.88 | 0.35 | 1 | 1 |

The playful idea of taking revenge with an omelet receives H = 0.88, versus human agreement 0.80. The humor threshold for this item's outer fold (fold 5) is 0.35, so H is correctly classified. GM is also correctly identified, although N remains a false positive. These four examples were deliberately chosen to illustrate successes and failures; they are not a random sample or an estimate of overall performance.

### Same validation item as the chat LLM experiment (key 1434)

A friend posts photos from a gathering; the reappraisal interprets the public
photos as evidence that the friendship is secure (summary of the actual
input). Comparing the cached Jev decision scores to the few-shot low-reasoning
Claude Opus 5 scores shows how the two prediction approaches differ on exactly
the same item.

| Label | Human vote fraction | Jev | Claude Opus 5 |
|---|---:|---:|---:|
| GM | 0.00 | 0.04 | 0.00 |
| PR | 0.60 | 0.92 | 0.80 |
| A | 0.00 | 0.15 | 0.00 |
| EJ | 0.00 | 0.36 | 0.10 |
| N | 0.20 | 0.82 | 0.20 |
| UC | 0.00 | 0.66 | 0.50 |
| V | 0.40 | 0.29 | 0.00 |
| H | 0.00 | 0.04 | 0.00 |

Both models overestimate UC and underestimate validation. Jev also
substantially overestimates N. This is illustrative rather than a controlled
comparison of architectures: Claude received eight demonstrations while Jev
received none. See the [common chat-model example](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#example-1-first-frozen-validation-item).

## Comparing actual answers across three types of model

For the same item (1434), compare the eight Jev decision scores to the learned conventional RoBERTa scores and the generated few-shot JSON scores. The response interprets a friend's public gathering photos as a sign of confidence in the friendship. Humans gave PR 0.6, N 0.2 and V 0.4. The table uses actual saved numbers, rounded to three decimals.

| Strategy | Human | Jev | RoBERTa OOF | Opus 5 few-shot | Fable 5 few-shot | Kimi K3 few-shot |
|---|---:|---:|---:|---:|---:|---:|
| GM | 0.000 | 0.040 | 0.049 | 0.000 | 0.000 | 0.000 |
| PR | 0.600 | 0.920 | 0.707 | 0.800 | 0.900 | 0.900 |
| A | 0.000 | 0.150 | 0.027 | 0.000 | 0.000 | 0.000 |
| EJ | 0.000 | 0.360 | 0.166 | 0.100 | 0.100 | 0.100 |
| N | 0.200 | 0.820 | 0.162 | 0.200 | 0.200 | 0.200 |
| UC | 0.000 | 0.660 | 0.242 | 0.500 | 0.400 | 0.400 |
| V | 0.400 | 0.290 | 0.164 | 0.000 | 0.000 | 0.000 |
| H | 0.000 | 0.040 | 0.010 | 0.000 | 0.000 | 0.000 |


This example helps clarify the three output types. Jev scores whether a criterion applies; the supervised encoder learns human vote fractions from training; chat models generate scores after reading demonstrations. They may disagree even when they recognize the same main strategy. The example is not an architecture leaderboard: RoBERTa uses a held-out five-fold prediction, the chat models use their fixed validation split, and Jev scores without examples. Use the matched protocol tables below for model selection.

[Complete few-shot prompt and all saved chat answers](llm-prompt-examples.md)

## 6. How probabilities become predictions

For the binary ground truth, a strategy is positive only if **strictly more than half** of the valid human votes are positive. Exact ties are negative. For the predicted label, the project uses `score >= threshold`.

Two modes were tested:
1. **Fixed 0.50 threshold:** direct zero-shot decision rule for every label.
2. **Validation-tuned thresholds:** search thresholds 0.01 to 0.99 in increments of 0.01 separately for each label, maximizing that label's F1 on validation data. Ties favor the value nearest 0.50, then the smaller value. If validation contains only one class for that label, fall back to 0.50.

The chosen thresholds are then frozen and used on the test set. This second mode is zero-shot **scoring** with supervised decision-rule selection; it is not entirely label-free evaluation.

### Actual fixed-split thresholds and test performance

| Label | Validation positives (of 91) | Threshold | Validation F1 | Test positives (of 91) | Test F1 at 0.50 | Test tuned F1 |
| --- | --- | --- | --- | --- | --- | --- |
| GM | 17 | 0.40 | 0.875 | 17 | 0.647 | 0.667 |
| PR | 46 | 0.81 | 0.845 | 46 | 0.783 | 0.894 |
| A | 1 | 0.77 | 1.000 | 2 | 0.000 | 0.000 |
| EJ | 23 | 0.62 | 0.538 | 23 | 0.500 | 0.506 |
| N | 18 | 0.87 | 0.778 | 18 | 0.429 | 0.564 |
| UC | 14 | 0.64 | 0.341 | 14 | 0.293 | 0.229 |
| V | 9 | 0.89 | 0.500 | 9 | 0.667 | 0.000 |
| H | 4 | 0.50 | 1.000 | 3 | 0.000 | 0.000 |

The high thresholds for PR, N and V show that 0.50 is not necessarily a good cutoff. But a threshold optimized on only 91 validation items may be unstable, particularly for rare labels (A has only one majority-positive validation example). For V, the tuned threshold of 0.89 produces no positive test predictions.

## 7. Results: frozen seed-42 split

The initial evaluation uses 91 validation responses to select thresholds and 91 held-out test responses to measure performance. Jev does not use the 424 train responses as examples. The train rows were subsequently scored to complete the full-dataset analysis.

| Metric | Fixed 0.50 | Validation-tuned |
| --- | --- | --- |
| Macro F1 | 0.415 | 0.357 |
| Micro F1 | 0.537 | 0.595 |
| Samples F1 | 0.531 | 0.562 |
| Mean Average Precision | 0.534 | 0.534 |

| Raw-score metric (unchanged by threshold) | Test value |
| --- | --- |
| Macro MAE | 0.242 |
| Macro RMSE | 0.299 |
| Mean Pearson | 0.513 |
| Mean Spearman | 0.499 |
| Soft BCE | 0.556 |
| Mean Brier score (binary majority) | 0.167 |
| Mean ECE (binary majority; 10 bins) | 0.247 |

Macro F1 decreased from 0.415 to 0.357 after tuning, while micro F1 improved from 0.537 to 0.595. Macro F1 gives every strategy equal weight, whereas micro F1 pools all label decisions and favors performance on frequent labels. This result is a warning not to equate successful threshold selection on validation with improved generalization. Average precision and soft metrics remain unchanged because they use the raw predictions.

## 8. Results: full dataset, five-fold and LOSO

After scoring the remaining 424 items, one set of 606 raw predictions was reused under the existing evaluation protocols:
- Five-fold multilabel evaluation: split into five outer test folds with designated inner validation rows.
- Leave-one-situation-out (LOSO): six outer folds, each holding out all reappraisals for one of the six situations.

For each outer fold, the code learns eight thresholds using only that fold's inner validation rows, then applies them to that fold's outer test rows. Out-of-fold (OOF) predictions are concatenated so each of the 606 items is evaluated exactly once per protocol. F1 is calculated on the pooled predictions, not by averaging fold F1 values.

Because Jev never learns from any of the training splits, neither protocol changes its original probabilities. LOSO tests threshold transfer to a held-out situation in our evaluation design; it does not prove that the situation was absent from TypeSafe's pretraining data.

| Evaluation | Macro MAE ↓ | Mean Pearson ↑ | Macro F1 at 0.50 ↑ | Tuned macro F1 ↑ | Tuned micro F1 ↑ | Mean AP ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Five-fold OOF | 0.242 | 0.546 | 0.494 | 0.524 | 0.579 | 0.563 |
| LOSO | 0.242 | 0.546 | 0.494 | 0.529 | 0.572 | 0.563 |

### Per-label results across all 606 items

Support is the number of majority-positive human labels; it is not the number of examples in a mutually exclusive category. MAE measures the absolute difference from the human vote fraction. Pearson measures linear association between Jev scores and human fractions. F1 measures the binary majority decisions.

| Label | Majority support | Human mean | Jev mean | MAE ↓ | Pearson ↑ | F1 at 0.50 | Five-fold tuned F1 | LOSO tuned F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GM | 113 | 0.218 | 0.224 | 0.121 | 0.834 | 0.749 | 0.750 | 0.730 |
| PR | 307 | 0.493 | 0.713 | 0.266 | 0.645 | 0.756 | 0.808 | 0.798 |
| A | 11 | 0.068 | 0.181 | 0.155 | 0.348 | 0.195 | 0.190 | 0.233 |
| EJ | 153 | 0.300 | 0.621 | 0.350 | 0.568 | 0.509 | 0.519 | 0.579 |
| N | 121 | 0.231 | 0.628 | 0.412 | 0.546 | 0.424 | 0.618 | 0.546 |
| UC | 93 | 0.237 | 0.549 | 0.351 | 0.219 | 0.303 | 0.276 | 0.297 |
| V | 61 | 0.166 | 0.305 | 0.211 | 0.474 | 0.404 | 0.420 | 0.371 |
| H | 22 | 0.061 | 0.092 | 0.071 | 0.736 | 0.612 | 0.612 | 0.682 |

**Interpretation:**
- GM and PR have strong associations with human scores and the highest tuned F1 values.
- H has the smallest MAE (0.071) and high Pearson (0.736), despite being infrequent. Its full-dataset F1 (0.612 five-fold, 0.682 LOSO) is encouraging, but its fixed-test F1 is zero, so its performance is sensitive to which examples are evaluated.
- N is substantially overpredicted: mean Jev score 0.628 versus mean human agreement 0.231. Five-fold threshold tuning reduces false positives from 317 to 76, but increases false negatives from 3 to 33.
- EJ and UC also show large positive mean-score gaps. UC has especially weak Pearson (0.219), so changing only the threshold cannot fully address the ranking problem.
- A has only 11 majority-positive items and weak F1 in both protocols. A low MAE for a rare label does not guarantee good detection.

### Comparison with the three-seed conventional RoBERTa reference

| Protocol | Jev MAE | RoBERTa MAE | Jev Pearson | RoBERTa Pearson | Jev tuned macro F1 | RoBERTa tuned macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Five-fold | 0.242 | 0.136 | 0.546 | 0.620 | 0.524 | 0.549 |
| LOSO | 0.242 | 0.148 | 0.546 | 0.522 | 0.529 | 0.481 |

See [conventional RoBERTa results](conventional-roberta.md). The encoder gives much closer estimates of annotator vote fractions, whereas Jev has higher observed majority F1 for held-out situations. These are point estimates; no statistical significance or uncertainty interval is established by this comparison.

## 9. Ensemble experiment: original-data BERT Large + Jev

To test whether their different error patterns can help, the completed analysis blends the original-data, two-seed BERT Large reference with Jev. This is **not** the newer three-seed conventional RoBERTa model.

For each label, the blend is:

`p_blend = w × p_Jev + (1 − w) × p_BERT`

The BERT scores are from the existing fold-specific seed ensemble. In every outer fold, the script tests 21 Jev weights (0.00, 0.05, …, 1.00). For each candidate weight, it selects eight thresholds on the inner validation set and calculates validation macro F1. The weight maximizing validation macro F1 is chosen (ties favor closeness to 0.50, then the smaller weight). That single weight and the eight thresholds are applied to the untouched outer test fold.

| Protocol | BERT F1 | Jev F1 | Blend F1 | Blend MAE | Mean Jev weight |
| --- | --- | --- | --- | --- | --- |
| Five-fold | 0.425 | 0.524 | 0.543 | 0.186 | 0.520 |
| LOSO | 0.372 | 0.529 | 0.512 | 0.199 | 0.558 |

| Protocol | Both correct | Only BERT wrong | Only Jev wrong | Both wrong | Error correlation |
| --- | --- | --- | --- | --- | --- |
| Five-fold | 3214 | 738 | 572 | 324 | 0.164 |
| LOSO | 3101 | 776 | 661 | 310 | 0.114 |

The error counts summarize all 4,848 item–label decisions using each model's binary majority predictions. The low correlations between binary error indicators motivate trying an ensemble, but do not guarantee improvement. The blend improves five-fold macro F1 over both components (0.543 vs 0.524 Jev), but loses to Jev alone in LOSO (0.512 vs 0.529). The blend's weights were selected for F1, not MAE.

## 10. Run cost and latency

The final saved cache contains one successful record for each of the 606 items. The reported aggregate cost is **$0.026502924** (about 2.65 US cents), and median recorded request latency is **0.191 seconds**. The cache's usage totals are 631,022 input tokens and 80,598 reported output tokens. Output token accounting is API metadata, not generated explanatory text.

These figures cover all 606 cached requests, even though `jev_summary.json` is located under the fixed-split directory. They are observed historical API usage, not a current pricing guarantee or a measurement of total wall-clock experiment duration.

## 11. Limitations and next steps

- **Target mismatch:** a yes-probability is not automatically an estimate of annotator agreement; the fixed-test Brier score and ECE also indicate imperfect calibration against majority labels.
- **Prompt sensitivity:** the completed run uses one short definition template. It does not establish how adding examples, explicit distinctions between labels, or alternative questions would change performance. A future study could compare those variants on validation data before testing.
- **Rare labels:** A and H have small support; the fixed-split threshold results can fluctuate. Confidence intervals or repeated evaluation would help quantify uncertainty.
- **Opaque model:** Jev provides no natural-language justification or accessible training details in this experiment. We cannot infer its internal reasoning from the returned numbers.
- **Ensemble follow-up:** the conventional RoBERTa–Jev blend is prepared, but no completed output for it exists in the checked workspace. Evaluate it with the three RoBERTa seeds and fold-local weight/threshold selection; report both protocols separately.
- **Calibration follow-up:** investigate fold-local probability recalibration against soft labels (separately from binary threshold selection), comparing held-out MAE and reliability against unmodified Jev. No recalibration experiment is reported here.

## 12. Reproduction and evidence

From the repository root:

```bash
# Print a real full request without calling the API
python Code/Jev/run_jev_baseline.py --dry-run

# Re-evaluate the existing cache, without API calls
python Code/Jev/run_jev_baseline.py --evaluate-only

# Rebuild full protocol scores from the cache, including BERT when artifacts exist
python Code/Jev/analyze_jev_protocols.py
# Or evaluate Jev alone
python Code/Jev/analyze_jev_protocols.py --skip-ensemble
```

See the [Jev implementation and reproduction guide](../../Code/Jev/README.md) for running new requests, completing the cache, and the prepared conventional RoBERTa ensemble.

### Saved experimental artifacts

- [Raw API response cache](../../Code/Jev/outputs/fixed_split_seed42/jev_raw_responses.jsonl) — contains the actual answers for the example keys above.
- [Run manifest](../../Code/Jev/outputs/fixed_split_seed42/jev_run_manifest.json) — model, split and template hash.
- [Fixed-split summary](../../Code/Jev/outputs/fixed_split_seed42/jev_summary.json)
- [Fixed-split test predictions](../../Code/Jev/outputs/fixed_split_seed42/jev_test_predictions.csv)
- [Fixed-split threshold selection](../../Code/Jev/outputs/fixed_split_seed42/jev_validation_thresholds.csv)
- [Fixed-split per-label metrics](../../Code/Jev/outputs/fixed_split_seed42/jev_per_label_metrics.csv)
- [Fixed-split reliability bins](../../Code/Jev/outputs/fixed_split_seed42/jev_reliability_bins.csv)
- [Full-dataset summary](../../Code/Jev/outputs/full_protocol_analysis/analysis_summary.json)
- [Five-fold OOF predictions](../../Code/Jev/outputs/full_protocol_analysis/multilabel_5fold/jev_oof_predictions.csv) and [metrics](../../Code/Jev/outputs/full_protocol_analysis/multilabel_5fold/jev_oof_metrics.csv)
- [LOSO OOF predictions](../../Code/Jev/outputs/full_protocol_analysis/loso_situation/jev_oof_predictions.csv) and [metrics](../../Code/Jev/outputs/full_protocol_analysis/loso_situation/jev_oof_metrics.csv)
- [Five-fold ensemble selection](../../Code/Jev/outputs/full_protocol_analysis/multilabel_5fold/bert_jev_ensemble_fold_selection.csv) and [LOSO ensemble selection](../../Code/Jev/outputs/full_protocol_analysis/loso_situation/bert_jev_ensemble_fold_selection.csv)

The results and examples in this document come from the existing saved experiment, not newly generated API responses.
