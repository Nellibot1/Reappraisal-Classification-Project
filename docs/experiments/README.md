# Experiment guides

Start with the [main comparison](../../README.md#latest-experiment-comparison). Each guide explains the question, what was changed, the results and their limitations. New examples use paraphrased descriptions of experiment inputs, actual saved scores, and selected generic synthetic paraphrases rather than reproducing raw participant responses. The underlying result artifacts are linked for auditing; private row-level files may only be available in the local research workspace, not a public clone (see [data-sharing policy](../../data/README.md)).

## LLMs and no-training approaches

- [LLM model screening and common few-shot comparison](eqbench-model-screen.md): which hosted model performs best with identical instructions?
- [Kimi prompt experiments](kimi-few-shot.md): definitions, demonstrations, joint versus separate outputs and probability versus binary scores.
- [LLM reasoning follow-up](llm-reasoning-followup.md): real prompt structure, side-by-side prediction examples, low-versus-high reasoning and unfinished runs.
- [Jev zero-shot classification](jev-zero-shot.md): independent yes/no probability questions and transfer to new situations.

## Trained models

- [Conventional RoBERTa](conventional-roberta.md): the strongest new supervised full-dataset reference.
- [Label-aware RoBERTa](label-aware-roberta.md): does spelling out the label definitions help a trained model?
- [Targeted A/H paraphrasing](rare-label-augmentation.md): actual generation prompt, label counts, selected examples and robustness.
- [Uniform and balance-aware paraphrasing](uniform-all-source-augmentation.md): adding synthetic training responses without touching validation or test.
- [Reduced-label training](reduced-labels.md): eight versus six outputs, with and without augmentation.
- [DeBERTa learning-rate screen](deberta-learning-rate.md): three settings compared on validation only.
- [Long training](long-training.md): a 200-epoch check for late improvements.

## Earlier experiments

- [Classical and transformer baselines and tuning](transformer-tuning.md): historical architecture comparisons, learning rates and schedulers.
- [Task-adaptive pretraining](tapt.md): paired standard and task-adapted RoBERTa results.
- [BERT Large robustness and seed ensembles](validation-robustness.md): full five-fold and LOSO results, threshold rules and paired bootstrap intervals.

## How to read results

MAE is the average absolute distance between the model score and the human vote fraction, so lower is better (0.10 means ten percentage points on average). Pearson correlation measures whether high and low human scores tend to move with model scores; higher is better. Majority macro F1 balances precision and recall for each label and averages the labels equally; higher is better. It is not accuracy.

Binary evaluation distinguishes weak presence (at least one annotator selected the strategy), strict majority (more than half), and strong presence (at least 80%). Compare only equivalent label sets, evaluation splits and threshold rules. A single fixed test split is not the same as cross-validation on all responses or testing a completely unseen situation. Validation results help select settings; they do not establish final held-out performance.
