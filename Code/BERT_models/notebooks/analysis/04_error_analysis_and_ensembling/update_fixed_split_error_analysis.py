"""Refresh the newer-run sections of the fixed-split error-analysis notebook.

The notebook remains the readable analysis artifact. This small, idempotent
updater keeps the paired augmentation and OOF protocol sections reproducible
without hand-editing notebook JSON.
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "Fixed_Split_Seed_Error_Correlation_and_Ensembling.ipynb"
GENERATED_TAG = "newer-runs-analysis"


def md(source: str):
    cell = new_markdown_cell(dedent(source).strip())
    cell.metadata["tags"] = [GENERATED_TAG]
    return cell


def code(source: str):
    cell = new_code_cell(dedent(source).strip())
    cell.metadata["tags"] = [GENERATED_TAG]
    return cell


def starts_with(cell, prefix: str) -> bool:
    return "".join(cell.get("source", "")).lstrip().startswith(prefix)


notebook = nbformat.read(NOTEBOOK, as_version=4)
notebook.cells = [
    cell for cell in notebook.cells if GENERATED_TAG not in cell.get("metadata", {}).get("tags", [])
]

# Make the setup portable and ensure matplotlib has a writable cache directory.
setup = notebook.cells[2]
setup_source = "".join(setup.source)
setup_source = setup_source.replace(
    "PROJECT_ROOT = Path(os.getenv('REAPPRAISAL_PROJECT_DIR', '/Users/janniella/Desktop/Reappraisal Classification'))",
    dedent(
        """
        def find_project_root(start=None):
            start = Path(start or Path.cwd()).resolve()
            configured = os.getenv('REAPPRAISAL_PROJECT_DIR')
            candidates = ([Path(configured).resolve()] if configured else []) + [start, *start.parents]
            for candidate in candidates:
                if (candidate / 'data' / 'annotate-lime.csv').exists():
                    return candidate
            raise FileNotFoundError('Could not locate the project root containing data/annotate-lime.csv.')

        PROJECT_ROOT = find_project_root()
        """
    ).strip(),
)
setup.source = setup_source

# Expand the opening description and guardrail without changing the original
# nine-run architecture comparison.
notebook.cells[0].source = dedent(
    """
    # Fixed-split seed error correlation and ensembling

    This notebook evaluates BERT-base, BERT-large, and ModernBERT when every run is tested on the same frozen 91-item test set. It also adds the paired A/H-augmentation runs and separate out-of-fold diagnostics for five-fold and leave-one-situation-out (LOSO) evaluation. It addresses seven questions:

    1. How much do aggregate and per-class results vary across training seeds?
    2. Do different seeds of the same architecture make the same mistakes?
    3. Are different architectures more diverse than different seeds?
    4. Does hard voting or validation-tuned probability averaging improve performance?
    5. Which classes and individual examples account for recurring errors?
    6. Which errors does A/H augmentation rescue, and which new errors does it introduce?
    7. Do those conclusions survive five-fold OOF evaluation and the stronger LOSO stress test?

    The six new seed-7/13 baseline runs are fully controlled. The older seed-42 predictions use the same test keys and targets, but come from the legacy training workflow; analyses that include them are labelled accordingly. Augmented BERT-large runs are evaluated as a paired intervention and are not inserted into the architecture vote, which would otherwise overweight BERT-large.
    """
).strip()

guardrail = notebook.cells[1]
guardrail.source = dedent(
    """
    ## Evaluation guardrails

    - The hard reference target is a strict annotator majority: positive votes must be greater than half of valid votes.
    - Category thresholds are tuned on validation only and then frozen for test.
    - Hard-vote ensembles below are prespecified rules. Soft ensembles tune thresholds on validation predictions from the six new baseline runs.
    - Augmented BERT-large runs are compared only with their paired original BERT-large runs. They are not added to the architecture ensemble because that would implicitly give one architecture extra weight.
    - Fixed-split, five-fold OOF, and LOSO predictions answer different generalization questions. Their results are displayed in separate blocks and are never pooled into a single ensemble.
    - Comparing several ensemble structures on the same test set is descriptive. A final selected ensemble needs another untouched evaluation set or nested/repeated cross-validation.
    - Classes A and H have only 2 and 3 positive fixed-test examples, respectively, so their fixed-split F1 and per-class correlations are intrinsically unstable.
    """
).strip()

conclusion_index = next(
    index for index, cell in enumerate(notebook.cells) if starts_with(cell, "## 8. Evidence-backed conclusions")
)

new_sections = [
    md(
        """
        ## 8. Paired fixed-split A/H augmentation analysis

        The original and augmented BERT-large runs use the same split fingerprint, model configuration, validation rows, test rows, and training seeds. The only intended intervention is adding 23 A/H paraphrases to the training data. This section therefore compares each augmented run with its paired original run and reports errors that were **rescued** or **introduced**.

        Augmented runs remain outside the architecture-voting ensemble above. Adding them there would count BERT-large more often than BERT-base or ModernBERT and would confound architecture diversity with duplicated model weight.
        """
    ),
    code(
        """
        AUGMENTED_DIR = EXPERIMENTS / 'fixed_split_augmentation' / 'split_seed42'
        AUGMENTED_MODEL = 'bert_large_uncased_augmented_ah'

        def augmented_prediction_path(seed, split='test'):
            return AUGMENTED_DIR / f'{AUGMENTED_MODEL}_fixedsplit42_trainseed{seed}_{split}_predictions.csv'

        augmented_test_runs = {
            seed: pd.read_csv(augmented_prediction_path(seed)).sort_values('key').reset_index(drop=True)
            for seed in (7, 13)
        }
        augmented_validation_runs = {
            seed: pd.read_csv(augmented_prediction_path(seed, split='validation')).sort_values('key').reset_index(drop=True)
            for seed in (7, 13)
        }

        augmentation_alignment_rows = []
        for seed in (7, 13):
            original_test = runs[('bert_large_uncased', seed)]
            original_validation = validation_runs[('bert_large_uncased', seed)]
            augmented_test = augmented_test_runs[seed]
            augmented_validation = augmented_validation_runs[seed]
            test_keys_equal = original_test['key'].equals(augmented_test['key'])
            test_targets_equal = np.array_equal(original_test[TRUE_COLS].to_numpy(), augmented_test[TRUE_COLS].to_numpy())
            validation_keys_equal = original_validation['key'].equals(augmented_validation['key'])
            validation_targets_equal = np.array_equal(original_validation[TRUE_COLS].to_numpy(), augmented_validation[TRUE_COLS].to_numpy())
            assert test_keys_equal and test_targets_equal and validation_keys_equal and validation_targets_equal
            augmentation_alignment_rows.append({
                'seed': seed,
                'test_rows': len(original_test),
                'validation_rows': len(original_validation),
                'test_keys_and_targets_identical': test_keys_equal and test_targets_equal,
                'validation_keys_and_targets_identical': validation_keys_equal and validation_targets_equal,
            })

        augmentation_alignment = pd.DataFrame(augmentation_alignment_rows)
        display(augmentation_alignment)
        """
    ),
    code(
        """
        augmentation_run_rows = []
        augmentation_error_rows = []
        augmentation_dependence_rows = []

        for seed in (7, 13):
            original = runs[('bert_large_uncased', seed)]
            augmented = augmented_test_runs[seed]
            true = original[TRUE_COLS].to_numpy(dtype=int)
            original_pred = original[PRED_COLS].to_numpy(dtype=int)
            augmented_pred = augmented[PRED_COLS].to_numpy(dtype=int)

            for condition, prediction in [('original', original_pred), ('augmented_AH', augmented_pred)]:
                metrics = evaluate_binary(true, prediction)
                augmentation_run_rows.append({
                    'seed': seed,
                    'condition': condition,
                    'macro_f1': metrics['macro_f1'],
                    'micro_f1': metrics['micro_f1'],
                    **{f'{label}_f1': metrics[label] for label in LABELS},
                })

            original_wrong = original_pred != true
            augmented_wrong = augmented_pred != true
            for label_index, label in enumerate(LABELS):
                rescued = int((original_wrong[:, label_index] & ~augmented_wrong[:, label_index]).sum())
                introduced = int((~original_wrong[:, label_index] & augmented_wrong[:, label_index]).sum())
                augmentation_error_rows.append({
                    'seed': seed,
                    'label': label,
                    'rescued_errors': rescued,
                    'introduced_errors': introduced,
                    'net_error_reduction': rescued - introduced,
                    'original_f1': f1_score(true[:, label_index], original_pred[:, label_index], zero_division=0),
                    'augmented_f1': f1_score(true[:, label_index], augmented_pred[:, label_index], zero_division=0),
                })

            augmentation_dependence_rows.append({'seed': seed, **pair_dependence(original, augmented)})

        augmentation_run_metrics = pd.DataFrame(augmentation_run_rows)
        augmentation_error_effects = pd.DataFrame(augmentation_error_rows)
        augmentation_dependence = pd.DataFrame(augmentation_dependence_rows)

        display(augmentation_run_metrics.round(3))
        display(augmentation_dependence.round(3))
        display(augmentation_error_effects.round(3))

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.barplot(data=augmentation_run_metrics, x='seed', y='macro_f1', hue='condition', ax=axes[0], palette=['#64748b', '#7c3aed'])
        axes[0].set_title('Paired fixed-test macro-F1')
        axes[0].set_ylim(0, max(.5, augmentation_run_metrics['macro_f1'].max() + .05))
        effects = augmentation_error_effects.groupby('label')[['rescued_errors', 'introduced_errors']].sum().reindex(LABELS).reset_index().melt('label', var_name='effect', value_name='count')
        sns.barplot(data=effects, x='label', y='count', hue='effect', ax=axes[1], palette=['#059669', '#dc2626'])
        axes[1].set_title('Errors rescued and introduced across both seeds')
        plt.tight_layout()
        plt.show()
        """
    ),
    code(
        """
        def validation_tuned_average(validation_frames, test_frames):
            validation_scores = np.mean(np.stack([frame[SCORE_COLS].to_numpy() for frame in validation_frames]), axis=0)
            test_scores = np.mean(np.stack([frame[SCORE_COLS].to_numpy() for frame in test_frames]), axis=0)
            thresholds = tune_thresholds(y_validation, validation_scores)
            return (test_scores >= thresholds).astype(int), thresholds

        original_ensemble_prediction, original_ensemble_thresholds = validation_tuned_average(
            [validation_runs[('bert_large_uncased', seed)] for seed in (7, 13)],
            [runs[('bert_large_uncased', seed)] for seed in (7, 13)],
        )
        augmented_ensemble_prediction, augmented_ensemble_thresholds = validation_tuned_average(
            [augmented_validation_runs[seed] for seed in (7, 13)],
            [augmented_test_runs[seed] for seed in (7, 13)],
        )

        fixed_augmentation_ensemble_metrics = pd.DataFrame([
            {'condition': 'original', **evaluate_binary(y_test, original_ensemble_prediction)},
            {'condition': 'augmented_AH', **evaluate_binary(y_test, augmented_ensemble_prediction)},
        ])
        fixed_augmentation_thresholds = pd.DataFrame(
            [original_ensemble_thresholds, augmented_ensemble_thresholds],
            index=['original', 'augmented_AH'], columns=LABELS,
        )

        paired_rng = np.random.default_rng(20261123)
        paired_indices = paired_rng.integers(0, len(y_test), size=(5000, len(y_test)))
        paired_deltas = np.array([
            f1_score(y_test[index], augmented_ensemble_prediction[index], average='macro', zero_division=0)
            - f1_score(y_test[index], original_ensemble_prediction[index], average='macro', zero_division=0)
            for index in paired_indices
        ])
        fixed_augmentation_effect = pd.DataFrame([{
            'augmented_minus_original_macro_f1': (
                fixed_augmentation_ensemble_metrics.set_index('condition').loc['augmented_AH', 'macro_f1']
                - fixed_augmentation_ensemble_metrics.set_index('condition').loc['original', 'macro_f1']
            ),
            'bootstrap_ci_low': np.quantile(paired_deltas, .025),
            'bootstrap_ci_high': np.quantile(paired_deltas, .975),
            'bootstrap_probability_augmented_better': np.mean(paired_deltas > 0),
        }])

        display(fixed_augmentation_ensemble_metrics[['condition', 'macro_f1', 'micro_f1', *LABELS]].round(3))
        display(fixed_augmentation_thresholds.round(2))
        display(fixed_augmentation_effect.round(3))
        """
    ),
    md(
        """
        ## 9. Separate five-fold and LOSO out-of-fold error analysis

        The following predictions cover all 606 items out of fold. Five-fold evaluation estimates new responses to the same six situations; LOSO holds out an entire situation and tests a stronger transfer claim. They share item IDs, which permits a paired robustness diagnostic, but they are **not ensemble members**: combining them would not correspond to a deployable model or a single evaluation protocol.

        Each condition below is already a two-seed probability ensemble whose thresholds were selected inside the corresponding outer fold. Aggregate F1 is computed after concatenating all outer-fold predictions.
        """
    ),
    code(
        """
        CV_ROOT = EXPERIMENTS / 'cross_validation'
        OOF_METHODS = {
            'Five-fold OOF': CV_ROOT / 'multilabel_5fold',
            'LOSO unseen situation': CV_ROOT / 'loso_situation',
        }

        def load_oof_method(directory):
            frame = pd.read_csv(directory / 'oof_seed_ensemble_predictions.csv')
            runs_by_condition = {
                condition: group.sort_values('key').reset_index(drop=True)
                for condition, group in frame.groupby('condition')
            }
            reference_condition = runs_by_condition['original']
            for condition, group in runs_by_condition.items():
                assert len(group) == 606 and group['key'].nunique() == 606
                assert group['key'].equals(reference_condition['key'])
                assert np.array_equal(group[TRUE_COLS].to_numpy(), reference_condition[TRUE_COLS].to_numpy())
            return runs_by_condition

        oof_runs = {method: load_oof_method(directory) for method, directory in OOF_METHODS.items()}
        five_fold_reference = oof_runs['Five-fold OOF']['original']
        loso_reference = oof_runs['LOSO unseen situation']['original']
        assert five_fold_reference['key'].equals(loso_reference['key'])
        assert np.array_equal(five_fold_reference[TRUE_COLS].to_numpy(), loso_reference[TRUE_COLS].to_numpy())

        oof_alignment = pd.DataFrame([
            {
                'method': method,
                'conditions': len(condition_runs),
                'rows_per_condition': len(condition_runs['original']),
                'unique_keys_per_condition': condition_runs['original']['key'].nunique(),
                'same_keys_and_targets_between_conditions': True,
            }
            for method, condition_runs in oof_runs.items()
        ])
        display(oof_alignment)
        """
    ),
    code(
        """
        oof_overall_rows = []
        oof_class_rows = []
        oof_shared_error_rows = []

        for method, condition_runs in oof_runs.items():
            reference_frame = condition_runs['original']
            true = reference_frame[TRUE_COLS].to_numpy(dtype=int)
            predictions = {}
            for condition, frame in condition_runs.items():
                prediction = frame[PRED_COLS].to_numpy(dtype=int)
                predictions[condition] = prediction
                metrics = evaluate_binary(true, prediction)
                oof_overall_rows.append({
                    'method': method,
                    'condition': condition,
                    'n_items': len(frame),
                    'macro_f1': metrics['macro_f1'],
                    'micro_f1': metrics['micro_f1'],
                })
                for label_index, label in enumerate(LABELS):
                    label_true = true[:, label_index]
                    label_prediction = prediction[:, label_index]
                    oof_class_rows.append({
                        'method': method,
                        'condition': condition,
                        'label': label,
                        'support': int(label_true.sum()),
                        'false_positives': int(((label_true == 0) & (label_prediction == 1)).sum()),
                        'false_negatives': int(((label_true == 1) & (label_prediction == 0)).sum()),
                        'f1': f1_score(label_true, label_prediction, zero_division=0),
                    })

            original_wrong = predictions['original'] != true
            augmented_wrong = predictions['augmented_ah'] != true
            for label_index, label in enumerate(LABELS):
                shared = original_wrong[:, label_index] & augmented_wrong[:, label_index]
                oof_shared_error_rows.append({
                    'method': method,
                    'label': label,
                    'shared_errors': int(shared.sum()),
                    'shared_false_positives': int((shared & (true[:, label_index] == 0)).sum()),
                    'shared_false_negatives': int((shared & (true[:, label_index] == 1)).sum()),
                })

        oof_overall = pd.DataFrame(oof_overall_rows)
        oof_per_class = pd.DataFrame(oof_class_rows)
        oof_shared_errors = pd.DataFrame(oof_shared_error_rows)
        display(oof_overall.round(3))
        display(oof_per_class.round(3))
        display(oof_shared_errors)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.barplot(data=oof_overall, x='method', y='macro_f1', hue='condition', ax=axes[0], palette=['#7c3aed', '#64748b'])
        axes[0].set_title('OOF macro-F1 by protocol')
        axes[0].tick_params(axis='x', rotation=10)
        oof_heat = oof_per_class.assign(run=lambda frame: frame['method'] + ' · ' + frame['condition']).pivot(index='run', columns='label', values='f1').reindex(columns=LABELS)
        sns.heatmap(oof_heat, annot=True, fmt='.2f', cmap='YlGnBu', vmin=0, vmax=1, ax=axes[1], cbar_kws={'label': 'F1'})
        axes[1].set_title('Per-class OOF F1')
        axes[1].set_xlabel('')
        axes[1].set_ylabel('')
        plt.tight_layout()
        plt.show()
        """
    ),
    code(
        """
        protocol_shift_rows = []
        for condition in ('original', 'augmented_ah'):
            five = oof_runs['Five-fold OOF'][condition]
            loso = oof_runs['LOSO unseen situation'][condition]
            true = five[TRUE_COLS].to_numpy(dtype=int)
            five_wrong = five[PRED_COLS].to_numpy(dtype=int) != true
            loso_wrong = loso[PRED_COLS].to_numpy(dtype=int) != true
            for label_index, label in enumerate(LABELS):
                protocol_shift_rows.append({
                    'condition': condition,
                    'label': label,
                    'fivefold_correct_loso_wrong': int((~five_wrong[:, label_index] & loso_wrong[:, label_index]).sum()),
                    'fivefold_wrong_loso_correct': int((five_wrong[:, label_index] & ~loso_wrong[:, label_index]).sum()),
                    'net_additional_loso_errors': int(loso_wrong[:, label_index].sum() - five_wrong[:, label_index].sum()),
                })
        protocol_shift = pd.DataFrame(protocol_shift_rows)

        oof_pairwise_correlations = pd.concat([
            pd.read_csv(directory / 'oof_pairwise_error_correlations.csv').assign(method=method)
            for method, directory in OOF_METHODS.items()
        ], ignore_index=True)

        loso_situation_rows = []
        for condition, frame in oof_runs['LOSO unseen situation'].items():
            for situation, group in frame.groupby('outer_name'):
                metrics = evaluate_binary(group[TRUE_COLS].to_numpy(dtype=int), group[PRED_COLS].to_numpy(dtype=int))
                loso_situation_rows.append({
                    'condition': condition,
                    'held_out_situation': situation,
                    'rows': len(group),
                    'macro_f1': metrics['macro_f1'],
                    'micro_f1': metrics['micro_f1'],
                })
        loso_by_situation = pd.DataFrame(loso_situation_rows)

        display(protocol_shift)
        display(oof_pairwise_correlations.round(3))
        display(loso_by_situation.round(3))
        """
    ),
]

notebook.cells[conclusion_index:conclusion_index] = new_sections

# Locate the shifted conclusion/recommendation cells and replace their contents.
conclusion_index = next(
    index for index, cell in enumerate(notebook.cells) if starts_with(cell, "## 8. Evidence-backed conclusions")
)
notebook.cells[conclusion_index].source = "## 10. Evidence-backed conclusions"
notebook.cells[conclusion_index + 1].source = dedent(
    """
    controlled = same_model_pairs[same_model_pairs['comparison_status'] == 'fully controlled']
    new_individuals = individual_metrics[individual_metrics['seed'].isin([7, 13])]
    soft_results = ensemble_metrics[ensemble_metrics['family'] == 'validation-tuned soft average']
    best_soft = soft_results.loc[soft_results['macro_f1'].idxmax()]
    class_means = per_class_metrics.groupby('label')['f1'].mean().reindex(LABELS)

    fixed_effect = fixed_augmentation_effect.iloc[0]
    method_pivot = oof_overall.pivot(index='method', columns='condition', values='macro_f1')
    fivefold_delta = method_pivot.loc['Five-fold OOF', 'augmented_ah'] - method_pivot.loc['Five-fold OOF', 'original']
    loso_delta = method_pivot.loc['LOSO unseen situation', 'augmented_ah'] - method_pivot.loc['LOSO unseen situation', 'original']

    display(Markdown(f'''\
    ### What the aligned baseline runs show

    - The fully controlled seed-7/13 pairs have mean binary error correlation **{controlled['error_phi'].mean():.3f}** and mean prediction disagreement **{controlled['prediction_disagreement'].mean():.1%}**. Seeds add some decision diversity, but do not learn independent solutions.
    - Their continuous residual correlations average **{controlled['residual_correlation'].mean():.3f}**. The models agree strongly about which examples are easy or difficult; threshold selection converts relatively small score shifts into many binary disagreements.
    - Across all pairs, same-architecture/different-seed error correlation is **{relation_summary.iloc[0]['error_phi']:.3f}**, versus **{relation_summary.iloc[1]['error_phi']:.3f}** for different architectures/the same seed. Architecture changes provide only slightly more diversity than seed changes.
    - The six new individual runs span macro-F1 **{new_individuals['macro_f1'].min():.3f}–{new_individuals['macro_f1'].max():.3f}**. The strongest validation-tuned baseline ensemble in this descriptive comparison is **{best_soft['ensemble']}** at fixed-test macro-F1 **{best_soft['macro_f1']:.3f}**.
    - PR and GM are the most reliable fixed-test classes. A, H, and V remain the weakest; A has only **{int(support.set_index('label').loc['A', 'positive_test_items'])}** majority-positive fixed-test items.

    ### What the newer augmentation and OOF runs add

    - On the fixed split, the two-seed augmented ensemble changes macro-F1 by **{fixed_effect['augmented_minus_original_macro_f1']:+.3f}** versus the paired original ensemble. Its item-bootstrap 95% interval is **[{fixed_effect['bootstrap_ci_low']:+.3f}, {fixed_effect['bootstrap_ci_high']:+.3f}]**, so the small in-domain change is uncertain.
    - Five-fold OOF produces a similarly small augmentation change of **{fivefold_delta:+.3f}** macro-F1 across all 606 items.
    - Under LOSO, augmentation changes macro-F1 by **{loso_delta:+.3f}**. The deterioration under an unseen situation is the scientifically important result: the current A/H augmentation is not a generalization improvement.
    - The rescued/introduced-error table shows why average deltas are insufficient: augmentation fixes some item-class decisions while creating others, and the direction differs by seed and label.
    - Fixed split, five-fold, and LOSO results are deliberately not pooled or ensembled. Five-fold is the main in-domain estimate; LOSO is a separate robustness stress test.

    ### What cannot yet be claimed

    - The fixed test set is too small for stable architecture rankings on A and H.
    - Seed 42 is useful for descriptive three-seed analysis but is not a perfectly controlled third seed because it came from the legacy workflow.
    - Selecting the best of several ensemble structures from the fixed test comparison would create test-set selection bias. Confirm one frozen ensemble through nested/repeated cross-validation or new untouched data.
    - With only six situations, LOSO diagnoses situation dependence but does not precisely estimate performance over all possible situations.
    '''))
    """
).strip()

recommendation_index = next(
    index for index, cell in enumerate(notebook.cells) if starts_with(cell, "## 9. Recommended next steps")
)
notebook.cells[recommendation_index].source = dedent(
    """
    ## 11. Recommended next steps

    1. Use five-fold multilabel OOF as the primary in-domain result and retain LOSO for any claim about transfer to new situations.
    2. Do not continue the current A/H augmentation recipe as a generalization improvement without redesigning it; inspect the rescued/introduced and shared-error tables first.
    3. Preselect one probability-averaging ensemble using validation or inner-fold predictions only; do not choose it from fixed-test comparisons.
    4. Rerun training seed 42 through the fixed-split runner if a fully controlled third training seed is needed.
    5. Review fixed-split consensus errors and OOF shared errors, especially A/UC/V false positives and EJ/GM false negatives.
    6. Stabilize rare-class thresholds with repeated validation splits, cross-validated OOF predictions, or shrinkage toward 0.5.
    7. Report macro- and micro-F1, per-class support, FP/FN, thresholds, soft-label metrics, and item-bootstrap intervals together.
    8. Collect more situations—and more majority-positive A, H, and V examples—before making stronger out-of-situation or rare-class claims.
    """
).strip()

nbformat.validate(notebook)
nbformat.write(notebook, NOTEBOOK)
print(f"Updated {NOTEBOOK}")
