"""Build the detailed, executable consensus-error manual-review notebook."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Consensus_Error_Manual_Review.ipynb"


def md(source: str):
    return new_markdown_cell(dedent(source).strip())


def code(source: str):
    return new_code_cell(dedent(source).strip())


cells = [
    md(
        """
        # Consensus-error audit and manual review

        This notebook examines item–strategy decisions that at least **7 of the 9 aligned baseline runs** got wrong on the same 91-item fixed test set. A consensus error is important because ordinary voting cannot repair a mistake shared by nearly every ensemble member.

        The notebook operationalizes six review questions:

        1. **Is the reference label convincing?** Show exact positive/valid votes, vote margin, distance from 0.5, and annotation entropy. These describe stability; they do not replace expert judgment.
        2. **Did annotators disagree strongly?** Flag decisions near the strict-majority boundary.
        3. **Could strategy definitions overlap?** Show co-occurring human labels, competing model scores, and dataset-level label co-occurrence.
        4. **Could the model be reacting to situation-specific wording?** Measure error concentration by situation and list repeated terms in each error group.
        5. **Is this type of example missing from training?** Show positive training support and the nearest training reappraisal under TF–IDF cosine similarity.
        6. **Would an expert code it differently?** Export an editable review template with blank expert-decision fields.

        Automated diagnostics are evidence, not causal proof. Semantic label validity and expert recoding remain human decisions.
        """
    ),
    md(
        """
        ## 1. Setup and data sources

        The analysis reconstructs annotator votes from the eight original annotation matrices, loads the frozen split assignment, and reads the nine baseline prediction files used by the fixed-split consensus analysis: three architectures × seeds 7, 13, and legacy seed 42.
        """
    ),
    code(
        """
        from pathlib import Path
        from IPython.display import display, Markdown
        import math
        import os
        import re
        import warnings

        os.environ.setdefault('MPLCONFIGDIR', '/tmp/reappraisal-matplotlib-cache')

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        warnings.filterwarnings('ignore', category=RuntimeWarning)
        pd.set_option('display.max_columns', 100)
        pd.set_option('display.max_colwidth', 140)
        sns.set_theme(style='whitegrid', context='notebook')

        def find_project_root(start=None):
            start = Path(start or Path.cwd()).resolve()
            configured = os.getenv('REAPPRAISAL_PROJECT_DIR')
            candidates = ([Path(configured).resolve()] if configured else []) + [start, *start.parents]
            for candidate in candidates:
                if (candidate / 'data' / 'annotate-lime.csv').exists():
                    return candidate
            raise FileNotFoundError('Could not locate data/annotate-lime.csv.')

        PROJECT_ROOT = find_project_root()
        DATA_DIR = PROJECT_ROOT / 'data'
        EXPERIMENTS = PROJECT_ROOT / 'Code' / 'BERT_models' / 'experiments'
        ANALYSIS_DIR = PROJECT_ROOT / 'Code' / 'BERT_models' / 'notebooks' / 'analysis' / '04_error_analysis_and_ensembling'
        FIXED_DIR = EXPERIMENTS / 'fixed_split_baselines' / 'split_seed42'
        LEGACY_DIR = EXPERIMENTS / 'baseline'

        LABELS = ['GM', 'PR', 'A', 'EJ', 'N', 'UC', 'V', 'H']
        LABEL_NAMES = {
            'GM': 'growth mindset', 'PR': 'positive repurposing', 'A': 'aberration',
            'EJ': 'external justification', 'N': 'normalizing',
            'UC': 'unwarranted conclusions', 'V': 'validation', 'H': 'humor',
        }
        MODELS = ['bert_base_uncased', 'bert_large_uncased', 'modernbert_base']
        MODEL_NAMES = {
            'bert_base_uncased': 'BERT-base',
            'bert_large_uncased': 'BERT-large',
            'modernbert_base': 'ModernBERT',
        }
        SEEDS = [7, 13, 42]
        TRUE_COLS = [f'{label}_majority_true_binary' for label in LABELS]
        PRED_COLS = [f'{label}_majority_pred_binary' for label in LABELS]
        SCORE_COLS = [f'{label}_score' for label in LABELS]

        print('Project:', PROJECT_ROOT)
        """
    ),
    code(
        """
        texts = pd.read_csv(DATA_DIR / 'annotate-lime.csv').reset_index(drop=True)
        expected_questions = [f'Q{index}' for index in range(1, len(texts) + 1)]

        vote_data = texts.copy()
        for label in LABELS:
            annotations = pd.read_csv(DATA_DIR / f'annotations-only-[{label}].csv', sep=';')
            assert list(annotations.columns) == expected_questions
            positive_votes = annotations.sum(axis=0, skipna=True).to_numpy(dtype=int)
            valid_votes = annotations.count(axis=0).to_numpy(dtype=int)
            vote_data[f'{label}_positive_votes'] = positive_votes
            vote_data[f'{label}_n_votes'] = valid_votes
            vote_data[f'{label}_soft_score'] = positive_votes / np.clip(valid_votes, 1, None)
            vote_data[f'{label}_majority'] = (positive_votes > valid_votes / 2).astype(int)

        split_assignments = pd.read_csv(FIXED_DIR / 'split_assignments_seed42.csv')[['key', 'split']]
        vote_data = vote_data.merge(split_assignments, on='key', how='left', validate='one_to_one')
        assert vote_data['split'].notna().all()
        assert len(vote_data) == 606

        vote_support = pd.DataFrame([
            {
                'label': label,
                'strategy': LABEL_NAMES[label],
                'full_majority_positive': int(vote_data[f'{label}_majority'].sum()),
                'train_majority_positive': int(vote_data.loc[vote_data['split'] == 'train', f'{label}_majority'].sum()),
                'test_majority_positive': int(vote_data.loc[vote_data['split'] == 'test', f'{label}_majority'].sum()),
            }
            for label in LABELS
        ])
        display(vote_support)
        """
    ),
    md(
        """
        ## 2. Reconstruct the consensus errors

        The strict-majority reference label is derived from annotator votes. It is not the model threshold. For five valid annotators, 3/5 is positive and 2/5 is negative.

        A model error is counted after applying that run's validation-selected strategy threshold. The consensus criterion below is deliberately strict: at least seven of nine models must make the same item–strategy decision incorrectly.
        """
    ),
    code(
        """
        def fixed_path(model, seed):
            return FIXED_DIR / f'{model}_fixedsplit42_trainseed{seed}_test_predictions.csv'

        def legacy_path(model):
            return LEGACY_DIR / model / 'seed42' / f'{model}_random_seed42_test_predictions.csv'

        runs = {}
        for model in MODELS:
            for seed in (7, 13):
                runs[(model, seed)] = pd.read_csv(fixed_path(model, seed)).sort_values('key').reset_index(drop=True)
            runs[(model, 42)] = pd.read_csv(legacy_path(model)).sort_values('key').reset_index(drop=True)

        run_order = [(model, seed) for model in MODELS for seed in SEEDS]
        run_names = [f'{MODEL_NAMES[model]} s{seed}' for model, seed in run_order]
        reference = runs[run_order[0]]
        assert all(frame['key'].equals(reference['key']) for frame in runs.values())
        assert all(np.array_equal(frame[TRUE_COLS].to_numpy(), reference[TRUE_COLS].to_numpy()) for frame in runs.values())

        y_true = reference[TRUE_COLS].to_numpy(dtype=int)
        prediction_cube = np.stack([runs[key][PRED_COLS].to_numpy(dtype=int) for key in run_order])
        score_cube = np.stack([runs[key][SCORE_COLS].to_numpy(dtype=float) for key in run_order])
        error_cube = prediction_cube != y_true[None, :, :]
        error_count = error_cube.sum(axis=0)
        mean_scores = score_cube.mean(axis=0)
        min_scores = score_cube.min(axis=0)
        max_scores = score_cube.max(axis=0)

        vote_lookup = vote_data.set_index('key')

        def binary_entropy(probability):
            if probability <= 0 or probability >= 1:
                return 0.0
            return -(probability * math.log2(probability) + (1 - probability) * math.log2(1 - probability))

        consensus_rows = []
        for item_index, label_index in np.argwhere(error_count >= 7):
            key = int(reference.loc[item_index, 'key'])
            label = LABELS[label_index]
            annotation = vote_lookup.loc[key]
            positive_votes = int(annotation[f'{label}_positive_votes'])
            valid_votes = int(annotation[f'{label}_n_votes'])
            soft_score = positive_votes / valid_votes
            wrong_members = [run_names[index] for index in np.flatnonzero(error_cube[:, item_index, label_index])]
            other_labels = [candidate for candidate in LABELS if candidate != label]
            human_other = sorted(
                ((candidate, float(annotation[f'{candidate}_soft_score'])) for candidate in other_labels),
                key=lambda value: value[1], reverse=True,
            )
            model_other = sorted(
                ((candidate, float(mean_scores[item_index, LABELS.index(candidate)])) for candidate in other_labels),
                key=lambda value: value[1], reverse=True,
            )
            consensus_rows.append({
                'key': key,
                'label': label,
                'strategy': LABEL_NAMES[label],
                'error_type': 'FP' if y_true[item_index, label_index] == 0 else 'FN',
                'models_wrong_out_of_9': int(error_count[item_index, label_index]),
                'wrong_models': '; '.join(wrong_members),
                'positive_votes': positive_votes,
                'valid_votes': valid_votes,
                'true_soft_score': soft_score,
                'majority_label': int(y_true[item_index, label_index]),
                'vote_margin': abs(positive_votes - (valid_votes - positive_votes)),
                'distance_from_half': abs(soft_score - .5),
                'annotation_entropy': binary_entropy(soft_score),
                'reference_stability_proxy': (
                    'borderline' if abs(soft_score - .5) <= .10 + 1e-9
                    else 'mixed' if abs(soft_score - .5) <= .30 + 1e-9
                    else 'strong agreement'
                ),
                'mean_model_score': float(mean_scores[item_index, label_index]),
                'min_model_score': float(min_scores[item_index, label_index]),
                'max_model_score': float(max_scores[item_index, label_index]),
                'top_human_other_label': human_other[0][0],
                'top_human_other_soft_score': human_other[0][1],
                'top_model_other_label': model_other[0][0],
                'top_model_other_score': model_other[0][1],
                'other_human_labels_at_least_0_4': ', '.join(f'{name}:{score:.1f}' for name, score in human_other if score >= .4),
                'SITUATION': reference.loc[item_index, 'SITUATION'],
                'REAPPRAISAL': reference.loc[item_index, 'REAPPRAISAL'],
            })

        consensus = pd.DataFrame(consensus_rows).sort_values(
            ['models_wrong_out_of_9', 'label', 'error_type', 'key'], ascending=[False, True, True, True]
        ).reset_index(drop=True)
        assert not consensus.empty

        consensus_summary = (
            consensus.groupby(['label', 'strategy', 'error_type'])
            .agg(
                cases=('key', 'size'),
                unanimous_cases=('models_wrong_out_of_9', lambda values: int((values == 9).sum())),
                borderline_cases=('reference_stability_proxy', lambda values: int((values == 'borderline').sum())),
                mean_annotation_entropy=('annotation_entropy', 'mean'),
            )
            .reset_index()
        )
        display(consensus_summary.round(3))
        """
    ),
    code(
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        count_plot = consensus.groupby(['label', 'error_type']).size().rename('cases').reset_index()
        sns.barplot(data=count_plot, x='label', y='cases', hue='error_type', order=LABELS, palette={'FP': '#dc2626', 'FN': '#2563eb'}, ax=axes[0])
        axes[0].set_title('Consensus errors: at least 7 of 9 models wrong')
        stability_plot = consensus.groupby(['label', 'reference_stability_proxy']).size().rename('cases').reset_index()
        sns.barplot(data=stability_plot, x='label', y='cases', hue='reference_stability_proxy', order=LABELS, ax=axes[1])
        axes[1].set_title('Reference-label stability proxy')
        plt.tight_layout()
        plt.show()
        """
    ),
    md(
        """
        ## 3. Question 1–2: reference-label stability and annotator disagreement

        A reference label is **borderline** when its vote fraction is close to 0.5—for example 2/5 versus 3/5. The binary labels differ, but only one annotator separates them. Entropy is highest near an even split and lowest at unanimous 0/5 or 5/5.

        These quantities answer “how stable was the vote?” They cannot decide whether the majority interpretation was substantively correct. That requires reading the reappraisal against the annotation codebook.
        """
    ),
    code(
        """
        stability_columns = [
            'key', 'label', 'error_type', 'models_wrong_out_of_9',
            'positive_votes', 'valid_votes', 'true_soft_score', 'majority_label',
            'vote_margin', 'annotation_entropy', 'reference_stability_proxy',
            'mean_model_score', 'SITUATION', 'REAPPRAISAL',
        ]
        display(consensus[stability_columns].sort_values(['reference_stability_proxy', 'annotation_entropy'], ascending=[True, False]))

        stability_counts = (
            consensus.groupby(['reference_stability_proxy', 'error_type']).size()
            .rename('cases').reset_index()
        )
        display(stability_counts)
        """
    ),
    md(
        """
        ## 4. Question 3: possible strategy overlap

        Strategy overlap is assessed in two complementary ways:

        - **Dataset-level co-occurrence:** how often two strategies are both majority-positive.
        - **Case-level alternatives:** which other strategy received the strongest human vote fraction or the largest mean model score.

        Co-occurrence does not prove that definitions are redundant. It identifies pairs and cases that deserve side-by-side codebook review.
        """
    ),
    code(
        """
        majority_matrix = vote_data[[f'{label}_majority' for label in LABELS]].to_numpy(dtype=int)
        jaccard_matrix = np.eye(len(LABELS))
        for left_index in range(len(LABELS)):
            for right_index in range(len(LABELS)):
                left = majority_matrix[:, left_index].astype(bool)
                right = majority_matrix[:, right_index].astype(bool)
                union = (left | right).sum()
                jaccard_matrix[left_index, right_index] = (left & right).sum() / union if union else np.nan

        label_overlap = pd.DataFrame(jaccard_matrix, index=LABELS, columns=LABELS)
        top_overlap_label = {
            label: label_overlap.loc[label].drop(label).idxmax()
            for label in LABELS
        }
        consensus['dataset_top_cooccurring_label'] = consensus['label'].map(top_overlap_label)

        plt.figure(figsize=(7, 6))
        sns.heatmap(label_overlap, annot=True, fmt='.2f', cmap='mako', vmin=0, vmax=1)
        plt.title('Majority-label Jaccard co-occurrence across all 606 items')
        plt.tight_layout()
        plt.show()

        overlap_columns = [
            'key', 'label', 'error_type', 'true_soft_score', 'mean_model_score',
            'top_human_other_label', 'top_human_other_soft_score',
            'top_model_other_label', 'top_model_other_score',
            'dataset_top_cooccurring_label', 'other_human_labels_at_least_0_4',
            'REAPPRAISAL',
        ]
        display(consensus[overlap_columns])
        """
    ),
    md(
        """
        ## 5. Question 4: situation concentration and repeated wording

        Situation concentration asks whether a label's errors cluster within one prompt rather than appearing uniformly. Repeated terms are only **cue candidates**: their presence does not establish that the neural model relied on them.
        """
    ),
    code(
        """
        situation_values = sorted(reference['SITUATION'].unique())
        situation_ids = {situation: f'S{index + 1}' for index, situation in enumerate(situation_values)}
        situation_legend = pd.DataFrame([
            {'situation_id': identifier, 'SITUATION': situation}
            for situation, identifier in situation_ids.items()
        ])
        display(situation_legend)

        situation_error_rows = []
        for item_index, row in reference.iterrows():
            for label_index, label in enumerate(LABELS):
                situation_error_rows.append({
                    'key': int(row['key']),
                    'label': label,
                    'SITUATION': row['SITUATION'],
                    'situation_id': situation_ids[row['SITUATION']],
                    'model_decisions': len(run_order),
                    'model_errors': int(error_cube[:, item_index, label_index].sum()),
                })
        situation_errors = pd.DataFrame(situation_error_rows)
        situation_error_rates = (
            situation_errors.groupby(['label', 'situation_id', 'SITUATION'])[['model_errors', 'model_decisions']]
            .sum().reset_index()
        )
        situation_error_rates['error_rate'] = situation_error_rates['model_errors'] / situation_error_rates['model_decisions']

        consensus['situation_id'] = consensus['SITUATION'].map(situation_ids)
        consensus = consensus.merge(
            situation_error_rates[['label', 'SITUATION', 'error_rate']],
            on=['label', 'SITUATION'], how='left', validate='many_to_one',
        ).rename(columns={'error_rate': 'situation_label_model_error_rate'})
        consensus_concentration = (
            consensus.groupby(['label', 'situation_id']).size().rename('consensus_cases').reset_index()
        )
        consensus_concentration['share_within_label'] = consensus_concentration['consensus_cases'] / consensus_concentration.groupby('label')['consensus_cases'].transform('sum')
        consensus = consensus.merge(
            consensus_concentration[['label', 'situation_id', 'share_within_label']],
            on=['label', 'situation_id'], how='left', validate='many_to_one',
        ).rename(columns={'share_within_label': 'share_of_label_consensus_errors_in_situation'})

        heat = situation_error_rates.pivot(index='label', columns='situation_id', values='error_rate').reindex(LABELS)
        plt.figure(figsize=(9, 5))
        sns.heatmap(heat, annot=True, fmt='.2f', cmap='Reds', vmin=0, vmax=1, cbar_kws={'label': 'Error rate across nine models'})
        plt.title('Model error concentration by strategy and situation')
        plt.tight_layout()
        plt.show()

        def repeated_terms(frame, limit=8):
            if len(frame) < 2:
                return ''
            vectorizer = CountVectorizer(stop_words='english', ngram_range=(1, 2), binary=True, min_df=1)
            matrix = vectorizer.fit_transform(frame['REAPPRAISAL'])
            document_counts = np.asarray(matrix.sum(axis=0)).ravel()
            order = np.argsort(document_counts)[::-1][:limit]
            terms = vectorizer.get_feature_names_out()
            return ', '.join(f'{terms[index]} ({int(document_counts[index])})' for index in order)

        repeated_term_table = (
            consensus.groupby(['label', 'error_type'], group_keys=False)
            .apply(lambda group: pd.Series({'cases': len(group), 'repeated_terms': repeated_terms(group)}), include_groups=False)
            .reset_index()
        )
        display(repeated_term_table)
        display(consensus[[
            'key', 'label', 'error_type', 'situation_id',
            'situation_label_model_error_rate', 'share_of_label_consensus_errors_in_situation',
            'SITUATION', 'REAPPRAISAL',
        ]])
        """
    ),
    md(
        """
        ## 6. Question 5: training coverage and nearest examples

        Two coverage signals are shown:

        - The number of majority-positive training examples for the focal strategy, overall and within the same situation.
        - The nearest original training reappraisal according to TF–IDF cosine similarity.

        High lexical similarity means a similar bag of words exists in training; it does not guarantee semantic or strategy-level coverage. Low similarity flags potential novelty but is not proof that the model lacked a useful analogue.
        """
    ),
    code(
        """
        training = vote_data[vote_data['split'] == 'train'].reset_index(drop=True)
        unique_cases = consensus[['key', 'REAPPRAISAL']].drop_duplicates('key').reset_index(drop=True)

        tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        combined_text = pd.concat([training['REAPPRAISAL'], unique_cases['REAPPRAISAL']], ignore_index=True)
        combined_matrix = tfidf.fit_transform(combined_text)
        train_matrix = combined_matrix[:len(training)]
        case_matrix = combined_matrix[len(training):]
        similarities = cosine_similarity(case_matrix, train_matrix)

        nearest_rows = []
        for case_index, case in unique_cases.iterrows():
            nearest_index = int(np.argmax(similarities[case_index]))
            nearest = training.iloc[nearest_index]
            similarity = float(similarities[case_index, nearest_index])
            nearest_rows.append({
                'key': int(case['key']),
                'nearest_training_key': int(nearest['key']),
                'nearest_training_similarity': similarity,
                'nearest_training_situation': nearest['SITUATION'],
                'nearest_training_reappraisal': nearest['REAPPRAISAL'],
                'lexical_coverage_proxy': 'high' if similarity >= .50 else ('moderate' if similarity >= .25 else 'low'),
            })
        nearest_training = pd.DataFrame(nearest_rows)
        consensus = consensus.merge(nearest_training, on='key', how='left', validate='many_to_one')

        consensus['positive_training_examples_for_label'] = consensus['label'].map({
            label: int(training[f'{label}_majority'].sum()) for label in LABELS
        })
        consensus['positive_training_examples_for_label_same_situation'] = consensus.apply(
            lambda row: int(training.loc[training['SITUATION'] == row['SITUATION'], f"{row['label']}_majority"].sum()), axis=1
        )

        coverage_columns = [
            'key', 'label', 'error_type',
            'positive_training_examples_for_label',
            'positive_training_examples_for_label_same_situation',
            'nearest_training_similarity', 'lexical_coverage_proxy',
            'REAPPRAISAL', 'nearest_training_reappraisal',
        ]
        display(consensus[coverage_columns].sort_values('nearest_training_similarity'))

        coverage_summary = (
            consensus.groupby(['label', 'lexical_coverage_proxy'])
            .agg(cases=('key', 'size'), mean_nearest_similarity=('nearest_training_similarity', 'mean'))
            .reset_index()
        )
        display(coverage_summary.round(3))
        """
    ),
    md(
        """
        ## 7. Question 6: detailed case cards and expert recoding template

        Each group below displays every consensus case with its annotation evidence, competing labels, situation concentration, and nearest training example. The exported CSV preserves blank fields for an expert to record the final judgment.

        Suggested expert entries:

        - `reference_label_assessment`: convincing / borderline but acceptable / questionable
        - `overlap_assessment`: none / possible / strong, plus the competing strategy
        - `cue_assessment`: no obvious cue / possible lexical cue / likely situation shortcut
        - `coverage_assessment`: represented / partly represented / missing
        - `expert_binary_label`: 0 or 1 after reviewing the codebook
        - `adjudication_action`: keep / recode / discuss / revise codebook
        """
    ),
    code(
        """
        detail_columns = [
            'key', 'label', 'error_type', 'models_wrong_out_of_9',
            'positive_votes', 'valid_votes', 'true_soft_score', 'reference_stability_proxy',
            'mean_model_score', 'min_model_score', 'max_model_score',
            'top_human_other_label', 'top_human_other_soft_score',
            'top_model_other_label', 'top_model_other_score',
            'dataset_top_cooccurring_label', 'other_human_labels_at_least_0_4',
            'situation_id', 'situation_label_model_error_rate',
            'positive_training_examples_for_label',
            'positive_training_examples_for_label_same_situation',
            'nearest_training_similarity', 'lexical_coverage_proxy',
            'SITUATION', 'REAPPRAISAL', 'nearest_training_reappraisal',
        ]

        for (label, error_type), group in consensus.groupby(['label', 'error_type'], sort=False):
            display(Markdown(f'### {label} — {LABEL_NAMES[label]} — {error_type} ({len(group)} cases)'))
            display(group[detail_columns].reset_index(drop=True))
        """
    ),
    code(
        """
        evidence_columns = [
            'key', 'label', 'strategy', 'error_type', 'models_wrong_out_of_9', 'wrong_models',
            'positive_votes', 'valid_votes', 'true_soft_score', 'majority_label',
            'vote_margin', 'distance_from_half', 'annotation_entropy', 'reference_stability_proxy',
            'mean_model_score', 'min_model_score', 'max_model_score',
            'top_human_other_label', 'top_human_other_soft_score',
            'top_model_other_label', 'top_model_other_score', 'dataset_top_cooccurring_label',
            'other_human_labels_at_least_0_4', 'situation_id',
            'situation_label_model_error_rate', 'share_of_label_consensus_errors_in_situation',
            'positive_training_examples_for_label',
            'positive_training_examples_for_label_same_situation',
            'nearest_training_key', 'nearest_training_similarity', 'lexical_coverage_proxy',
            'SITUATION', 'REAPPRAISAL', 'nearest_training_situation', 'nearest_training_reappraisal',
        ]
        manual_columns = [
            'reference_label_assessment', 'reference_label_comment',
            'overlap_assessment', 'overlap_candidate',
            'cue_assessment', 'cue_comment',
            'coverage_assessment', 'coverage_comment',
            'expert_binary_label', 'expert_confidence',
            'adjudication_action', 'expert_notes',
        ]

        evidence_path = ANALYSIS_DIR / 'consensus_error_evidence.csv'
        review_path = ANALYSIS_DIR / 'consensus_error_manual_review_template.csv'
        evidence = consensus[evidence_columns].copy()
        evidence.to_csv(evidence_path, index=False)

        review = evidence.copy()
        for column in manual_columns:
            review[column] = ''

        # Preserve previous expert entries when the notebook is rerun.
        if review_path.exists():
            previous = pd.read_csv(review_path, keep_default_na=False)
            keys = ['key', 'label', 'error_type']
            available_manual = [column for column in manual_columns if column in previous.columns]
            if available_manual:
                review = review.merge(previous[keys + available_manual], on=keys, how='left', suffixes=('', '_previous'))
                for column in available_manual:
                    previous_column = f'{column}_previous'
                    review[column] = review[previous_column].fillna(review[column])
                    review = review.drop(columns=previous_column)

        review.to_csv(review_path, index=False)
        print('Wrote evidence:', evidence_path)
        print('Wrote editable review template:', review_path)
        print('Consensus cases:', len(review))
        """
    ),
    md(
        """
        ## 8. Interpretation rules

        Use the evidence conservatively:

        - A borderline vote is evidence of annotation uncertainty, not evidence that the model was correct.
        - A competing strategy score is evidence for possible overlap, not proof that definitions are indistinguishable.
        - Repeated words and situation concentration identify shortcut hypotheses, not neural feature attributions.
        - TF–IDF similarity measures lexical coverage, not semantic equivalence.
        - Only an expert applying the codebook can decide whether to keep or change a reference label.

        The most actionable cases are usually those where all nine models agree on the same error, the annotation vote is borderline, another strategy has substantial human support, or the same label error clusters strongly within one situation.
        """
    ),
    code(
        """
        n_cases = len(consensus)
        unanimous = int((consensus['models_wrong_out_of_9'] == 9).sum())
        borderline = int((consensus['reference_stability_proxy'] == 'borderline').sum())
        low_coverage = int((consensus['lexical_coverage_proxy'] == 'low').sum())
        concentrated = int((consensus['share_of_label_consensus_errors_in_situation'] >= .5).sum())
        overlap_candidates = int(consensus['other_human_labels_at_least_0_4'].ne('').sum())

        display(Markdown(f'''\
        ### Audit summary

        - **{n_cases}** item–strategy decisions meet the ≥7/9 consensus-error criterion.
        - **{unanimous}** were wrong for all nine baseline runs.
        - **{borderline}** have annotator votes close to the strict-majority boundary.
        - **{overlap_candidates}** have at least one other strategy with a human soft score of 0.4 or higher.
        - **{concentrated}** occur in a situation containing at least half of that label's consensus errors.
        - **{low_coverage}** have low lexical similarity to their nearest fixed-split training example.

        These groups overlap. Prioritize unanimous errors and then read the vote, overlap, situation, and coverage evidence together before making any recoding decision.
        '''))
        """
    ),
]

notebook = new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python (reappraisal)",
            "language": "python",
            "name": "reappraisal",
        },
        "language_info": {"name": "python", "version": "3.14.0"},
    },
)
nbformat.validate(notebook)
nbformat.write(notebook, OUTPUT)
print(f"Wrote {OUTPUT}")
