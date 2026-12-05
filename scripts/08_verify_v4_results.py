"""Inspect an archived v4 run without fitting models or changing its outputs."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy import stats


def verify(archive_path, expected_mode=None):
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert len(names) == len(set(names))
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
        prefix = 'p10_outputs/'
        assert all(n.startswith(prefix) for n in names)
        def table(name):
            return pd.read_csv(io.BytesIO(z.read(prefix + name)))
        config = json.loads(z.read(prefix + 'config.json'))
        assert config['run_mode'] in {'full', 'smoke'}
        if expected_mode is not None:
            assert config['run_mode'] == expected_mode, f"Expected {expected_mode} run; found {config['run_mode']}"
        manifest = table('manifest.csv')
        assert manifest.id.is_unique and manifest.file.is_unique
        assert (manifest.kind == 'figure').sum() == 12
        assert (manifest.kind == 'table').sum() == 21
        for r in manifest.itertuples():
            data = z.read(prefix + r.file)
            assert data
            if r.kind == 'figure':
                assert data.startswith(b'%PDF-')
            else:
                assert len(pd.read_csv(io.BytesIO(data))) > 0
        method_checks = table('tables/TableS4_method_verification.csv')
        assert method_checks.all_passed.astype(str).str.lower().eq('true').all()
        seeds = config['seeds']
        expected_grid = 2 * len(seeds) * 3 * 3 * len(config['k_grid']) * 4
        grid = table('raw_results/runs_grid.csv')
        assert len(grid) == expected_grid
        run_keys = ['dataset', 'seed', 'space', 'family', 'k', 'method']
        assert not grid.duplicated(run_keys).any()
        expected_grid_keys = set(itertools.product(['German', 'Credit'], seeds, config['spaces'],
                                                  config['families'], config['k_grid'],
                                                  ['GCN', 'GCN-SP', 'GCN-EO', 'CFA-GCN']))
        assert set(grid[run_keys].itertuples(index=False, name=None)) == expected_grid_keys
        expected_random = 2 * len(seeds) * 2 * len(config['k_grid']) * config['retrain_random_draws'] * 4
        random = table('raw_results/runs_random_matched.csv')
        assert len(random) == expected_random and not random.duplicated(run_keys + ['rep']).any()
        tabular = table('raw_results/runs_tabular.csv')
        ablation = table('raw_results/runs_ablation.csv')
        interventions = table('raw_results/interventions.csv')
        assert len(tabular) == 14 * len(seeds)
        assert not tabular.duplicated(['dataset', 'seed', 'node', 'method']).any()
        assert len(ablation) == 16 * len(seeds) and not ablation.duplicated(run_keys + ['node', 'topology']).any()
        expected_interventions = 2 * len(seeds) * 2 * 4 * 4 * (1 + config['drop_repeats'])
        assert len(interventions) == expected_interventions
        assert not interventions.duplicated(['dataset', 'seed', 'space', 'k', 'method', 'intervention']).any()
        selections = table('raw_results/selections.csv')
        assert len(selections) == 2 * len(seeds) * 3 * 3
        assert not selections.duplicated(['dataset', 'seed', 'method', 'selector']).any()
        chosen = selections[selections.selector.isin(['utility_only', 'constraint_audit'])]
        fair_keys = chosen[run_keys].drop_duplicates()
        recipe_keys = ['dataset', 'seed', 'space', 'family', 'k']
        plain_keys = chosen[recipe_keys].drop_duplicates().assign(method='GCN')[run_keys]
        deploy_keys = pd.concat([fair_keys, plain_keys], ignore_index=True)
        deploy = table('raw_results/runs_deployment.csv')
        stress = table('raw_results/runs_edge_deletion.csv')
        expected_deploy_keys = {tuple(row) + (protocol,) for row in deploy_keys.itertuples(index=False, name=None)
                                for protocol in ['transductive', 'inductive']}
        assert len(deploy) == len(expected_deploy_keys)
        assert set(deploy[run_keys + ['protocol']].itertuples(index=False, name=None)) == expected_deploy_keys
        assert not deploy.duplicated(run_keys + ['protocol']).any()
        evaluations_per_fit = sum(1 if rate == 0 else config['drop_repeats'] for rate in config['drop_rates'])
        assert len(stress) == len(deploy) * evaluations_per_fit
        assert not stress.duplicated(run_keys + ['protocol', 'rate', 'rep']).any()
        metric_columns = ['acc', 'bal_acc', 'auc', 'f1', 'dsp', 'deo', 'eodds']
        for frame in [grid, random, tabular, ablation, deploy, stress]:
            values = frame[metric_columns + ['val_' + c for c in metric_columns]].to_numpy()
            assert np.isfinite(values).all() and (values >= 0).all() and (values <= 100).all()
        cohort = table('raw_results/credit_cohort_provenance.csv')
        assert len(cohort) == 2 and cohort.cohort.is_unique
        assert set(cohort.n) == ({5000, 1200} if config['run_mode'] == 'smoke' else {5000, 30000})
        op = table('raw_results/credit_operating_points.csv')
        op_keys = ['cohort', 'seed', 'protocol', 'method', 'recipe', 'rule']
        assert not op.duplicated(op_keys).any()
        expected_op = 2 * len(seeds) * 2 * (len(config['credit_recipes']) * 4 + 4) * 2
        assert len(op) == expected_op
        feasible = op.feasible.astype(str).str.lower().eq('true')
        assert op.loc[~feasible, ['threshold', 'bal_acc', 'eodds']].isna().all().all()
        assert op.loc[op.rule.eq('fixed_0.5'), 'threshold'].eq(.5).all()
        assert feasible[op.rule.eq('fixed_0.5')].all()
        metrics = ['acc', 'bal_acc', 'auc', 'f1', 'dsp', 'deo', 'eodds']
        assert np.isfinite(op.loc[feasible, metrics].to_numpy()).all()
        assert op.loc[feasible, metrics].ge(0).all().all()
        assert op.loc[feasible, metrics].le(100).all().all()
        for _, group in op.groupby(['cohort', 'seed', 'protocol']):
            floor = group.max_val_bal_acc.max() - config['utility_tol']
            assert np.allclose(group.val_floor_bal_acc, floor)
        selected = feasible & op.rule.eq('validation_selected')
        assert (op.loc[selected, 'val_bal_acc'] >= op.loc[selected, 'val_floor_bal_acc'] - 1e-8).all()
        fixed_below_floor = op.rule.eq('fixed_0.5') & (op.val_bal_acc < op.val_floor_bal_acc - 1e-8)
        confusion = table('tables/TableS10_credit_group_error_rates.csv')
        assert len(confusion) == int(feasible.sum()) * 4
        confusion_keys = op_keys + ['split', 'group']
        assert not confusion.duplicated(confusion_keys).any()
        assert (confusion.tp + confusion.fn == confusion.n_positive).all()
        assert (confusion.fp + confusion.tn == confusion.n_negative).all()
        assert (confusion.n_positive + confusion.n_negative == confusion.n).all()
        assert (confusion[['n_positive', 'n_negative']] > 0).all().all()
        indexed = op.set_index(op_keys)
        reconstructed = 0
        for keys, group in confusion.groupby(op_keys + ['split']):
            assert set(group.group) == {0, 1}
            group = group.set_index('group')
            tp, tn = group.tp.sum(), group.tn.sum()
            positives, negatives = group.n_positive.sum(), group.n_negative.sum()
            tpr = group.tp / group.n_positive
            fpr = group.fp / group.n_negative
            positive_rate = (group.tp + group.fp) / group.n
            calculated = {
                'acc': 100 * (tp + tn) / group.n.sum(),
                'bal_acc': 50 * (tp / positives + tn / negatives),
                'dsp': 100 * abs(positive_rate[0] - positive_rate[1]),
                'deo': 100 * abs(tpr[0] - tpr[1]),
                'eodds': 100 * max(abs(tpr[0] - tpr[1]), abs(fpr[0] - fpr[1])),
            }
            row = indexed.loc[keys[:-1]]
            tag = 'val_' if keys[-1] == 'validation' else ''
            for name, value in calculated.items():
                assert np.isclose(row[tag + name], value, atol=1e-8), (keys, name)
            reconstructed += 1
        pairs = table('raw_results/credit_paired_comparisons.csv')
        expected_pairs = 2 * len(seeds) * 2 * len(config['credit_recipes']) * 3 * 2 * 4
        assert len(pairs) == expected_pairs
        assert not pairs.duplicated(op_keys + ['comparator']).any()
        assert np.allclose(pairs.eodds_gain_pp, pairs.eodds_ref - pairs.eodds, equal_nan=True)
        assert np.allclose(pairs.bal_acc_diff_pp, pairs.bal_acc - pairs.bal_acc_ref, equal_nan=True)
        op_group = ['cohort', 'protocol', 'rule', 'recipe', 'method']
        expected_s8 = op.groupby(op_group).agg(
            n_splits=('seed', 'size'), n_feasible=('feasible', 'sum'),
            mean_threshold=('threshold', 'mean'), mean_val_floor_bal_acc=('val_floor_bal_acc', 'mean'),
            mean_val_bal_acc=('val_bal_acc', 'mean'), mean_test_bal_acc=('bal_acc', 'mean'),
            mean_test_eodds_pp=('eodds', 'mean')).reset_index()
        actual_s8 = table('tables/TableS8_credit_operating_points.csv')
        def compare_summary(expected, actual, keys):
            pd.testing.assert_frame_equal(
                expected.sort_values(keys).reset_index(drop=True),
                actual[expected.columns].sort_values(keys).reset_index(drop=True),
                check_dtype=False, check_exact=False, atol=1e-8, rtol=1e-8)
        compare_summary(expected_s8, actual_s8, op_group)
        pairs['joint_observed'] = pairs.eodds_gain_pp.notna()
        pairs['gain_within_1pp'] = pairs.eodds_gain_pp.gt(0) & pairs.bal_acc_diff_pp.ge(-1)
        def half_width(values):
            a = np.asarray(values, dtype=float)
            a = a[np.isfinite(a)]
            return np.nan if len(a) < 2 else stats.t.ppf(.975, len(a)-1) * a.std(ddof=1) / np.sqrt(len(a))
        pair_keys = op_group + ['comparator']
        expected_s9 = pairs.groupby(pair_keys).agg(
            n_splits=('seed', 'size'), n_comparable=('joint_observed', 'sum'),
            n_gain_within_1pp=('gain_within_1pp', 'sum'),
            mean_eodds_gain_pp=('eodds_gain_pp', 'mean'), eodds_gain_interval_half_width=('eodds_gain_pp', half_width),
            mean_bal_acc_diff_pp=('bal_acc_diff_pp', 'mean'), bal_acc_diff_interval_half_width=('bal_acc_diff_pp', half_width)).reset_index()
        compare_summary(expected_s9, table('tables/TableS9_credit_paired_comparisons.csv'), pair_keys)
        return {
            'status': 'verified', 'archive': archive_path.name,
            'sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            'run_mode': config['run_mode'], 'seeds': seeds,
            'archive_files': len(names), 'figures': 12, 'tables': 21,
            'main_grid_records': len(grid), 'operating_point_records': len(op),
            'random_control_records': len(random), 'tabular_records': len(tabular),
            'additional_ablation_records': len(ablation), 'fixed_model_interventions': len(interventions),
            'deployment_records_derived_from_selections': len(deploy), 'edge_deletion_evaluations': len(stress),
            'feasible_operating_point_records': int(feasible.sum()),
            'selected_thresholds_available': int(selected.sum()),
            'selected_threshold_attempts': int(op.rule.eq('validation_selected').sum()),
            'fixed_threshold_rows_below_validation_floor': int(fixed_below_floor.sum()),
            'feasible_flag_scope': 'Threshold availability; fixed_0.5 rows can be below the floor. All available validation_selected rows pass their floor.',
            'group_confusion_rows': len(confusion), 'reconstructed_metric_sets': reconstructed,
            'paired_comparison_records': len(pairs),
            'supplementary_summary_tables_recomputed': ['TableS8', 'TableS9'],
            'built_in_assertions': int(method_checks.times_checked.sum()),
            'scope': 'Archive integrity, coverage, bounds, utility floors, confusion-derived metrics, paired arithmetic and S8/S9 split-summary/interval reconstruction; no training rerun or AUC reconstruction.',
        }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('--expected-mode', choices=['full', 'smoke'])
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, expected_mode=args.expected_mode), indent=2))
