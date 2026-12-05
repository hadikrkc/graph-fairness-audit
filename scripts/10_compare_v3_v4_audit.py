"""Describe differences between archived v3 and full v4 audit records; do not pool them."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def compare(root=ROOT):
    root = Path(root)
    old = root / 'results/kaggle_v3'
    new = root / 'results/kaggle_v4'
    keys = ['dataset', 'seed', 'space', 'family', 'k', 'method']
    a = pd.read_csv(old / 'raw_results/runs_grid.csv')
    b = pd.read_csv(new / 'raw_results/runs_grid.csv')
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
    merged = a.merge(b, on=keys, suffixes=('_v3', '_v4'), how='outer', indicator=True, validate='one_to_one')
    assert len(merged) == 1080 and merged._merge.eq('both').all()
    source_a = pd.read_csv(old / 'tables/TableS1_data_provenance.csv').set_index('dataset')
    source_b = pd.read_csv(new / 'tables/TableS1_data_provenance.csv').set_index('dataset')
    sources_match = source_a.sha256.sort_index().equals(source_b.sha256.sort_index())
    measures = {}
    for metric in ['eodds', 'bal_acc', 'auc']:
        delta = abs(merged[metric + '_v4'] - merged[metric + '_v3'])
        measures[metric] = {
            'mean_absolute_difference_pp': float(delta.mean()),
            'max_absolute_difference_pp': float(delta.max()),
            'fraction_below_0_01_pp': float((delta < .01).mean()),
            'all_close_at_1e_8': bool(np.allclose(merged[metric + '_v4'], merged[metric + '_v3'], atol=1e-8, rtol=0)),
        }
    select_keys = ['dataset', 'seed', 'method', 'selector']
    sa = pd.read_csv(old / 'raw_results/selections.csv')
    sb = pd.read_csv(new / 'raw_results/selections.csv')
    selections = sa.merge(sb, on=select_keys, suffixes=('_v3', '_v4'), validate='one_to_one')
    recipe_equal = np.ones(len(selections), dtype=bool)
    for column in ['space', 'family', 'k']:
        recipe_equal &= selections[column + '_v3'].eq(selections[column + '_v4']).to_numpy()
    return {
        'comparison': 'Preserved v3 versus fresh full-v4 original-audit records; not the added full-cohort experiment.',
        'matched_main_grid_records': len(merged), 'source_csv_bytes_match': sources_match,
        'metrics': measures, 'matched_selector_records': len(selections),
        'identical_selected_recipes': int(recipe_equal.sum()),
        'scope': 'Recorded data/input identity and aggregate numerical comparison. This does not establish equality of unrecorded dependencies, model parameters, or person-level predictions.',
    }


if __name__ == '__main__':
    print(json.dumps(compare(), indent=2))
