"""Recompute every cell of the interactive replay from the published Parquet."""
from pathlib import Path
from statistics import mean
import argparse
import json
import math

import numpy as np

from datadecide_budget import TASKS, FOLDS, fetch, snapshot, selection_weights


def verify(path):
    html = Path(__file__).with_name('experiment-replay.html').read_text(encoding='utf-8')
    data, _ = json.JSONDecoder().raw_decode(html.split('const source=', 1)[1])
    rows = fetch(path)
    unit, _ = snapshot(rows, '300M')
    trial, pilots = snapshot(rows, '90M')
    assert math.isclose(data['trial'], trial / unit)
    names = data['names']
    assert len(set(names)) == 26 and set(names[1:]) == set(next(iter(pilots.values())).index)
    assert set(data['blocks']) == {'6', '8', '10', '12', '14'}
    assert data['ks'] == [0, 2, 4, 6, 8, 10, 12, 16, 20, 25]
    count = 0
    changes = {name: [] for name in names}
    for k in data['ks']:
        # Average the selection probability over pilot seeds, separately by fold.
        weights = np.zeros((len(names), len(names)-1, len(TASKS)))
        for pilot in pilots.values():
            for held in FOLDS:
                ranking = pilot.drop(columns=held).mean(axis=1).sort_values(ascending=False)
                for i, name in enumerate(names):
                    w = selection_weights(ranking, k, i != 0, name).loc[names[1:]]
                    for task in held:
                        weights[i, :, TASKS.index(task)] += w.to_numpy() / len(pilots)
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        for cap, block in data['blocks'].items():
            cost, outcomes = snapshot(rows, '1B', int(cap) * unit - k * trial)
            # Every pilot seed is crossed with every final seed.
            final = np.mean([f.loc[names[1:], TASKS].to_numpy() for f in outcomes.values()], axis=0)
            fixed = final.mean(axis=1)
            policy = (weights * final).sum(axis=1).mean(axis=1)
            cell = block[str(k)]
            assert math.isclose(cost / unit, cell['cost'])
            np.testing.assert_allclose(policy, cell['policy'], atol=0.00000051, rtol=0)
            np.testing.assert_allclose([mean(fixed), *fixed], cell['keep'], atol=0.00000051, rtol=0)
            count += len(names)
            if k:
                for i, name in enumerate(names):
                    changes[name].append(policy[i] - block['0']['policy'][i])
    print(f'Checked {count} policy scores, their fixed-recipe comparisons and all costs.')
    for name in ['C4', 'DCLM-Baseline']:
        deltas = changes[name]
        print(f'{name}: {sum(d > 0 for d in deltas)}/{len(deltas)} positive changes')
    assert min(changes['C4']) > 0 and max(changes['DCLM-Baseline']) < 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet', nargs='?', help='Local Parquet, fetched from Ai2 if omitted')
    verify(parser.parse_args().parquet)
