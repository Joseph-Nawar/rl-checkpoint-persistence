"""Recompute the main results from raw scores with analysis/estimators.py and write results/*.csv."""
import csv, os
import numpy as np
from joblib import Parallel, delayed
import estimators as e

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = lambda *p: os.path.join(ROOT, 'experiments', *p)
GAMES = {'breakout': 'Breakout', 'seaquest': 'Seaquest', 'space': 'Space Invaders', 'snake': 'Snake'}
TIMES = [0, 20, 50, 80, 140, 200, 260, 320]      # updates after copying
ONE, THREE = 3, 7                                # 80 updates (original budget) and 320 updates


def save(name, header, rows):
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    with open(os.path.join(ROOT, 'results', name), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(header)
        w.writerows([[f'{v:.6g}' if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])
    print('wrote results/' + name)


def load(game):
    f, q = (np.load(X('persistence', 'conf', f'{game}_{arm}.npz')) for arm in ('full', 'quarter'))
    assert str(f['parents']) == str(q['parents']), 'the two conditions must share parents'
    return f['Y'], f['V'], q['Y'], q['V']


def confirmatory(game):
    fy, fv, qy, qv = load(game); n = fy.shape[1]
    cv = lambda y: e.spread(y) / y.mean()
    stats = {
        'slope_full': lambda i: e.persistence_slope(fy[ONE][i], fy[THREE][i]),
        'proportional_slope_full': lambda i: e.proportional_slope(fy[ONE][i], fy[THREE][i]),
        'slope_quarter': lambda i: e.persistence_slope(qy[ONE][i], qy[THREE][i]),
        'proportional_slope_quarter': lambda i: e.proportional_slope(qy[ONE][i], qy[THREE][i]),
        'matched_progress': lambda i: e.matched_progress(fy[:, i], qy[:, i]),
        'equal_accumulated_rate': lambda i: cv(qy[THREE][i]) - cv(fy[ONE][i]),
        'equal_duration_320': lambda i: cv(qy[THREE][i]) - cv(fy[THREE][i]),
    }
    rows = []
    for name, s in stats.items():
        lo, hi = e.interval(e.bootstrap(s, n))
        rows.append([game, name, s(np.arange(n)), lo, hi])
    curves = []
    for arm, y, v in (('full', fy, fv), ('quarter', qy, qv)):
        for t, a, b in zip(TIMES, y, v):
            B = e.bootstrap(lambda i: (a[i].mean(), e.spread(a[i]), e.fixed_share(a[i], b[i])), n, 2000)
            (ml, sl, fl), (mh, sh, fh) = e.interval(B)
            curves.append([game, arm, t, a.mean(), ml, mh, e.spread(a), sl, sh, e.fixed_share(a, b), fl, fh])
    return rows, curves


def seed_check(game, seed):
    fy, _, qy, _ = load(game)
    return [game, seed, e.interval(e.bootstrap(lambda i: e.matched_progress(fy[:, i], qy[:, i]), fy.shape[1], 4000, seed))[0]]


if __name__ == '__main__':
    pool = Parallel(max(1, (os.cpu_count() or 4) - 3))
    out = pool(delayed(confirmatory)(g) for g in GAMES)
    save('confirmatory.csv', ['game', 'statistic', 'estimate', 'low95', 'high95'], [r for o in out for r in o[0]])
    save('confirmatory_curves.csv', ['game', 'condition', 'updates_after_copy', 'mean', 'mean_low', 'mean_high', 'spread', 'spread_low', 'spread_high', 'fixed_share', 'fixed_low', 'fixed_high'], [r for o in out for r in o[1]])
    save('posthoc_bootstrap_seeds.csv', ['game', 'seed', 'matched_progress_low95'], pool(delayed(seed_check)(g, s) for g in ('space', 'snake') for s in range(1000, 1020)))
    rows = []
    for g in ('snake', 'seaquest', 'lava', 'space', 'breakout', 'dq_breakout', 'dq_snake'):
        z = np.load(X('v2', g + '.npz'))
        for k, t in ((1, '1/3'), (0, '1/6')):
            y, v = z['Y'][k], z['V'][k]
            if np.isfinite(y).all():
                lo, hi = e.interval(e.bootstrap(lambda i: e.fixed_share(y[i], v[i]), len(y)))
                rows.append([g, t, e.fixed_share(y, v), lo, hi, y.mean(), e.spread(y)])
    save('fixed_share_replication.csv', ['task', 'copied_at', 'fixed_share', 'low95', 'high95', 'mean_score', 'spread'], rows)
