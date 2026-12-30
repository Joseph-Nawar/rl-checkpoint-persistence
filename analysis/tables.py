"""Builds each results table in the report from results/*.csv and analysis/outputs/*.txt."""
import csv, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
text = lambda n: open(os.path.join(ROOT, 'analysis', 'outputs', n + '.txt')).read()
rows = lambda n: list(csv.DictReader(open(os.path.join(ROOT, 'results', n))))
GAMES = [('breakout', 'Breakout'), ('seaquest', 'Seaquest'), ('space', 'Space Invaders'), ('snake', 'Snake')]
NUM = r'\s*(-?[\d.]+) \[\s*(-?[\d.]+),\s*(-?[\d.]+)\]'


def f2(x, d=2):
    s = f'{float(x):.{d}f}'
    return s[1:] if float(s) == 0 and s[0] == '-' else s


def ci(t, d=2):
    return f'{f2(t[0], d)} [{f2(t[1], d)}, {f2(t[2], d)}]'


def table(head, body):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] + ['---:'] * (len(head) - 1)) + '|'] + ['| ' + ' | '.join(r) + ' |' for r in body])


def replication():
    out = []
    for g, n, role in (('snake', 'Snake', 'Decision'), ('seaquest', 'Seaquest', 'Decision'), ('lava', 'Lava Crossing', 'Decision'), ('space', 'Space Invaders', 'Supplementary'), ('breakout', 'Breakout', 'Retest'), ('dq_breakout', 'Breakout (DQN)', 'Extension')):
        t = text('replication_' + g); m = re.search(r't=1/3 returns\s+F=' + NUM + r'\s+V=' + NUM + r'\s+H=' + NUM + r'.*SUPPORTS=(\w+)', t).groups()
        logs = re.search(r't=1/3 all logs.*?H=' + NUM, t).group(1)
        out.append([n, role, ci(m[:3]), ci(m[3:6]), ci(m[6:9]), f2(logs), 'Yes' if m[9] == 'True' else 'No'])
    return table(['Task', 'Role', 'Fixed, F', 'Predicted, V', 'Gap, H', 'H with logs', 'Meets rule'], out)


def transplants():
    P = [('actor weights', 'Actor weights'), ('actor weights+Adam', 'Actor weights and optimiser state'), ('actor Adam only', 'Actor optimiser state only'), ('critic weights+Adam', 'Critic weights and optimiser state'), ('game state only', 'Game state only')]
    out = []
    for k, n in P:
        r = [n]
        for g in ('breakout', 'seaquest'):
            m = re.search(re.escape(k) + r'\s+donor of part' + NUM + r'\s+donor of rest' + NUM, text('transplants_' + g)).groups(); r += [ci(m[:3]), ci(m[3:])]
        out.append(r)
    return table(['Part moved', 'Breakout: part donor', 'Breakout: rest donor', 'Seaquest: part donor', 'Seaquest: rest donor'], out)


def exploratory_persistence():
    N = {'breakout_const': 'Breakout, constant', 'breakout_low': 'Breakout, quarter rate', 'breakout_decay': 'Breakout, decay over 3x', 'lava_const': 'Lava Crossing, constant', 'lava_decay': 'Lava Crossing, decay over 3x', 'seaquest_const': 'Seaquest, constant'}
    t, sl, out = text('persistence_exploratory'), text('exploratory_slopes'), []
    for k, n in N.items():
        b = t.split(f'pe_{k}.npz')[1]; F = re.findall(r'[123]x mean=.*? F=' + NUM, b)[:3]; sd = re.search(r'sd ([\d.]+)', b.split('ratio 3x/1x')[1]).group(1)
        m = re.search(k + r' slope ([\d.]+) \[([\d.]+),([\d.]+)\] \| proportional slope ([\d.]+) \[([\d.]+),([\d.]+)\]', sl)
        out.append([n, f2(F[0][0]), ci(F[2]), sd, ci(m.groups()[:3]) if m else 'not computed', ci(m.groups()[3:]) if m else 'not computed'])
    return table(['Task and later schedule', 'F at 1x', 'F at 3x', 'Spread ratio, 3x/1x', 'Slope', 'Proportional slope'], out)


C = {(r['game'], r['statistic']): (r['estimate'], r['low95'], r['high95']) for r in rows('confirmatory.csv')}


def confirm_slopes():
    return table(['Game', 'Slope, full rate', 'Proportional slope, full rate', 'Slope, quarter rate', 'Proportional slope, quarter rate'],
                 [[n] + [ci(C[g, s]) for s in ('slope_full', 'proportional_slope_full', 'slope_quarter', 'proportional_slope_quarter')] for g, n in GAMES])


def confirm_rate():
    return table(['Game', 'Equal average score (primary)', 'Equal accumulated rate', 'Equal duration, 320 updates'],
                 [[n] + [ci(C[g, s], 3) for s in ('matched_progress', 'equal_accumulated_rate', 'equal_duration_320')] for g, n in GAMES])


def confirm_shares():
    R = {(r['game'], r['condition'], int(r['updates_after_copy'])): r for r in rows('confirmatory_curves.csv')}; out = []
    for g, n in GAMES:
        k = lambda a, t, c, d=2: f2(R[g, a, t][c], d)
        out.append([n] + [f"{k('full', t, 'mean', 1)} / {k('quarter', t, 'mean', 1)}" for t in (80, 320)] + [f"{k('full', t, 'spread')} / {k('quarter', t, 'spread')}" for t in (80, 320)] + [f"{k('full', t, 'fixed_share')} / {k('quarter', t, 'fixed_share')}" for t in (80, 320)])
    return table(['Game', 'Mean, 80', 'Mean, 320', 'Spread, 80', 'Spread, 320', 'F, 80', 'F, 320'], out)


def tuning():
    import numpy as np
    out = []
    for gr in (1, 2):
        for lr, l in (('1e-4', '0.0001'), ('2.5e-4', '0.00025'), ('5e-4', '0.0005'), ('1e-3', '0.001')):
            out.append([f'{l}, {gr}'] + [f2(np.median(np.load(os.path.join(ROOT, 'experiments/stageA', f'tune_{g}_{lr}_{gr}.npz'))['eps'][0])) for g in ('breakout', 'snake', 'seaquest')])
    return table(['Learning rate, gradient steps', 'Breakout', 'Snake', 'Seaquest'], out)


def more_runs():
    out = []
    for g, n in (('snake', 'Snake'), ('breakout', 'Breakout')):
        F = float(re.search(r't=1/3 returns\s+F=' + NUM, text('replication_' + g)).group(1))
        for t, i in ((0, 'returns'), (1, 'returns and logs')):
            s = text(f'audit_more_runs_{g}_{t}'); H = dict(re.findall(r'runs\s+(\d+) H=([\d.]+)', s)); m = re.search(r'V=\s*([\d.]+) H=\s*([\d.]+) \[\s*([\d.]+),\s*([\d.]+)\] meets criteria (\w+)', s).groups()
            o = re.search(r't=1/3 ' + ('all logs' if t else 'returns') + r'.*?H=\s*([\d.]+)', text('replication_' + g)).group(1)
            out.append([f'{n}, {i}', o, f2(H['240']), f2(H['480']), ci(m[1:4]), m[0], 'Yes' if m[4] == 'True' else 'No'])
    return table(['Task and inputs', 'H, original 120', 'H, 240', 'H, 480', 'H, 600', 'V, 600', 'Meets rule at 600'], out)


ALL = dict(replication=replication, transplants=transplants, exploratory_persistence=exploratory_persistence, confirm_slopes=confirm_slopes, confirm_rate=confirm_rate, confirm_shares=confirm_shares, tuning=tuning, more_runs=more_runs)
if __name__ == '__main__':
    for n, f in ALL.items(): print(f'\n## {n}\n' + f())
