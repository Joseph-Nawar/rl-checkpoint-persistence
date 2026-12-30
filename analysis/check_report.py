"""Check the numbers in report/report.md and README.md against the archived results.

1. Every generated table must appear in the report exactly.
2. Each sentence in PROSE must appear in a document, and its numbers must equal recomputed values.
3. The study's own analysis code and the separately written estimators must agree.
4. Every relative link and image must point to a file that exists.
"""
import glob, os, re, sys
import numpy as np
import estimators as e, tables as t

ROOT = t.ROOT
read = lambda *p: open(os.path.join(ROOT, *p), encoding='utf8').read()
report, readme = read('report', 'report.md'), read('README.md')
fails = count = 0


def check(label, ok):
    global fails, count
    count += 1; fails += not ok
    if not ok: print('FAIL', label)


def find(name, pattern, group=1):
    return re.search(pattern, t.text(name), re.S).group(group)


# 1. tables
for name, make in t.ALL.items(): check('table ' + name, make() in report)

# 2. prose: (document, sentence with {} for each number, values)
f = t.f2
F = {r['task']: r for r in t.rows('fixed_share_replication.csv') if r['copied_at'] == '1/3'}
F6 = {r['task']: r for r in t.rows('fixed_share_replication.csv') if r['copied_at'] == '1/6'}
ppo = [float(F[g]['fixed_share']) for g in ('snake', 'seaquest', 'lava', 'space', 'breakout')]
S = {g: [float(r['matched_progress_low95']) for r in t.rows('posthoc_bootstrap_seeds.csv') if r['game'] == g] for g in ('space', 'snake')}
curve = {(r['game'], r['condition'], r['updates_after_copy']): r for r in t.rows('confirmatory_curves.csv')}
C = t.C
sticky, small, tuned = (t.text('exploratory_' + n) for n in ('sticky', 'small', 'tuned'))
kill = lambda s, k: re.search(rf't={k}/6 fixed\s+(-?[\d.]+).*?loo\s+(-?[\d.]+|nan)', s)
start = re.findall(r't=\d fixed (-?[\d.]+) \[(-?[\d.]+),(-?[\d.]+)\]', t.text('exploratory_start_weights'))
corr = re.findall(r'r=(-?[\d.]+)', t.text('exploratory_start_weights'))
rule = [re.search(r'rule supports: frozen ([\d.]+)', t.text(f'audit_rule_test_{i}')).group(1) for i in range(6)]
pct = lambda x: f'{100 * float(x):.0f}'
level = lambda w: re.search(rf'level {w} of the way \([\d.]+\): (-?[\d.]+)', t.text('posthoc_snake')).group(1)
ranks = re.findall(r'accumulated rate (-?[\d.]+), with training time (-?[\d.]+)', t.text('accumulated_rate'))
fp = lambda g: f"{100 * float(re.search(r'false positive rate ([\d.]+)', t.text('posthoc_' + g)).group(1)):.1f}"
swap = re.search(r'breakout\s+actor weights\s+part ([\d.]+)\+-([\d.]+)', t.text('audit_swaps_and_coverage')).groups()
cover = [float(x) for x in re.findall(r'covers ([\d.]+)', t.text('audit_swaps_and_coverage'))]
val = t.text('persistence_design_validation')
het = [float(x) for x in re.findall(r"'([\d.e-]+)'", t.text('posthoc_heterogeneity'))[2:]]
snake = np.load(os.path.join(ROOT, 'experiments', 'v2', 'snake.npz'))
dqs, dqb = (np.load(os.path.join(ROOT, 'experiments', 'v2', n + '.npz')) for n in ('dq_snake', 'dq_breakout'))
qual = t.text('dqn_qualification')
Q = {g: re.search(g + r': median ([\d.]+) \(need ([\d.]+)\).*?untrained (\d+)/16.*?at cap ([\d.]+).*?spread ([\d.]+) vs eval error ([\d.]+)', qual, re.S).groups() for g in ('breakout', 'snake', 'seaquest')}

PROSE = [
    (report, '{}% to {}% of the final variance was already fixed', [pct(min(ppo)), pct(max(ppo))]),
    (readme, '{}% to {}% of the final variance between runs', [pct(min(ppo)), pct(max(ppo))]),
    (report, 'became {} points later in Breakout and {} in Snake', [f(C['breakout', 'slope_full'][0]), f(C['snake', 'slope_full'][0])]),
    (report, 'passed in only {} of {} bootstrap seeds', [sum(x > 0 for x in S['space']), len(S['space'])]),
    (readme, 'Space Invaders passed in only {} of {} repeats', [sum(x > 0 for x in S['space']), len(S['space'])]),
    (report, 'it passed in {} of 20 repeats, and Snake in {} of 20', [sum(x > 0 for x in S[g]) for g in ('space', 'snake')]),
    (report, 'The lower limit for Space Invaders was {}.', [f(C['space', 'matched_progress'][1], 4)]),
    (readme, 'rested on a margin of {},', [f(C['space', 'matched_progress'][1], 4)]),
    (report, '$F$ rose from {} at the start to {} at two thirds', [kill(small, 0).group(1), kill(small, 4).group(1)]),
    (report, 'A tuned version gave {} at one sixth of training and {} at one third', [kill(tuned, 1).group(1), kill(tuned, 2).group(1)]),
    (report, '| Start, weights only | {} [{}, {}] |', start[0]),
    (report, '| One sixth | {} [{}, {}] | {} |', [*start[1], kill(sticky, 1).group(2)]),
    (report, '| One third | {} [{}, {}] | {} |', [*start[2], kill(sticky, 2).group(2)]),
    (report, '(r = {} and {})', corr),
    (report, '(mean {}, standard deviation {} between runs)', [f(snake['Yp'].mean()), f(snake['Yp'].std(ddof=1))]),
    (report, 'only {} of its variance was fixed at one sixth', [f(F6['snake']['fixed_share'])]),
    (report, 'it was wrong in {}% (Snake curves) and {}% (Seaquest curves)', [pct(rule[1]), pct(rule[3])]),
    (report, 'in {}% of trials with Snake curves and 120 training runs', [pct(find('stage_b_false_support_snake', r'curved[^\n]*runs 120[^\n]*supports ([\d.]+)'))]),
    (report, 'gave F = {} instead of {}', [find('audit_snake_keys', r'returns all keys refreshed\s+F=([\d.]+)'), f(F['snake']['fixed_share'])]),
    (report, 'cover the truth {}% to {}% of the time', [f'{100 * min(cover) + .01:.0f}', f'{100 * max(cover) + .01:.0f}']),
    (report, '{} ± {} for Breakout actor weights', swap),
    (report, '$F$ was {} [{}, {}], below the required 0.40', [f(F['dq_breakout'][k]) for k in ('fixed_share', 'low95', 'high95')]),
    (report, 'With about {}% power at a true value of 0.50', [pct(find('audit_power', r'parents\s+40 .*?F=0\.5: ([\d.]+)'))]),
    (report, 'DQN scored {} against {} for PPO', [f(np.nanmean(dqs['Yp'])), f(snake['Yp'].mean())]),
    (report, '| {} against {}, pass | {} against {}, **fail** | {} against {}, pass |', [x for g in Q for x in Q[g][:2]]),
    (report, '| {}, pass | {}, pass | {}, pass |', [Q[g][2] for g in Q]),
    (report, '| {}%, pass | {}%, **fail** | {}%, pass |', [pct(Q[g][3]) for g in Q]),
    (report, '| {} against 1.14, **fail** | **fail** | {} against 0.29, pass |', [Q['breakout'][4], Q['seaquest'][4]]),
    (report, 'rank correlations {} against {}, and {} against {}', [*ranks[0], *ranks[1]]),
    (report, '({} against {}, from only four points)', ranks[2]),
    (report, 'wrongly declared positive {}% of the time', [f"{100 * float(re.search(r'keeps more spread. ([\d.]+)', val).group(1)):.1f}"]),
    (report, 'slope intervals covered the truth {}% of the time', [pct(re.search(r'true centre ([\d.]+)', val).group(1))]),
    (report, 'wrongly positive in {}% of simulations for Space Invaders and {}% for Snake', [fp('space'), fp('snake')]),
    (report, 'The estimate is {} at 40% of the way to the highest shared score, {} at 60% and {} at the top', [level(r'0\.4'), level(r'0\.6'), level(r'1\.0')]),
    (report, 'fixes just {}% of the variance by 320 updates', [pct(curve['snake', 'full', '320']['fixed_share'])]),
    (report, 'matched score in {} updates instead of {}', re.search(r'full (\d+), quarter (\d+)', t.text('posthoc_space')).groups()[::-1]),
    (report, 'p = {} proportional', [f(find('confirm', r'p values : \[np\.float64\([\d.]+\), np\.float64\(([\d.]+)\)'), 4)]),
    (report, 'Held in only {}% of resamples', [pct(find('persistence_ratios', r'lava_const.*?persists ([\d.]+) fades'))]),
]
for doc, sentence, values in PROSE:
    text = sentence.format(*values); check('sentence: ' + text, text in doc)
check('spread needed, DQN Breakout and Seaquest', [f(2 * np.load(os.path.join(ROOT, 'experiments', 'stageA', f'qual_{g}.npz'))['eps'][1].mean() ** .5) for g in ('breakout', 'seaquest')] == ['1.14', '0.29'])
check('H4 with any game left out, all p < 0.01', len(het) == 8 and max(het) < .01)
check('H4 absolute p < 0.00001', 'p values : [np.float64(0.0),' in t.text('confirm'))
check('decision rule returned develop', 'DECISION : develop' in t.text('confirm'))
check('confirmatory output identical to the archived run', t.text('confirm') == read('experiments', 'persistence', 'conf', 'analysis_output.txt'))
check('qualification output identical to the archived run', qual == read('experiments', 'stageA', 'qual_result.txt'))
check('Breakout positive at every matching level', all(float(x) > 0 for x in re.findall(r'level [\d.]+ of the way \([\d.]+\): -?[\d.]+ \[(-?[\d.]+)', t.text('posthoc_breakout'))))
check('audit estimators agree to four decimals', all(m.group(1, 2) == m.group(3, 4) for m in re.finditer(r'mine (\S+) (\S+) independent (\S+) (\S+)', t.text('audit_independent_estimators'))))
check('persistence hypotheses all supported', t.text('confirm').count(': True') == 5)

# 3. the study's code against the separate estimators
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'persistence'))
import confirm
for g in confirm.GAMES:
    y, q = (np.load(os.path.join(ROOT, 'experiments', 'persistence', 'conf', f'{g}_{a}.npz'))['Y'] for a in ('full', 'quarter'))
    mine = [e.persistence_slope(y[3], y[7]), e.proportional_slope(y[3], y[7]), e.matched_progress(y, q)]
    check(f'{g}: two implementations agree', np.allclose(mine, confirm.stats(y, q)[:3], rtol=1e-9))

# 4. links
for path in glob.glob(os.path.join(ROOT, '**', '*.md'), recursive=True):
    if any(p.startswith(('.venv', 'venv')) for p in os.path.relpath(path, ROOT).split(os.sep)): continue
    body = open(path, encoding='utf8').read()
    for link in re.findall(r'\]\(([^)\s]+)\)', body):
        if link.startswith(('http', 'mailto:')): continue
        file, _, anchor = link.partition('#'); target = os.path.normpath(os.path.join(os.path.dirname(path), file)) if file else path
        check(f'link {link} in {os.path.relpath(path, ROOT)}', os.path.exists(target))
        if anchor and os.path.exists(target) and target.endswith('.md'):
            slugs = [re.sub(r'[^\w\- ]', '', h.lower()).replace(' ', '-') for h in re.findall(r'^#+ (.*)$', open(target, encoding='utf8').read(), re.M)]
            check(f'anchor {link} in {os.path.relpath(path, ROOT)}', anchor in slugs)

print(f'{count - fails} of {count} checks passed'); sys.exit(fails > 0)
