"""Re-run every archived analysis script on the archived data. No agent is trained.

    python analysis/reproduce.py            # core analyses, about 1-2 minutes
    python analysis/reproduce.py --full     # also the slower audit simulations, tens of minutes

Output goes to analysis/outputs/<name>.txt. The scripts are the ones used in the study, unmodified.
"""
import argparse, glob, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'analysis', 'outputs')
SM = 'k_Breakout-MinAtar_'
PE = [f'pe_{n}.npz' for n in ('breakout_const', 'breakout_low', 'breakout_decay', 'lava_const', 'lava_decay', 'seaquest_const')]

# (output name, folder to run in, script and arguments)
CORE = [(f'replication_{g}', 'v2', ['analyse.py', f'{g}.npz']) for g in ('snake', 'seaquest', 'lava', 'space', 'breakout', 'dq_breakout', 'dq_snake')]
CORE += [
    ('persistence_exploratory', 'v2', ['persist_an.py', *PE]),
    ('persistence_ratios', 'v2', ['ratio_an.py']),
    ('lr_intervention_exploratory', 'v2', ['lr_an.py']),
    ('transplants_breakout', 'v2', ['swap_an.py', 'breakout']),
    ('transplants_seaquest', 'v2', ['swap_an.py', 'seaquest']),
    ('accumulated_rate', 'v2', ['clock.py']),
    ('discard', 'v2', ['cull.py']),
    *[(f'skill_{g}', 'v2', ['skill_an.py', g]) for g in ('snake', 'seaquest', 'space', 'breakout')],
    ('dqn_qualification', 'stageA', ['qual.py', 'breakout', 'snake', 'seaquest']),
    ('confirm', 'persistence', ['confirm.py', 'conf']),
    ('exploratory_slopes', 'persistence', ['beta.py']),
    ('exploratory_small', 'exploratory', ['kill.py', 'r_break_100.npz', 'r_break_200.npz']),
    ('exploratory_tuned', 'exploratory', ['kill.py', 'b_300.npz', 'b_400.npz']),
    ('exploratory_sticky', 'exploratory', ['kill.py', SM + '500.npz', SM + '600.npz']),
    ('exploratory_start_weights', 'exploratory', ['init_an.py']),
    ('exploratory_robustness', 'exploratory', ['rob.py', 'r_break_100.npz', 'r_break_200.npz']),
]
A = '../audit/'
FULL = [('audit_independent_estimators', 'v2', [A + 'a1.py']), ('audit_swaps_and_coverage', 'v2', [A + 'a4.py']), ('audit_snake_keys', 'v2', [A + 'a5.py'])]
FULL += [(f'audit_fitting_{g}_{"logs" if t else "returns"}', 'v2', [A + 'a2.py', g, str(t)]) for g, t in
         [(g, 0) for g in ('snake', 'seaquest', 'lava', 'space', 'breakout', 'dq_breakout')] + [(g, 1) for g in ('snake', 'seaquest', 'space', 'breakout')]]
FULL += [(f'audit_rule_test_{i}', 'v2', [A + 'a3.py', *a.split()]) for i, a in enumerate(
         ('snake linear .5 0', 'snake hard .5 0', 'seaquest linear .9 0', 'seaquest hard .9 0', 'seaquest linear .25 .65', 'snake linear .1 .4'))]
FULL += [(f'audit_more_runs_{g}_{t}', 'v2', [A + 'a6b.py', g, t]) for g in ('snake', 'breakout') for t in '01']
FULL += [('audit_power', 'v2', [A + 'power2.py']), ('stage_b_false_support_snake', 'stageA', ['fs.py', 'snake', '.5']), ('stage_b_false_support_breakout', 'stageA', ['fs.py', 'breakout', '.9']),
         ('stage_b_power', 'stageA', ['power3.py']), ('persistence_design_validation', 'persistence', ['valid.py']), ('posthoc_heterogeneity', 'persistence', ['post/het.py'])]
FULL += [(f'posthoc_{g}', 'persistence', ['post/robust.py', g]) for g in ('breakout', 'seaquest', 'space', 'snake')]


def run(job):
    name, folder, args = job
    t = time.time()
    r = subprocess.run([sys.executable, '-W', 'ignore', *args], cwd=os.path.join(ROOT, 'experiments', folder), capture_output=True, text=True,
                       env={**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONWARNINGS': 'ignore'})
    if r.returncode == 0:
        open(os.path.join(OUT, name + '.txt'), 'w').write(r.stdout)
    print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {name} ({time.time() - t:.0f}s)" + ('' if r.returncode == 0 else '\n' + r.stderr[-600:]), flush=True)
    return r.returncode == 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--full', action='store_true'); p.add_argument('--only-full', action='store_true'); p.add_argument('-j', type=int, default=None)
    a = p.parse_args(); os.makedirs(OUT, exist_ok=True); ok = []
    if not a.only_full:
        with ThreadPoolExecutor(a.j or max(1, (os.cpu_count() or 4) - 2)) as ex: ok += ex.map(run, CORE)
    if a.full or a.only_full:   # these start five worker processes each
        with ThreadPoolExecutor(a.j or 2) as ex: ok += ex.map(run, FULL)
    print(f'{sum(ok)} of {len(ok)} analyses finished'); sys.exit(not all(ok))
