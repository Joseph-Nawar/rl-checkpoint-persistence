"""Draw every figure in the report from results/*.csv and analysis/outputs/*.txt."""
import csv, os, re
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE, INK, GREY, GRID, AXIS = '#257de0', '#f47230', '#191919', '#666666', '#e7e7e7', '#c2c2c2'
GAMES = [('breakout', 'Breakout'), ('seaquest', 'Seaquest'), ('space', 'Space Invaders'), ('snake', 'Snake')]
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 8.5, 'axes.edgecolor': AXIS, 'axes.linewidth': .8, 'axes.labelcolor': GREY,
                     'xtick.color': GREY, 'ytick.color': GREY, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'figure.dpi': 110, 'svg.hashsalt': 'fixed', 'axes.axisbelow': True})
rows = lambda name: list(csv.DictReader(open(os.path.join(ROOT, 'results', name))))
text = lambda name: open(os.path.join(ROOT, 'analysis', 'outputs', name + '.txt')).read()
C = {(r['game'], r['statistic']): tuple(float(r[k]) for k in ('estimate', 'low95', 'high95')) for r in rows('confirmatory.csv')}


def save(fig, name):
    fig.savefig(os.path.join(ROOT, 'figures', name + '.png'), dpi=220, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(ROOT, 'figures', name + '.svg'), bbox_inches='tight', facecolor='white', metadata={'Date': None})
    plt.close(fig); print('figure', name)


def dot(ax, y, est, colour, **k):
    m, lo, hi = est
    ax.plot([lo, hi], [y, y], color=colour, lw=2, solid_capstyle='round', zorder=3)
    ax.plot(m, y, 'o', ms=8, mfc=colour, mec='white', mew=1.5, zorder=4, **k)


def reference(ax, x, label, y=-.72, ha='left'):
    ax.axvline(x, color=GREY, lw=1.2, dashes=(5, 3), zorder=1); ax.text(x, y, (' ' if ha == 'left' else '') + label + (' ' if ha == 'right' else ''), color=GREY, fontsize=7.5, va='center', ha=ha)


def game_axis(ax, labels=True, pad=.95):
    ax.set_ylim(3.6, -pad); ax.set_yticks(range(4), [n for _, n in GAMES] if labels else []); ax.tick_params(axis='y', length=0, labelcolor=INK); ax.spines['left'].set_visible(False); ax.grid(axis='x', color=GRID, lw=.8)


def slopes():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    for k, (ax, s, t) in enumerate(zip(axs, ('slope_full', 'proportional_slope_full'), ('Lead in points', 'Lead relative to average score'))):
        for y, (g, _) in enumerate(GAMES):
            dot(ax, y, C[g, s], BLUE); ax.text(C[g, s][0], y - .28, f'{C[g, s][0]:.2f}', ha='center', fontsize=8, zorder=5, bbox=dict(fc='white', ec='none', pad=.8))
        ax.set_xscale('log'); ax.set_xlim(.13, 7); ax.xaxis.set_major_locator(FixedLocator([.25, .5, 1, 2, 4])); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        reference(ax, 1, 'lead kept (1)'); game_axis(ax, k == 0); ax.set_title(t); ax.set_xlabel('Later lead per unit of early lead (log scale)')
    fig.tight_layout(w_pad=2); save(fig, 'fig1_persistence_by_game')


def design():
    fig, ax = plt.subplots(figsize=(7.2, 2.75)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis('off')
    ys = [31, 20, 9]
    for i, y in enumerate(ys):
        ax.plot([6, 30], [y, y], color=INK, lw=2, solid_capstyle='round'); ax.text(5, y, f'Parent {i + 1}' if i < 2 else 'Parent n', ha='right', va='center', fontsize=8)
        ax.plot(30, y, 'o', ms=9, mfc=INK, mec='white', mew=1.5, zorder=5)
        for c, off in ((BLUE, 2.4), (ORANGE, -2.4)):
            for j in (-1, 0, 1):
                e = y + off + j * 1.25; ax.plot([30, 36, 74], [y, e, e], color=c, lw=1.5, solid_joinstyle='round'); ax.plot(74, e, 'o', ms=4, color=c)
    ax.text(18, 38, 'Ordinary training\n40 updates', ha='center', va='center', fontsize=8, color=GREY); ax.text(30, 1.6, 'exact copy of\nthe full state', ha='center', va='center', fontsize=8, color=GREY)
    ax.text(54, 38, 'Copies continue for 320 updates\nwith fresh, matched randomness', ha='center', va='center', fontsize=8, color=GREY)
    ax.annotate('', (79, 34.6), (79, 5.2), arrowprops=dict(arrowstyle='<->', color=GREY, lw=1.2)); ax.text(80.5, 20, 'Between parents:\nfixed at the copy\n\nWithin a parent:\ndecided later', va='center', fontsize=8)
    ax.plot([62, 65], [1.8, 1.8], color=BLUE, lw=2.5); ax.text(66, 1.8, 'full rate', va='center', fontsize=8); ax.plot([80, 83], [1.8, 1.8], color=ORANGE, lw=2.5); ax.text(84, 1.8, 'quarter rate', va='center', fontsize=8)
    save(fig, 'fig2_checkpoint_branching')


def trajectories():
    R = rows('confirmatory_curves.csv'); fig, axs = plt.subplots(3, 4, figsize=(7.4, 5.2), sharex=True)
    for c, (g, n) in enumerate(GAMES):
        for r, (k, lab) in enumerate((('mean', 'Average score'), ('spread', 'Spread between\nparents (SD)'), ('fixed', 'Fixed share F'))):
            ax = axs[r, c]
            for arm, col in (('full', BLUE), ('quarter', ORANGE)):
                q = [x for x in R if x['game'] == g and x['condition'] == arm]; t = [int(x['updates_after_copy']) for x in q]
                key = 'fixed_share' if k == 'fixed' else k; f = lambda s: [float(x[s]) for x in q]
                ax.fill_between(t, f(k + '_low'), f(k + '_high'), color=col, alpha=.13, lw=0); ax.plot(t, f(key), color=col, lw=2, solid_capstyle='round', label={'full': 'Full rate', 'quarter': 'Quarter rate'}[arm])
            ax.set_ylim(0, None if r < 2 else 1.08); ax.grid(axis='y', color=GRID, lw=.8); ax.yaxis.set_major_locator(MaxNLocator(4)); ax.set_xticks([0, 80, 200, 320])
            if r == 0: ax.set_title(n)
            if c == 0: ax.set_ylabel(lab)
    fig.supxlabel('Updates after copying (the original budget ends at 80)', fontsize=8.5, color=GREY, y=.03); fig.tight_layout(h_pad=.8, w_pad=.6)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.5, 1.045)); save(fig, 'fig3_training_after_copying')


def learning_rate():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.75), gridspec_kw=dict(width_ratios=[1, 1, .95]))
    for k, (ax, s, t) in enumerate(zip(axs, ('matched_progress', 'equal_accumulated_rate'), ('a  Equal average score', 'b  Equal accumulated rate'))):
        for y, (g, _) in enumerate(GAMES): dot(ax, y, C[g, s], ORANGE)
        reference(ax, 0, 'no difference'); game_axis(ax, k == 0); ax.set_xlim(-.13, .2); ax.set_title(t); ax.set_xlabel('Extra relative spread,\nquarter minus full rate')
    ax = axs[2]; S = rows('posthoc_bootstrap_seeds.csv')
    for y, (g, n) in enumerate(GAMES[2:]):
        v = np.sort([float(r['matched_progress_low95']) for r in S if r['game'] == g]) * 1000; off = np.linspace(-.24, .24, len(v))
        ax.scatter(v, y + off, s=20, c=[ORANGE if x > 0 else 'white' for x in v], edgecolors=ORANGE, linewidths=1.1, zorder=3); ax.text(1.0, y - .38, f'{n}: {(v > 0).sum()} of 20 pass', ha='right', fontsize=7.8, transform=ax.get_yaxis_transform(), zorder=5, bbox=dict(fc='white', ec='none', pad=.8))
    ax.set_xlim(-1, 7.6)
    reference(ax, 0, 'pass if above', y=1.52); ax.set_ylim(1.62, -.62); ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.grid(axis='x', color=GRID, lw=.8); ax.set_title('c  Fragility of panel a'); ax.set_xlabel('Lower 95% limit (thousandths),\n20 bootstrap seeds')
    fig.tight_layout(w_pad=1.2); save(fig, 'fig4_learning_rate')


def replication():
    T = [('snake', 'Snake', 'decision'), ('seaquest', 'Seaquest', 'decision'), ('lava', 'Lava Crossing', 'decision'), ('space', 'Space Invaders', 'supplementary'), ('breakout', 'Breakout', 'retest'), ('dq_breakout', 'Breakout, DQN', 'extension')]
    fig, ax = plt.subplots(figsize=(6.6, 3.1)); num = r'\s*(-?[\d.]+) \[\s*(-?[\d.]+),\s*(-?[\d.]+)\]'
    for y, (g, n, role) in enumerate(T):
        m = re.search(r't=1/3 returns\s+F=' + num + r'\s+V=' + num, text('replication_' + g)); v = [float(x) for x in m.groups()]
        dot(ax, y - .15, v[:3], BLUE, label='Fixed at the copy (F)' if y == 0 else None); dot(ax, y + .17, v[3:], ORANGE, label='Predicted from the return curve (V)' if y == 0 else None)
    ax.set_yticks(range(6), [f'{n}\n({r})' for _, n, r in T]); ax.tick_params(axis='y', length=0, labelcolor=INK, labelsize=8); ax.spines['left'].set_visible(False); ax.set_ylim(5.6, -.95); ax.set_xlim(-.42, 1.05); ax.grid(axis='x', color=GRID, lw=.8)
    reference(ax, .4, 'F must exceed 0.40'); ax.set_xlabel('Share of the final variance between copies'); ax.legend(loc='upper center', bbox_to_anchor=(.4, 1.14), ncol=2, frameon=False); fig.tight_layout(); save(fig, 'fig5_replication')


def transplants():
    P = [('actor weights', 'Actor weights'), ('actor weights+Adam', 'Actor weights and optimiser state'), ('actor Adam only', 'Actor optimiser state only'), ('critic weights+Adam', 'Critic weights and optimiser state'), ('game state only', 'Game state only')]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True); num = r'\s*(-?[\d.]+) \[\s*(-?[\d.]+),\s*(-?[\d.]+)\]'
    for k, (ax, g, n) in enumerate(zip(axs, ('breakout', 'seaquest'), ('Breakout', 'Seaquest'))):
        for y, (key, _) in enumerate(P):
            v = [float(x) for x in re.search(re.escape(key) + r'\s+donor of part' + num + r'\s+donor of rest' + num, text('transplants_' + g)).groups()]
            dot(ax, y - .15, v[:3], BLUE, label='Donor of the named part' if y == 0 else None); dot(ax, y + .17, v[3:], ORANGE, label='Donor of everything else' if y == 0 else None)
        ax.set_yticks(range(5), [l for _, l in P] if k == 0 else []); ax.tick_params(axis='y', length=0, labelcolor=INK); ax.spines['left'].set_visible(False); ax.set_ylim(4.55, -.5); ax.grid(axis='x', color=GRID, lw=.8); ax.set_title(n); ax.set_xlabel("Weight of the donor's outcome")
    fig.tight_layout(w_pad=1.5); fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.6, 1.08)); save(fig, 'fig6_transplants')


def predictors():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    for k, (ax, g, n) in enumerate(zip(axs, ('snake', 'breakout'), ('a  Snake', 'b  Breakout'))):
        for t, col, lab in ((0, BLUE, 'Returns only'), (1, ORANGE, 'Returns and routine logs')):
            r = re.findall(r'runs\s+(\d+) H=([\d.]+)', text(f'audit_more_runs_{g}_{t}')); ax.plot([int(a) for a, _ in r], [float(b) for _, b in r], '-o', color=col, lw=2, ms=7, mec='white', mew=1.3, label=lab)
        ax.set_ylim(0, .6); ax.set_xlim(60, 660); ax.set_xticks([120, 240, 480, 600]); ax.grid(axis='y', color=GRID, lw=.8); ax.set_title(n); ax.set_xlabel('Training runs for the predictor')
        if k == 0: ax.set_ylabel('Prediction gap H')
    ax = axs[2]; n_ = [120, 320, 640]
    for g, col, lab in (('snake', INK, 'Snake curves'), ('breakout', GREY, 'Breakout curves')):
        r = re.findall(r'complicated.*?training runs (\d+).*?false supports ([\d.]+)', text('stage_b_false_support_' + g)); ax.plot([int(a) for a, _ in r], [100 * float(b) for _, b in r], '-o', color=col, lw=2, ms=7, mec='white', mew=1.3); ax.text(*((145, 76, lab) if g == 'snake' else (665, 14, lab)), fontsize=7.8, ha='left' if g == 'snake' else 'right')
    ax.set_ylim(0, 90); ax.set_xticks(n_); ax.set_xlim(60, 700); ax.grid(axis='y', color=GRID, lw=.8); ax.set_title('c  Simulated, true H = 0'); ax.set_xlabel('Training runs for the predictor'); ax.set_ylabel('Wrong "supports" (%)')
    fig.tight_layout(w_pad=1.2); fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(.35, 1.09)); save(fig, 'fig7_predictor_limits')


if __name__ == '__main__':
    os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
    for f in (slopes, design, trajectories, learning_rate, replication, transplants, predictors): f()
