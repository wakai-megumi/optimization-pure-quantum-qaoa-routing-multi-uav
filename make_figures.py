"""
Generates all result figures (vector PDF + PNG preview) from the numbers already in the manuscript / tables.
Run:  python make_figures.py   (needs numpy, matplotlib; the baseline tables are read from gen_tables.py)
Output: ./figs/*.pdf, ./figs/*.png
"""
import io, contextlib, os, math
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

with contextlib.redirect_stdout(io.StringIO()):
    import gen_tables as G        # baseline per-instance, warm-start and depth data (typed from the run tables)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs')
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 7, 'axes.labelsize': 7.5, 'axes.titlesize': 8, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.3, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.dpi': 120, 'savefig.dpi': 300, 'axes.grid': False,
})

C = dict(Standard='#0072B2', CVaR='#CC79A7', **{'WS_eps1e-4': '#00574B', 'WS_eps0.1': '#009E73', 'WS_eps0.25': '#8FD6BF'},
         SA='#E69F00', RRLS='#D55E00', **{'Relax-round': '#777777'}, Greedy='#222222', Uniform='#BBBBBB')
LAB = {'Standard': 'Standard', 'CVaR': 'CVaR', 'WS_eps1e-4': r'WS $\varepsilon{=}10^{-4}$', 'WS_eps0.1': r'WS $\varepsilon{=}0.1$',
       'WS_eps0.25': r'WS $\varepsilon{=}0.25$', 'SA': 'SA', 'RRLS': 'RRLS', 'Relax-round': 'Relax-round',
       'Greedy': 'Greedy', 'Uniform': 'Uniform'}
QAOA = ['Standard', 'CVaR', 'WS_eps1e-4', 'WS_eps0.1', 'WS_eps0.25']
ALLM = QAOA + ['Greedy', 'SA', 'RRLS', 'Relax-round', 'Uniform']
INST = [f'S{i:02d}' for i in range(1, 13)] + [f'D{i:02d}' for i in range(1, 14)]
QUBITS = G.QUBITS

def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight')
    plt.close(fig)

def panel(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')

# ---- per-instance lookup
PER = {}
for inst, m, f in G.per:
    PER[(inst, m)] = [None if x == '-' else float(x) for x in f]
def per(inst, m, k):
    r = PER.get((inst, m)); return np.nan if r is None or r[k] is None else r[k]
K = dict(seeds=0, rho=1, std=2, reached=3, feas=4, best=5, rr=6, ctrl=7, ctrlR=8, eb=9, ea=10, rt=11)

# =====================================================================================
# F1  layer effect: optimized vs no-layer control  + <H> reduction
# =====================================================================================
def fig_layer_effect():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.5), constrained_layout=True)
    axs = axs.ravel()
    for k, m in enumerate(QAOA):
        ax = axs[k]
        xs = np.array([per(i, m, K['ctrl']) for i in INST]); ys = np.array([per(i, m, K['rho']) for i in INST])
        fam = np.array([i[0] for i in INST])
        for fm, mk in (('S', 's'), ('D', 'o')):
            sel = fam == fm
            ax.scatter(xs[sel], ys[sel], s=14, marker=mk, color=C[m], edgecolor='k', linewidth=0.3, alpha=0.9,
                       label='family S' if fm == 'S' else 'family D')
        # energy-binding instances: ring
        for i, nm in enumerate(INST):
            if nm in ('S07', 'S08', 'S09', 'S10'):
                ax.scatter(xs[i], ys[i], s=48, facecolor='none', edgecolor='#B22222', linewidth=0.7)
        ax.plot([0, 1.02], [0, 1.02], color='0.35', lw=0.6, ls='--')
        above = int(np.sum(ys > xs + 2e-3)); below = int(np.sum(ys < xs - 2e-3)); eq = 25 - above - below
        ax.text(0.03, 0.97, f'above {above} | equal {eq} | below {below}', transform=ax.transAxes, va='top', fontsize=6.2)
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_aspect('equal')
        ax.set_xlabel(r'no-layer control $\rho_{\mathrm{QUBO}}$'); ax.set_ylabel(r'optimized $\rho_{\mathrm{QUBO}}$')
        ax.set_title(LAB[m]); panel(ax, 'abcde'[k])
        if k == 0: ax.legend(loc='lower right', frameon=False, handletextpad=0.2)
    ax = axs[5]
    data = []
    for m in QAOA:
        red = [100 * (per(i, m, K['eb']) - per(i, m, K['ea'])) / per(i, m, K['eb']) for i in INST]
        data.append(red)
    rng = np.random.default_rng(3)
    for j, (m, red) in enumerate(zip(QAOA, data)):
        ax.scatter(j + rng.uniform(-0.17, 0.17, len(red)), red, s=7, color=C[m], edgecolor='none', alpha=0.85)
        ax.hlines(np.median(red), j - 0.3, j + 0.3, color='k', lw=1.0)
    ax.axhline(0, color='0.4', lw=0.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(['Std', 'CVaR', r'WS$10^{-4}$', 'WS0.1', 'WS0.25'], rotation=30, ha='right')
    ax.set_ylabel(r'reduction of $\langle H\rangle$ by optimization (%)'); ax.set_title('Energy reduction'); panel(ax, 'f')
    fig.suptitle('Open red rings: energy-binding instances S07--S10. Dashed line: optimized = control.', fontsize=6.3, y=-0.02)
    save(fig, 'fig_layer_effect')

# =====================================================================================
# F2  method x instance heatmaps
# =====================================================================================
def fig_method_heatmap():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 6.4), constrained_layout=True)
    for ax, key, title in ((axs[0], 'rho', r'$\rho_{\mathrm{QUBO}}$ (mean over seeds)'), (axs[1], 'reached', 'reached_opt (fraction of runs)')):
        M = np.array([[per(i, m, K[key]) for m in ALLM] for i in INST])
        im = ax.imshow(M, cmap='YlGnBu', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(ALLM))); ax.set_xticklabels([LAB[m].replace(r'$\varepsilon{=}', r'$\varepsilon{=}') for m in ALLM], rotation=55, ha='right')
        ax.set_yticks(range(len(INST))); ax.set_yticklabels(INST)
        ax.axvline(4.5, color='k', lw=0.8); ax.axhline(11.5, color='k', lw=0.8)
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                v = M[r, c]
                if np.isnan(v): ax.text(c, r, '–', ha='center', va='center', fontsize=5, color='0.4'); continue
                ax.text(c, r, f'{v:.2f}'.lstrip('0') if v < 1 else '1', ha='center', va='center', fontsize=4.6,
                        color='white' if v > 0.55 else 'k')
        ax.add_patch(plt.Rectangle((-0.5, 5.5), len(ALLM), 4, fill=False, ec='#B22222', lw=1.0))
        ax.set_title(title)
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0)
    panel(axs[0], 'a'); panel(axs[1], 'b')
    fig.colorbar(im, ax=axs, shrink=0.5, pad=0.01, label='value')
    fig.text(0.5, -0.01, 'Red frame: energy-binding instances S07--S10 (baseline QUBO minimizer infeasible). Vertical line: QAOA variants | classical references.',
             ha='center', fontsize=6.3)
    save(fig, 'fig_method_heatmap')

# =====================================================================================
# F3  depth (p=1..5 on 13 instances; p up to 20 on all 25)
# =====================================================================================
HIGHP = dict(p=[1, 2, 4, 6, 8, 12, 16, 20],
             Standard=[.080, .040, .093, .133, .147, .107, .040, .053],
             CVaR=[.173, .160, .160, .267, .307, .200, .067, .080],
             WS_eps0_1=[.720, .720, .600, .493, .227, .107, .120, .067])
def fig_depth():
    insts = sorted({r['inst'] for r in G.depth})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    mm = [('Standard', 'Standard'), ('CVaR', 'CVaR'), ('WS_eps0.1', 'WS_eps0.1')]
    ax = axs[0]
    for key, m in mm:
        ys = [np.mean([float(r['reached']) for r in G.depth if r['method'] == key and r['p'] == p]) for p in range(1, 6)]
        ax.plot(range(1, 6), ys, '-o', color=C[m], ms=3.5, lw=1.2, label=LAB[m])
    ax.set_xlabel('circuit depth $p$'); ax.set_ylabel(r'reached_opt'); ax.set_ylim(0, 1.0); ax.set_xticks(range(1, 6))
    ax.set_title('13 instances, 2 seeds'); ax.legend(frameon=False, loc='center right'); panel(ax, 'a')
    ax = axs[1]
    for i in insts:
        ys = [float([r for r in G.depth if r['method'] == 'WS_eps0.1' and r['inst'] == i and r['p'] == p][0]['feas']) for p in range(1, 6)]
        ax.plot(range(1, 6), ys, color='0.75', lw=0.6)
    ys = [np.mean([float(r['feas']) for r in G.depth if r['method'] == 'WS_eps0.1' and r['p'] == p]) for p in range(1, 6)]
    ax.plot(range(1, 6), ys, '-o', color=C['WS_eps0.1'], ms=3.5, lw=1.4, label='mean')
    ax.set_xlabel('circuit depth $p$'); ax.set_ylabel('feasible-shot rate'); ax.set_xticks(range(1, 6))
    ax.set_title(r'WS $\varepsilon{=}0.1$ (grey: instances)'); panel(ax, 'b')
    ax = axs[2]
    x = np.arange(len(HIGHP['p']))
    for key, m in (('Standard', 'Standard'), ('CVaR', 'CVaR'), ('WS_eps0_1', 'WS_eps0.1')):
        ax.plot(x, HIGHP[key], '-o', color=C[m], ms=3.2, lw=1.2, label=LAB[m])
    ax.axhline(0.848, color=C['RRLS'], lw=0.9, ls='--'); ax.text(7.1, 0.86, 'RRLS 0.848', color=C['RRLS'], ha='right', fontsize=6)
    ax.axhline(0.720, color=C['Relax-round'], lw=0.9, ls='--'); ax.text(7.1, 0.64, 'Relax-round 0.720', color='0.35', ha='right', fontsize=6)
    ax.axhline(0.016, color='k', lw=0.6, ls=':'); ax.text(7.1, 0.035, 'control 0.016', color='k', ha='right', fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(HIGHP['p']); ax.set_xlabel('circuit depth $p$'); ax.set_ylabel('reached_opt'); ax.set_ylim(0, 1.0)
    ax.set_title('25 instances, 3 seeds (resolution 0.013)'); panel(ax, 'c')
    save(fig, 'fig_depth')

# =====================================================================================
# F4  warm-start diagnostics
# =====================================================================================
def fig_ws_diagnostics():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    # (a) distance of each gamma_beta entry to the nearest multiple of pi
    ax = axs[0]
    rng = np.random.default_rng(1)
    names = [r'entry 1', 'entry 2', 'entry 3', 'entry 4']
    for j in range(4):
        d = [abs(float(r['gb'][j]) - round(float(r['gb'][j]) / math.pi) * math.pi) for r in G.ws]
        ax.scatter(j + rng.uniform(-0.2, 0.2, len(d)), d, s=5, color='#0072B2' if j < 2 else '#D55E00', alpha=0.7, edgecolor='none')
        ax.hlines(np.median(d), j - 0.32, j + 0.32, color='k', lw=1)
    ax.axhline(math.pi / 4, color='0.5', ls='--', lw=0.6); ax.text(3.45, math.pi / 4 + 0.03, 'random: mean $\\pi/4$', ha='right', fontsize=6, color='0.4')
    ax.set_xticks(range(4)); ax.set_xticklabels(names, rotation=20, ha='right'); ax.set_ylim(-0.02, math.pi / 2 + 0.05)
    ax.set_ylabel(r'distance to nearest $k\pi$ (rad)'); ax.set_title(r'\texttt{gamma\_beta}, 75 warm-start runs'.replace(r'\texttt{gamma\_beta}', 'gamma_beta')); panel(ax, 'a')
    # (b) <H> first / before / after
    ax = axs[1]
    VAR = ['WS_eps1e-4', 'WS_eps0.1', 'WS_eps0.25']
    for j, v in enumerate(VAR):
        rows = [r for r in G.ws if r['var'] == v]
        first = [float(r['first']) / float(r['eb']) for r in rows]; after = [float(r['ea']) / float(r['eb']) for r in rows]
        ax.scatter(j - 0.18 + rng.uniform(-0.09, 0.09, len(rows)), first, s=5, color='#E69F00', edgecolor='none', alpha=0.8,
                   label='first COBYLA evaluation' if j == 0 else None)
        ax.scatter(j + 0.18 + rng.uniform(-0.09, 0.09, len(rows)), after, s=5, color=C[v], edgecolor='none', alpha=0.9,
                   label='after optimization' if j == 0 else None)
    ax.axhline(1, color='k', lw=0.7); ax.set_yscale('log')
    ax.set_xticks(range(3)); ax.set_xticklabels([r'$10^{-4}$', '0.1', '0.25']); ax.set_xlabel(r'warm-start $\varepsilon$')
    ax.set_ylabel(r'$\langle H\rangle\,/\,\langle H\rangle_{\mathrm{no\ layer}}$'); ax.set_title('Optimizer trajectory'); ax.legend(frameon=False, loc='upper left')
    panel(ax, 'b')
    # (c) Pmax before/after
    ax = axs[2]
    for v in VAR:
        rows = [r for r in G.ws if r['var'] == v]
        ax.scatter([float(r['Pb']) for r in rows], [float(r['Pa']) for r in rows], s=8, color=C[v], edgecolor='k', linewidth=0.25, label=LAB[v], alpha=0.9)
    ax.plot([0.003, 1.05], [0.003, 1.05], color='0.4', ls='--', lw=0.6)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.003, 1.2); ax.set_ylim(0.003, 1.2)
    ax.set_xlabel(r'$P_{\max}$ before'); ax.set_ylabel(r'$P_{\max}$ after'); ax.set_title('Concentration of the output state')
    ax.legend(frameon=False, loc='lower right'); panel(ax, 'c')
    save(fig, 'fig_ws_diagnostics')

# =====================================================================================
# F5  runtime vs number of qubits
# =====================================================================================
def fig_runtime():
    fig, ax = plt.subplots(figsize=(3.5, 2.7), constrained_layout=True)
    for m, mk in (('Standard', 'o'), ('CVaR', '^'), ('WS_eps0.1', 's'), ('SA', 'x')):
        xs = [QUBITS[i] for i in INST if not np.isnan(per(i, m, K['rt']))]
        ys = [per(i, m, K['rt']) for i in INST if not np.isnan(per(i, m, K['rt']))]
        jit = np.random.default_rng(5).uniform(-0.12, 0.12, len(xs))
        ax.scatter(np.array(xs) + jit, ys, s=9, marker=mk, color=C[m], alpha=0.8, label=LAB[m], edgecolor='none' if mk != 'x' else None)
    n = np.array([14, 19]); ax.plot(n, 1.2 * 2.0 ** (n - 14), color='k', lw=0.8, ls='--'); ax.text(16.1, 8.5, r'$\propto 2^{n}$', fontsize=7, rotation=33)
    ax.set_yscale('log'); ax.set_xlabel('qubits $n$'); ax.set_ylabel('wall time per seed (s)'); ax.legend(frameon=False, loc='upper left', ncol=2)
    ax.set_xticks(range(14, 20))
    save(fig, 'fig_runtime')

# =====================================================================================
# F6  hard-regime family H
# =====================================================================================
HARD = [('H01', 19, 10, .004, .115, .600, .922, 0, 0, 0), ('H02', 19, 9, .090, .152, .183, .850, 0, 0, 0),
        ('H03', 17, 6, .018, .418, .708, 1.000, .33, .33, 1), ('H04', 19, 7, .048, .150, .462, .786, 0, 0, 0),
        ('H05', 18, 7, .050, .162, .411, .944, 0, 0, 0), ('H06', 18, 6, .006, .101, .447, .749, 0, 0, 0),
        ('H07', 19, 6, .015, .133, .150, .975, 0, 0, 0), ('H08', 18, 8, .070, .370, .106, 1.000, 0, 0, 1),
        ('H09', 17, 6, .044, .399, .427, 1.000, 0, 0, 1), ('H10', 18, 6, .037, .146, .084, .965, 0, 0, 0)]
def fig_hard():
    fig, ax = plt.subplots(figsize=(7.2, 2.5), constrained_layout=True)
    x = np.arange(len(HARD)); w = 0.26
    for k, (m, col) in enumerate((('Standard', C['Standard']), ('CVaR', C['CVaR']), ('WS_eps0.1', C['WS_eps0.1']))):
        v = [h[4 + k] for h in HARD]
        ax.bar(x + (k - 1) * w, v, w, color=col, label=LAB[m] if m != 'WS_eps0.1' else r'WS ($\varepsilon\leq0.1$)', edgecolor='k', linewidth=0.3)
        for xi, h in zip(x, HARD):
            if h[7 + k] > 0:
                ax.text(xi + (k - 1) * w, h[4 + k] + 0.02, '★' if h[7 + k] >= 0.99 else f'{h[7 + k]:.2f}'.lstrip('0'), ha='center', fontsize=7 if h[7 + k] >= .99 else 5.5)
    ax.set_xticks(x); ax.set_xticklabels([f'{h[0]}\n{h[1]}q, {h[2]} tours\ngap {100 * h[3]:.1f}%' for h in HARD], fontsize=5.6)
    ax.set_ylabel(r'best-shot $\rho_{\mathrm{QUBO}}$'); ax.set_ylim(0, 1.12); ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.12))
    ax.text(0.995, 0.04, '★ = optimum reached in every run; numbers = fraction of runs', transform=ax.transAxes, ha='right', fontsize=6)
    save(fig, 'fig_hard')

# =====================================================================================
# F7  budget encodings: before / after (energy S07-S10, risk R07/R09/R10)
# =====================================================================================
ENERGY = {  # method: (before mean, S07, S08, S09, S10)
    'Standard': (.125, .020, .064, .027, .020), 'CVaR': (.128, .036, .062, .042, .028),
    'WS_eps1e-4': (.985, .049, .091, .098, .048), 'WS_eps0.1': (.985, .114, .127, .098, .077),
    'WS_eps0.25': (.985, .050, .096, .065, .098), 'Uniform': (.100, .047, .042, .030, .032),
    'Greedy': (.059, .006, .011, .030, .011), 'SA': (.419, .038, .045, .035, .034),
    'RRLS': (.987, .082, .094, .053, .063), 'Relax-round': (.985, .049, .091, .098, .048)}
RISK = {  # method: (before R07,R09,R10, after R07,R09,R10)
    'Standard': (.105, .099, .093, .068, .102, .086), 'CVaR': (.105, .867, .098, .109, .053, .051),
    'WS_eps1e-4': (1, 1, 1, .993, .999, 1.0), 'WS_eps0.1': (1, 1, 1, .993, .999, 1.0), 'WS_eps0.25': (1, .706, .099, .993, .999, 1.0)}
def heat(ax, M, rows, cols, vmax=1.0, split=None, star=None, fs=5.4):
    im = ax.imshow(M, cmap='YlGnBu', vmin=0, vmax=vmax, aspect='auto')
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            v = M[r, c]; t = f'{v:.3f}'.lstrip('0') if v < 1 else '1.000'
            if star and (r, c) in star: t += '*'
            ax.text(c, r, t, ha='center', va='center', fontsize=fs, color='white' if v > 0.55 * vmax else 'k')
    if split is not None: ax.axvline(split - 0.5, color='k', lw=1.0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    return im
def fig_budget():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[5, 6.2]), constrained_layout=True)
    ml = list(ENERGY); M = np.array([ENERGY[m] for m in ml])
    heat(axs[0], M, [LAB[m] for m in ml], ['before\n(mean)', 'S07', 'S08', 'S09', 'S10'], split=1)
    axs[0].set_title(r'Energy budget, best-shot $\rho_{\mathrm{QUBO}}$'); axs[0].text(2.5, -0.9, 'after encoding', ha='center', fontsize=6.3)
    axs[0].axhline(4.5, color='k', lw=0.8); panel(axs[0], 'a')
    ml = list(RISK); M = np.array([RISK[m] for m in ml])
    im = heat(axs[1], M, [LAB[m] for m in ml], ['R07', 'R09', 'R10'] * 2, split=3, star={(2, 5), (3, 5), (4, 5)})
    axs[1].set_title(r'Risk budget, best-shot $\rho_{\mathrm{QUBO}}$'); axs[1].text(1, -0.75, 'before', ha='center', fontsize=6.3); axs[1].text(4, -0.75, 'after encoding', ha='center', fontsize=6.3)
    panel(axs[1], 'b')
    fig.colorbar(im, ax=axs, shrink=0.75, pad=0.01, label=r'$\rho_{\mathrm{QUBO}}$')
    fig.text(0.5, -0.03, '* = best sample equals the extended-QUBO optimum (the feasible constrained optimum). Energy: none of the methods reaches it after encoding.',
             ha='center', fontsize=6.2)
    save(fig, 'fig_budget_before_after')

# =====================================================================================
# F8  joint energy + risk (Family J)
# =====================================================================================
JD = [('J16', 3, 82.1, 265, 97.2, 136), ('J19', 5, 9.12, 22.1, 1.2, 1.5), ('J25', 5, 9.12, 24.3, 1.2, 1.54), ('J26', 5, 9.12, 26.3, 1.2, 1.7),
      ('J02', 7, 1.01, 2.15, .0148, .0177), ('J07', 7, .451, .833, .00457, .00528), ('J12', 7, 1.01, 2.62, .0148, .019),
      ('J01', 8, .338, .829, .00164, .00194), ('J11', 8, .225, .334, 9.1e-4, 7.9e-4), ('J18', 10, .025, .0444, 1.1e-5, 1.3e-5),
      ('J29', 10, .025, .0347, 1.1e-5, 1.4e-5)]
JI = ['J01', 'J02', 'J07', 'J11', 'J12', 'J16', 'J18', 'J19', 'J25', 'J26', 'J29']
JNORM = {  # normalized-Hamiltonian best-shot rho, per instance in JI order
    'Standard': [.071, .061, .054, .074, .055, .048, .057, .049, .062, .962, .087],
    'CVaR': [.039, .078, .059, .078, .082, .091, .060, .094, .046, .047, .073],
    'WS_eps1e-4': [.063, .040, .029, .033, .092, .047, .076, .041, .040, .048, .051],
    'WS_eps0.1': [.067, .047, .047, .073, .103, .077, .876, .065, .414, .091, .074],
    'WS_eps0.25': [.470, .074, .102, .896, .103, 1.000, .876, .065, .064, .170, .138]}
JRAW_I = ['J01', 'J02', 'J07', 'J11', 'J12', 'J16', 'J18', 'J29']
JRAW = {'Standard': [.031, .021, .034, .043, .043, .047, .043, .049], 'CVaR': [.035, .025, .052, .089, .024, .091, .035, .043],
        'WS_eps1e-4': [.063, .040, .029, .033, .092, .047, .076, .051], 'WS_eps0.1': [.082, .040, .052, .054, .103, .077, .876, .074],
        'WS_eps0.25': [.063, .061, .659, .063, .103, .081, .876, .126]}
def fig_joint():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0]), constrained_layout=True)
    ax = axs[0]
    for lab, (b, a, col, mk) in {r'$\varepsilon{=}0.25$': (2, 3, C['WS_eps0.25'], 'o'), r'$\varepsilon{=}0.1$': (4, 5, C['WS_eps0.1'], 's')}.items():
        for r in JD:
            ax.plot([r[1], r[1]], [r[b], r[a]], color=col, lw=0.8, alpha=0.8)
        ax.scatter([r[1] for r in JD], [r[b] for r in JD], s=14, marker=mk, facecolor='white', edgecolor=col, linewidth=0.9)
        ax.scatter([r[1] for r in JD], [r[a] for r in JD], s=14, marker=mk, color=col, edgecolor='k', linewidth=0.3, label=r'WS ' + lab)
    ax.axhline(1, color='k', lw=0.7, ls='--'); ax.text(10.4, 1.25, 'uniform', ha='right', fontsize=6)
    ax.set_yscale('log'); ax.set_xlabel(r'Hamming distance $d$ (rounded start to $x_{\mathrm{ER}}$)'); ax.set_ylabel(r'enrichment of $x_{\mathrm{ER}}$')
    ax.set_xticks([3, 5, 7, 8, 10]); ax.set_title('Distance dependence'); ax.legend(frameon=False, loc='upper right'); panel(ax, 'a')
    ax.text(0.03, 0.04, 'open = before QAOA, filled = after', transform=ax.transAxes, fontsize=5.8)
    ax = axs[1]
    ml = list(JNORM); M = np.array([JNORM[m] for m in ml]).T
    ax.imshow(M, cmap='YlGnBu', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(5)); ax.set_xticklabels(['Std', 'CVaR', r'WS$10^{-4}$', 'WS0.1', 'WS0.25'], rotation=35, ha='right')
    ax.set_yticks(range(11)); ax.set_yticklabels(JI)
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            v = M[r, c]; ax.text(c, r, f'{v:.2f}'.lstrip('0') if v < 1 else '1', ha='center', va='center', fontsize=5, color='white' if v > 0.55 else 'k')
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0); ax.set_title(r'Normalized $H$: best-shot $\rho_{\mathrm{QUBO}}$'); panel(ax, 'b')
    ax = axs[2]
    for m in QAOA:
        idx = [JI.index(i) for i in JRAW_I]
        ax.scatter(JRAW[m], [JNORM[m][k] for k in idx], s=12, color=C[m], edgecolor='k', linewidth=0.25, label=LAB[m], alpha=0.9)
    ax.plot([0.015, 1], [0.015, 1], color='0.4', ls='--', lw=0.6)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.015, 1.1); ax.set_ylim(0.015, 1.5)
    ax.set_xlabel(r'unscaled $H$: $\rho_{\mathrm{QUBO}}$'); ax.set_ylabel(r'normalized $H$: $\rho_{\mathrm{QUBO}}$')
    ax.set_title('Effect of normalization (8 paired instances)'); ax.legend(frameon=False, loc='lower right', fontsize=5.6); panel(ax, 'c')
    save(fig, 'fig_joint')

if __name__ == '__main__':
    for f in (fig_layer_effect, fig_method_heatmap, fig_depth, fig_ws_diagnostics, fig_runtime, fig_hard, fig_budget, fig_joint):
        f(); print('done', f.__name__)
