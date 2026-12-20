#!/usr/bin/env python3
"""
make_map_figures_v2.py -- map-style instance figures, readability-revised.

Run from the folder that contains:
    s_registry.py, make_instance_figures.py, joint_results__1_.pkl, risk_results__1_.pkl
    python make_map_figures_v2.py

Outputs: fig_map_energy / fig_map_risk / fig_map_joint  (.png 300 dpi + .pdf)

Visual hierarchy: background field -> faint candidate arcs -> distance labels -> tour arrows -> nodes.
LABEL_MODE = 'active' : distances printed only on arcs used by a drawn tour (clean; default)
LABEL_MODE = 'all'    : every arc labelled; non-tour labels are small and grey
(The full distance matrices are always in instance_plot_data*.json.)
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D

import s_registry as S
import make_instance_figures as M

POOL_DIR = '.'            # folder with the two pkls
LABEL_MODE = 'active'     # 'active' or 'all'
DPI = 300

PHI = S.WindWaveEnvironment().convolved
FIELD_NORM = mcolors.Normalize(PHI.min(), PHI.max())
FIELD_CMAP = matplotlib.colormaps['Blues']


def _place_label(xi, yi, xj, yj, placed):
    """Pick the point on the segment (25-75 %) that is farthest from nodes and already placed labels."""
    best = None
    for t in np.linspace(0.25, 0.75, 21):
        px, py = xi + t * (xj - xi), yi + t * (yj - yi)
        score = min(np.hypot(px - qx, py - qy) for qx, qy in placed)
        if best is None or score > best[0]:
            best = (score, px, py)
    return best[1], best[2]


def draw_map(I, ax, tours, norm, cmap, title, mat, node_scores=None):
    N = I['N']
    pos = I['meta']['pos']
    xs = [p[1] for p in pos]
    ys = [p[0] for p in pos]

    # 1. background wind-wave field (kept light so routes dominate)
    ax.imshow(PHI, origin='lower', extent=(-0.5, 6.5, -0.5, 6.5), cmap=FIELD_CMAP, norm=FIELD_NORM,
              alpha=0.25, zorder=0)
    ax.set_xlim(-0.7, 6.7)
    ax.set_ylim(-0.7, 6.7)

    # arcs that belong to at least one drawn tour (undirected key)
    active = set()
    for tour, _, _, _ in tours:
        for u, v in zip(tour[:-1], tour[1:]):
            active.add(tuple(sorted((u, v))))

    # 2. candidate arcs: faint unless used by a tour
    edges = sorted(((i, j) for i in range(N) for j in range(i + 1, N)),
                   key=lambda e: -np.hypot(xs[e[0]] - xs[e[1]], ys[e[0]] - ys[e[1]]))
    for i, j in edges:
        v = 0.5 * (mat[i][j] + mat[j][i])
        on = (i, j) in active
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=cmap(norm(v)),
                lw=1.0 if on else 0.6, alpha=0.55 if on else 0.22, zorder=1)

    # 3. distance labels (greedy, collision-avoiding; active arcs get first pick of positions)
    placed = [(xs[i], ys[i]) for i in range(N)]
    label_edges = [e for e in edges if e in active]
    if LABEL_MODE == 'all':
        label_edges += [e for e in edges if e not in active]
    for i, j in label_edges:
        px, py = _place_label(xs[i], ys[i], xs[j], ys[j], placed)
        placed.append((px, py))
        on = (i, j) in active
        ax.text(px, py, f"{I['D'][i][j]:.0f}", fontsize=7.0 if on else 5.0,
                color='black' if on else 'dimgray', ha='center', va='center', zorder=5,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='gray' if on else 'none',
                          lw=0.4, alpha=0.95 if on else 0.65))

    # 4. tour arrows (thick; colour = resource value of the arc)
    for tour, ls, lw, rad in tours:
        for a, b in zip(tour[:-1], tour[1:]):
            ax.add_patch(FancyArrowPatch(
                (xs[a], ys[a]), (xs[b], ys[b]), connectionstyle=f"arc3,rad={rad}",
                arrowstyle='-|>', mutation_scale=12, lw=lw, ls=ls,
                color=cmap(norm(mat[a][b])), zorder=4, shrinkA=10, shrinkB=10))

    # 5. nodes (+ SORA scores pushed away from the node cluster, family S only)
    cx, cy = np.mean(xs), np.mean(ys)
    for i in range(N):
        ax.scatter(xs[i], ys[i], marker='s' if i == 0 else 'o', s=300,
                   c='#1f77b4' if i == 0 else '#ff7f0e', edgecolor='k', linewidth=1.0, zorder=6)
        ax.text(xs[i], ys[i], 'D' if i == 0 else str(i), ha='center', va='center',
                color='white', fontsize=9, fontweight='bold', zorder=7)
        if node_scores is not None and i > 0:
            dx = 0.38 if xs[i] >= cx else -0.38
            dy = 0.38 if ys[i] >= cy else -0.38
            ax.text(xs[i] + dx, ys[i] + dy, rf"$\rho$={node_scores[i]:.2f}", fontsize=6.5,
                    ha='center', va='center', zorder=8,
                    bbox=dict(boxstyle='round,pad=0.14', fc='#ffe3ee', ec='#d05080', lw=0.5))

    ax.set_title(title, fontsize=8.5, pad=6)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel('x (grid column)', fontsize=7)
    ax.set_ylabel('y (grid row)', fontsize=7)


def make(items, out, ncols, cbar_label, legend):
    n = len(items)
    nrows = (n + ncols - 1) // ncols
    allv = [m[i][j] for _, _, _, m, _ in items for i in range(len(m)) for j in range(len(m)) if i != j]
    norm = mcolors.Normalize(min(allv), max(allv))
    cmap = matplotlib.colormaps['RdYlGn_r']

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols + 1.8, 5.9 * nrows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).reshape(-1)
    for ax, (I, tours, ttl, mat, ns) in zip(axes, items):
        draw_map(I, ax, tours, norm, cmap, ttl, mat, ns)
    for ax in axes[n:]:
        ax.axis('off')

    live = axes[:n].tolist()
    sm1 = cm.ScalarMappable(norm=norm, cmap=cmap); sm1.set_array([])
    cb = fig.colorbar(sm1, ax=live, shrink=0.7, pad=0.02, fraction=0.035)
    cb.set_label(cbar_label, fontsize=9); cb.ax.tick_params(labelsize=7.5)
    sm2 = cm.ScalarMappable(norm=FIELD_NORM, cmap=FIELD_CMAP); sm2.set_array([])
    cb2 = fig.colorbar(sm2, ax=live, shrink=0.7, pad=0.06, fraction=0.035)
    cb2.set_label(r'Wind-wave field $\Phi$ (background)', fontsize=9); cb2.ax.tick_params(labelsize=7.5)

    h = [Line2D([0], [0], marker='s', color='w', mfc='#1f77b4', mec='k', ms=8, label='Depot'),
         Line2D([0], [0], marker='o', color='w', mfc='#ff7f0e', mec='k', ms=8, label='Visit node')]
    h += [Line2D([0], [0], color='k', ls=ls, lw=lw, label=lb) for lb, ls, lw in legend]
    h.append(Line2D([0], [0], color='gray', lw=1.0,
                    label=r'numbers on arcs = distance $D_{ij}$' + (' (tour arcs)' if LABEL_MODE == 'active' else '')))
    fig.legend(handles=h, loc='lower center', ncol=min(len(h), 4), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.10 if nrows == 1 else -0.04))

    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print('saved', out)


# ============================================================ ENERGY (S07-S10)
reg = {x.name: x for x in S.build_registry_S()}
items = []
for n in ['S07', 'S08', 'S09', 'S10']:
    J = reg[n]
    tw = [m for _, m in S.enumerate_tours(J) if m['tw_ok']]
    xC = min(tw, key=lambda m: m['cost'])                       # cheapest time-window-feasible
    xF = min([m for m in tw if m['feas']], key=lambda m: m['cost'])   # cheapest fully feasible
    d = dict(N=J.N, D=J.D.tolist(), meta=dict(pos=J.meta['pos']))
    ttl = (f"{n}   $B_E$={J.BE:.2f}\n$x^*$ {M.fmt(xF)}  E={xF['energy']:.2f}\n"
           f"cost-opt {M.fmt(xC)}  E={xC['energy']:.2f} (> $B_E$)")
    items.append((d, [(xC['tour'], '--', 2.0, 0.18), (xF['tour'], '-', 3.4, -0.18)],
                  ttl, J.E.tolist(), J.meta['sora']))
make(items, 'fig_map_energy', 2, 'Arc energy $E_{ij}$',
     [('feasible optimum $x^*$', '-', 3.4), ('cost-optimal (violates $B_E$)', '--', 2.0)])

# ============================================================ RISK (R07, R09, R10)
j, r = M.load(POOL_DIR)          # NOTE: load() needs the pool-dir argument
items = []
for n in ['R07', 'R09', 'R10']:
    I = r[n]['twin']
    xC, xE, xER = M.classify(I, M.all_tours(I))
    ttl = (f"{n} (geometry of {I['meta']['source']})   $B_R$={I['BR']:.3f}\n"
           f"$x^*$ {M.fmt(xER)}  R={xER['risk']:.3f}\ncost-opt {M.fmt(xC)}  R={xC['risk']:.3f} (> $B_R$)")
    items.append((I, [(xC['tour'], '--', 2.0, 0.18), (xER['tour'], '-', 3.4, -0.18)], ttl, I['R'], None))
make(items, 'fig_map_risk', 3, 'Arc risk exposure $R_{ij}$',
     [('constrained optimum $x^*$', '-', 3.4), ('cost-optimal (violates $B_R$)', '--', 2.0)])

# ============================================================ JOINT (J16, J02, J18, J29)
items = []
for n in ['J16', 'J02', 'J18', 'J29']:
    I = j[n]['instance']
    xC, xE, xER = M.classify(I, M.all_tours(I))
    ttl = (f"{n}   $B_E$={I['BE']:.2f}  $B_R$={I['BR']:.3f}\n"
           f"$x_{{ER}}$ {M.fmt(xER)}   $x_E$ {M.fmt(xE)}   $x_C$ {M.fmt(xC)}")
    items.append((I, [(xC['tour'], '--', 1.8, 0.22), (xE['tour'], '-.', 2.3, -0.22), (xER['tour'], '-', 3.5, 0.0)],
                  ttl, I['R'], None))
make(items, 'fig_map_joint', 2, 'Arc risk $R_{ij}$',
     [('$x_{ER}$: all budgets', '-', 3.5), ('$x_E$: energy only', '-.', 2.3), ('$x_C$: time windows only', '--', 1.8)])
