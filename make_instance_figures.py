#!/usr/bin/env python3
"""
make_instance_figures.py  -- manuscript instance diagrams (needs only numpy + matplotlib + the pkls).

  python make_instance_figures.py --pool-dir .            # risk + joint figures, PNG + PDF + JSON data

Figure R (risk twins): R07, R09, R10  (arc colour = path-dependent exposure R_ij)
Figure J (joint)     : J16, J02, J18, J29 (arc colour = R_ij)
Tour styles (arrows follow the real travel direction, curved so shared arcs stay separable):
  R : solid thick = cheapest tour with risk <= B_R (constrained optimum x*)
      dashed      = cheapest time-window-feasible tour (cost-optimal, violates B_R)
  J : solid thick = x_ER (TW + energy + risk feasible, cheapest)
      dash-dot    = x_E  (TW + energy feasible, cheapest)   [violates B_R]
      dashed      = x_C  (TW feasible, cheapest)           [violates B_E and B_R]
"""
import os, json, pickle, itertools, argparse
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors, matplotlib.cm as cm
from matplotlib.patches import FancyArrowPatch

def ev(I, p):
    tour = [0] + list(p) + [0]; t = 0.0; ok = True
    for a, b in zip(tour[:-1], tour[1:]):
        t += I['D'][a][b]
        if b != 0: t = max(t, I['e'][b])
        if t > I['l'][b] + 1e-9: ok = False
    arcs = list(zip(tour[:-1], tour[1:]))
    return dict(tour=tour, tw=ok, cost=sum(I['C'][a][b] for a, b in arcs),
                energy=sum(I['E'][a][b] for a, b in arcs), risk=sum(I['R'][a][b] for a, b in arcs))

def all_tours(I):
    return [ev(I, p) for p in itertools.permutations(range(1, I['N']))]

def classify(I, T):
    BE = np.inf if I['BE'] is None else I['BE']; BR = np.inf if I['BR'] is None else I['BR']
    tw = [t for t in T if t['tw']]
    xC = min(tw, key=lambda t: t['cost'])
    en = [t for t in tw if t['energy'] <= BE + 1e-9]
    xE = min(en, key=lambda t: t['cost']) if en else None
    er = [t for t in en if t['risk'] <= BR + 1e-9]
    xER = min(er, key=lambda t: t['cost']) if er else None
    return xC, xE, xER

def load(pool):
    j = pickle.load(open(os.path.join(pool, 'joint_results__1_.pkl'), 'rb'))['store']
    r = pickle.load(open(os.path.join(pool, 'risk_results__1_.pkl'), 'rb'))['store']
    return j, r

def draw(I, ax, tours, norm, cmap, title):
    N = I['N']; pos = I['meta']['pos']; xs = [p[1] for p in pos]; ys = [p[0] for p in pos]
    for i in range(N):
        for k in range(i + 1, N):
            rv = 0.5 * (I['R'][i][k] + I['R'][k][i])
            ax.plot([xs[i], xs[k]], [ys[i], ys[k]], color=cmap(norm(rv)), lw=1.0, alpha=0.55, zorder=1)
    # tours: (tour, linestyle, lw, rad)
    for tour, ls, lw, rad in tours:
        for a, b in zip(tour[:-1], tour[1:]):
            col = cmap(norm(I['R'][a][b]))
            ax.add_patch(FancyArrowPatch((xs[a], ys[a]), (xs[b], ys[b]), connectionstyle=f"arc3,rad={rad}",
                         arrowstyle='-|>', mutation_scale=11, lw=lw, ls=ls, color=col, zorder=2,
                         shrinkA=9, shrinkB=9))
    for i in range(N):
        if i == 0: ax.scatter(xs[i], ys[i], marker='s', s=330, c='#1f77b4', zorder=4, edgecolor='k')
        else:      ax.scatter(xs[i], ys[i], marker='o', s=330, c='#ff7f0e', zorder=4, edgecolor='k')
        ax.text(xs[i], ys[i], 'D' if i == 0 else str(i), ha='center', va='center', color='w', fontsize=10, fontweight='bold', zorder=5)
    ax.set_title(title, fontsize=9); ax.set_aspect('equal'); ax.margins(0.15)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

def fmt(t): return '-'.join('D' if v == 0 else str(v) for v in t['tour'])

def make_fig(items, out, ncols, legend, cbar_label):
    from matplotlib.lines import Line2D
    n = len(items); nrows = (n + ncols - 1) // ncols
    allr = [I['R'][i][k] for I, _, _ in items for i in range(I['N']) for k in range(I['N']) if i != k]
    norm = mcolors.Normalize(min(allr), max(allr)); cmap = matplotlib.colormaps['RdYlGn_r']
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols + 0.8, 5.6 * nrows)); axes = np.array(axes).reshape(-1)
    for ax, (I, tours, title) in zip(axes, items): draw(I, ax, tours, norm, cmap, title)
    for ax in axes[n:]: ax.axis('off')
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes.tolist(), shrink=0.7, label=cbar_label)
    fig.legend(handles=[Line2D([0],[0],color='k',ls=ls,lw=lw,label=lb) for lb,ls,lw in legend], loc='lower center',
               ncol=len(legend), frameon=False, fontsize=9, bbox_to_anchor=(0.45, -0.02))
    for ext in ('png', 'pdf'): fig.savefig(f'{out}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig); print('saved', out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pool-dir', default='.'); ap.add_argument('--out-dir', default='.')
    a = ap.parse_args(); j, r = load(a.pool_dir); data = {}

    # ---- Risk figure
    items = []
    for n in ['R07', 'R09', 'R10']:
        I = r[n]['twin']; T = all_tours(I); xC, xE, xER = classify(I, T)
        data[n] = dict(pos=I['meta']['pos'], D=np.array(I['D']).tolist(), R=np.array(I['R']).tolist(), BR=I['BR'],
                       cost_opt=xC, constrained_opt=xER, source_geometry=I['meta']['source'])
        ttl = (f"{n} (geometry of {I['meta']['source']})\n$B_R$={I['BR']:.3f}\n"
               f"x*: {fmt(xER)}  C={xER['cost']:.1f}, R={xER['risk']:.3f}\n"
               f"cost-opt: {fmt(xC)}  C={xC['cost']:.1f}, R={xC['risk']:.3f} (> $B_R$)")
        items.append((I, [(xC['tour'], '--', 2.0, 0.18), (xER['tour'], '-', 3.2, -0.18)], ttl))
    make_fig(items, os.path.join(a.out_dir, 'fig_instances_risk'), 3,
             [('constrained optimum $x^*$ (risk $\\leq B_R$)','-',3.2),('cost-optimal tour (violates $B_R$)','--',2.0)],
             'Arc risk exposure $R_{ij}$ (this figure only)')

    # ---- Joint figure
    items = []
    for n in ['J16', 'J02', 'J18', 'J29']:
        I = j[n]['instance']; T = all_tours(I); xC, xE, xER = classify(I, T)
        m = I['meta']
        for lab, t, key in [('xC', xC, 'x_C_cost'), ('xE', xE, 'x_E_cost'), ('xER', xER, 'x_ER_cost')]:
            assert abs(t['cost'] - m[key]) < 1e-2, (n, lab, t['cost'], m[key])   # cross-check against pkl metadata
        data[n] = dict(pos=m['pos'], D=np.array(I['D']).tolist(), R=np.array(I['R']).tolist(), BE=I['BE'], BR=I['BR'],
                       xC=xC, xE=xE, xER=xER)
        ttl = (f"{n}   $B_E$={I['BE']:.2f}  $B_R$={I['BR']:.3f}\n"
               f"$x_{{ER}}$ {fmt(xER)}  C={xER['cost']:.1f}\n"
               f"$x_E$ {fmt(xE)}  C={xE['cost']:.1f}   $x_C$ {fmt(xC)}  C={xC['cost']:.1f}")
        items.append((I, [(xC['tour'], '--', 1.8, 0.22), (xE['tour'], '-.', 2.2, -0.22), (xER['tour'], '-', 3.2, 0.0)], ttl))
    make_fig(items, os.path.join(a.out_dir, 'fig_instances_joint'), 2,
             [('$x_{ER}$: all budgets met','-',3.2),('$x_E$: energy only (violates $B_R$)','-.',2.2),('$x_C$: time windows only','--',1.8)],
             'Arc risk $R_{ij}$ (this figure only)')

    json.dump(data, open(os.path.join(a.out_dir, 'instance_plot_data.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('saved instance_plot_data.json')

if __name__ == '__main__': main()
