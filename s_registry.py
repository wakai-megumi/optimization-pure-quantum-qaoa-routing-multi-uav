"""Minimal, verbatim-logic extract of gusrn_v2.make_synthetic / build_registry (family S only).
Needs only numpy. Used to rebuild S01-S12 geometry + budgets without the QAOA modules."""
import itertools, numpy as np
W_DEF = (0.30, 0.20, 0.25, 0.25)

class WindWaveEnvironment:
    def __init__(self, size=7):
        self.size = size; w = np.zeros((size, size)); s = np.zeros((size, size))
        for i in range(size):
            for j in range(size):
                if i > j: w[i, j] = 3
                elif i < j: w[i, j] = -3
        for i in range(size):
            for j in range(size):
                if i < size / 2: s[j, i] = -1
                elif i > size / 2: s[j, i] = 1
        g = w + s; conv = np.zeros_like(g)
        for i in range(1, size - 1):
            for j in range(1, size - 1): conv[i, j] = g[i-1:i+2, j-1:j+2].sum()
        conv[0, :] = conv[1, :]; conv[-1, :] = conv[-2, :]; conv[:, 0] = conv[:, 1]; conv[:, -1] = conv[:, -2]
        self.convolved = conv
    def arc_energy_cost(self, a, b):
        (ri, ci), (rj, cj) = a, b; m = self.size - 1
        ri, ci, rj, cj = [min(max(v, 0), m) for v in (ri, ci, rj, cj)]
        return np.sqrt((ri-rj)**2 + (ci-cj)**2) + 0.1 * (max(0, self.convolved[ri, ci]) + max(0, self.convolved[rj, cj]))

class TourInstance:
    def __init__(self, name, family, D, e, l, C, E, R, BE, BR, meta):
        self.name, self.family = name, family
        self.D, self.e, self.l = np.array(D, float), np.array(e, float), np.array(l, float)
        self.C, self.E, self.R = np.array(C, float), np.array(E, float), np.array(R, float)
        self.BE, self.BR = (np.inf if BE is None else BE), (np.inf if BR is None else BR)
        self.N = len(self.D); self.meta = meta

def tour_eval(I, tour):
    t = 0.0; tw_ok = True
    for a, b in zip(tour[:-1], tour[1:]):
        t += I.D[a, b]
        if b != 0: t = max(t, I.e[b])
        if t > I.l[b] + 1e-9: tw_ok = False
    arcs = list(zip(tour[:-1], tour[1:]))
    en = sum(I.E[a, b] for a, b in arcs); rk = sum(I.R[a, b] for a, b in arcs); cost = sum(I.C[a, b] for a, b in arcs)
    batt = en <= I.BE + 1e-9; sora = rk <= I.BR + 1e-9
    return dict(tw_ok=tw_ok, batt_ok=batt, sora_ok=sora, cost=float(cost), energy=float(en), risk=float(rk), feas=bool(tw_ok and batt and sora), tour=list(tour))

def enumerate_tours(I):
    return [(p, tour_eval(I, [0] + list(p) + [0])) for p in itertools.permutations(range(1, I.N))]

def make_synthetic(name, seed, N=5, width=100, budget_mode='loose', scale=20.0):
    rng = np.random.default_rng(seed); env = WindWaveEnvironment()
    cells = [(r, c) for r in range(7) for c in range(7)]
    pos = [cells[i] for i in rng.choice(len(cells), N, replace=False)]
    D = np.array([[round(scale * np.hypot(pos[i][0]-pos[j][0], pos[i][1]-pos[j][1])) for j in range(N)] for i in range(N)], float)
    sora = np.clip(rng.uniform(0.1, 0.9, N), 0.05, 0.95)
    E = np.zeros((N, N)); R = np.zeros((N, N)); C = np.zeros((N, N)); a1, a2, a3, a4 = W_DEF
    for i in range(N):
        for j in range(N):
            if i == j: continue
            aec = env.arc_energy_cost(pos[i], pos[j]) * (1.0 if i < j else 1.1)
            E[i, j] = D[i, j]*0.05 + aec; R[i, j] = 0.5*(sora[i]+sora[j])
            C[i, j] = a1*(2.0*D[i, j]+10.0) + a2*D[i, j]/60.0 + a3*R[i, j]*D[i, j] + a4*0.5*E[i, j]
    perm = list(rng.permutation(np.arange(1, N))); planted = [0] + perm + [0]
    t = 0.0; arr = {0: 0.0}
    for a, b in zip(planted[:-1], planted[1:]): t += D[a, b]; arr[b] = t
    e = np.zeros(N); l = np.zeros(N)
    for j in range(1, N):
        e[j] = max(0.0, arr[j] - rng.uniform(0, width)); l[j] = arr[j] + rng.uniform(0, width)
    l[0] = t + width
    I = TourInstance(name, 'S', D, e, l, C, E, R, None, None, dict(seed=seed, width=width, budget_mode=budget_mode, planted=planted, pos=[list(p) for p in pos], sora=sora.tolist()))
    tw_feas = [(p_, m) for p_, m in enumerate_tours(I) if m['tw_ok']]; pl = tour_eval(I, planted)
    if budget_mode == 'loose': I.BE, I.BR = 1.5*pl['energy'], 1.5*pl['risk']
    else:
        tw_best0 = min(tw_feas, key=lambda z: z[1]['cost'])[1]; e_min = min(m['energy'] for _, m in tw_feas)
        I.BR = 1.5*pl['risk']
        I.BE = e_min + 0.5*(tw_best0['energy']-e_min) if tw_best0['energy'] > e_min + 1e-6 else 1.5*pl['energy']
    I.meta['n_tw_feasible_tours'] = len(tw_feas)
    tw_best = min(tw_feas, key=lambda z: z[1]['cost'])
    I.meta['budget_bites'] = bool(not tour_eval(I, [0] + list(tw_best[0]) + [0])['feas'])
    return I

def n_qubits(I):
    """Arc count of gusrn_v2.build_qubo_v2 after time-window pruning (only n is needed for the registry filter)."""
    N = I.N; LB = np.full(N, np.inf); LB[0] = 0.0; done = set()
    while len(done) < N:
        u = min((v for v in range(N) if v not in done), key=lambda v: LB[v]); done.add(u)
        for v in range(1, N):
            if v in done: continue
            LB[v] = min(LB[v], max(LB[u] + I.D[u, v], I.e[v]))
    dep = lambda i: 0.0 if i == 0 else max(LB[i], I.e[i])
    return sum(1 for i in range(N) for j in range(N) if i != j and dep(i) + I.D[i, j] <= I.l[j] + 1e-9)

def build_registry_S(max_qubits=19):
    reg = []; k = 0
    cells = [(100,'loose',2),(200,'loose',2),(400,'loose',2),(200,'binding',2),(400,'binding',2),(30,'loose',2)]
    for ci, (w, bm, cnt) in enumerate(cells):
        got = 0; seed = 1000*(ci+1)
        while got < cnt and seed < 1000*(ci+1)+900:
            seed += 1
            I = make_synthetic(f"S{k+1:02d}", seed, width=w, budget_mode=bm)
            feas = [m for _, m in enumerate_tours(I) if m['feas']]
            if not feas: continue
            if bm == 'loose' and w > 30 and len(feas) < 2: continue
            if bm == 'binding' and not (I.meta['budget_bites'] and I.meta['n_tw_feasible_tours'] >= 3): continue
            q = n_qubits(I)
            if q > max_qubits: continue
            I.meta['n_feasible_tours'] = len(feas); I.meta['qubits'] = q
            reg.append(I); got += 1; k += 1
    return reg
