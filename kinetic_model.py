"""Kinetic model of glycerol acetylation with acetic acid over NbOPO4.

Pseudo-homogeneous power-law model adapted from Reinoso and Boldrini (Fuel 264, 2020, 116879),
with catalysis by the acid sites of NbOPO4 and by acetic acid:

    G   + AA  -> MAG + W   r1 = k1*phi*C_G*C_AA
    MAG + AA <-> DAG + W   r2 = k2*phi*(C_MAG*C_AA - C_DAG*C_W/K2)
    DAG + AA <-> TAG + W   r3 = k3*phi*(C_DAG*C_AA - C_TAG*C_W/K3)
    phi = m_cat*C_TS/V + alpha*C_AA^0.5
    k_j = k_j,ref*exp[-E_j/R*(1/T - 1/T_ref)],  T_ref = 378.15 K

Output: estimated parameters with 95 % confidence intervals, goodness of fit, leave-one-run-out
(LORO) validation, test of the reversibility of the first step, and concentration profiles.
Requires numpy, scipy, matplotlib and openpyxl.
"""
import numpy as np
import openpyxl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import t as student_t

DATA = 'glycerol_acetylation_data.xlsx'
VAR = ['X', 'S_MAG', 'S_DAG', 'S_TAG']
C_TS = 0.455                                    # acid site density of NbOPO4, mmol H+ per g
T_REF = 378.15                                  # reference temperature, K (105 °C)
# p = [ln k1..k3, E1..E3 (J/mol)/1e4, ln K2, ln K3, ln alpha]
# Neutral initial guess: k1 = k2 = k3, E = 50 kJ/mol, K2 = K3 = 1, alpha = 0.05. Starting from
# E = 60 kJ/mol, K2 = 0.1, K3 = 0.01 and alpha = 0.01, the fit converges to the same parameters.
P0 = np.array([-6, -6, -6, 5, 5, 5, 0, 0, np.log(0.05)])


def main():
    out = open('kinetic_model_output.txt', 'w', encoding='utf-8')
    def log(s=''):
        print(s); out.write(s + '\n')

    D = load_data(DATA)
    fit_rows = np.flatnonzero(D['kind'][D['idx']] != 'cp_replicate')   # design runs, blanks and 4 g runs
    obs = fit_rows[D['t'][fit_rows] > 0]

    # 1. Fit and parameters
    F = fit(P0, D, fit_rows)
    p = F['p']
    v = np.r_[np.exp(p[:3]) * 1000 / 60, p[3:6] * 10, np.exp(p[6:9])]
    ci = np.r_[v[:3] * F['ci'][:3], F['ci'][3:6] * 10, v[6:9] * F['ci'][6:9]]
    name = ['k1,ref', 'k2,ref', 'k3,ref', 'E1', 'E2', 'E3', 'K2', 'K3', 'alpha']
    unit = ['mL2 mmol-1 mol-1 s-1'] * 3 + ['kJ mol-1'] * 3 + ['-', '-', 'mmol mL-1 (mol L-1)^-0.5']
    log('Parameters (T_ref = 105 °C; 95 % confidence intervals)')
    for i in range(9):
        log(f'  {name[i]:<7s} = {v[i]:8.4f} ± {ci[i]:7.4f}  {unit[i]}')

    # 2. Goodness of fit
    log(f'\nFit ({len(obs)} samples): R2 and RMSE (percentage points)')
    for nm, (r2, rmse) in zip(VAR, metrics(D, obs, predict(p, D, obs)[1])):
        log(f'  {nm:<6s} R2 = {r2:.3f}  RMSE = {rmse:5.2f}')

    # 3. Leave-one-run-out validation of the experimental design runs
    design = [k for k in range(len(D['runs'])) if D['kind'][k] == 'design']
    rep = [k for k in range(len(D['runs'])) if D['kind'][k] == 'cp_replicate']
    test, pred = [], {nm: [] for nm in VAR}
    for k in design:
        Fk = fit(p, D, fit_rows[D['idx'][fit_rows] != k])           # model fitted without run k
        target = rep if D['runs'][k].startswith('CP') else [k]       # central point: each replicate
        for q in target:
            r = np.flatnonzero((D['idx'] == q) & (D['t'] > 0))
            O = predict(Fk['p'], D, r)[1]
            test += list(r)
            for nm in VAR:
                pred[nm] += list(O[nm])
    test = np.array(test)
    log(f'\nLeave-one-run-out validation ({len(test)} samples): R2 and RMSE (percentage points)')
    for nm, (r2, rmse) in zip(VAR, metrics(D, test, {nm: np.array(pred[nm]) for nm in VAR})):
        log(f'  {nm:<6s} R2 = {r2:.3f}  RMSE = {rmse:5.2f}')

    # 4. Reversibility of the first step: K1 fixed at 10 and 1 (likelihood-ratio test)
    log('\nReversible first step with fixed K1 (LR = n·Σln s² - n·Σln s²_irreversible; χ²(0.95; 1) = 3.84)')
    for K1 in (10, 1):
        Fk = fit(p, D, fit_rows, K1=K1)
        r2 = metrics(D, obs, predict(Fk['p'], D, obs, K1)[1])[0, 0]
        log(f'  K1 = {K1:>2d}: R2 of X = {r2:.3f}, LR = {Fk["crit"] - F["crit"]:.1f}')
    out.close()

    # 5. Concentration profiles: experimental (symbols) and calculated (lines)
    plot(p, D, [D['runs'].index(f'{g} ({R}:1)') for g in ('Blank', '4 g') for R in (2, 4, 6)],
         (2, 3), 'profiles_120C_blank_and_4g.png')
    plot(p, D, design, (3, 3), 'profiles_experimental_design.png')


def load_data(path):
    """Reads the measured data in the spreadsheet (sheets "inputs" and "targets", values only, no
    formulas) and calculates here the responses. Conversion X is referred to the glycerol measured at
    t = 0, and the selectivity to each acetin is its share of the acetins formed, S_j = 100*C_j/(C_MAG +
    C_DAG + C_TAG). Initial concentrations are calculated from the nominal molar ratio (ideal mixing),
    and the concentrations of G, MAG, DAG and TAG (mol/L) are reconstructed from X and S."""
    wb = openpyxl.load_workbook(path, data_only=True)
    I = list(wb['inputs'].iter_rows(values_only=True))
    T = list(wb['targets'].iter_rows(values_only=True))
    col = {str(h).split(' (')[0]: j for j, h in enumerate(T[0]) if h}   # targets columns by header
    num = lambda c: float(c) if isinstance(c, (int, float)) and c == c else 0.0
    cur, A, run = '', [], []
    for a, b in zip(I[1:], T[1:]):
        if isinstance(a[0], str):
            cur = a[0].strip()
        if not isinstance(a[1], (int, float)):
            continue
        mr = a[4] if isinstance(a[4], (int, float)) else float(str(a[4]).split(':')[0])
        g0 = b[col['Glycerol measured at t = 0']]
        run.append(cur)
        A.append([a[1], a[2], a[3], mr, num(b[col['Glycerol concentration']]), num(b[col['MAG concentration']]),
                  num(b[col['DAG concentration']]), num(b[col['TAG concentration']]),
                  g0 if isinstance(g0, (int, float)) else np.nan])
    A = np.array(A)
    D = dict(zip(['t', 'T', 'm', 'MR', 'G'], A[:, :5].T))
    tot = A[:, 5:8].sum(1)                                       # acetins formed, mol/L
    for j, nm in enumerate(['S_MAG', 'S_DAG', 'S_TAG']):        # selectivities (%), 0 when none formed
        D[nm] = np.divide(100 * A[:, 5 + j], tot, out=np.zeros(len(tot)), where=(tot > 0) & (A[:, 0] > 0))
    D['runs'] = list(dict.fromkeys(run))
    D['idx'] = np.array([D['runs'].index(e) for e in run])
    D['kind'] = np.array(['blank' if n.startswith('Blank') else '4g' if n.startswith('4 g') else
                          'cp_replicate' if n.startswith('CP (') and 'mean' not in n else 'design'
                          for n in D['runs']])
    D['X'] = np.zeros(len(run))
    for k in range(len(D['runs'])):                              # X referred to glycerol at t = 0
        r = np.flatnonzero(D['idx'] == k)
        g0 = A[r[0], 8] if not np.isnan(A[r[0], 8]) else D['G'][r[0]]
        D['X'][r] = 100 * (1 - D['G'][r] / g0) * (D['t'][r] > 0)
    Vm = (92.09 / 1.261 + D['MR'] * 60.05 / 1.049) / 1000        # L per mol of glycerol (ideal mixing)
    D['G0'], D['AA0'] = 1 / Vm, D['MR'] / Vm
    V = 1000 / ((D['MR'] + 1) * D['G0'])                         # mL (1 mol of reactants)
    D['w'] = D['m'] * C_TS / V                                   # acid sites in the liquid, mmol H+/mL
    X = D['X'] / 100
    D['c'] = D['G0'][:, None] * np.c_[1 - X, X * D['S_MAG'] / 100, X * D['S_DAG'] / 100, X * D['S_TAG'] / 100]
    return D


def simulate(p, D, r, t, K1=None):
    """Integrates the mass balances of the run of row r; Y = [G MAG DAG TAG AA W] (mol/L).
    K1 = None: irreversible first step."""
    k = np.exp(p[:3]) * np.exp(-p[3:6] * 1e4 / 8.314 * (1 / (D['T'][r] + 273.15) - 1 / T_REF))
    K2, K3, alpha, w = np.exp(p[6]), np.exp(p[7]), np.exp(p[8]), D['w'][r]

    def f(_, y):
        G, M, Dg, Tg, A, W = np.maximum(y, 0)
        phi = w + alpha * np.sqrt(A)
        r1 = k[0] * phi * (G * A - (M * W / K1 if K1 else 0))
        r2 = k[1] * phi * (M * A - Dg * W / K2)
        r3 = k[2] * phi * (Dg * A - Tg * W / K3)
        return [-r1, r1 - r2, r2 - r3, r3, -(r1 + r2 + r3), r1 + r2 + r3]

    t = np.atleast_1d(t)
    try:
        sol = solve_ivp(f, (0, t.max()), [D['G0'][r], 0, 0, 0, D['AA0'][r], 0], method='BDF',
                        t_eval=t, rtol=1e-8, atol=1e-11)
        if sol.success:
            return sol.y.T
    except Exception:
        pass
    return 1e3 * np.ones((len(t), 6))                            # failed integration: penalize


def predict(p, D, rows, K1=None):
    """Concentrations (n x 6) and outputs X and selectivities (%) at the requested rows."""
    P = np.zeros((len(rows), 6))
    for k in np.unique(D['idx'][rows]):
        j = np.flatnonzero(D['idx'][rows] == k)
        P[j] = simulate(p, D, rows[j[0]], D['t'][rows[j]], K1)
    tot = P[:, 1:4].sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        O = {'X': 100 * (1 - P[:, 0] / D['G0'][rows]), 'S_MAG': 100 * P[:, 1] / tot,
             'S_DAG': 100 * P[:, 2] / tot, 'S_TAG': 100 * P[:, 3] / tot}
    return P, O


def fit(p0, D, rows, K1=None):
    """Multiresponse maximum likelihood with unknown variances (min Σ ln SSR_j), solved by
    iteratively reweighted least squares; 95 % confidence intervals from the linearized covariance."""
    rows = rows[D['t'][rows] > 0]
    Yo, n = D['c'][rows], len(rows)
    E = lambda q: predict(q, D, rows, K1)[0][:, :4] - Yo
    res = lambda q, s: (E(q) / s).ravel()
    lb, ub = [-30] * 3 + [0] * 3 + [-6, -6, -15], [15] * 3 + [20] * 3 + [8, 8, 6]
    p, s = np.asarray(p0, float), np.ones(4)
    for _ in range(9):
        p = least_squares(res, p, args=(s,), bounds=(lb, ub), ftol=1e-10, xtol=1e-10, max_nfev=4000).x
        s_new = np.sqrt(np.mean(E(p) ** 2, 0))
        done = np.all(np.abs(s_new - s) / s < 1e-3)
        s = s_new
        if done:
            break
    J = np.array([(res(p + h, s) - res(p - h, s)) / (2 * h[i])
                  for i, h in enumerate(np.diag(1e-6 * np.maximum(1, np.abs(p))))]).T
    ci = student_t.ppf(0.975, 4 * n - len(p)) * np.sqrt(np.diag(np.linalg.pinv(J.T @ J)))
    return {'p': p, 'ci': ci, 'crit': n * np.sum(np.log(s ** 2))}


def metrics(D, rows, O):
    """R2 and RMSE (percentage points) of X and of the selectivities."""
    return np.array([[1 - np.sum((D[v][rows] - O[v]) ** 2) / np.sum((D[v][rows] - D[v][rows].mean()) ** 2),
                      np.sqrt(np.mean((D[v][rows] - O[v]) ** 2))] for v in VAR])


def plot(p, D, runs, shape, path):
    """Experimental (symbols) and calculated (lines) concentrations."""
    color = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
    fig, ax = plt.subplots(*shape, figsize=(7.2, 2.4 * shape[0]))
    for a, k in zip(ax.flat, runs):
        r = np.flatnonzero(D['idx'] == k)
        tt = np.linspace(0, D['t'][r].max(), 200)
        Y = simulate(p, D, r[0], tt)
        for j, s in enumerate(['G', 'MAG', 'DAG', 'TAG']):
            a.plot(tt, Y[:, j], color=color[j])
            a.plot(D['t'][r], D['c'][r, j], 'o', color=color[j], ms=3, label=s)
        a.set_title(f"{D['T'][r[0]]:g} °C, {D['m'][r[0]]:g} g, {D['MR'][r[0]]:g}:1", fontsize=8)
        a.set_xlabel('Time (min)', fontsize=8)
        a.set_ylabel('C (mol L$^{-1}$)', fontsize=8)
        a.tick_params(labelsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(*ax.flat[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False, fontsize=8)
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # read and write in the folder of this file
    main()
