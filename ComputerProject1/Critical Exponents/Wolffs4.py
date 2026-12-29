# Import
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import curve_fit
from scipy.optimize import least_squares

# Constants
Q_cnst = 3
J_cnst = 1
Kb_cnst = 1
N_cnst = 40
T_critical = 1/np.log(1+np.sqrt(Q_cnst))

#=========================================#

# Functions 
def model(k, A, xi):
    return A * (np.exp(-k / xi) + np.exp(-(N_cnst - k) / xi))

def model_below(k, A, xi, C):
    return A * (np.exp(-k / xi) + np.exp(-(N_cnst - k) / xi)) + C

def Hamiltonian(sigma):
    """Imput: NxN matrix. Returns the Hamiltonian of said matrix."""
    if sigma.shape[0] != sigma.shape[1]:
        print("Error")
    bonds = np.sum(sigma == np.roll(sigma, 1, 0)) + np.sum(sigma == np.roll(sigma, 1, 1))
    return -J_cnst * bonds

@njit
def wolff_step(sigma, p_add, Q, J):
    """Imput: NxN matrix, and parameters as float. 
    Updates sigma in place and returns a float representing the exchange of Energy after one step of Wolffs Algorithm. """
    N = sigma.shape[0]
    ci = np.random.randint(0, N)
    cj = np.random.randint(0, N)
    seed = sigma[ci, cj]
    new = np.random.randint(1, Q+1)      
    while new == seed:
        new = np.random.randint(1, Q+1) 

    in_cl = np.zeros((N, N), dtype=np.bool_)
    stack_i = np.empty(N*N, dtype=np.int64)
    stack_j = np.empty(N*N, dtype=np.int64)
    in_cl[ci, cj] = True
    stack_i[0] = ci; stack_j[0] = cj; top = 1

    while top > 0:
        top -= 1
        i = stack_i[top]; j = stack_j[top]
        for k in range(4):
            if k == 0:   ni, nj = (i-1) % N, j
            elif k == 1: ni, nj = (i+1) % N, j
            elif k == 2: ni, nj = i, (j-1) % N
            else:        ni, nj = i, (j+1) % N
            if sigma[ni, nj] == seed and not in_cl[ni, nj] and np.random.random() < p_add:
                in_cl[ni, nj] = True
                stack_i[top] = ni; stack_j[top] = nj; top += 1

    dE = 0.0
    for i in range(N):
        for j in range(N):
            if in_cl[i, j]:
                for k in range(4):
                    if k == 0:   ni, nj = (i-1) % N, j
                    elif k == 1: ni, nj = (i+1) % N, j
                    elif k == 2: ni, nj = i, (j-1) % N
                    else:        ni, nj = i, (j+1) % N
                    if not in_cl[ni, nj]:
                        if sigma[ni, nj] == seed:  dE += J
                        elif sigma[ni, nj] == new: dE -= J

    for i in range(N):
        for j in range(N):
            if in_cl[i, j]:
                sigma[i, j] = new
    return dE

def gamma_from_sums(sum_s, sum_ss, M):
    """Imput: samples. Returns Gamma."""
    mean_s = sum_s / M
    Gamma = []
    for a, k in enumerate(ks):
        total = 0.0
        for ax in (0, 1):
            ss = sum_ss[a, ax] / M
            total += np.mean(ss - mean_s * np.roll(mean_s, -k, axis=ax))
        Gamma.append(total / 2)    
    return np.array(Gamma)

def fit_xi(Gamma, below):
    """Imput: Function Gamma as a list and boolean. Fits xi and returns."""
    k_fit = ks[fit_mask]
    G_fit = Gamma[fit_mask]
    try:
        if below:
            popt, pcov = curve_fit(model_below, k_fit, G_fit,
                                   p0=[max(G_fit[0] - G_fit[-1], 1e-6), 1.0, max(G_fit[-1], 0.0)],
                                   bounds=([0, 0.05, 0], [np.inf, 1e3, 1]))
        else:
            popt, pcov = curve_fit(model, k_fit, G_fit,
                                   p0=[max(G_fit[0], 1e-6), 1.0],
                                   bounds=([0, 0.05], [np.inf, 1e3]))
        return popt[1]
    except (RuntimeError, ValueError):
        return np.nan

def specific_heat_error(E, beta, N, n_blocks=40):
    """Imput: List of samples and float parameters. Computes the error bar using Jackknife."""
    E = np.asarray(E) 
    L = len(E) // n_blocks
    E = E[:L*n_blocks]
    Cs = []
    for b in range(n_blocks):
        keep = np.ones(len(E), dtype=bool)
        keep[b*L:(b+1)*L] = False            
        Cs.append(beta**2 * E[keep].var(ddof=1) / N)
    Cs = np.array(Cs)
    return np.sqrt((n_blocks-1) / n_blocks * np.sum((Cs - Cs.mean())**2))

def jackknife_error(reps):
    """Imput: List of samples. Computates the error using Jackknife."""
    reps = np.array(reps)
    if np.all(np.isnan(reps)):
        return np.nan
    n = len(reps)
    return np.sqrt((n - 1) / n * np.nansum((reps - np.nanmean(reps))**2))

def c_joint_fit(x, c_up, e_up, c_dn, e_dn):
    """Fit c = c0 + A*eps^(-alpha) on both sides with one common alpha."""
    f = lambda e, c0, A, a: c0 + A * e**(-a)
    def res(p):
        a, c0u, Au, c0d, Ad = p
        return np.concatenate([(np.asarray(c_up) - f(x, c0u, Au, a)) / np.asarray(e_up),
                               (np.asarray(c_dn) - f(x, c0d, Ad, a)) / np.asarray(e_dn)])
    best = None
    for a0 in (0.2, 0.5, 0.9):                    # several starting points
        r = least_squares(res, [a0, 0, 1, 0, 1], bounds=([0, -20, 0, -20, 0], [3, 20, 100, 20, 100]))
        if best is None or r.cost < best.cost:
            best = r
    cov = np.linalg.inv(best.jac.T @ best.jac)
    return best.x, np.sqrt(np.diag(cov)), 2 * best.cost / (len(best.fun) - 5)

def nu_joint_fit(eps, xi_up, e_up, xi_dn, e_dn, rel_floor=0.03):
    """Fit xi = xi0 + A*epx^(-nu) on both sides with one common nu."""
    n = len(eps)
    y = np.log(np.concatenate([xi_up, xi_dn]))
    s = np.sqrt(np.concatenate([e_up / xi_up, e_dn / xi_dn])**2 + rel_floor**2)
    X = np.zeros((2 * n, 3)); X[:n, 0] = 1; X[n:, 1] = 1     
    X[:, 2] = -np.log(np.concatenate([eps, eps]))            
    Xw, yw = X / s[:, None], y / s
    sol = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    cov = np.linalg.inv(Xw.T @ Xw)
    chi2dof = np.sum((yw - Xw @ sol)**2) / (2 * n - 3)
    return sol[2], np.sqrt(cov[2, 2] * max(chi2dof, 1)), chi2dof, sol[:2]

#==============================================#

# Project:
burn_in = 1000
sigma0 = np.random.randint(1, Q_cnst+1, (N_cnst, N_cnst))

size = 40
n_blocks = 20
eps = np.logspace(np.log10(0.05), np.log10(0.15), size)
Temp1 = [T_critical*(1+e) for e in eps]
Temp2 = [T_critical*(1-e) for e in eps]
beta1 = [1/(Kb_cnst*T) for T in Temp1]
beta2 = [1/(Kb_cnst*T) for T in Temp2]

ks = np.arange(1, N_cnst//2 + 1)

fit_mask = ks <= N_cnst//4

Specific_heat, C_err = [], []
Corr_len, xi_err = [], []    

load = 0
for beta_cnst in beta1+beta2:
    load += 1
    print(f"loading {load} of {len(beta1+beta2)}")

    below = load > len(beta1)
    steps = 20000 if below else 400000
    every = 10 if below else 100         

    sample = []
    curr_sigma = sigma0.copy()
    E = Hamiltonian(curr_sigma)
    p_add = 1 - np.exp(-beta_cnst * J_cnst)

    for _ in range(burn_in):
        E += wolff_step(curr_sigma, p_add, Q_cnst, J_cnst)


    bsum_s  = np.zeros((n_blocks, N_cnst, N_cnst))
    bsum_ss = np.zeros((n_blocks, len(ks), 2, N_cnst, N_cnst))
    bM = np.zeros(n_blocks)

    for n in range(steps - burn_in):

        E += wolff_step(curr_sigma, p_add, Q_cnst, J_cnst)
        sample.append(E)

        if n % every == 0:
            b = n * n_blocks // (steps - burn_in)
            s = curr_sigma.astype(np.float64)
            bsum_s[b] += s
            for a, k in enumerate(ks):
                for ax in (0, 1):
                    bsum_ss[b, a, ax] += s * np.roll(s, -k, axis=ax)
            bM[b] += 1

    sum_s, sum_ss, M = bsum_s.sum(0), bsum_ss.sum(0), bM.sum()

    Gamma = gamma_from_sums(sum_s, sum_ss, M)
    xi = fit_xi(Gamma, below)

    xi_reps = [fit_xi(gamma_from_sums(sum_s - bsum_s[b], sum_ss - bsum_ss[b], M - bM[b]), below)
               for b in range(n_blocks)]
    xi_e = jackknife_error(xi_reps)

    if np.isfinite(xi) and xi > N_cnst/4:
        print(f"  AVISO: xi = {xi:.1f} e grande comparado com N = {N_cnst}")

    Corr_len.append(xi)
    xi_err.append(xi_e)

    est_E = np.mean(sample)
    est_V = np.var(sample, ddof=1)

    Specific_heat.append((Kb_cnst*(beta_cnst**2)*est_V) / (N_cnst**2))
    C_err.append(specific_heat_error(sample, beta_cnst, N_cnst**2))

p, pe, chi2dof = c_joint_fit(eps, Specific_heat[:size], C_err[:size], Specific_heat[size:], C_err[size:])
gamma1, gamma1_err = p[0], pe[0]

print(f"exponent Specific Heat: {gamma1}+-{gamma1_err}")
print(f"Chi2dof: {chi2dof}")

p_nu, pe_nu, chi2dof_nu, lnxi0 = nu_joint_fit(eps, Corr_len[:size], np.array(xi_err[:size]), Corr_len[size:], np.array(xi_err[size:]))
nu1, nu1_err = p_nu, pe_nu
print(f"Exponent Correlation Length: {nu1}+-{nu1_err}")
print(f"Chi2dof: {chi2dof_nu}")

#==================================================#

#Plots
fig, bx = plt.subplots()
bx.set_title(r"Specific heat near $T_c$")
bx.errorbar(eps, Specific_heat[:size], yerr=C_err[:size], fmt='o', capsize=2, label=rf"$T > T_c$")
bx.errorbar(eps, Specific_heat[size:], yerr=C_err[size:], fmt='s', capsize=2, label=rf"$T < T_c$")
bx.plot(eps, p[1] + p[2] * eps**(-p[0]), color='C0', ls='-',
        label=rf"joint fit $c_0 + A\,\varepsilon^{{-\gamma}}$: $\gamma={gamma1:.2f}\pm{gamma1_err:.2f}$")  
bx.plot(eps, p[3] + p[4] * eps**(-p[0]), color='C1', ls='-')        # T < Tc
bx.set_xscale("log"); bx.set_yscale("log")
bx.set_xlabel(r"$\varepsilon = |T - T_c|/T_c$"); 
bx.set_ylabel(r"Specific heat per site, $C$ ($k_B$)"); 
bx.legend()
plt.tight_layout()
fig.savefig("plot1.png") 

fig, ax = plt.subplots()
ax.set_title(r"Correlation length near $T_c$")
ax.errorbar(eps, Corr_len[:size], yerr=xi_err[:size], fmt='o', capsize=2, label=rf"$T > T_c$")
ax.errorbar(eps, Corr_len[size:], yerr=xi_err[size:], fmt='s', capsize=2, label=rf"$T < T_c$")
ax.plot(eps, np.exp(lnxi0[0]) * eps**(-nu1), color='C0', ls='-',
        label=rf"joint fit $\xi_0\,\varepsilon^{{-\delta}}$: $\delta_{{\rm eff}}={nu1:.2f}\pm{nu1_err:.2f}$")  
ax.plot(eps, np.exp(lnxi0[1]) * eps**(-nu1), color='C1', ls='-')    # T < Tc
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\varepsilon = |T - T_c|/T_c$")
ax.set_ylabel(r"Correlation length $\xi$")
ax.legend()
plt.tight_layout()
fig.savefig("plot2.png")  
