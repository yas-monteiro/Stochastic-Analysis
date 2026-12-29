# Import
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import curve_fit

# Constants
Q_cnst = 3
J_cnst = 1.0
Kb_cnst = 1
H_cnst = 0
N_cnst = 50

#=====================================================#

#Functions
@njit
def wolff_step(sigma, p_add, Q):
    """Imput: NxN matrix, and parameters as float. Returns a float representing the exchange of Energy after one step of Wolffs Algorithm. """
    N = sigma.shape[0]
    ci = np.random.randint(0, N)
    cj = np.random.randint(0, N)
    seed = sigma[ci, cj]
    new = np.random.randint(1, Q)    
    if new >= seed:
        new += 1                       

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

    # vira o cluster
    for i in range(N):
        for j in range(N):
            if in_cl[i, j]:
                sigma[i, j] = new
    return sigma

def jackknife(stat, B):
    """Imput: B: (n_blocks, ...) block means. stat: function of a mean vector. Computes Jackknife error."""
    n = len(B)
    full = stat(B.mean(0))
    reps = np.array([stat(np.delete(B, b, 0).mean(0)) for b in range(n)])
    err = np.sqrt((n - 1) / n * np.nansum((reps - np.nanmean(reps))**2))
    return full, err

def gamma_fit_xi(v):
    """Imput: Function G(k) as a list. Fits function and return xi."""
    Gamma = v[1:].reshape(len(ks), 2).mean(axis=1) - v[0]**2 

    def model(k, A, xi, c):
        return A * (np.exp(-k / xi) + np.exp(-(N_cnst - k) / xi)) + c

    try:
        popt, _ = curve_fit(model, ks, Gamma, p0=[max(Gamma[0], 1e-6), 1.0, 0.0],
                            bounds=([0, 0.05, -1], [np.inf, 1e3, 5]))
        return popt[1]
    except (RuntimeError, ValueError):
        return np.nan

#====================================================#

# Project
steps = 10000
burn_in = 1000
n_blocks = 20                
sigma0 = np.random.randint(1, Q_cnst+1, (N_cnst, N_cnst))

Temperature = np.concatenate([
    np.linspace(0.5, 0.9, 12, endpoint=False),
    np.linspace(0.9, 1.2, 60, endpoint=False),
    np.linspace(1.2, 2.5, 20),
])

Corr_len = []
E_Corr_len = []

ks = np.arange(1, N_cnst//2 + 1)

for idx, T in enumerate(Temperature):
    print(f"loading: {idx+1}/{len(Temperature)}")
    
    beta_cnst = 1 / (Kb_cnst * T)
    p_add = 1 - np.exp(-beta_cnst * J_cnst)
    curr_sigma = sigma0.copy()

    for _ in range(burn_in):
        wolff_step(curr_sigma, p_add, Q_cnst)

    L = (steps - burn_in) // n_blocks
    nk = len(ks)
    B = np.zeros((n_blocks, 1 + nk * 2))
    for b in range(n_blocks):
        sum_s = 0.0
        sum_ss = np.zeros((nk, 2))
        for _ in range(L):
            wolff_step(curr_sigma, p_add, Q_cnst)
            s = curr_sigma.astype(np.float64)
            sum_s += s.mean()
            for a, k in enumerate(ks):
                for ax in (0, 1):
                    sum_ss[a, ax] += np.mean(s * np.roll(s, -k, axis=ax))
        B[b, 0] = sum_s / L
        B[b, 1:] = sum_ss.ravel() / L

    xi, xi_err = jackknife(gamma_fit_xi, B)

    Corr_len.append(xi)
    E_Corr_len.append(xi_err)

#===============================================================#

#Plot
fig, ax = plt.subplots()
ax.set_xlabel("Temperature")
ax.set_ylabel("Correlation Length")
ax.set_title("Estimate of Correlation Length")
ax.grid(True)
ax.errorbar(Temperature, Corr_len, yerr=E_Corr_len, fmt='o-', capsize=2)
ax.set_yscale('log') 
ax.axvline(0.995, ls='--')

ax.set_yscale('log')
ticks = [0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5]
ax.set_yticks(ticks)
ax.set_yticklabels([str(t) for t in ticks])
ax.minorticks_off()

fig.tight_layout()
fig.savefig("Correlation Length.png")
