# Import
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numba import njit

# Constants
Q_cnst = 3
J_cnst = 1.0
Kb_cnst = 1
H_cnst = 0
N_cnst = 70

#===============================================#

# Functions
def Hamiltonian(sigma):
    """Imput: NxN matrix. Returns the Hamiltonian of said matrix."""
    bonds = np.sum(sigma == np.roll(sigma, 1, 0)) + np.sum(sigma == np.roll(sigma, 1, 1))
    return -J_cnst * bonds - H_cnst * np.sum(sigma == 1)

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

def error_of_mean(E, n_blocks=40):
    """Imput: List of samples. Computates the error bar using Blocking."""
    E = np.asarray(E)
    L = len(E) // n_blocks
    blocks = E[:L*n_blocks].reshape(n_blocks, L).mean(axis=1)
    return blocks.std(ddof=1) / np.sqrt(n_blocks)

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

def peak_location(T, C, sigma, half_window=5):
    i0 = np.argmax(C)
    lo, hi = max(0, i0-half_window), min(len(T), i0+half_window+1)
    a, b, c = np.polyfit(T[lo:hi], C[lo:hi], 2, w=1/sigma[lo:hi])
    return -b/(2*a)

#==========================================================================#

# Project
steps = 10000
burn_in = 1000
curr_sigma = np.random.randint(1, Q_cnst+1, (N_cnst, N_cnst))

Temperature = np.concatenate((np.linspace(0.1, 0.8, 30), np.linspace(0.8, 1.3, 100), np.linspace(1.3, 2, 30)))
Internal_energy, U_err, Specific_heat, C_err = [], [], [], []

for k, T in enumerate(Temperature):
    beta_cnst = 1 / (Kb_cnst * T)
    print(f"loading: {k+1} of {len(Temperature)}")

    E = Hamiltonian(curr_sigma)            
    p_add = 1 - np.exp(-beta_cnst * J_cnst)

    sample = []
    for count in range(steps):
        E += wolff_step(curr_sigma, p_add, Q_cnst, J_cnst)
        if count >= burn_in:
            sample.append(E)

    sample = np.array(sample)
    Ntot = N_cnst**2
    Internal_energy.append(sample.mean() / Ntot)
    U_err.append(error_of_mean(sample) / Ntot)
    Specific_heat.append(Kb_cnst * beta_cnst**2 * sample.var(ddof=1) / Ntot)
    C_err.append(specific_heat_error(sample, beta_cnst, Ntot))


rng = np.random.default_rng()
Tc_boot = [peak_location(Temperature, np.array(Specific_heat) + rng.normal(0, C_err), np.array(C_err))    for _ in range(2000)]
Tc = np.mean(Tc_boot); 
dTc_stat = np.std(Tc_boot, ddof=1)

#=========================================================#

#Plots
fig, ax = plt.subplots()
ax.errorbar(Temperature, Internal_energy, yerr=U_err, fmt='o-', capsize=2)
ax.set_xlabel("Temperature"); ax.set_ylabel("Internal Energy")
ax.set_title("Estimate of Internal Energy"); ax.grid(True)
ax.axvline(Tc, ls='--', label=f'$T_c$ = {Tc:.3f} $\pm$ {dTc_stat:.3f}')
ax.legend()
fig.savefig("Internal Energy.png")

fig, bx = plt.subplots()
bx.errorbar(Temperature, Specific_heat, yerr=C_err, fmt='o-', capsize=2)
bx.set_xlabel("Temperature"); bx.set_ylabel("Specific Heat")
bx.set_title("Estimate of Specific Heat"); bx.grid(True)
bx.axvline(Tc, ls='--', label=f'$T_c$ = {Tc:.3f} $\pm$ {dTc_stat:.3f}')
bx.legend()
fig.savefig("Specific Heat.png")