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
N_cnst = 50

#==================================================#

# Functions
@njit
def run_chain(sigma, beta, J, H, Q, steps, burn_in):
    """
    Imput: NxN matrix and parameters as float.
    Runs the Wolff chain + Metropolis test. 
    Updates sigma in place and returns samples from M = sum of spins.
    """

    N = sigma.shape[0]
    p_add = 1.0 - np.exp(-beta * J)
    in_cl = np.zeros((N, N), dtype=np.bool_)
    cl_i = np.empty(N*N, dtype=np.int64)   
    cl_j = np.empty(N*N, dtype=np.int64)
    samples = np.empty(steps - burn_in, dtype=np.float64)
    M = 0.0
    for i in range(N):
        for j in range(N):
            M += sigma[i, j]               

    for count in range(steps):
        ci = np.random.randint(0, N)
        cj = np.random.randint(0, N)
        seed = sigma[ci, cj]
        new = np.random.randint(1, Q)      
        if new >= seed:
            new += 1                          

        in_cl[ci, cj] = True
        cl_i[0] = ci; cl_j[0] = cj
        n_c = 1; head = 0
        while head < n_c:
            i = cl_i[head]; j = cl_j[head]; head += 1
            for k in range(4):
                if k == 0:   ni, nj = (i-1) % N, j
                elif k == 1: ni, nj = (i+1) % N, j
                elif k == 2: ni, nj = i, (j-1) % N
                else:        ni, nj = i, (j+1) % N
                if sigma[ni, nj] == seed and not in_cl[ni, nj] and np.random.random() < p_add:
                    in_cl[ni, nj] = True
                    cl_i[n_c] = ni; cl_j[n_c] = nj; n_c += 1

        dM = n_c * (new - seed)
        dE_field = -H * dM
        accept = dE_field <= 0 or np.random.random() < np.exp(-beta * dE_field)

        for m in range(n_c):
            if accept:
                sigma[cl_i[m], cl_j[m]] = new
            in_cl[cl_i[m], cl_j[m]] = False     
        if accept:
            M += dM

        if count >= burn_in:
            samples[count - burn_in] = M
    return samples

def error_of_mean(E, n_blocks=40):
    """Imput: List of samples. Computates the error bar using Blocking."""
    E = np.asarray(E)
    L = len(E) // n_blocks
    blocks = E[:L*n_blocks].reshape(n_blocks, L).mean(axis=1)
    return blocks.std(ddof=1) / np.sqrt(n_blocks)

#==============================================#

# Project
steps = 10000
burn_in = 1000
sigma0 = np.random.randint(1, Q_cnst+1, (N_cnst, N_cnst))

h_list = np.concatenate(([0.0], np.logspace(-4, np.log10(3), 99)))
Temperature = np.array([0.4, 0.7, 0.85, 0.95, 0.995, 1.05, 1.15, 1.3, 1.6, 2.0])

Tc_exact = 1 / np.log(1 + np.sqrt(3)) 

results = {}

for k, T in enumerate(Temperature):
    beta_cnst = 1 / (Kb_cnst * T)
    print(f"loading: T {k+1}/{len(Temperature)}")

    magnetization, M_err = [], []
    curr_sigma = sigma0.copy()

    for H_cnst in h_list:
        sample = run_chain(curr_sigma, beta_cnst, J_cnst, H_cnst, Q_cnst, steps, burn_in)
        magnetization.append(sample.mean() / N_cnst**2)
        M_err.append(error_of_mean(sample) / N_cnst**2)

    results[T] = (np.array(magnetization), np.array(M_err))  

#===============================================#

#Plot
Ts = sorted(results.keys())
colors = plt.cm.coolwarm(np.linspace(0, 1, len(Ts))) 

fig, ax = plt.subplots(figsize=(7, 5))

for T, color in zip(Ts, colors):
    m, e = results[T]
    ax.errorbar(h_list, m, yerr=e, fmt='o-', capsize=2, color=color, label=f"T = {T:.3g}")

ax.set_xscale('symlog', linthresh=1e-4)
ax.set_xlabel("h")
ax.set_ylabel("Magnetization per site")
ax.set_title("Magnetization vs field for several temperatures")
ax.grid(True, alpha=0.3)
ax.legend(ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig("magnetization_combined.png", dpi=200)