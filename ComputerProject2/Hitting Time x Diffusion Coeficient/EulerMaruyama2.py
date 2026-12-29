# Euler-Maruyama scheme
# Xn+1 = Xn + b(Xn)dtn + s(Xn)dWt

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng()

psi_list = np.logspace(np.log10(10.0), np.log10(0.0005), 50)
Time_Limit = 100000000
dt = 0.0005
N = 50000
x0 = 1.0

def p_pos(x):
    return 1/(2*np.pi) * np.exp(-((x-1)**2)/2)

def p_neg(x):
    return 1/(2*np.pi) * np.exp(-((x+1)**2)/2)

def p(x):
    return (p_pos(x) + p_neg(x))/2

def dV(x):
    pos = p_pos(x)
    neg = p_neg(x)
    return -((x-1)*pos + (x+1)*neg)/(pos + neg)

tau_list = []
tau_err = []

for psi in psi_list:

    hitting_time = []
    sigma = np.sqrt(2 * psi * dt)
    x = np.array([x0 for _ in range(N)])
    step = 0

    while step <= Time_Limit:
        step += 1

        dW = rng.standard_normal(x.size)
        x = x + (np.tanh(x)-x)*dt + sigma*dW

        crossed = x <= 0

        if np.any(crossed):
            n_crossed = np.count_nonzero(crossed)
            hitting_time.extend([step * dt] * n_crossed)
            x = x[~crossed]
            if x.size == 0:
                break


    hitting_time = np.array(hitting_time)
    E_HT = np.mean(hitting_time)
    Err_HT = hitting_time.std(ddof=1) / np.sqrt(len(hitting_time))

    tau_list.append(E_HT)
    tau_err.append(Err_HT)

    print(f"Expectation of Hitting Time for psi {psi:.6f}: {E_HT:.6f} +- {Err_HT:.6f}")
    if x.size > 0:
        print(f"Aviso: {x.size} trajetórias atingiram o Time_Limit.")

log_x = np.log(psi_list)
log_y = np.log(tau_list)

(slope, intercept), cov = np.polyfit(log_x, log_y, 1, cov=True)
slope_err = np.sqrt(cov[0, 0])
print(f"Inclinação: {slope:.4f} +- {slope_err:.4f}")
print(f"Intercepto: {intercept:.4f} (C = {np.exp(intercept):.4f})")

plt.errorbar(psi_list, tau_list, yerr = tau_err)
plt.xscale("log")
plt.yscale("log")
plt.gca().invert_xaxis()
plt.xlabel("Diffusion coefficient")
plt.ylabel("Hitting Time")
plt.savefig("Hitting Time graph")