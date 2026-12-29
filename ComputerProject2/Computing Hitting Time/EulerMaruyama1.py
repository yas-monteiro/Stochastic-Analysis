# Euler-Maruyama scheme
# Xn+1 = Xn + b(Xn)dtn + s(Xn)dWt

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy
from scipy.integrate import quad

rng = np.random.default_rng()

Time_Limit = 100000000
dt = 0.0001
N = 100000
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

def log_cosh(x):
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - np.log(2.0)

def V1(x):
    return 0.5 * x**2 - log_cosh(x)

def exact_T(eps, x0):
    def inner(y):
        vy = V1(y)
        val, _ = quad(lambda z: np.exp((vy - V1(z)) / eps), y, np.inf)
        return val

    total, err = quad(inner, 0.0, x0)
    return total / eps, err / eps

psi = 0.4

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

print(f"Expectation of Hitting Time for psi {psi:.6f}: {E_HT:.6f} +- {Err_HT:.6f}")
if x.size > 0:
    print(f"Aviso: {x.size} trajetórias atingiram o Time_Limit.")

T_ex, err = exact_T(0.4, 1.0)
print(f"eps = 0.4 -> T_exato = {T_ex:.6f} (erro quad ~ {err:.1e})")
