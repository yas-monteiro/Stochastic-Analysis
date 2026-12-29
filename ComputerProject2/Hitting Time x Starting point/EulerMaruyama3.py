# Euler-Maruyama scheme
# Xn+1 = Xn + b(Xn)dtn + s(Xn)dWt

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng()

psi = 0.4
Time_Limit = 1000000
dt = 0.0005
N = 10000

def p_pos(x,y):
    return 1/(2*np.pi) * np.exp(-((x-1)**2 + y**2)/2)

def p_neg(x,y):
    return 1/(2*np.pi) * np.exp(-((x+1)**2 + y**2)/2)

def p(x,y):
    return (p_pos(x,y) + p_neg(x,y))/2

def dV(x,y):
    pos = p_pos(x,y)
    neg = p_neg(x,y)
    return np.array([-((x-1)*pos + (x+1)*neg)/(pos + neg), -y])

def estimate_ht(x0):
    hitting_time = []
    sigma = np.sqrt(2 * psi * dt)
    Xt = np.array([x0 for _ in range(N)])
    step = 0
    
    while step <= Time_Limit:
        step += 1
        dW = rng.standard_normal(Xt.shape)

        Xt[:, 0] += (np.tanh(Xt[:, 0]) - Xt[:, 0]) * dt + sigma * dW[:, 0]
        Xt[:, 1] += -Xt[:, 1] * dt + sigma * dW[:, 1]

        if x0[0] >= 0:
            crossed = Xt[:, 0] <= 0
        else:
            crossed = Xt[:, 0] >= 0

        if np.any(crossed):
            n_crossed = np.count_nonzero(crossed)
            hitting_time.extend([step * dt] * n_crossed)
            Xt = Xt[~crossed]
            if Xt.size == 0:
                break

    hitting_time = np.array(hitting_time)
    E_HT = np.mean(hitting_time)
    Err_HT = hitting_time.std(ddof=1) / np.sqrt(len(hitting_time))

    print(f"Expectation of Hitting Time for x0 {x0}: {E_HT:.6f} +- {Err_HT:.6f}")
    if Xt.size > 0:
        print(f"Aviso: {Xt.size/2} trajetórias atingiram o Time_Limit.")

    return (E_HT, Err_HT)


l = np.linspace(-2, 2)

HT_xcnst = []
ErrHT_xcnst = []

HT_ycnst = []
ErrHT_ycnst = []

for point in l:
    x0 = (1.0, point)
    y0 = (point, 1.0)

    hx = estimate_ht(x0)
    hy = estimate_ht(y0)
   
    HT_xcnst.append(hx[0])
    ErrHT_xcnst.append(hx[1])

    HT_ycnst.append(hy[0])
    ErrHT_ycnst.append(hy[1])

x0_vals = np.logspace(np.log10(0.001), np.log10(1), 50)
HT_orig = []
ErrHT_orig = []

for x0 in x0_vals:
    x0 = (x0, 0.0)

    hx = estimate_ht(x0)
    HT_orig.append(hx[0])
    ErrHT_orig.append(hx[1])

plt.figure()
plt.errorbar(l, HT_xcnst, yerr = ErrHT_xcnst)
plt.title("Hitting Time: X0 constant")
plt.xlabel("Values for y0 - (1.0, y0)")
plt.ylabel("Hitting Time")
plt.savefig("Hitting Time X cnst")

plt.figure()
plt.errorbar(l, HT_ycnst, yerr = ErrHT_ycnst)
plt.title("Hitting Time: Y0 constant")
plt.xlabel("Values for x0 - (x0, 1.0)")
plt.ylabel("Hitting Time")
plt.savefig("Hitting Time Y cnst")

plt.figure()
plt.errorbar(x0_vals, HT_orig, yerr = ErrHT_orig)
plt.title("Hitting Time Near Origin")
plt.xlabel("Values for x0 - (x0, 0.0)")
plt.ylabel("Hitting Time")
plt.savefig("Hitting Time Near Origin")