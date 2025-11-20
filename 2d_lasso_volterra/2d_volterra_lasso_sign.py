import sys
import os

# Add parent directory to sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

import numpy as np
import math
import json
import matplotlib.pyplot as plt
import functools
from sklearn.linear_model import LassoCV

from stochastic_volterra import generate_bm_2d_sine_kernel_samples
from helpers import choose_predictor_paths, generate_coefficients, dump_data_txt, get_file_name

n = 100               # Number of time steps
T = 1                 # Ending time
N = 10              # Number of trials
d = 2                 # Dimension of x
K = 4                 # Signature cutoff
qs = [2, 4, 6]        # Different number of predictors
samples = 100         # number of sample points
err_std_dev = 0.01    # standard deviation of gaussian error

rhos = np.arange(-0.9, 1, 0.1)
itos = [True, False]
# Color coding for different values of q
colors = {
    2: "orange",
    4: "blue",
    6: "green"
}

total_cons_rate = []

for ito in itos:
    for q in qs:
        cons_rate = []
        for rho in rhos:
            fail_count = 0
            for _ in range(N):
                # Dimension is d + 1 as it is augmented with time
                pred_paths = choose_predictor_paths(d + 1, K, q)
                beta_true = generate_coefficients(q)

                X, y = generate_bm_2d_sine_kernel_samples(math.pi, rho, n, T, pred_paths, beta_true, samples, err_std_dev, is_ito=ito)
                
                reg = LassoCV(cv=5).fit(X, y)
                estimated_coeffs = reg.coef_

                for (i, x) in enumerate(estimated_coeffs):
                    if x * beta_true[i] <= 0:
                        fail_count += 1
                        break
            cons_rate.append(1 - fail_count / N)

        print("Finished q =", q)
        total_cons_rate.append(cons_rate)
        plt.plot(rhos, np.array(cons_rate), label=f"q = {q}", linestyle="-." if ito else ":", color=f"{colors[q]}")

output_file = get_file_name(__file__)
dump_data_txt(output_file, total_cons_rate)

plt.legend()
plt.xlabel("rho")
plt.xticks(ticks=np.arange(-1.0, 1.1, 0.2))
plt.ylabel("Consistency Rate")
plt.title("Consistency Rate of Different No. of Predictors (q) of\nIto (Dashdot) vs Stratanovich (Dot) for 2-D Volterra")
plt.savefig("2d_volterra_lasso_sign_test.png")
