import sys
import os

# Add parent directory to sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

import numpy as np
import math
import matplotlib.pyplot as plt
import functools
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from stochastic_volterra import generate_bm_2d_sine_kernel_samples
from helpers import choose_predictor_paths, generate_coefficients, dump_data_txt, get_file_name

n = 100               # Number of time steps
T = 1                 # Ending time
N = 1000               # Number of trials
d = 2                 # Dimension of x
K = 4                 # Signature cutoff
qs = [2, 4, 6]        # Different number of predictors
itos = [True, False]  # Ito/Stratanovich or both
samples = 200         # number of sample points
err_std_dev = 0.01    # standard deviation of gaussian error

rhos = np.arange(-0.9, 1, 0.1)
# Color coding for different values of q
colors = {
    2: "orange",
    4: "blue",
    6: "green"
}

mse_values = []

for is_ito in itos:
    for q in qs:
        mse = []
        for rho in rhos:
            current_mse = []
            for _ in range(N):
                pred_paths = choose_predictor_paths(d + 1, K, q)
                beta_true = generate_coefficients(q)

                X, y = generate_bm_2d_sine_kernel_samples(math.pi, rho, n, T, pred_paths, beta_true, samples, err_std_dev, is_ito)
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)

                reg = LassoCV(cv=5).fit(X_train, y_train)

                y_fit = reg.predict(X_test)
                
                current_mse.append(mean_squared_error(y_test, y_fit))

            mse.append(np.mean(current_mse))
        print("Finished q =", q, "and ito =", str(is_ito))
        plt.plot(rhos, np.array(mse), label=f"q = {q}", linestyle="-." if is_ito else ":", color=f"{colors[q]}")
        
        mse_values.append({
            "q": q,
            "is_ito": is_ito,
            "mse": mse
        })

output_file = get_file_name(__file__)
dump_data_txt(output_file, mse_values)

plt.legend()
plt.xlabel("rho")
plt.xticks(ticks=np.arange(-1.0, 1.1, 0.2))
plt.ylabel("MSE")
plt.title("MSE (Lasso) of Different No. of Predictors (q) of\nIto (Dashdot) vs Stratanovich (Dot) Signatures for 2-D Volterra")
plt.savefig(f"{output_file}.png")
