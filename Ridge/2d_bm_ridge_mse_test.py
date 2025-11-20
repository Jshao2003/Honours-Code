import sys
import os
import json

# Add parent directory to sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from brownian_motion import generate_2d_bm_samples
from helpers import choose_predictor_paths, generate_coefficients

n = 100               # Number of time steps
T = 1                 # Ending time
N = 500               # Number of trials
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

for is_ito in itos:
    for q in qs:
        mse = []
        for rho in rhos:
            current_mse = []
            for _ in range(N):
                pred_paths = choose_predictor_paths(d, K, q)
                beta_true = generate_coefficients(q)

                X, y = generate_2d_bm_samples(rho, n, T, pred_paths, beta_true, samples, err_std_dev, is_ito)
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)

                reg = RidgeCV(cv=5).fit(X_train, y_train)

                y_fit = reg.predict(X_test)
                
                current_mse.append(mean_squared_error(y_test, y_fit))

            mse.append(np.mean(current_mse))
        print("Finished q =", q, "and ito =", str(is_ito))
        plt.plot(rhos, np.array(mse), label=f"q = {q}", linestyle="-." if is_ito else ":", color=f"{colors[q]}")
        with open("mse_data.txt", "a") as f:
            json.dump(mse, f, indent=2)
            f.write("\n")

plt.legend()
plt.xlabel("rho")
plt.xticks(ticks=np.arange(-1.0, 1.1, 0.2))
plt.ylabel("MSE")
plt.title("MSE (Ridge) of Different No. of Predictors (q) of\nIto (Dashdot) vs Stratanovich (Dot) Signatures for 2-D BM")
plt.savefig("Ridge_BM_Ito_vs_Stratanovich_MSE.png")
