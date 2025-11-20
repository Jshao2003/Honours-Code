import sys
import os
import json

# Add parent directory to sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import RidgeCV, LassoCV, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from brownian_motion import generate_2d_bm_samples
from helpers import choose_predictor_paths, generate_coefficients

n = 100               # Number of time steps
T = 1                 # Ending time
N = 1000               # Number of trials
d = 2                 # Dimension of x
K = 4                 # Signature cutoff
qs = [2, 4, 6]        # Different number of predictors
is_ito = True
samples = 200         # number of sample points
err_std_dev = 0.01    # standard deviation of gaussian error

rhos = np.arange(-0.9, 1, 0.1)
# Color coding for different values of q
colors = {
    2: "orange",
    4: "blue",
    6: "green"
}

for q in qs:
    mse_lasso = []
    mse_ridge = []
    mse_ols = []
    for rho in rhos:
        current_mse_lasso = []
        current_mse_ridge = []
        current_mse_ols = []
        for _ in range(N):
            pred_paths = choose_predictor_paths(d, K, q)
            beta_true = generate_coefficients(q)

            X, y = generate_2d_bm_samples(rho, n, T, pred_paths, beta_true, samples, err_std_dev, is_ito)
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)

            ridge_reg = RidgeCV(cv=5, fit_intercept=False).fit(X_train, y_train)

            y_ridge_fit = ridge_reg.predict(X_test)

            current_mse_ridge.append(mean_squared_error(y_test, y_ridge_fit))

            lasso_reg = LassoCV(cv=5, fit_intercept=False).fit(X_train, y_train)

            y_lasso_fit = lasso_reg.predict(X_test)
            
            current_mse_lasso.append(mean_squared_error(y_test, y_lasso_fit))

            ols_reg = LinearRegression(fit_intercept=False).fit(X_train, y_train)

            y_ols_fit = ols_reg.predict(X_test)
            
            current_mse_ols.append(mean_squared_error(y_test, y_ols_fit))

        mse_lasso.append(np.mean(current_mse_lasso))
        mse_ridge.append(np.mean(current_mse_ridge))
        mse_ols.append(np.mean(current_mse_ols))
    print("Finished q =", q)

    plt.plot(rhos, np.array(mse_lasso), label=f"q = {q}", linestyle="-.", color=f"{colors[q]}")
    plt.plot(rhos, np.array(mse_ridge), label=f"q = {q}", linestyle=":", color=f"{colors[q]}")

    with open("Ridge/2d_bm_ridge_ito_lasso_vs_ridge_mse_data.txt", "a") as f:
        json.dump({
            "lasso": mse_lasso,
            "ridge": mse_ridge,
            "ols": mse_ols,
            "q": q
        }, f, indent=2)
        f.write("\n")

plt.legend()
plt.xlabel("rho")
plt.xticks(ticks=np.arange(-1.0, 1.1, 0.2))
plt.ylabel("MSE")
plt.title("MSE of Different No. of Predictors (q) of\n Lasso (Dashdot) vs Ridge (Dot) with Ito Signatures for 2-D BM")
plt.savefig("Ridge_BM_Ito_Lasso_vs_Ridge_MSE.png")
