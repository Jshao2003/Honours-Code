import sys
import os

# Add parent directory to sys.path
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

import json
import numpy as np
import matplotlib.pyplot as plt
import functools
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from stochastic_volterra import generate_bm_sine_kernel_samples
from helpers import choose_predictor_paths, generate_coefficients, dump_data_txt, get_file_name

from itertools import product, permutations

def all_orderings_with_repeats(numbers, max_len):
    length = len(numbers)

    queue = [[x] for x in numbers]
    all_orderings = [[]] + queue

    if max_len == 1:
        return all_orderings

    while len(all_orderings) != length ** (max_len - 1) / (max_len - 1) and len(queue) != 0:
        elem = queue.pop(0)
        if len(elem) < max_len:
            for x in numbers:
                all_orderings.append(elem + [x])
                queue.append(elem + [x])
    
    return all_orderings

path_mappings = {}

n = 100               # Number of time steps
T = 1                 # Ending time
N = 1000              # Number of trials
d = 2                 # Dimension of x
Ks = [1, 2, 3, 4]     # Signature cutoffs
samples = 200         # number of sample points
err_std_dev = 0.01     # standard deviation of gaussian error
nums = [i for i in range(1, d + 1)]      # Indices of components

for K in Ks:
    path_mappings[K] = all_orderings_with_repeats(nums, K)

lasso_mse = []
ridge_mse = []

zero_count = {}

for K in Ks:
    current_lasso_mse = []
    current_ridge_mse = []
    
    shrink_coeff_count = {}
    for _ in range(N):
        pred_paths = path_mappings[K]

        beta_true = generate_coefficients((2 ** (K + 1) - 1))

        X, y = generate_bm_sine_kernel_samples(1, n, T, pred_paths, beta_true, samples, err_std_dev, is_ito=True)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        # Lasso regression
        lasso_reg = LassoCV(cv=5).fit(X_train, y_train)

        coeffs = lasso_reg.coef_.tolist()

        for i, x in enumerate(coeffs):
            if x == 0:
                if i in shrink_coeff_count:
                    shrink_coeff_count[i] += 1
                else:
                    shrink_coeff_count[i] = 1


        y_lasso_fit = lasso_reg.predict(X_test)
        
        current_lasso_mse.append(mean_squared_error(y_test, y_lasso_fit))

        # Ridge regression
        ridge_reg = RidgeCV(cv=5).fit(X_train, y_train)

        y_ridge_fit = ridge_reg.predict(X_test)
        
        current_ridge_mse.append(mean_squared_error(y_test, y_ridge_fit))

    lasso_mse.append(np.mean(current_lasso_mse))
    ridge_mse.append(np.mean(current_ridge_mse))

    zero_count[K] = shrink_coeff_count
    print("Finished cutoff K =", K)

plt.plot(Ks, np.array(lasso_mse), label=f"Lasso, K = {K}", linestyle="-", color=f"red")
plt.plot(Ks, np.array(ridge_mse), label=f"Ridge, K = {K}", linestyle="-", color=f"blue")


output_file = get_file_name(__file__)
dump_data_txt(output_file, {
    "lasso": lasso_mse,
    "ridge": ridge_mse,
    "shrink_coeff": zero_count
})

plt.legend()
plt.xlabel("Cutoff")
plt.xticks(ticks=Ks)
plt.ylabel("MSE")
plt.title("MSE of Different Cutoffs K of\n Lasso, Ridge for 1-D Volterra")
plt.savefig(f"{output_file}.png")

