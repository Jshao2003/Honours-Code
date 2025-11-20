import numpy as np
import matplotlib.pyplot as plt
import functools
from typing import Callable
from sklearn.linear_model import lars_path
from sklearn.model_selection import train_test_split

from helpers import choose_predictor_paths, generate_coefficients
from brownian_motion import generate_2d_bm_samples, generate_2d_fbm_samples

'''
Returns the proportion of times lasso is consistent
------------------------- Parameters -------------------------
            d: dimension of paths
            K: cutoff for signature
            q: number of random paths to generate
            N: number of times to simulate
       is_ito: when true, uses Ito integral,
               else uses Stratanovich integral
    generator: function to generate the samples, must have args
               generator(n, T, pred_paths, beta_true, samples,
                         err_std_dev, is_ito)
'''
def test_lasso_sign_consistency(n: int, T: float, d: int, K: int, q: int, N: int, is_ito: bool, generator: Callable) -> bool:    
    pass_count = N
    
    for i in range(0, N):
        pred_paths = choose_predictor_paths(d, K, q)
        beta_true = generate_coefficients(q)

        samples = 100       # number of sample points
        err_std_dev = 0.01  # standard deviation of gaussian error

        X, y = generator(n, T, pred_paths, beta_true, samples, err_std_dev, is_ito)

        alphas, active, estimated_coeffs = lars_path(X, y, method="lasso", return_path=False)

        for (i, x) in enumerate(estimated_coeffs):
            if x * beta_true[i] <= 0:
                pass_count -= 1
                break

    return pass_count / N

'''
Runs a test on 2D Brownian motion on a grid of rhos [-0.9, -0.8, ..., 0.9]
------------------------- Parameters -------------------------
        N: number of times to simulate
        d: dimension of paths
        K: cutoff for signature
       qs: list of q (num of predictors)
     itos: list of bools (True for ito, False for Stratavonich)
'''
def test_2d_bm_lasso_sign(n: int, T: float, N: int, d: int, K: int, qs: list, itos: list):
    rhos = np.arange(-0.9, 1, 0.1)
    # Color coding for different values of q
    colors = {
        2: "orange",
        4: "blue",
        6: "green"
    }

    for is_ito in itos:
        for q in qs:
            cons_rate = []
            for rho in rhos:
                generator = functools.partial(generate_2d_bm_samples, rho)
                cons_rate.append(test_lasso_sign_consistency(n, T, d, K, q, N, is_ito, generator))

            print("Finished q =", q)
            plt.plot(rhos, np.array(cons_rate), label=f"q = {q}", linestyle="-." if is_ito else ":", color=f"{colors[q]}")

    plt.legend()
    plt.xlabel("rho")
    plt.xticks(ticks=np.arange(-1.0, 1.1, 0.2))
    plt.ylabel("Consistency Rate")
    plt.title("Consistency Rate of Different No. of Predictors (q) of\nIto (Dashdot) vs Stratanovich (Dot) Signatures for 2-D BM")
    plt.savefig("Lasso_BM_Ito_vs_Statanovich.png")

'''
Runs a test on 2D fractional Brownian motion
------------------------- Parameters -------------------------
        N: number of times to simulate
        d: dimension of paths
        K: cutoff for signature
       qs: list of q (num of predictors)
     itos: list of bools (True for ito, False for Stratavonich)
'''
def test_2d_fbm_lasso_sign(n: int, T: float, N: int, d: int, K: int, qs: list, itos: list):
    hursts = np.arange(0.55, 1, 0.05)
    # Color coding for different values of q
    colors = {
        2: "orange",
        4: "blue",
        6: "green"
    }

    for is_ito in itos:
        for q in qs:
            cons_rate = []
            for hurst in hursts:
                generator = functools.partial(generate_2d_fbm_samples, hurst)
                cons_rate.append(test_lasso_sign_consistency(n, T, d, K, q, N, is_ito, generator))

            print("Finished q =", q)
            plt.plot(hursts, np.array(cons_rate), label=f"q = {q}", linestyle="-." if is_ito else ":", color=f"{colors[q]}")

    plt.legend()
    plt.xlabel("Hurst")
    plt.xticks(ticks=np.arange(0.5, 1.0, 0.1))
    plt.ylabel("Consistency Rate")
    plt.title("Consistency Rate of Different No. of Predictors (q) of\nIto (Dashdot) vs Stratanovich (Dot) Signatures for 2-D FBM")
    plt.savefig("Lasso_FBM_Ito_vs_Strat.png")

if __name__ == "__main__":
    N = 5                 # number of trials
    d = 2                   # dimension of x
    K = 4                   # signature cutoff
    T = 1
    n = 100
    qs = [2, 4, 6]          # Values of q
    itos = [True, False]    # Ito/Stratanovich or both
    test_2d_bm_lasso_sign(n, T, N, d, K, qs, itos)
    # test_2d_fbm_lasso_sign(n, T, N, d, K, qs, itos)
    # print("Nothing here yet")