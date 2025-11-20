import numpy as np
import matplotlib.pyplot as plt
import math

from fbm import fbm
from signature import complete_signature
from helpers import generate_samples
from sklearn.preprocessing import normalize

'''
Returns the path (as an array) of a brownian motion with
n time steps, (n + 1) values in the interval [0, T]
'''
def bm(n: int, T: float) -> list:
    w = [0 for i in range(n + 1)]
    dt = T / n
    for i in range(n):
        w[i + 1] = w[i] + np.random.normal(0, np.sqrt(dt))
    
    return w

'''
Returns the paths (as an array of arrays) of two rho correlated 
brownian motions with n time steps, (n + 1) values in the
interval [0, T] 
'''
def bm_2d(n: int, T: float, rho=0.0) -> list:
    w1 = bm(n, T)
    z2 = bm(n, T)
    w2 = [0 for i in range(n + 1)]
    for i in range(n):
      w2[i + 1] = rho * w1[i + 1] + np.sqrt(1 - rho ** 2) * z2[i + 1]
    
    times = [i * T / n for i in range(0, n + 1)]
    return [times, w1, w2]

'''
Returns the path (as an array) of a fractional brownian motion
with n time steps, (n + 1) values in the interval [0, T]
'''
def fbm_wrapper(n: int, T: float, hurst: float) -> list:
    return fbm(n, hurst, T, method='daviesharte')
'''
Returns the paths (as an array of arrays) of two fractional
brownian motions with n time steps, (n + 1) values in the 
interval [0, T]
'''
def fbm_2d(n: int, T: float, hurst: float) -> list:
    return [fbm_wrapper(n, T, hurst) for _ in range(2)]

'''
Returns a X and y matrix as a tuple, corresponding to those in y = Xb
------------------------- Parameters -------------------------
          rho: correlation between brownian motion paths
            n: number of steps
            T: stopping time
   pred_paths: chosen paths for signatures
         beta: true coefficients
         size: number of times to simulate
error_std_dev: standard deviation of gaussian error
       is_ito: when true, uses Ito integral,
               else uses Stratanovich integral
'''
def generate_2d_bm_samples(rho: float, n: int, T: float, pred_paths: list,
                           beta: list, size: int, error_std_dev: float, is_ito: bool) -> list:
    path_generator = lambda n, T: bm_2d(n, T, rho)
    return generate_samples(n, T, pred_paths, beta, size, error_std_dev, is_ito, path_generator)

def generate_2d_fbm_samples(hurst: float, n: int, T: float, pred_paths: list, beta: list,
                            size: int, error_std_dev: float, is_ito: bool) -> list:
    path_generator = lambda n, T: fbm_2d(n, T, hurst)
    return generate_samples(n, T, pred_paths, beta, size, error_std_dev, is_ito, path_generator)

def generate_bm_exp_cutoff_samples(n: int, T: float, cutoff: list, size: int):
    Y = []
    X = []
    times = [i * T / n for i in range(0, n + 1)]
    for _ in range(size):
        bm_path = bm(n, T)
        aug_path = [times, bm_path]
        comps = complete_signature(aug_path, cutoff)

        X.append(comps)
        Y.append(math.exp(bm_path[-1]))

    X = normalize(X, axis=0, norm='l2')

    return (X, Y)

'''
------------------------- Testing Functions -------------------------
'''
def test_bm():
    n = 100
    T = 1
    for i in range(10):
        plt.plot(bm(n, T))
    plt.savefig("bm_test.png")

def test_bm_2d():
    n = 100
    T = 1
    rho = -1

    w1, w2 = bm_2d(n, T, rho)
    plt.plot(w1)
    plt.plot(w2)

    plt.savefig("bm_2d_test.png")

# Test plotting brownian motion paths
if __name__ == "__main__":
    # test_bm()
    test_bm_2d()