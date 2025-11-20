import math
from sklearn.preprocessing import normalize

from brownian_motion import bm, bm_2d
from signature import path_integral
from helpers import generate_samples

def bm_sine_kernel(n: int, T: float, k) -> list:
    new_b = [0 for _ in range(n + 1)]
    b = bm(n, T)
    for i in range(1, n + 1):
        new_b[i] = sum([math.sin(k * ((i - j) * T / n)) * (b[j + 1] - b[j]) for j in range(i)])
    return new_b

def bm_sine_kernel_time(n: int, T: float, k) -> list:
    new_b = [0 for _ in range(n + 1)]
    b = bm(n, T)
    for i in range(1, n + 1):
        new_b[i] = sum([math.sin(k * ((i - j) * T / n)) * (b[j + 1] - b[j]) for j in range(i)])

    times = [i * T / n for i in range(0, n + 1)]
    return [times, new_b]


def bm_2d_sine_kernel(n: int, T: float, k: float, rho: float) -> list:
    new_b1 = [0 for _ in range(n + 1)]
    new_b2 = [0 for _ in range(n + 1)]
    times, b1, b2 = bm_2d(n, T, rho)
    for i in range(1, n + 1):
        new_b1[i] = sum([math.sin(k * ((i - j) * T / n)) * (b1[j + 1] - b1[j]) for j in range(i)])
    for i in range(1, n + 1):
        new_b2[i] = sum([math.sin(k * ((i - j) * T / n)) * (b2[j + 1] - b2[j]) for j in range(i)])

    return [times, b1, b2]

def generate_bm_sine_kernel_samples(k: float, n: int, T: float, pred_paths: list,
                                    beta: list, size: int, error_std_dev: float, is_ito: bool) -> list:
    path_generator = lambda n, T: bm_sine_kernel_time(n, T, k)
    return generate_samples(n, T, pred_paths, beta, size, error_std_dev, is_ito, path_generator)

def generate_bm_2d_sine_kernel_samples(k: float, rho: float, n: int, T: float, pred_paths: list,
                                    beta: list, size: int, error_std_dev: float, is_ito: bool) -> list:
    path_generator = lambda n, T: bm_2d_sine_kernel(n, T, k, rho)
    return generate_samples(n, T, pred_paths, beta, size, error_std_dev, is_ito, path_generator)


def generate_bm_sine_kernel_exp_samples(n, T, K, samples, k):
    Y = []
    X = []
    for _ in range(samples):
        path = bm_sine_kernel(n, T, k)
        sig_paths = [[1 for _ in range(n + 1)]]
        for i in range(1, K + 1):
            sig_paths.append(path_integral(sig_paths[i - 1], path))

        X.append([x[-1] for x in sig_paths])
        Y.append(math.exp(path[-1]))

    X = normalize(X, axis=0, norm='l2')

    return (X, Y)

def generate_bm_sine_kernel_square_samples(n, T, K, samples, k):
    Y = []
    X = []
    for _ in range(samples):
        path = bm_sine_kernel(n, T, k)
        sig_paths = [[1 for _ in range(n + 1)]]
        for i in range(1, K + 1):
            sig_paths.append(path_integral(sig_paths[i - 1], path))

        X.append([x[-1] for x in sig_paths])
        Y.append(path[-1] ** 2)

    X = normalize(X, axis=0, norm='l2')

    return (X, Y)

def generate_bm_sine_kernel_cube_samples(n, T, K, samples, k):
    Y = []
    X = []
    for _ in range(samples):
        path = bm_sine_kernel(n, T, k)
        sig_paths = [[1 for _ in range(n + 1)]]
        for i in range(1, K + 1):
            sig_paths.append(path_integral(sig_paths[i - 1], path))

        X.append([x[-1] for x in sig_paths])
        Y.append((path[-1]) ** 3)

    X = normalize(X, axis=0, norm='l2')

    return (X, Y)