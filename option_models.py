import numpy as np
import scipy.stats as sc

from brownian_motion import bm, bm_2d, fbm_wrapper

def gbm(n, T, r, sigma, S_0=1):
    w = bm(n, T)
    t = [i * T / n for i in range(0, n + 1)]
    path = []
    for (t_val, w_val) in zip(t, w):
        path.append(S_0 * np.exp((r - (pow(sigma, 2) / 2)) * t_val + sigma * w_val))
    
    return [t, path]

def gbm_fbm(n, T, r, sigma, hurst, S_0=1):
    w = fbm_wrapper(n, T, hurst)
    t = [i * T / n for i in range(0, n + 1)]
    path = []
    for (t_val, w_val) in zip(t, w):
        path.append(S_0 * np.exp(r * t_val - (pow(sigma, 2) * (t_val ** (2 * hurst)) / 2) + sigma * w_val))
    
    return [t, path]


def euro_call_payoff(K, S_t):
    return max(S_t - K, 0)

def euro_put_payoff(K, S_t):
    return max(K - S_t, 0)


def euro_call_price(n, T, r, sigma, S, K):
    d_plus = (np.log(S / K) + (r + pow(sigma, 2) / 2) * T) / (sigma * np.sqrt(T))
    d_minus = d_plus - sigma * np.sqrt(T)
    return sc.norm.cdf(d_plus) * S - sc.norm.cdf(d_minus) * K * np.exp(-r * T)

def euro_put_price(n, T, r, sigma, S, K):
    d_plus = (np.log(S / K) + (r + pow(sigma, 2) / 2) * T) / (sigma * np.sqrt(T))
    d_minus = d_plus - sigma * np.sqrt(T)
    return sc.norm.cdf(-d_minus) * K * np.exp(-r * T) - sc.norm.cdf(-d_plus) * S

def euro_call_price_fbm(n, T, r, sigma, S, K, hurst):
    d_plus = (np.log(S / K) + r * T + ((pow(sigma, 2) * (T ** (2 * hurst))) / 2)) / (sigma * (T ** hurst))
    d_minus = d_plus - sigma * (T ** hurst)
    return sc.norm.cdf(d_plus) * S - sc.norm.cdf(d_minus) * K * np.exp(-r * T)

def euro_put_price_fbm(n, T, r, sigma, S, K, hurst):
    d_plus = (np.log(S / K) + r * T + ((pow(sigma, 2) * (T ** (2 * hurst))) / 2)) / (sigma * (T ** hurst))
    d_minus = d_plus - sigma * (T ** hurst)
    return sc.norm.cdf(-d_minus) * K * np.exp(-r * T) - sc.norm.cdf(-d_plus) * S


def amer_call_price(n, T, r, sigma, S, K):
    delta = T / n
    u = np.exp(sigma * np.sqrt(delta))
    d = np.exp(-sigma * np.sqrt(delta))
    p = (np.exp(r * delta) - d) / (u - d)
    prices = []

    for j in range(n + 1):
        asset_price = S * pow(u, j) * pow(d, n - j)
        payoff = max(0, asset_price - K)
        prices.append(payoff)

    for i in reversed(range(n)):
        curr_prices = []
        for j in range(i + 1):
            curr_price = max(max(0, S * pow(u, j) * pow(d, i - j) - K),
                             np.exp(-r * delta) * (p * prices[j + 1] + (1 - p) * prices[j]))
            curr_prices.append(curr_price)
        prices = curr_prices
    return prices[0]

def amer_put_price(n, T, r, sigma, S, K):
    delta = T / n
    u = np.exp(sigma * np.sqrt(delta))
    d = np.exp(-sigma * np.sqrt(delta))
    p = (np.exp(r * delta) - d) / (u - d)
    prices = []

    for j in range(n + 1):
        asset_price = S * pow(u, j) * pow(d, n - j)
        payoff = max(0, K - asset_price)
        prices.append(payoff)

    for i in reversed(range(n)):
        curr_prices = []
        for j in range(i + 1):
            curr_price = max(max(0, K - S * pow(u, j) * pow(d, i - j)),
                             np.exp(-r * delta) * (p * prices[j + 1] + (1 - p) * prices[j]))
            curr_prices.append(curr_price)
        prices = curr_prices
    return prices[0]

def euro_call_prices(n, T, r, sigma, S, K):
    prices = []
    for i in range(0, n + 1):
        t = i * T / n
        d_plus = (np.log(S[i] / K) + (r + pow(sigma, 2) / 2) * (T - t)) / (sigma * np.sqrt(T - t))
        d_minus = d_plus - sigma * np.sqrt(T - t)
        prices.append(sc.norm.cdf(d_plus) * S[i] - sc.norm.cdf(d_minus) * K * np.exp(-r * (T - t)))
    
    return prices

def euro_put_prices(n, T, r, sigma, S, K):
    prices = []
    for i in range(0, n + 1):
        t = i * T / n
        d_plus = (np.log(S[i] / K) + (r + pow(sigma, 2) / 2) * (T - t)) / (sigma * np.sqrt(T - t))
        d_minus = d_plus - sigma * np.sqrt(T - t)
        prices.append(sc.norm.cdf(-d_minus) * K * np.exp(-r * (T - t)) - sc.norm.cdf(-d_plus) * S[i])
    
    return prices