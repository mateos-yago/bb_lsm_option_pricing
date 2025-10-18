import numpy as np
from scipy.stats import norm
import math


def option_payoff(paths: np.ndarray, K: int, option_type="call"):
    """ Returns payoff for every path at each step"""
    if option_type == "call":
        return np.maximum(paths - K, 0)
    elif option_type == "put":
        return np.maximum(K - paths, 0)
    else:
        raise ValueError("option_type must be 'call' or 'put'")


def black_scholes_price(S0, K, T, r, sigma, option_type, q=0.0):
    """
    European option price under Black–Scholes with continuous dividend yield q.

    Parameters:
    - S0: Spot price
    - K: Strike price
    - T: Time to maturity (in years)
    - r: Risk-free rate
    - sigma: Volatility
    - q: Continuous dividend yield (default 0)
    - option_type: "call" or "put"
    """
    sqrtT = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT

    if option_type.lower() == "call":
        price = S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type.lower() == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be either 'call' or 'put'")

    return price

def binomial_tree_american_option_price(option_type, S0, K, T, r, sigma, n_steps, q=0.0):
    """
    Price an American put option using a Cox-Ross-Rubinstein (CRR) binomial tree.

    Parameters
    ----------
    S0 : float
        Spot price of the underlying
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Continuously compounded risk-free rate
    sigma : float
        Volatility (annualized)
    n_steps : int
        Number of time steps in the binomial tree
    q : float, optional
        Continuous dividend yield (default 0.0)

    Returns
    -------
    float
        American put price
    """
    dt = T / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not (0 < p < 1):
        raise ValueError("Arbitrage condition violated: choose larger N or different params so 0<p<1.")

    # Terminal payoffs
    prices = [S0 * (u ** j) * (d ** (n_steps - j)) for j in range(n_steps + 1)]
    if option_type=="put":
        values = [max(K - P, 0.0) for P in prices]
    elif option_type=="call":
        values = [max(P - K, 0.0) for P in prices]
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    # Backward induction with early exercise
    for i in range(n_steps - 1, -1, -1):
        for j in range(i+1):
            # continuation value
            cont = disc * (p * values[j+1] + (1 - p) * values[j])
            # spot at node (i, j)
            S_ij = S0 * (u ** j) * (d ** (i - j))
            # early exercise value
            if option_type=="put":
                exer = max(K - S_ij, 0.0)
            else:
                exer = max(S_ij - K, 0.0)

            values[j] = max(exer, cont)
    return values[0]

