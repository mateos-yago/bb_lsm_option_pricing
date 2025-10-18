import numpy as np
from gbm.gbm_simulator import GBMSimulator
from options_functions.options_functions import option_payoff
from sklearn.linear_model import LinearRegression
from basis_functions import laguerre_polynomials


def lsm_option_price_with_bug(option_type, S0, K, T, r, sigma, n_steps, n_paths, n_polys, antithetics=True, seed=None):

    assert option_type in ["call", "put"], "option_type must be 'call' or 'put'"

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    discount_factor = np.exp(-r * dt)

    gbm_simulator = GBMSimulator()

    if antithetics:
        paths = gbm_simulator.generate_paths_antithetic(S0=S0, mu=r, sigma=sigma, T=T, n_steps=n_steps, n_paths=n_paths,
                                                    rng=rng)
    else:
        paths = gbm_simulator.generate_paths(S0=S0, mu=r, sigma=sigma, T=T, n_steps=n_steps, n_paths=n_paths, rng=rng)

    payoffs = option_payoff(paths, K=K, option_type=option_type)

    value_array = np.zeros_like(payoffs)
    value_array[:, -1] = payoffs[:, -1]


    for t in np.arange(payoffs.shape[1] - 1)[::-1]:
        itm_mask = payoffs[:, t] > 0

        # we calculate expected continuation value if there is at least 1 ITM path
        # otherwise, assign value to discounted expected value of last step
        if np.any(itm_mask):
            x = paths[:, t][itm_mask]  # probar que pasa si no filtramos solo ITM?

            y = value_array[:, t + 1][itm_mask] * discount_factor

            x = laguerre_polynomials.generate_laguerre_regressor_variables(x, n_polys)

            fitted_lin_reg = LinearRegression(fit_intercept=False).fit(x, y)  # L0 lagarre polynomial is the intercept

            expected_continuation_value = fitted_lin_reg.predict(x)

            value_array[:, t][itm_mask] = np.maximum(expected_continuation_value,
                                                                 payoffs[:, t][itm_mask])
            value_array[:, t][~itm_mask] = value_array[:, t + 1][~itm_mask] * discount_factor

        else:
            value_array[:, t] = value_array[:, t + 1] * discount_factor

    option_price = value_array[:, 0].mean()
    montecarlo_variance = value_array[:, 0].var()

    return {'option_price': option_price,
            'montecarlo_variance': montecarlo_variance}


def lsm_option_price(option_type, S0, K, T, r, sigma, n_steps, n_paths, n_basis, rng, antithetics=True):

    assert option_type in ["call", "put"], "option_type must be 'call' or 'put'"

    dt = T / n_steps
    discount_factor = np.exp(-r * dt)

    gbm_simulator = GBMSimulator()

    if antithetics:
        paths = gbm_simulator.generate_paths_antithetic(S0=S0, mu=r, sigma=sigma, T=T, n_steps=n_steps, n_paths=n_paths,
                                                    rng=rng)
    else:
        paths = gbm_simulator.generate_paths(S0=S0, mu=r, sigma=sigma, T=T, n_steps=n_steps, n_paths=n_paths, rng=rng)

    payoffs = option_payoff(paths, K=K, option_type=option_type)

    value_array = np.zeros_like(payoffs)
    value_array[:, -1] = payoffs[:, -1]


    for t in np.arange(payoffs.shape[1] - 1)[::-1]:
        itm_mask = payoffs[:, t] > 0

        # default: continue for all paths
        value_array[:, t] = discount_factor * value_array[:, t + 1]

        # we calculate expected continuation value if there is at least 1 ITM path
        if np.any(itm_mask):
            x_itm = paths[itm_mask, t]
            y_itm = value_array[itm_mask, t + 1] * discount_factor

            x = laguerre_polynomials.generate_laguerre_regressor_variables(x_itm, n_basis)

            reg_model = LinearRegression(fit_intercept=False).fit(x, y_itm)  # L0 lagarre polynomial is the intercept

            expected_continuation_value = reg_model.predict(x)

            # create mask that tells us when we should exercise
            exercise_mask = payoffs[itm_mask, t] > expected_continuation_value
            # create index of paths that should be exercised
            idx = np.where(itm_mask)[0][exercise_mask]

            value_array[idx, t] = payoffs[idx, t]

    option_price = value_array[:, 0].mean()
    montecarlo_variance = value_array[:, 0].var()

    return {'option_price': option_price,
            'montecarlo_variance': montecarlo_variance}