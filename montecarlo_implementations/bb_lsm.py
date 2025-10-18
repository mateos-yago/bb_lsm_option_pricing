
from gbm.brownian_bridge import generate_brownian_bridge_step_t
from matplotlib import pyplot as plt
from montecarlo_implementations.lsm import *
from options_functions.options_functions import option_payoff
from options_functions.options_functions import black_scholes_price
from utils.utils import find_boundary_from_grid
from basis_functions import natural_splines


# ---- Basis adapters (fit_transform / transform) ----
class _LaguerreAdapter:
    def __init__(self, n):
        self.n = n

    def fit_transform(self, x):
        return laguerre_polynomials.generate_laguerre_regressor_variables(x, self.n)

    def transform(self, x):
        return laguerre_polynomials.generate_laguerre_regressor_variables(x, self.n)


class _SplineAdapter:
    def __init__(self, n):
        # include_intercept=True to mirror the old spline behavior
        self.ns = natural_splines.NaturalSplineBasis(
            n_splines=n, include_intercept=True
        )
        self._fitted = False

    def fit_transform(self, x):
        X = self.ns.fit_transform(x)
        self._fitted = True
        return X

    def transform(self, x):
        # ns.transform does not refit; OK as long as we called fit_transform earlier
        return self.ns.transform(x)

def bb_lsm_option_price(
    option_type, S0, K, T, r, sigma,
    n_steps, n_paths, n_basis, rng,
    basis_type="laguerre",                     # "laguerre" or "spline"
    control_variates=True,
    plot_intermediate_regressions=None,
    compute_exercise_boundary=False,
    antithetic=False, output_figure_folder=None):

    """
    American option pricing via LSM with Brownian bridge stepping.
    Unifies Laguerre-polynomial and Natural-spline bases.

    Parameters
    ----------
    option_type : {"call","put"}
    S0, K, T, r, sigma : floats
    n_steps : int
    n_paths : int
    n_basis : int
        Number of basis functions (Laguerre polys OR spline basis functions).
    basis_type : {"laguerre","spline"}
        Choice of regression basis for continuation value.
    control_variates : bool
        If True, apply European-option control variate using the same paths.
    seed : int or None
    plot_intermediate_regressions : int or None
        If set (e.g., 10), plot the regression fit every N steps and at the last step.
    compute_exercise_boundary : bool
        Computes the exercise boundary.
    antithetic : bool
        Use antithetic variables when sampling the brownian steps.

    Returns
    -------
    dict with keys:
        'option_price', 'montecarlo_variance', 'exercise_boundary' (list over time, will be empty
        if compute_exercise_boundary not True)
    """

    assert option_type in ["call", "put"], "option_type must be 'call' or 'put'"
    assert basis_type in ["laguerre", "spline"], "basis_type must be 'laguerre' or 'spline'"

    if basis_type == "laguerre":
        basis = _LaguerreAdapter(n_basis)
    else:
        basis = _SplineAdapter(n_basis)

    dt = T / n_steps
    discount_factor = np.exp(-r * dt)

    # Terminal step (t=T) with optional antithetic pairing
    muT = (r - 0.5 * sigma ** 2) * T
    if not antithetic:
        Z_T = rng.standard_normal(size=n_paths)
        x_T = muT + sigma * np.sqrt(T) * Z_T
        S_T = S0 * np.exp(x_T)
    else:
        Z_T_base = rng.standard_normal(size=n_paths)
        x_T_pos = muT + sigma * np.sqrt(T) * Z_T_base
        x_T_neg = muT + sigma * np.sqrt(T) * (-Z_T_base) # antithetics
        S_T_pos = S0 * np.exp(x_T_pos)
        S_T_neg = S0 * np.exp(x_T_neg)
        S_T = np.concatenate([S_T_pos, S_T_neg], axis=0)  # length = 2*n_paths


    value_array = option_payoff(S_T, K=K, option_type=option_type)

    S_t_plus_1 = S_T
    exercise_boundary_list = []

    i=0
    for t in np.linspace(T-dt,0, n_steps):
        # Generation of new brownian step
        if not antithetic:
            S_t = generate_brownian_bridge_step_t(
                S0, S_t_plus_1, sigma, t, dt, rng=rng, Z=None)
        else:
            # antithetic: pair first half (pos) with Z_base and second half (neg) with -Z_base
            total = len(S_t_plus_1)
            assert total % 2 == 0, "Antithetic expects an even number of paths."
            half = total // 2

            Z_base = rng.standard_normal(size=half)
            S_t_pos = generate_brownian_bridge_step_t(
                S0, S_t_plus_1[:half], sigma, t, dt, rng=None, Z=Z_base)
            S_t_neg = generate_brownian_bridge_step_t(
                S0, S_t_plus_1[half:], sigma, t, dt, rng=None, Z=-Z_base)
            S_t = np.concatenate([S_t_pos, S_t_neg], axis=0)


        payoffs = option_payoff(S_t, K=K, option_type=option_type)

        itm_mask = payoffs > 0

        # we calculate expected continuation value if there is at least 1 ITM path
        # otherwise, for all paths assign value to discounted expected value of last step
        if np.any(itm_mask):
            # get ITM values
            S_itm = S_t[itm_mask]

            # we regress the price at step t to the discounted value at step t+1
            y = value_array[itm_mask] * discount_factor

            x = basis.fit_transform(S_itm)

            reg_model = LinearRegression(fit_intercept=False).fit(x, y) # spline includes intercept term

            expected_discounted_continuation_estimate = reg_model.predict(x)

            # Now that we have the estimate, we want to know whether we should exercise or not for each path
            eps = 1e-10 * K if option_type == "call" else 0 # No-exercise tolerance for calls
            exercise_mask = payoffs[itm_mask] > expected_discounted_continuation_estimate + eps
            idx_itm = np.where(itm_mask)[0]

            idx_exercise = idx_itm[exercise_mask]
            idx_continuation = idx_itm[~exercise_mask]

            # If path is ITM and should exercise, we assign the payoff, otherwise we assign discounted value at step t+1
            value_array[idx_exercise] = payoffs[idx_exercise]
            value_array[idx_continuation] = value_array[idx_continuation] * discount_factor
            value_array[~itm_mask] = value_array[~itm_mask] * discount_factor

            # ALL THIS CODE IS ONLY FOR PLOTTING
            # Code for plotting regression results every given number of steps
            if plot_intermediate_regressions:
                if i%plot_intermediate_regressions==0 or i==n_steps-1:
                    S_min, S_max = np.min(S_itm), np.max(S_itm)
                    S_grid = np.linspace(S_min, S_max, 300)
                    X_grid = basis.transform(S_grid)
                    y_pred_grid = reg_model.predict(X_grid)
                    plt.figure(figsize=(7, 5))
                    plt.scatter(S_itm, y, s=12, alpha=0.45, label="Actual values (discounted)")
                    plt.plot(S_grid, y_pred_grid, linewidth=2, color='r', label="Regression (expected continuation)")
                    plt.xlabel(r"$S_t$")
                    plt.ylabel("Expected continuation value")
                    plt.title(f"LSM Regression at step i = {i}")
                    plt.legend()
                    plt.tight_layout()
                    if output_figure_folder:
                        plt.savefig(f"{output_figure_folder}/regression_step_{i}.png")
                    plt.show()

            if compute_exercise_boundary:
                # Boundary chosen from sampled values this step (no new grid)
                if exercise_mask.any():
                    S_exercise = S_itm[exercise_mask]
                    if option_type == "call":
                        # Lowest sampled price where exercising is optimal
                        S_boundary = np.min(S_exercise)
                    else:
                        # Highest sampled price where exercising is optimal
                        S_boundary = np.max(S_exercise)
                else:
                    # No sampled point prefers exercise at this step
                    S_boundary = np.nan

        else:
            value_array= value_array * discount_factor
            if compute_exercise_boundary:
                S_boundary = np.nan

        if compute_exercise_boundary:
            exercise_boundary_list.append(S_boundary)

        S_t_plus_1 = S_t

        i += 1

    option_price = value_array.mean()
    montecarlo_variance = value_array.var()



    if control_variates:
        # 1) Known expectation of the control variate: European price via Black–Scholes
        #    (Assumes you already have this function implemented.)
        bs_euro_price = black_scholes_price(S0=S0, K=K, T=T, r=r, sigma=sigma, option_type=option_type)

        # 2) Pathwise realization of the control variate using the SAME paths
        #    European payoff at maturity discounted to t=0
        euro_path = np.exp(-r * T) * option_payoff(S_T, K=K, option_type=option_type)

        # 3) Compute the optimal control-variate coefficient:
        #    beta* = Cov(X, Y) / Var(Y)
        #    where X = LSM estimator sample (value_array) and Y = euro_path
        var_y = euro_path.var(ddof=1)
        if var_y > 0.0:
            cov_xy = np.cov(value_array, euro_path)[0, 1]
            beta_opt = cov_xy / var_y
        else:
            beta_opt = 0.0  # degenerate safeguard (no variance to exploit)

        # 4) Regression-adjusted control variate estimator (finite-sample unbiased):
        #    X_CV = X - beta*(Y - E[Y])
        adjusted_values = value_array - beta_opt * (euro_path - bs_euro_price)

        # 5) Replace the reported estimator and variance with the adjusted ones
        option_price = adjusted_values.mean()
        montecarlo_variance = adjusted_values.var(ddof=1)

    else:
        beta_opt = None


    return {'option_price': option_price,
            'montecarlo_variance': montecarlo_variance,
            'exercise_boundary': list(reversed(exercise_boundary_list)),
            'beta_control_variate': beta_opt}




