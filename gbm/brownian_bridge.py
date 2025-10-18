import numpy as np

def generate_brownian_bridge_step_t(S0, S_t_plus_1, sigma, t, dt, rng=None, Z=None, dtype=np.float64):
    """
    One-step Brownian bridge from t+dt to t.
    If Z is provided, it must be len(S_t_plus_1).
    If Z is None, rng must be provided to generate Z.
    """
    X_t_plus_1 = np.log(S_t_plus_1) - np.full(len(S_t_plus_1), np.log(S0))

    # In this updated version, I give the option of introducing Z from outside the function to be able to
    # correctly generate antithetic variables

    if Z is None:
        assert rng is not None, "Either provide Z or an rng."
        Z = rng.standard_normal(size=len(S_t_plus_1), dtype=dtype)

    X_t = t*X_t_plus_1/(t+dt) + sigma*np.sqrt(t*dt/(t+dt))*Z

    return S0*np.exp(X_t)