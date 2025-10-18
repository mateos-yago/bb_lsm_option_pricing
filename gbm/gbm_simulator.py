import numpy as np

class GBMSimulator:
    @staticmethod
    def generate_paths(S0, mu, sigma, T, n_steps, n_paths, rng, dtype=np.float64):

        dt = T / n_steps
        drift = (mu - 0.5 * sigma ** 2) * dt
        vol = sigma * np.sqrt(dt)

        # Standard normals: shape (n_paths, n_steps)
        Z = rng.standard_normal(size=(n_paths, n_steps), dtype=dtype)

        # Work in log-space for stability: log S_t is arithmetic BM
        log_increments = drift + vol * Z
        log_paths = np.cumsum(log_increments, axis=1)  # (n_paths, n_steps)
        paths = S0 * np.exp(log_paths)  # (n_paths, n_steps)

        # Prepend S0 as time 0 column
        return np.concatenate([np.full((n_paths, 1), S0, dtype=dtype), paths], axis=1)

    @staticmethod
    def generate_paths_antithetic(S0, mu, sigma, T, n_steps, n_paths, rng, dtype=np.float64):
        """ Uses antithetics to reduce variance"""

        assert n_paths % 2 == 0, "Use an even number of paths for antithetics."
        dt = T / n_steps
        drift = (mu - 0.5 * sigma**2) * dt
        vol = sigma * np.sqrt(dt)

        half = n_paths // 2
        Z = rng.standard_normal(size=(half, n_steps), dtype=dtype)
        Z_full = np.concatenate([Z, -Z], axis=0)

        log_increments = drift + vol * Z_full
        log_paths = np.cumsum(log_increments, axis=1)
        paths = S0 * np.exp(log_paths)
        return np.concatenate([np.full((n_paths, 1), S0, dtype=dtype), paths], axis=1)