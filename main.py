from montecarlo_implementations.bb_lsm import bb_lsm_option_price
import time
from gbm.gbm_simulator import GBMSimulator
import numpy as np
from gbm.brownian_bridge import generate_brownian_bridge_step_t
from pympler import asizeof
import pandas as pd
from joblib import Parallel, delayed


# NEW: one run with its own RNG
def lsm_price_once(option_type, S0, K, T, r, sigma, n_steps, n_paths, n_basis, seed):
    rng = np.random.default_rng(seed)
    results = bb_lsm_option_price(
        option_type=option_type, S0=S0, K=K, T=T, r=r, sigma=sigma,
        n_steps=n_steps, n_paths=n_paths, n_basis=n_basis, rng=rng,
        basis_type='laguerre', control_variates=False,
        plot_intermediate_regressions=False, compute_exercise_boundary=False
    )
    return results['option_price']

def main():

    option_type = 'put'
    S0_list = [90, 100, 110]
    n_basis_iter = range(1, 6)
    n_steps_iter = range(10, 201, 10)
    r = 0.03
    sigma = 0.15
    T = 1
    K = 100
    n_paths = int(1e6)
    iterations = 20
    rng = np.random.default_rng(1)

    # CHANGED: keep a base seed, but spawn child seeds per run
    base_ss = np.random.SeedSequence(1)

    true_prices = {
        90: 10.726486710094511,
        100: 4.820608184813253,
        110: 1.828207584020458
    }

    experiments_list = []
    for S0 in S0_list:
        for n_steps in n_steps_iter:
            print(f"S0: {S0}, n_steps: {n_steps}")
            for n_basis in n_basis_iter:
                start = time.perf_counter()
                # NEW: independent seeds for each iteration/run
                child_ss = base_ss.spawn(iterations)
                seeds = [int(ss.generate_state(1)[0]) for ss in child_ss]

                # NEW: parallelize the inner loop (all CPU-bound)
                price_list = Parallel(n_jobs=-1, prefer="processes")(
                    delayed(lsm_price_once)(
                        option_type, S0, K, T, r, sigma, n_steps, n_paths, n_basis, seed
                    )
                    for seed in seeds
                )

                end = time.perf_counter()
                average_execution_time = (end - start) / iterations
                mean_price = np.mean(price_list)
                std_price = np.std(price_list)

                experiment = {'S0': S0, 'n_steps': n_steps, 'n_basis': n_basis, 'mean_price': mean_price,
                              'std_price': std_price,
                              'average_execution_time': average_execution_time, 'true_price': true_prices[S0]}

                experiments_list.append(experiment)

    experiment_results_path = "/home/yago/Documents/00_PhD/AMS514/project_1/results/replication_results.csv"
    experiment_results_df = pd.DataFrame(experiments_list)
    experiment_results_df.to_csv(experiment_results_path, index=False)

if __name__ == "__main__":
    main()
