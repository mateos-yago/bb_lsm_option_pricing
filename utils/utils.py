import numpy as np
import pandas as pd

def find_boundary_from_grid(S_grid, diff, K, option_type):
    # Identify sign-change intervals
    idx = np.where(np.sign(diff[:-1]) * np.sign(diff[1:]) <= 0)[0]
    if len(idx) == 0:
        return np.nan

    # Prefer the crossing closest to K on the “correct” side
    candidates = []
    for j in idx:
        a, b = S_grid[j], S_grid[j+1]
        fa, fb = diff[j], diff[j+1]
        # simple linear interpolation fallback (or use brentq if available)
        if fb != fa:
            s_star = a - fa * (b - a) / (fb - fa)
        else:
            s_star = (a + b) / 2
        candidates.append(s_star)

    if option_type == "put":
        # boundary should be the largest S where exercise becomes optimal
        return max(c for c in candidates if c <= K) if any(c <= K for c in candidates) else max(candidates)
    else:
        # for calls, the smallest S where exercise becomes optimal
        return min(c for c in candidates if c >= K) if any(c >= K for c in candidates) else min(candidates)


def plot_exercise_boundary(exercise_boundary_list, T, n_steps):
    time_steps = [i * (T / n_steps) for i in range(n_steps)]
    df = pd.DataFrame({
        'time': time_steps,
        'exercise_boundary': exercise_boundary_list
    })
    ax = df.plot(x='time', y='exercise_boundary')
    ax.set_xlabel("Intermediate step")
    ax.set_ylabel("St")