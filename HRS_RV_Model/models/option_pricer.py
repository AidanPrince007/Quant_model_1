import numpy as np
from tqdm import tqdm

class OptionPricer:
    def __init__(self, S0, r=0.0):
        self.S0 = S0
        self.r = r

    def monte_carlo(self, vol_path, T, K, n_paths=5000):
        dt = T / len(vol_path)
        S_paths = np.zeros((n_paths, len(vol_path)))
        S_paths[:, 0] = self.S0

        for t in tqdm(range(1, len(vol_path))):
            z = np.random.normal(0, 1, n_paths)
            S_paths[:, t] = S_paths[:, t-1] * np.exp(
                (self.r - 0.5 * vol_path[t]) * dt
                + np.sqrt(vol_path[t] * dt) * z
            )

        payoff = np.maximum(S_paths[:, -1] - K, 0)
        return np.exp(-self.r * T) * payoff.mean()
