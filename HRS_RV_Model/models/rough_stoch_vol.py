import numpy as np

class RoughStochasticVol:
    """
    Hybrid Rough-Stochastic volatility model:
    v_t = RV_t + κ ( (1-t)^H - v_t ) dt + ξ dW_t^H
    """
    def __init__(self, H=0.1, kappa=1.0, xi=0.3, dt=1/390):
        self.H = H
        self.kappa = kappa
        self.xi = xi
        self.dt = dt

    def fractional_noise(self, n):
        """
        Generate approximate fractional Gaussian noise.
        """
        t = np.arange(1, n + 1)
        cov = 0.5 * ((t)**(2*self.H))
        noise = np.random.normal(size=n)
        return np.convolve(noise, cov/np.sum(cov), mode='same')

    def simulate(self, rv_series):
        n = len(rv_series)
        fgn = self.fractional_noise(n)

        v = np.zeros(n)
        v[0] = rv_series[0]

        for i in range(1, n):
            dv = self.kappa * (rv_series[i] - v[i-1]) * self.dt \
                 + self.xi * np.sqrt(self.dt) * fgn[i]
            v[i] = max(1e-10, v[i-1] + dv)

        return v
