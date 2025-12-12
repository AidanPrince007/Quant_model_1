import numpy as np
from statsmodels.tsa.arima.model import ARIMA

class ARFIMA:
    """
    ARFIMA(d) approximation using fractional differencing + ARIMA.
    """
    def __init__(self, d=0.3, p=1, q=1):
        self.d = d
        self.p = p
        self.q = q
        self.model = None

    def fractional_diff(self, series):
        """
        Apply fractional differencing weights.
        """
        T = len(series)
        w = [1]
        for k in range(1, T):
            w.append(w[-1] * (-(self.d - k + 1)) / k)
        w = np.array(w[::-1])
        return np.convolve(series, w, mode='valid')

    def fit(self, series):
        fd = self.fractional_diff(series)
        self.model = ARIMA(fd, order=(self.p, 0, self.q)).fit()
        return self.model

    def simulate(self, T):
        sim = self.model.simulate(T)
        return sim
