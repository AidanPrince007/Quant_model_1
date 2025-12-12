import numpy as np
import pandas as pd

def realized_volatility(prices, window=5):
    returns = np.diff(np.log(prices))     # FX uses log returns
    rv = pd.Series(returns**2).rolling(window).sum()
    return rv.dropna()


