import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


import pandas as pd
from models.realized_vol import realized_volatility
from models.arfima_vol import ARFIMA
from models.rough_stoch_vol import RoughStochasticVol
from models.option_pricer import OptionPricer
from utils.plotting import plot_series

# 1. Load minute price data
df = pd.read_csv("data/sample_minute_data.csv")
prices = df['close'].values

# 2. Realized volatility extraction
rv = realized_volatility(prices, window=5)

# 3. Fit ARFIMA to autocorrelation
arf = ARFIMA(d=0.35)
arf.fit(rv.values)
rv_sim = arf.simulate(len(rv))

# 4. Hybrid rough-stochastic volatility
rsv = RoughStochasticVol(H=0.1)
vol_path = rsv.simulate(rv_sim)

plot_series(vol_path, "Hybrid Rough-Stochastic Volatility")

# 5. Option price
pricer = OptionPricer(S0=prices.iloc[-1])
price = pricer.monte_carlo(vol_path, T=1/12, K=prices.iloc[-1] * 1.02)

print("\nCall Option Price =", price)
