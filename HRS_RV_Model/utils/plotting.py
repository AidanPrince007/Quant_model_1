import matplotlib.pyplot as plt

def plot_series(series, title):
    plt.figure(figsize=(9,4))
    plt.plot(series)
    plt.title(title)
    plt.grid(True)
    plt.show()
