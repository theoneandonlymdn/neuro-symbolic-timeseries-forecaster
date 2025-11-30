import numpy as np
import matplotlib.pyplot as plt

def plot_series(x: np.ndarray, title: str = "Series", step: int = 1, figsize=(12, 4)):
    """
    x: (T,) or (T,C)
    """
    x = np.asarray(x)
    T = x.shape[0]
    t = np.arange(0, T, step)
    plt.figure(figsize=figsize)
    if x.ndim == 1:
        plt.plot(t, x[::step], label="series")
    else:
        for c in range(x.shape[1]):
            plt.plot(t, x[::step, c], label=f"ch{c}")
        plt.legend(loc="best")
    plt.title(title); plt.xlabel("time"); plt.ylabel("value"); plt.tight_layout(); plt.show()