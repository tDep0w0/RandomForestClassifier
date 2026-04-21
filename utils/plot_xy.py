import matplotlib.pyplot as plt


def plot_xy(x, y, title="X vs Y", xlabel="X", ylabel="Y"):
    plt.figure(figsize=(8, 6))
    plt.plot(x, y, color="blue", marker="o", label="Data Points")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid()
    plt.legend()
    plt.show()
