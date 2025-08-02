import matplotlib.pyplot as plt
from matplotlib import rc
import numpy as np
from scipy.special import erf
plt.rcParams['text.usetex'] = True

font = {'family': 'monospace',
        'weight': 'bold',
        'size': 22}
# bold font default
rc('font', **font)


def plot_identity():
    # Create the data
    x = np.linspace(-10, 10, 100)
    y = x

    # Plot the identity line
    plt.plot(x, y, 'k-')

    # Add a title and labels to the axes
    plt.title(r'Identity Function $\mathbf{1}$')
    plt.xlabel('x')
    plt.ylabel('y')

    # Show the plot
    plt.show()


def plot_sigmoid():
    # Create the x-values
    x = np.linspace(-10, 10, 100)

    # Create the y-values
    y = 1 / (1 + np.exp(-x))

    # Plot the graph
    plt.plot(x, y, 'k-')
    plt.title(r'Sigmoid Function')
    plt.xlabel(r'$x$')
    plt.ylabel(r'$\sigma(x) = \frac{1}{1 + e^{-x}}$')
    plt.grid(True)
    plt.show()


def plot_relu():
    def relu(x):
        return np.maximum(0, x)

    x = np.linspace(-10, 10, 100)
    y = relu(x)

    plt.plot(x, y)
    # Plot the graph
    plt.plot(x, y, 'k-')
    plt.title('ReLU Function ')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()


def plot_parametric_relu(alpha=0.01):
    # Define the function
    def leaky_relu(x, alpha):
        return np.maximum(alpha * x, x)

    # Create a range of values to plot
    x = np.linspace(-10, 10, 100)

    # Plot the function
    plt.plot(x, leaky_relu(x, alpha))

    # Add a title and labels to the axes
    plt.title(f"Parametric ReLU Function (alpha={alpha})")
    plt.xlabel("x")
    plt.ylabel("y")

    # Show the plot
    plt.show()


def plot_leaky_relu():
    # Define the function
    def leaky_relu(x):
        return np.maximum(0.01 * x, x)

    # Create a range of values to plot
    x = np.linspace(-10, 10, 100)

    # Plot the function
    plt.plot(x, leaky_relu(x))

    # Add a title and labels to the axes
    plt.title("Leaky ReLU Function")
    plt.xlabel("x")
    plt.ylabel("y")

    # Show the plot
    plt.show()


def plot_gelu():
    def gelu(x):
        cdf = 0.5 * (1.0 + erf(x / np.sqrt(2.0)))
        return x * cdf

    x = np.linspace(-4, 4, 100)
    y = gelu(x)

    plt.plot(x, y)

    # Add a title and labels to the axes
    plt.title("GeLU Function")
    plt.xlabel("x")
    plt.ylabel("y")

    # Show the plot
    plt.show()


def plot_tanh():
    def tanh(x):
        return np.tanh(x)

    x = np.linspace(-5, 5, 100)
    y = tanh(x)

    plt.plot(x, y)
    # Add a title and labels to the axes
    plt.title(r"Hyperbolic Tangent Activation Function $\tanh\left(\frac{y}{x}\right)$")
    plt.xlabel("x")
    plt.ylabel("y")

    # Show the plot
    plt.show()


def main():
    #plot_identity()
    plot_sigmoid()
    #plot_tanh()
    #plot_relu()
    #plot_leaky_relu()
    #plot_parametric_relu(alpha = 0.05)
    #plot_gelu()


if __name__ == "__main__":
    main()
