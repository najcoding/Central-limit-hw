import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Utility: Plot histogram with normal curve overlay
def plot_distribution(data, title):
    plt.hist(data, bins=30, density=True, alpha=0.6, color='skyblue')
    mu, sigma = np.mean(data), np.std(data)
    x = np.linspace(min(data), max(data), 100)
    plt.plot(x, norm.pdf(x, mu, sigma), 'r-', lw=2)
    plt.title(title)
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.grid(True)
    plt.show()

# Example 1: CLT with Uniform Distribution
def clt_uniform(sample_size=50, num_samples=1000):
    means = []
    for _ in range(num_samples):
        sample = np.random.uniform(low=0, high=10, size=sample_size)
        means.append(np.mean(sample))
    plot_distribution(means, f"CLT - Uniform Distribution (n={sample_size})")

# Example 2: CLT with Exponential Distribution
def clt_exponential(sample_size=50, num_samples=1000):
    means = []
    for _ in range(num_samples):
        sample = np.random.exponential(scale=2.0, size=sample_size)
        means.append(np.mean(sample))
    plot_distribution(means, f"CLT - Exponential Distribution (n={sample_size})")

# Example 3: CLT with Bernoulli Distribution
def clt_bernoulli(sample_size=50, num_samples=1000):
    means = []
    for _ in range(num_samples):
        sample = np.random.binomial(n=1, p=0.3, size=sample_size)
        means.append(np.mean(sample))
    plot_distribution(means, f"CLT - Bernoulli Distribution (n={sample_size})")

# Example 4: CLT with Poisson Distribution
def clt_poisson(sample_size=50, num_samples=1000):
    means = []
    for _ in range(num_samples):
        sample = np.random.poisson(lam=4, size=sample_size)
        means.append(np.mean(sample))
    plot_distribution(means, f"CLT - Poisson Distribution (n={sample_size})")

# Example 5: CLT with Custom Skewed Distribution
def clt_skewed(sample_size=50, num_samples=1000):
    means = []
    for _ in range(num_samples):
        # Skewed distribution: square of uniform random numbers
        sample = np.random.uniform(low=0, high=5, size=sample_size) ** 2
        means.append(np.mean(sample))
    plot_distribution(means, f"CLT - Skewed Distribution (n={sample_size})")

# Main runner with input validation
if __name__ == "__main__":
    try:
        print("Running Central Limit Theorem Examples...")
        clt_uniform()
        clt_exponential()
        clt_bernoulli()
        clt_poisson()
        clt_skewed()
    except Exception as e:
        print(f"Error occurred: {e}")
