from setuptools import setup, find_packages


setup(
    name="ml_mcp",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=[
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "scipy>=1.12.0",
        "scikit-learn>=1.4.0",
        "statsmodels>=0.14.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "pmdarima>=2.0.0",
        "pyarrow>=15.0.0",
        "quantstats>=0.0.62",
        "arch>=6.0",
        "hurst>=0.0.5",
        "hmmlearn>=0.3.0",
        "ruptures>=1.1.8",
        "tigramite>=5.2",
        "dcor>=0.6",
        "alphalens-reloaded>=0.4.5",
        "linearmodels>=5.0",
        "skfolio>=0.3.0",
    ],
    extras_require={
        "advanced_finance": [
            "quantstats>=0.0.62",
            "arch>=6.0",
            "hurst>=0.0.5",
            "hmmlearn>=0.3.0",
            "ruptures>=1.1.8",
            "tigramite>=5.2",
            "dcor>=0.6",
            "alphalens-reloaded>=0.4.5",
            "linearmodels>=5.0",
            "skfolio>=0.3.0",
        ],
        "mic": [
            "minepy>=1.2.6",
        ],
        "deep_learning": [
            "pytorch-forecasting>=1.0.0",
            "lightning>=2.0.0",
        ],
    },
)

