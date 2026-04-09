from setuptools import setup, find_packages

setup(
    name="gbma",
    version="1.0.0",
    author="Черкасов Борис Юрьевич",
    author_email="boris.cherkasov@outlook.com",
    description="Generalized Bayesian Model Averaging",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/BorDch/GBMA",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
    ],
)