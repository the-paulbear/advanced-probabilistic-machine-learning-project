# Bayesian Inference in Diffusion Tensor Imaging

This repository contains the implementation of a course project for [Advanced Probabilistic Machine Learning (1RT705)](https://www.uu.se/en/study/course?query=1RT705) at **Uppsala University**.

The project explores Bayesian inference methods for Diffusion Tensor Imaging (DTI), focusing on estimating local tissue properties from diffusion MRI measurements. Three inference approaches are implemented and compared: **Metropolis–Hastings**, **Variational Inference**, and the **Laplace Approximation**.

The course is led by [Jens Sjölund](https://jsjol.github.io/) at the Department of Information Technology, Uppsala University.

## Authors

- Parthena Dimitra Iosifidou
- Paul Mbaru Kamau
- Dino Keylas.

## Implemented Methods

- Metropolis–Hastings (MH): Markov Chain Monte Carlo sampling.
- Variational Inference (VI): Approximation of the posterior using a Gamma–Wishart variational family.
- Laplace Approximation: Gaussian approximation around the posterior mode.

The methods are evaluated using posterior distributions and credible intervals for quantities including baseline signal ($S_0$), mean diffusivity (MD), fractional anisotropy (FA), and principal diffusion direction.

## Dataset

The project uses the [Stanford HARDI dataset](https://purl.stanford.edu/ng782rw8378), accessed and preprocessed using [DIPY](https://dipy.org/).

## Repository Contents

- `dmri_project.py` – Main implementation, including data preprocessing, Bayesian model components, inference methods, and visualization.
- `report.pdf` – Complete project report presenting the methodology, experiments, results, and discussion.

## Requirements

Install the required dependencies:

```bash
pip install numpy matplotlib scipy dipy
```

## Running the Project

```bash
python dmri_project.py
```
The script preprocesses the dataset, runs the inference methods, and generates posterior visualizations and summary statistics.

## Report
See the [report](APML_Project.pdf) for the complete project report.


## Repository Structure

```text
repository/
├── README.md              # Project overview and instructions
├── dmri_project.py        # Main Python implementation
├── APML_Project.pdf       # Final project report
├── tests.ipynb            # Notebook for verifying the prior and likelihood
└── results/               # Figures generated from the analysis

