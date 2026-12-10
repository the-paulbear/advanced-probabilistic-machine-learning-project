# Bayesian Inference in Diffusion Tensor Imaging

This repository contains the implementation of a course project for [Advanced Probabilistic Machine Learning (1RT705)](https://www.uu.se/en/study/course?query=1RT705) at **Uppsala University**.

The project explores Bayesian inference methods for Diffusion Tensor Imaging (DTI), focusing on estimating local tissue properties from diffusion MRI measurements. Three inference approaches are implemented and compared: Metropolis–Hastings, Variational Inference, and the Laplace Approximation.

The course is led by [Jens Sjölund](https://jsjol.github.io/) at the Department of Information Technology, Uppsala University.

## Authors

- Parthena Dimitra Iosifidou
- Paul Mbaru Kamau
- Dino Keylas.

## Implemented Methods

- Metropolis–Hastings (MH)
- Variational Inference (VI)
- Laplace Approximation

The methods are evaluated through posterior distributions and credible intervals for baseline signal (S0), mean diffusivity (MD), fractional anisotropy (FA), and principal diffusion direction.

## Dataset

The project uses the [Stanford HARDI dataset](https://purl.stanford.edu/ng782rw8378), accessed and preprocessed using [DIPY](https://dipy.org/).

## Repository Contents

- `dmri_project.py` – Main implementation, including data preprocessing, Bayesian model components, inference methods, and visualization.
- `report.pdf` – Complete project report presenting the methodology, experiments, results, and discussion.

## Requirements

Install the required dependencies:

```bash
pip install numpy matplotlib scipy dipy
