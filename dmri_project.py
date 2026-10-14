"""
===============================================================================
Bayesian Inference in Diffusion Tensor Imaging - Project Template
===============================================================================

This Python file provides the starter template for the course project in
"Advanced Probabilistic Machine Learning",
Department of Information Technology, Uppsala University.

Authors:
- Jens Sjölund (original author) - jens.sjolund@it.uu.se
- Anton O'Nils (updates & finalization) - anton.o-nils@it.uu.se
- Stina Brunzell (updates & finalization) - stina.brunzell@it.uu.se

------------------------------------------------------------------------------
Purpose
------------------------------------------------------------------------------
The project concerns Bayesian inference in diffusion MRI (dMRI), specifically
the diffusion tensor model (DTI). The goal is to estimate local tissue
properties (baseline signal S0 and diffusion tensor D) from real-world dMRI
measurements, using different Bayesian inference techniques.

Each student/group member will implement one of the following inference methods:
  1. Metropolis-Hastings  
  2. Importance Sampling  
  3. Variational Inference  
  4. Laplace Approximation  

The provided code gives:
  - Utilities for loading and preprocessing the "Stanford HARDI dataset". 
  - Helper functions for matrix operations, parameterizations and gradients.  
  - A skeleton structure for the prior, likelihood, and posterior approx.   
  - Placeholders where each inference method should be implemented.  
  - Plotting routines to visualize posterior summaries.

------------------------------------------------------------------------------
Dataset
------------------------------------------------------------------------------
The code uses the Stanford HARDI diffusion MRI dataset (Rokem et al., 2015),
accessible via DIPY's "get_fnames('stanford_hardi')".

------------------------------------------------------------------------------
Notes
------------------------------------------------------------------------------
- Several classes and methods are left as "NotImplementedError"; students are
  expected to fill these in.  
- Computations are memoized with "disk_memoize" to avoid repeated costly runs.  
- Results for each inference method are automatically plotted and saved.  

=============================================================================
Imports
=============================================================================
Required libraries: numpy, matplotlib, scipy, dipy
Install with: pip install numpy matplotlib scipy dipy
"""

# Standard library: general utilities
import os
import pickle
import hashlib
from functools import wraps

# NumPy and Matplotlib: math and plotting
import numpy as np
import matplotlib.pyplot as plt

# SciPy: probability distributions, math functions, and optimization
# Hint: these tools might be useful later in the project
from scipy.stats import gamma, norm, wishart, multivariate_normal
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp, digamma
from scipy.optimize import minimize

# DIPY: diffusion MRI utilities and models
from dipy.io.image import load_nifti, save_nifti   # for loading / saving imaging datasets
from dipy.io.gradients import read_bvals_bvecs     # for loading / saving our bvals and bvecs
from dipy.core.gradients import gradient_table     # for constructing gradient table from bvals/bvecs
from dipy.data import get_fnames                   # for small datasets that we use in tests and examples
from dipy.segment.mask import median_otsu          # for masking out the background
import dipy.reconst.dti as dti                     # for diffusion tensor model fitting and metrics



"""
=============================================================================
Caching Utility (already implemented)
=============================================================================
Provides disk-based memoization to avoid recomputation.
"""

def disk_memoize(cache_dir="cache"):
    """
    Decorator for caching function outputs on disk.

    This utility is already implemented and should not be modified by students.
    It allows expensive computations to be stored and re-used across runs,
    based on the function arguments. If you call the same function again with
    the same inputs, it returns the cached results instead of recomputing.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Optionally force a fresh computation (ignores cache if True)
            force = kwargs.pop("force_recompute", False)

            # Make sure the cache directory exists
            os.makedirs(cache_dir, exist_ok=True)

            # Build a unique hash key from the function name and arguments
            func_name = func.__name__
            key = (func_name, args, kwargs)
            hash_str = hashlib.md5(pickle.dumps(key)).hexdigest()
            cache_path = os.path.join(cache_dir, f"{func_name}_{hash_str}.pkl")

            # Load the cached result if it exists (and recomputation is not forced)
            if not force and os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    return pickle.load(f)

            # Otherwise: compute the result, then cache it to disk
            result = func(*args, **kwargs)
            with open(cache_path, "wb") as f:
                pickle.dump(result, f)

            return result
        
        return wrapper
    return decorator



"""
=============================================================================
Data Loading & Preprocessing (already implemented)
=============================================================================
Loads the Stanford HARDI dataset, applies masking/cropping, and
extracts one voxel with a DTI point estimate for testing.
"""

@disk_memoize()
def get_preprocessed_data():
    """
    Load and preprocess a single voxel of diffusion MRI data.

    What it does:
    - Loads the dataset and gradient information (b-values and b-vectors).
    - Fits a diffusion tensor model (DTI) to one voxel.
    - Extracts a point estimate: baseline signal (S0), eigenvalues, eigenvectors.

    Returns
    -------
    y : ndarray
        Observed diffusion MRI signal vector for a single voxel.
    point_estimate : [S0, evals, evecs]
        Estimated baseline signal, eigenvalues, and eigenvectors.
    gtab : GradientTable
        Gradient table with b-values (diffusion weighting strength)
        and b-vectors (gradient directions).
    """

    # Load the masked data, background mask, and gradient information
    data, mask, gtab = get_data()

    # Initialize a diffusion tensor model (DTI) with S0 estimation enabled
    tenmodel = dti.TensorModel(gtab, return_S0_hat=True)

    # Extract the signal for a single voxel (coordinates chosen for this project)
    y = data[35, 35, 30, :]

    # Fit the DTI model to this voxel's signal
    tenfit = tenmodel.fit(y)
    
    # Extract point estimates: baseline signal, eigenvalues, and eigenvectors
    S0 = tenfit.S0_hat
    evals = tenfit.evals
    evecs = tenfit.evecs
    point_estimate = [S0, evals, evecs]

    # Return the raw voxel signal, point estimate, and gradient table
    return y, point_estimate, gtab


def get_data():
    """
    Load and preprocess the Stanford HARDI diffusion MRI dataset.

    What it does:
    - Downloads the dataset if not already present (via DIPY).
    - Loads the 4D diffusion MRI volume (x, y, z, measurements).
    - Reads b-values (diffusion weighting strength) and b-vectors (gradient directions).
    - Creates a gradient table (gtab) combining this information.
    - Applies a brain mask and cropping to remove background and reduce size.

    Returns
    -------
    maskdata : ndarray
        The masked and cropped diffusion MRI data.
    mask : ndarray (boolean)
        The brain mask used to exclude background voxels.
    gtab : GradientTable
        Gradient information (b-values and b-vectors) for each measurement.
    """

    # Download filenames for the Stanford HARDI dataset if not already cached 
    hardi_fname, hardi_bval_fname, hardi_bvec_fname = get_fnames('stanford_hardi')

    # Load the raw 4D dataset: dimensions are (x, y, z, diffusion measurements)
    data, _ = load_nifti(hardi_fname)

    # Read diffusion weighting information (b-values, b-vectors) and build gradient table
    bvals, bvecs = read_bvals_bvecs(hardi_bval_fname, hardi_bvec_fname)
    gtab = gradient_table(bvals, bvecs)

    # Apply brain masking and cropping to remove background and save compute
    maskdata, mask = median_otsu(
        data, vol_idx=range(10, 50), median_radius=3, numpass=1, autocrop=True, dilate=2
    )

    # Print the final data shape for confirmation
    print('Loaded data with shape: (%d, %d, %d, %d)' % maskdata.shape)

    return maskdata, mask, gtab


"""
=============================================================================
Linear Algebra Helpers (already implemented)
=============================================================================
Functions for reconstructing tensors and switching between
parameterizations. Already implemented.
Hint: you will make use of these helpers later in the project,
the ones involving theta are useful for VI and Laplace.
"""

def compute_D(evals, V):
    """
    Reconstruct the diffusion tensor D from eigenvalues and eigenvectors.

    D = V Λ V.T, where Λ is the diagonal matrix of eigenvalues.

    Parameters
    ----------
    evals : ndarray
        Eigenvalues, shape (3,) or batched.
    V : ndarray
        Eigenvectors, shape (3, 3) or batched.

    Returns
    -------
    D : ndarray
        Diffusion tensor(s), shape (..., 3, 3).
    """

    # Ensure inputs have the correct batch dimensions
    if evals.ndim == 1:
        evals = evals[None, None, :]
    elif evals.ndim == 2:
        evals = evals[:, None, :]
    if V.ndim == 2:
        V = V[None, :, :]

    # Compute D = V Λ V.T as V (V @ Λ).T
    V_scaled = V * evals
    D = np.matmul(V, np.transpose(V_scaled, axes=[0, 2, 1]))

    return D


def theta_from_D(D):
    """
    Convert a diffusion tensor D into an unconstrained parameter vector theta.

    Follows Eq. (18): D = L L.T with L from Cholesky factorization.
    Diagonals are log-transformed, off-diagonals kept raw.

    Parameters
    ----------
    D : ndarray (3, 3)
        Symmetric positive-definite diffusion tensor.

    Returns
    -------
    theta : ndarray (6,)
        Unconstrained parameter vector corresponding to the lower-triangular
        entries of L (log of diagonals, raw off-diagonals).
    """
    
    # Compute Cholesky factor (lower-triangular L) of D
    L = np.linalg.cholesky(D)
    
    # Indices of lower-triangular entries (including diagonal)
    p = D.shape[0]
    tril_indices = np.tril_indices(p)
    theta = []

    # Store log of diagonal entries, raw off-diagonal entries
    for i, j in zip(*tril_indices):
        if i == j:
            theta.append(np.log(L[i, j]))   # Diagonal: log-transform
        else:
            theta.append(L[i, j])           # Off-diagonal: raw value

    return np.array(theta)


def D_from_theta(theta):
    """
    Convert unconstrained parameter vector theta back into diffusion tensor D.

    Follows Eq. (18): D = L L.T with L constructed from theta.
    Diagonal entries of L are exponentiated to ensure positivity,
    off-diagonals are used as raw values.

    Parameters
    ----------
    theta : ndarray (..., 6)
        Unconstrained parameters corresponding to the lower-triangular
        entries of L (log-diagonals, raw off-diagonals).

    Returns
    -------
    D : ndarray (..., 3, 3)
        Symmetric positive-definite diffusion tensor(s).
    """
    
    # Ensure theta is an array and check shape
    theta = np.asarray(theta)
    *batch_shape, _ = theta.shape
    assert theta.shape[-1] == 6, "Last dimension must be 6 for 3x3 lower-triangular matrices."

    # Initialize lower-triangular matrix L
    L = np.zeros((*batch_shape, 3, 3), dtype=theta.dtype)

    # Fill L with exponentiated diagonals and raw off-diagonals
    tril_indices = np.tril_indices(3)
    for k, (i, j) in enumerate(zip(*tril_indices)):
        if i == j:
            L[..., i, j] = np.exp(theta[..., k])   # Diagonal
        else:
            L[..., i, j] = theta[..., k]           # Off-diagonal

    # Reconstruct D = L @ L.T (batch-aware matrix multiplication)
    D = L @ np.swapaxes(L, -1, -2)

    return D.squeeze()


def grad_D_wrt_theta_at_D(D):
    """
    Compute nabla_theta D evaluated at D.

    Uses the parameterization in Eq. (18): D = L L.T where L is built from 
    theta. Returns the gradient tensor with one (3x3) slice per theta component.

    Parameters
    ----------
    D : ndarray (3, 3)
        Symmetric positive-definite diffusion tensor.

    Returns
    -------
    grad_D : ndarray (3, 3, 6)
        Gradient of D w.r.t. theta, one 3x3 matrix per parameter.
    """
    
    # Get Cholesky factor of D and set up indices for lower-triangular entries
    p = D.shape[0]
    L = np.linalg.cholesky(D)
    tril_indices = np.tril_indices(p)
    num_params = len(tril_indices[0])

    # Prepare output container
    grad_D = np.zeros((p, p, num_params))

    # Loop over all parameters in theta
    for k, (m, n) in enumerate(zip(*tril_indices)):

        # Build a basis matrix for the effect of this parameter
        E_mn = np.zeros((p, p))
        if m == n:
            # Diagonal: dL_mm/dtheta = L_mm since L_mm = exp(theta)
            factor = L[m, n]
        else:
            # Off-diagonal: dL_mn/dtheta = 1
            factor = 1.0
        E_mn[m, n] = factor

        # Work out the corresponding change in D
        dD_k = E_mn @ L.T + L @ E_mn.T
        grad_D[:, :, k] = dD_k

    return grad_D


"""
=============================================================================
Bayesian Model Components (need to be implemented)
=============================================================================
Students: implement all parts in this section (priors, likelihoods, etc.)
These are required before any inference method can be attempted.
"""

class frozen_prior:
    # Placeholder for the prior distribution.
    # Hint: you may want to add input parameters to these methods.

    def __init__(self,alpha_S=2.0,theta_S=500.0,alpha_lambda=4.0,theta_lambda=2.5e-4,):
        self.alpha_S = alpha_S
        self.theta_S = theta_S
        self.alpha_lambda = alpha_lambda
        self.theta_lambda = theta_lambda

    def rvs(self, size=None, random_state=None):
        rng = np.random.default_rng(random_state)
        if size is None:
            S0 = rng.gamma(shape=self.alpha_S,scale=self.theta_S)
            evals = rng.gamma(shape=self.alpha_lambda,scale=self.theta_lambda,size=3)
            evecs = Rotation.random(random_state=rng).as_matrix()
        else:
            S0 = rng.gamma(shape=self.alpha_S,scale=self.theta_S,size=size)
            evals = rng.gamma(shape=self.alpha_lambda,scale=self.theta_lambda,size=(size, 3))
            evecs = np.array([Rotation.random(random_state=rng).as_matrix()
                for _ in range(size)
            ])
        return S0, evals, evecs
    
    def logpdf(self, S0, evals, evecs=None):
        S0 = np.asarray(S0)
        evals = np.asarray(evals)
        # Invalid Gamma support -> log probability = -inf
        invalid_S0 = S0 <= 0
        invalid_evals = np.any(evals <= 0, axis=-1)
        # Gamma log densities.
        # scipy.stats.gamma.logpdf uses the same shape-scale
        # parameterization as the project.
        logp_S0 = gamma.logpdf(S0,a=self.alpha_S,scale=self.theta_S,)
        logp_evals = np.sum(gamma.logpdf(evals,a=self.alpha_lambda,scale=self.theta_lambda,),axis=-1,)
        logp = logp_S0 + logp_evals
        invalid = invalid_S0 | invalid_evals
        logp = np.where(invalid, -np.inf, logp)
        return logp

class frozen_likelihood:
    # Placeholder for the likelihood (with partial code provided).
    # Hint: you may want to add input parameters to these methods.

    def __init__(self, gtab, sigma=29.0, y=None):
        self.gtab = gtab
        self.sigma = sigma
        # y is stored here because the likelihood is associated with
        # the observed voxel.
        self.y = None if y is None else np.asarray(y)

    def logpdf(self, S0, evecs, evals, y=None):
        if y is None:
            if self.y is None:
                raise ValueError("No observations supplied. Pass y to the constructor or to logpdf(..., y=...).")
            y = self.y
        y = np.asarray(y)
        S0 = np.asarray(S0)
        # Reconstruct D = V Lambda V^T.
        D = compute_D(np.asarray(evals),np.asarray(evecs),)
        # Remove unnecessary singleton dimensions while retaining
        # the batch dimension when multiple samples are supplied.
        D = np.asarray(D)
        if D.ndim == 4 and D.shape[1] == 1:
            D = D[:, 0, :, :]
        elif D.ndim == 3 and D.shape[0] == 1 and np.asarray(evals).ndim == 1:
            D = D[0]
        # Experimental setting:
        q = (np.sqrt(self.gtab.bvals)[:, None] * self.gtab.bvecs)
        if D.ndim == 2:
            quad_form = np.einsum("ij,jk,ik->i",q,D,q,)
            predicted_signal = (np.asarray(S0).reshape(-1)[0] * np.exp(-quad_form))
        else:
            quad_form = np.einsum("ij,mjk,ik->mi",q,D,q,)
            predicted_signal = (np.asarray(S0).reshape(-1, 1) * np.exp(-quad_form))
        # Gaussian log likelihood.
        log_likelihood = np.sum(norm.logpdf(y,loc=predicted_signal,scale=self.sigma,),axis=-1,)
        return log_likelihood


"""
=============================================================================
Posterior Approximations (need to be implemented)
=============================================================================
Students: implement these approximations, which are only used in the
corresponding inference methods below:
  - variational_posterior: used only for Variational Inference
  - mvn_reparameterized: used only for Laplace Approximation

They are NOT needed for Metropolis-Hastings or Importance Sampling.
"""

class variational_posterior:
    # Placeholder for variational posterior approximation.
    # Hint: you may want to add input parameters to these methods.
    # The score() method is already implemented and can be used later
    # when implementing inference (with REINFORCE leave-one-out estimator).

    def __init__(self,shape,scale,Sigma,df,):
        self.shape = float(shape)
        self.scale = float(scale)
        self.Sigma = np.asarray(Sigma, dtype=float)
        self.df = float(df)
        # Basic validation
        if self.shape <= 0:
            raise ValueError("Gamma shape must be positive.")
        if self.scale <= 0:
            raise ValueError("Gamma scale must be positive.")
        if self.Sigma.shape != (3, 3):
            raise ValueError("Sigma must have shape (3, 3).")
        if not np.allclose(self.Sigma, self.Sigma.T):
            raise ValueError("Sigma must be symmetric.")
        if not np.all(np.linalg.eigvalsh(self.Sigma) > 0):
            raise ValueError("Sigma must be positive definite.")
        # For a p-dimensional Wishart distribution,
        # df >= p is the standard safe domain for a proper distribution.
        if self.df <= 2:
            raise ValueError("Wishart degrees of freedom must be > 2.")

    def logpdf(self, S0, D):
            S0 = np.asarray(S0)
            D = np.asarray(D)
            logq_S0 = gamma.logpdf(S0,a=self.shape,scale=self.scale,)
            logq_D = wishart.logpdf(D,df=self.df,scale=self.Sigma,)
            return logq_S0 + logq_D
    
    def rvs(self, size=1, random_state=None):
        rng = np.random.default_rng(random_state)
        # Sample S0 from Gamma.
        S0_samples = rng.gamma(shape=self.shape,scale=self.scale,size=size,)
        # Sample D from Wishart.
        D_samples = wishart.rvs(df=self.df,scale=self.Sigma,size=size,random_state=rng,)
        D_samples = np.asarray(D_samples)
        # Ensure a batch dimension exists.
        if size == 1 and D_samples.ndim == 2:
            D_samples = D_samples[None, ...]
        # Eigen-decomposition of each symmetric positive-definite D.
        evals_samples, evecs_samples = np.linalg.eigh(D_samples)
        order = np.argsort(evals_samples, axis=-1)
        evals_samples = np.take_along_axis(evals_samples,order,axis=-1,)
        evecs_samples = np.take_along_axis(evecs_samples,order[:, None, :],axis=-1,)
        return S0_samples, evals_samples, evecs_samples

    def score(self, S0, D):
        # Combine score contributions from gamma and Wishart parts
        score_wrt_log_shape, score_wrt_log_scale = self.gamma_score(S0)
        score_wrt_theta, score_wrt_log_df = self.wishart_score(D)
        return np.concatenate([
            np.atleast_1d(score_wrt_log_shape),
            np.atleast_1d(score_wrt_log_scale),
            np.atleast_1d(score_wrt_theta),
            np.atleast_1d(score_wrt_log_df),
        ])

    def gamma_score(self, x):
        # Score function for gamma distribution
        score_wrt_log_shape = (np.log(x / self.scale) - digamma(self.shape)) * self.shape
        score_wrt_log_scale = (x / self.scale**2 - self.shape / self.scale) * self.scale
        return score_wrt_log_shape, score_wrt_log_scale

    def wishart_score(self, D):
        # Score function for the Wishart distribution.
        Sigma_inv = np.linalg.inv(self.Sigma)
        # Gradient with respect to Sigma:
        # d/dSigma log q(D)
        score_wrt_Sigma = 0.5 * Sigma_inv @ (D - self.df * self.Sigma) @ Sigma_inv
        # Chain rule through Sigma = L L.T and the six
        # Cholesky parameters.
        score_wrt_theta = np.tensordot(score_wrt_Sigma,
            grad_D_wrt_theta_at_D(self.Sigma),axes=([0, 1], [0, 1])
        )
        p = D.shape[0]
        _, logdet_D = np.linalg.slogdet(D)
        _, logdet_Sigma = np.linalg.slogdet(self.Sigma)
        digamma_sum = np.sum([
            digamma((self.df + 1 - j) / 2.0)
            for j in range(1, p + 1)
        ])
        # theta_9 = log(df - 2)
        # Therefore d(df)/d(theta_9) = df - 2.
        score_wrt_log_df = ((self.df - 2) / 2) * (logdet_D
            - p * np.log(2) - logdet_Sigma - digamma_sum
        )

        return score_wrt_theta, score_wrt_log_df


class mvn_reparameterized:
    # Placeholder for multivariate normal approximation.
    # Hint: you may want to add input parameters to these methods.
    
    def __init__(self, mean, covariance):
        self.mean = mean
        self.covariance = covariance

    def rvs(self, size):
            theta = multivariate_normal.rvs(mean=self.mean, cov=self.covariance, size=size)      # theta_1 to theta_7
            S0_samples = np.exp(theta[:, 0])                                                     # log S0 = theta_1
    
            D = D_from_theta(theta[:, 1:])
            evals_samples, evecs_samples = np.linalg.eigh(D)
    
            return S0_samples, evals_samples, evecs_samples

    def logpdf(self, theta):
            return multivariate_normal.logpdf(theta, mean=self.mean, cov=self.covariance)
    

"""
=============================================================================
Inference Methods (need to be implemented)
=============================================================================
Students: implement one method each (MH, IS, VI, or Laplace).
Uses memoization to speed up repeated runs.
"""

@disk_memoize()
def metropolis_hastings(n_samples=10_000, gamma_param=0.01, nu_param=2500, plot_traces=True):
    """
    Metropolis-Hastings sampling for Bayesian diffusion tensor imaging.

    Parameters
    ----------
    n_samples : int
        Number of MCMC iterations.

    gamma_param : float
        Spread parameter for the Gamma proposal of S0.

    nu_param : float
        Degrees of freedom for the Wishart proposal of D.

    plot_traces : bool
        Whether to plot trace plots for S0 and tensor eigenvalues.

    Returns
    -------
    S0_samples : ndarray, shape (n_samples,)
    evals_samples : ndarray, shape (n_samples, 3)
    evecs_samples : ndarray, shape (n_samples, 3, 3)
    """

    # --------------------------------------------------
    # 1. Load data and initialize from the prior
    # --------------------------------------------------

    y, point_estimate, gtab = get_preprocessed_data()

    # Random number generator
    rng = np.random.default_rng(0)  # Fixed seed for reproducibility

    # Initialize prior before sampling the starting point.
    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab=gtab, sigma=29.0, y=y)

    S0_init, evals_init, evecs_init = prior.rvs(random_state=rng)
    S0_current = float(np.asarray(S0_init).squeeze()) # initial baseline signal
    evals_current = np.asarray(evals_init).reshape(3) # initial eigenvalues
    evecs_current = np.asarray(evecs_init).reshape(3, 3) # initial eigenvectors

    # Reconstruct initial diffusion tensor
    D_current = compute_D(evals_current, evecs_current).squeeze()

    # Validate proposal parameters
    if gamma_param <= 0:
        raise ValueError("gamma_param must be positive.")
    if nu_param <= 2:
        raise ValueError("nu_param must be greater than 2.")

    # --------------------------------------------------
    # 2. Initialize posterior function
    # --------------------------------------------------

    def log_eig_factor(evals):
        l1, l2, l3 = evals
        return -np.log(abs(l1 - l2)) - np.log(abs(l1 - l3)) - np.log(abs(l2 - l3))

    def log_posterior(S0, evals, evecs):
        """
        Log posterior, up to a normalization constant.
        log p(S0, D | y) = log p(y | S0, D) + log p(S0, D) - log p(y)
        """
        log_prior = prior.logpdf(S0, evals, evecs)
        log_likelihood = likelihood.logpdf(S0, evecs, evals)
        return float(log_prior + log_likelihood + log_eig_factor(evals))

    # --------------------------------------------------
    # 3. Allocate storage
    # --------------------------------------------------

    S0_samples = np.zeros(n_samples)
    evals_samples = np.zeros((n_samples, 3))
    evecs_samples = np.zeros((n_samples, 3, 3))
    posterior_samples = np.zeros(n_samples)
    
    accepted = 0
    
    # Log posterior at the initial state
    log_posterior_current = log_posterior(S0_current, evals_current, evecs_current)

    # --------------------------------------------------
    # 4. Metropolis-Hastings iterations
    # --------------------------------------------------

    for t in range(n_samples):

        # ==============================================
        # A. Propose S0 using Gamma distribution
        # ==============================================

        # Gamma(γ^(−2), γ^2(S0)), from eq 12 of the project description
        S0_proposed = rng.gamma(
            shape=gamma_param ** (-2),
            scale=gamma_param**2 * S0_current
        ) 

        # ==============================================
        # B. Propose D using Wishart distribution
        # ==============================================

        # W(D, ν), from eq 13 of the project description
        D_proposed = wishart.rvs(
            df=nu_param, # Degrees of freedom for the Wishart proposal
            scale=D_current / nu_param, # Scale matrix for the Wishart proposal
            random_state=rng
        ) 
        D_proposed = np.asarray(D_proposed)
        D_proposed = 0.5 * (D_proposed + D_proposed.T) # Ensure symmetry

        # ==============================================
        # C. Decompose proposed tensor
        # ==============================================

        evals_proposed, evecs_proposed = np.linalg.eigh(D_proposed)

        # Eigenvalues are ascending:
        # lambda1 <= lambda2 <= lambda3
        #
        # This ordering is useful for the existing
        # plot_results(), which accesses evecs[:, :, 2]
        # as the principal eigenvector.

        # ==============================================
        # D. Evaluate proposed posterior 
        # ==============================================
        
        log_posterior_proposed = log_posterior(
            S0_proposed,
            evals_proposed,
            evecs_proposed
        )

        # ==============================================
        # E. Calculate forward and reverse proposals
        # ==============================================

        # Gamma proposal:
        # q(S0_proposed | S0_current)
        log_q_S_forward = gamma.logpdf(
            S0_proposed,
            a=gamma_param ** (-2),
            scale=gamma_param**2 * S0_current
        )

        # q(S0_current | S0_proposed)
        log_q_S_reverse = gamma.logpdf(
            S0_current,
            a=gamma_param ** (-2),
            scale=gamma_param**2 * S0_proposed
        )

        # Wishart proposal:
        # q(D_proposed | D_current)
        log_q_D_forward = wishart.logpdf(
            D_proposed,
            df=nu_param,
            scale=D_current / nu_param
        )

        # q(D_current | D_proposed)
        log_q_D_reverse = wishart.logpdf(
            D_current,
            df=nu_param,
            scale=D_proposed / nu_param
        )

        # ==============================================
        # F. Calculate log acceptance ratio
        # ==============================================

        # The acceptance ratio is given by:
        # alpha = (p(S0_proposed, D_proposed | y) / p(S0_current, D_current | y)) *
        #         (q(S0_current | S0_proposed) / q(S0_proposed | S0_current)) *
        #         (q(D_current | D_proposed) / q(D_proposed | D_current))   
        log_alpha = (
            log_posterior_proposed
            - log_posterior_current
            + log_q_S_reverse
            - log_q_S_forward
            + log_q_D_reverse
            - log_q_D_forward
        )

        # ==============================================
        # G. Accept or reject
        # ==============================================

        log_u = np.log(rng.random())
        
        if t % 1000 == 0:
            print(f"Iteration {t}: log_alpha = {log_alpha:.4f}, log_u = {log_u:.4f}, rejection = {log_u >= log_alpha}")

        if log_u < min(0.0, log_alpha):
            S0_current = S0_proposed
            D_current = D_proposed
            evals_current = evals_proposed
            evecs_current = evecs_proposed
            log_posterior_current = log_posterior_proposed
            accepted += 1

        # ==============================================
        # H. Store current state
        # ==============================================

        S0_samples[t] = S0_current
        evals_samples[t] = evals_current
        evecs_samples[t] = evecs_current
        posterior_samples[t] = log_posterior_current
    # --------------------------------------------------
    # 5. Report acceptance rate
    # --------------------------------------------------

    acceptance_rate = accepted / n_samples

    print("nu_param:", nu_param)
    print("gamma_param:", gamma_param)
    print(
        f"MH acceptance rate: "
        f"{acceptance_rate:.3f} "
        f"({acceptance_rate * 100:.1f}%)"
    )

    # --------------------------------------------------
    # 6. Optional trace plots
    # --------------------------------------------------

    if plot_traces:
        fig, axes = plt.subplots(
            3, 1,
            figsize=(12, 12),
            sharex=True
        )
        
        axes[0].plot(posterior_samples,linewidth=0.5)
        axes[0].set_ylabel("Log Posterior")
        axes[0].set_title("Metropolis-Hastings Trace: Log Posterior")
        axes[0].grid(alpha=0.3)

        axes[1].plot(S0_samples,linewidth=0.5)
        axes[1].axhline(S0_current,color="red",linestyle="--",alpha=0.5)
        axes[1].set_ylabel("S0")
        axes[1].set_title("Metropolis-Hastings Trace: S0")
        axes[1].grid(alpha=0.3)
        
        for i in range(3):
            axes[2].plot(
                evals_samples[:, i],
                linewidth=0.5,
                label=f"Eigenvalue {i+1}"
            )
        axes[2].set_xlabel("Iteration")
        axes[2].set_ylabel("Diffusion coefficient")
        axes[2].set_title("Trace: Tensor Eigenvalues")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig("mh_trace_plots.png", dpi=300)

    return S0_samples, evals_samples, evecs_samples


@disk_memoize()
def variational_inference(max_iters=2000, K=1024,learning_rate=0.009,):
    """
    Variational inference using the REINFORCE leave-one-out estimator.
    The variational family is: q(z) = q(S0) q(D)
    where;
        q(S0) = Gamma(alpha, beta)
        q(D)  = Wishart(Sigma, df)
    The optimization parameters are
        theta = [
            log(alpha),
            log(beta),
            six Cholesky parameters for Sigma,
            log(df - 2)
        ]
    Parameters
    ----------
    max_iters : int
        Number of stochastic gradient iterations.
    K : int
        Number of Monte Carlo samples per iteration.
        Must satisfy K >= 2.
    learning_rate : float
        Adam learning rate.
    Returns
    -------
    posterior : variational_posterior
        Optimized variational posterior.
    """
    if K < 2:
        raise ValueError("K must be at least 2.")
    
    # Load data and DTI initialization
    # ----------------------
    y, point_estimate, gtab = get_preprocessed_data(force_recompute=False)
    S0_init, evals_init, evecs_init = point_estimate
    D_init = compute_D(evals_init,evecs_init).squeeze()

    # Construct prior and likelihood
    # -------------------------
    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab=gtab,sigma=29.0,y=y)

    # Initialize variational parameters
    # ----------------------
    # Gamma: E[S0] = alpha * beta
    alpha_init = 10.0
    beta_init = S0_init / alpha_init
    # Wishart: E[D] = df * Sigma
    df_init = 10.0
    Sigma_init = D_init / df_init
    # theta = [log(alpha), log(beta), theta_Sigma(6), log(df - 2)]
    theta = np.concatenate([
        [
            np.log(alpha_init),
            np.log(beta_init)
        ],
        theta_from_D(Sigma_init),
        [
            np.log(df_init - 2.0)
        ]
    ])

    # Adam state
    # ----------------
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    # Store diagnostics for later analysis
    # ----------------------
    elbo_history = []
    gradient_norm_history = []
    rng = np.random.default_rng(0)

    # Main VI optimization loop
    # ----------------------
    for iteration in range(1, max_iters + 1):
        # Transform theta into distribution parameters
        shape = np.exp(theta[0])
        scale = np.exp(theta[1])
        Sigma = D_from_theta(theta[2:8])
        df = np.exp(theta[8]) + 2.0
        # Construct current variational posterior
        q = variational_posterior(shape=shape,scale=scale,Sigma=Sigma,df=df)
        # Draw K samples from q
        # -----------------
        S0_samples, evals_samples, evecs_samples = q.rvs(size=K,random_state=rng)
        # Reconstruct D for each sample
        D_samples = np.array([compute_D(evals_samples[k],evecs_samples[k]).squeeze()
            for k in range(K)
        ])

        # Calculate f(z) = log p(y,z) - log q(z)
        #       = log p(y|z) + log p(z) - log q(z)
        # ------------------------------
        f_values = np.zeros(K)
        for k in range(K):
            S0_k = S0_samples[k]
            D_k = D_samples[k]
            # Convert D back to eigendecomposition
            evals_k, evecs_k = np.linalg.eigh(D_k)
            # Sort largest eigenvalue first
            order = np.argsort(evals_k)[::-1]
            evals_k = evals_k[order]
            evecs_k = evecs_k[:, order]
            # log p(z)
            log_prior = prior.logpdf(S0_k,evals_k,evecs_k)
            # log p(y | z)
            log_likelihood = likelihood.logpdf(S0_k,evecs_k,evals_k)
            # log q(z)
            log_q = q.logpdf(S0_k,D_k)
            f_values[k] = (log_prior + log_likelihood - log_q)

        # REINFORCE leave-one-out estimator
        # ----------------------
        # Sum of all f values, used to efficiently calculate
        # the leave-one-out baseline.
        f_sum = np.sum(f_values)
        advantages = np.empty(K)
        for k in range(K):
            loo_baseline = (f_sum - f_values[k]) / (K - 1)
            advantages[k] = (f_values[k] - loo_baseline)

        # Analytical score: score[k] = grad_theta log q_theta(z_k)
        # ----------------------------------------
        scores = np.array([
            q.score(S0_samples[k],D_samples[k])
            for k in range(K)
        ])
        # REINFORCE gradient estimate
        gradient = np.mean(advantages[:, None] * scores,axis=0)

        # Adam update
        # ----------
        m = beta1 * m + (1.0 - beta1) * gradient
        v = beta2 * v + (1.0 - beta2) * gradient**2
        m_hat = m / (1.0 - beta1**iteration)
        v_hat = v / (1.0 - beta2**iteration)
        theta += learning_rate * (m_hat / (np.sqrt(v_hat) + eps))

        # Diagnostics
        # ---------
        elbo_estimate = np.mean(f_values)
        elbo_history.append(elbo_estimate)
        gradient_norm_history.append(np.linalg.norm(gradient))
        # Print progress periodically
        if (iteration == 1 or iteration % 100 == 0 or iteration == max_iters):
            print(
                f"VI iteration {iteration:4d}/{max_iters}: "
                f"ELBO = {elbo_estimate:.3f}, "
                f"|grad| = {np.linalg.norm(gradient):.3e}"
            )

    # Construct final variational posterior
    # --------------------------
    shape = np.exp(theta[0])
    scale = np.exp(theta[1])
    Sigma = D_from_theta(theta[2:8])
    df = np.exp(theta[8]) + 2.0
    posterior = variational_posterior(shape=shape,scale=scale,Sigma=Sigma,df=df)
    # Attach diagnostics to the posterior object.
    # This does not change the required interface of rvs/logpdf.
    posterior.elbo_history = np.asarray(elbo_history)
    posterior.gradient_norm_history = np.asarray(gradient_norm_history)
    posterior.optimization_theta = theta.copy()

    return posterior


@disk_memoize()
def laplace_approximation():

    y, point_estimate, gtab = get_preprocessed_data()

    # Points for the optimizer from the DTI point estimate
    S0_init = point_estimate[0]
    evals_init = point_estimate[1]
    evecs_init = point_estimate[2]
    D_init = compute_D(evals_init, evecs_init).squeeze()

    # First point for optimization
    first_theta = np.concatenate(([np.log(S0_init)], theta_from_D(D_init)))

    def log_posterior(theta, y, gtab):

        S0 = np.exp(theta[0])
        D = D_from_theta(theta[1:])
        evals, evecs = np.linalg.eigh(D)

        log_prior = frozen_prior().logpdf(S0, evals, evecs)
        log_likelihood = frozen_likelihood(gtab).logpdf(S0, evecs, evals, y)

        return log_prior + log_likelihood


    def minus_post(theta):
        return -log_posterior(theta, y, gtab)

    # Find the MAP estimate 
    map_estimate = minimize(minus_post, first_theta,method="BFGS")
    theta_hat = map_estimate.x

    # Hessian matrix, step size = 1e-5
    n = len(theta_hat)
    Hessian = np.zeros((n, n))
    h = 1e-5

    for i in range(n):
        for j in range(n):
            
            ei = np.zeros(n); ei[i] = h
            ej = np.zeros(n); ej[j] = h

            Hessian[i, j] = ( minus_post(theta_hat + ei + ej)
                              - minus_post(theta_hat + ei - ej)
                              - minus_post(theta_hat - ei + ej)
                              + minus_post(theta_hat - ei - ej)
                            ) / (4 * h**2)

    Hessian = (Hessian + Hessian.T) / 2
    assert np.all(np.linalg.eigvalsh(Hessian) > 0), "Hessian not positive definite"
    Cov = np.linalg.inv(Hessian)                #positive definite
    
    return mvn_reparameterized(theta_hat, Cov)

# Matrix of posterior summaries for Laplace approximation
def laplace_summary():

    np.random.seed(0)

    y, point_estimate, gtab = get_preprocessed_data()
    post = laplace_approximation()

    S0, evals, evecs = post.rvs(size=10000)

    md = dti.mean_diffusivity(evals).squeeze()
    fa = dti.fractional_anisotropy(evals).squeeze()

    angle = 360/(2*np.pi) * np.arccos(
        np.abs(np.dot(evecs[:, :, 2], point_estimate[2][:, 0]))
    )

    results = {
        "S_0": (S0, point_estimate[0]),
        "MD": (md, dti.mean_diffusivity(point_estimate[1])),
        "FA": (fa, dti.fractional_anisotropy(point_estimate[1])),
        r"$\phi$ ($^\circ$)": (angle, None)
    }

    for name, (samples, dti_value) in results.items():
        mean = np.mean(samples)
        std = np.std(samples)
        low, upper = np.percentile(samples, [2.5, 97.5])

        print(name, mean, std, low, upper, dti_value)

#Comparison log-posterior vs Gaussian approximations per theta_i
def plot_laplace_slices():

    y, point_estimate, gtab = get_preprocessed_data()
    post = laplace_approximation()

    theta_hat = post.mean

    def f(theta):
        S0 = np.exp(theta[0])
        D = D_from_theta(theta[1:])
        evals, evecs = np.linalg.eigh(D)

        lp = frozen_prior().logpdf(S0, evals, evecs)
        ll = frozen_likelihood(gtab).logpdf(S0, evecs, evals, y)

        return -(lp + ll)

    x = np.linspace(-3, 3, 61)
    prec = np.linalg.inv(post.covariance)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    axes = axes.ravel()

    for i in range(7):

        e = np.zeros(7)
        e[i] = 1.0

        t = x / np.sqrt(prec[i, i])

        true = [f(theta_hat) - f(theta_hat + ti * e) for ti in t]
        gauss = -0.5 * x**2

        axes[i].plot(x, true, label="log-posterior")
        axes[i].plot(x, gauss, "--", label="Gaussian")
        axes[i].set_title(rf"$\theta_{i+1}$")

    axes[0].legend()
    axes[7].axis("off")

    plt.tight_layout()
    plt.savefig("laplace_slices.png", dpi=300, bbox_inches="tight")
    plt.close()

def posterior_summary(method, S0, evals, evecs, evec_ref):
    """
    Calculate posterior means, standard deviations, and 95% credible
    intervals for S0, mean diffusivity, fractional anisotropy, and angle.
    """
    S0 = np.asarray(S0).reshape(-1)
    evals = np.asarray(evals)
    evecs = np.asarray(evecs)
    # Derived diffusion metrics
    md = np.asarray(dti.mean_diffusivity(evals)).reshape(-1)
    fa = np.asarray(dti.fractional_anisotropy(evals)).reshape(-1)
    # Acute angle between sampled and reference principal eigenvectors
    principal_vectors = evecs[:, :, 2]
    dot_products = np.sum(principal_vectors * np.asarray(evec_ref)[None, :],axis=1)
    angle = np.degrees(np.arccos(np.clip(np.abs(dot_products), 0.0, 1.0)))
    # Calculate posterior summaries
    quantities = {"S0": S0, "MD": md, "FA": fa, "Angle (degrees)": angle}

    print(f"\n{'=' * 75}")
    print(f"95% POSTERIOR CREDIBLE INTERVALS: {method}")
    print(f"{'=' * 75}")
    print(f"{'Quantity':<20} {'Mean':>14} {'Std':>14} " f"{'Lower 2.5%':>14} {'Upper 97.5%':>14}")
    print("-" * 75)

    summaries = {}

    for name, samples in quantities.items():
        mean = np.mean(samples)
        std = np.std(samples, ddof=1)
        lower, upper = np.percentile(samples, [2.5, 97.5])
        summaries[name] = {"mean": mean, "std": std, "lower": lower, "upper": upper}
        print(f"{name:<20} {mean:>14.6g} {std:>14.6g} " f"{lower:>14.6g} {upper:>14.6g}")

    return summaries


"""
=============================================================================
Visualization & Experiment Runner
=============================================================================
Plotting function and the main() script to run experiments.
"""

def main():
    # Initialize with preprocessed data and DTI point estimate
    # (these values can be used as starting points for inference methods)
    y, point_estimate, gtab = get_preprocessed_data(force_recompute=False)
    S0_init, evals_init, evecs_init = point_estimate
    D_init = compute_D(evals_init, evecs_init).squeeze()

    # Find principal eigenvector from DTI estimate (for plotting)
    evec_principal = evecs_init[:, 0]

    # Set random seed and number of posterior samples
    np.random.seed(0)
    n_samples = 10000

    # Run Metropolis–Hastings and plot results
    S0_mh, evals_mh, evecs_mh = metropolis_hastings(force_recompute=True)
    burn_in = 500
    plot_results(S0_mh[burn_in:], evals_mh[burn_in:], evecs_mh[burn_in:, :, :], evec_principal, method="mh")
    mh_summary = posterior_summary("Metropolis-Hastings", S0_mh[burn_in:], evals_mh[burn_in:], evecs_mh[burn_in:, :, :], evec_principal)

    # Run Variational Inference and plot results
    posterior_vi = variational_inference(force_recompute=True)
    S0_vi, evals_vi, evecs_vi = posterior_vi.rvs(size=n_samples)
    plot_results(S0_vi, evals_vi, evecs_vi, evec_principal, method="vi")
    vi_summary = posterior_summary("Variational Inference",S0_vi, evals_vi, evecs_vi, evec_principal)

    # Run Laplace Approximation and plot results
    posterior_laplace = laplace_approximation(force_recompute=True)
    S0_laplace, evals_laplace, evecs_laplace = posterior_laplace.rvs(size=n_samples)
    plot_results(S0_laplace, evals_laplace, evecs_laplace, evec_principal, method="laplace")
    laplace_summary()
    plot_laplace_slices()
    laplace_summary_results = posterior_summary("Laplace Approximation", S0_laplace, evals_laplace, evecs_laplace, evec_principal)
    print("Done.")


def plot_results(S0, evals, evecs, evec_ref, weights=None, method=""):
    """
    Plot posterior results as histograms and save to file.

    Creates histograms of baseline signal (S0), mean diffusivity (MD),
    fractional anisotropy (FA), and the angle between estimated and
    reference eigenvectors.

    Parameters
    ----------
    S0 : ndarray
        Sampled baseline signals.
    evals : ndarray
        Sampled eigenvalues of the diffusion tensor.
    evecs : ndarray
        Sampled eigenvectors of the diffusion tensor.
    evec_ref : ndarray
        Reference principal eigenvector (from point estimate).
    weights : ndarray, optional
        Importance weights for samples. Uniform if None.
    method : str
        Name of inference method (used in output filename).
    """
    
    # Use uniform weights if none provided
    if weights is None:
        weights = np.ones_like(S0)
        weights /= np.sum(weights)

    # Choose number of bins based on sample size
    n_bins = np.floor(np.sqrt(len(weights))).astype(int)

    # Squeeze arrays for plotting
    weights = weights.squeeze()
    S0 = S0.squeeze()
    md = dti.mean_diffusivity(evals).squeeze()
    fa = dti.fractional_anisotropy(evals).squeeze()

    # Compute acute angle between estimated and reference eigenvectors
    angle = 360/(2*np.pi) * np.arccos(np.abs(np.dot(evecs[:, :, 2], evec_ref)))
    
    # Create 2x2 grid of histograms
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), sharey=False)

    axes[0, 0].hist(S0, bins=n_bins, density=True, weights=weights, 
                    alpha=0.7, color='red', edgecolor='black')
    axes[0, 0].set_xlabel("S0")
    axes[0, 0].set_ylabel("Density")

    axes[0, 1].hist(md, bins=n_bins, density=True, weights=weights, 
                    alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].set_xlabel("Mean diffusivity")
    axes[0, 1].set_ylabel("Density")

    axes[1, 0].hist(fa, bins=n_bins, density=True, weights=weights,
                     alpha=0.7, color='blue', edgecolor='black')
    axes[1, 0].set_xlabel("Fractional anisotropy")
    axes[1, 0].set_ylabel("Density")

    axes[1, 1].hist(angle, bins=n_bins, density=True, weights=weights, 
                    alpha=0.7, color='magenta', edgecolor='black')
    axes[1, 1].set_xlabel("Acute angle")
    axes[1, 1].set_ylabel("Density")

    # Adjust layout and save figure with method name
    plt.tight_layout()
    plt.savefig("results_{}.png".format(method), dpi=300, bbox_inches='tight')


if __name__ == "__main__":
    main()