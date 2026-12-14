"""
Gaussian Processes from Scratch: Kernels, Marginal Likelihood, Classification and Scaling

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - se_kernel
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


def as_2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X

def se_kernel(X1, X2, length_scale=1.0, signal_var=1.0):
    """
    Computes the squared exponential (RBF) kernel with ARD length scales.
    """
    # Scale inputs by length_scale (supports scalar or 1D array of shape (D,))
    X1_2d = as_2d(X1) / length_scale
    X2_2d = as_2d(X2) / length_scale
    
    # Compute pairwise squared Euclidean distances: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a b^T
    d2 = (np.sum(X1_2d**2, axis=1, keepdims=True) + 
          np.sum(X2_2d**2, axis=1, keepdims=True).T - 
          2 * (X1_2d @ X2_2d.T))
    
    # Clip small negative values due to floating-point inaccuracies
    d2 = np.clip(d2, 0, None)
    
    # Return (n1, n2) kernel matrix
    return signal_var * np.exp(-0.5 * d2)

# Step 2 - matern_kernel
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


def as_2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def matern_kernel(X1, X2, nu=1.5, length_scale=1.0, signal_var=1.0):
    # TODO: r = pairwise Euclidean distance / length_scale (clip squared distances at 0 first);
    #       closed forms for nu = 0.5, 1.5, 2.5 (eq 17.11-17.13); ValueError for any other nu.
    X1_2d, X2_2d = as_2d(X1), as_2d(X2)
    r = (np.sum(X1_2d**2, axis=1, keepdims=True) + 
          np.sum(X2_2d**2, axis=1, keepdims=True).T - 
          2 * (X1_2d @ X2_2d.T))
    
    # Clip small negative values due to floating-point inaccuracies
    r = np.sqrt(np.clip(r, 0, None))

    if nu == 0.5:
        return signal_var*np.exp(-r/length_scale)
    elif nu == 1.5:
        return signal_var*(1+np.sqrt(3)*r/length_scale)*np.exp(-np.sqrt(3)*r/length_scale)
    elif nu == 2.5:
        return signal_var*(1+np.sqrt(5)*r/length_scale + 5*r**2 / (3*length_scale**2))*np.exp(-np.sqrt(5)*r / length_scale)
    else:
        raise ValueError

# Step 3 - periodic_kernel
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


def as_2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def periodic_kernel(X1, X2, length_scale=1.0, period=1.0, signal_var=1.0):
    # TODO: r = pairwise Euclidean distance; return signal_var * exp(-2 sin^2(pi r / period) / length_scale^2).
    # Compute pairwise squared Euclidean distances: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a b^T
    X1_2d, X2_2d = as_2d(X1), as_2d(X2)
    r = (np.sum(X1_2d**2, axis=1, keepdims=True) + 
          np.sum(X2_2d**2, axis=1, keepdims=True).T - 
          2 * (X1_2d @ X2_2d.T))
    
    # Clip small negative values due to floating-point inaccuracies
    r = np.sqrt(np.clip(r, 0, None))
    return signal_var*np.exp(-2/length_scale**2 * np.sin(np.pi*r / period)**2)

# Step 4 - linear_kernel
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


def as_2d(X):
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def linear_kernel(X1, X2, c=0.0, tau=1.0):
    # TODO: return tau * (X1 - c) @ (X2 - c).T for 2-D inputs.
    X1_2d, X2_2d = as_2d(X1), as_2d(X2)
    return tau* (X1_2d-c) @ (X2_2d - c).T

# Step 5 - kernel_from_spec
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


KERNELS = {"se": se_kernel, "matern": matern_kernel, "periodic": periodic_kernel, "linear": linear_kernel}


def kernel_from_spec(spec, X1, X2):
    """
    Evaluates a kernel built from a nested specification using the sum and product rules.
    """
    op = spec[0]
    
    if op == "+":
        # Sum of all child specs: sum their resulting (n1, n2) matrices
        return sum(kernel_from_spec(child, X1, X2) for child in spec[1:])
    
    elif op == "*":
        # Product of all child specs: multiply their resulting (n1, n2) matrices elementwise
        result = 1.0
        for child in spec[1:]:
            result = result * kernel_from_spec(child, X1, X2)
        return result
    
    else:
        # Leaf node: (name, params) or just (name,)
        name = op
        params = spec[1] if len(spec) > 1 else {}
        return KERNELS[name](X1, X2, **params)

# Step 6 - is_valid_gram
def is_valid_gram(K, tol=1e-8):
    """
    Checks if a matrix K is a valid Gram matrix (symmetric and positive semi-definite).
    Returns: (symmetric, min_eig, valid) as (bool, float, bool).
    """
    K = np.asarray(K)
    
    # Check symmetry: max absolute difference between K and its transpose <= 1e-10
    symmetric = bool(np.max(np.abs(K - K.T)) <= 1e-10)
    
    # Compute smallest eigenvalue of the symmetrized matrix
    K_sym = (K + K.T) / 2.0
    min_eig = float(np.min(np.linalg.eigvalsh(K_sym)))
    
    # Valid if it is symmetric and the minimum eigenvalue is >= -tol
    valid = bool(symmetric and min_eig >= -tol)
    
    return symmetric, min_eig, valid

# Step 7 - sample_gp_prior
def sample_gp_prior(K, n_samples, rng, jitter=1e-8):
    """
    Draws samples from a Gaussian Process prior with covariance matrix K.
    """
    n = K.shape[0]
    # Add jitter to the diagonal for numerical stability during Cholesky decomposition
    L = np.linalg.cholesky(K + jitter * np.eye(n))
    
    # Draw standard normal noise of shape (n, n_samples)
    Z = rng.standard_normal((n, n_samples))
    
    # Transform noise and transpose to get (n_samples, n)
    return (L @ Z).T

# Step 8 - gp_condition
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize

def gp_condition(X, f, Xs, kernel, jitter=1e-10):
    """
    Computes the noiseless GP posterior mean and covariance conditioned on observations (X, f).
    
    mu  = Ks.T @ K^{-1} @ f
    cov = Kss - Ks.T @ K^{-1} @ Ks
    """
    X, Xs = np.asarray(X), np.asarray(Xs)
    N = X.shape[0]

    # Compute covariance matrices
    K = kernel(X, X) + jitter * np.eye(N)
    Ks = kernel(X, Xs)
    Kss = kernel(Xs, Xs)

    # Cholesky decomposition: K = L @ L.T
    L = np.linalg.cholesky(K)

    # Compute v = L^{-1} @ Ks so that v.T @ v = Ks.T @ K^{-1} @ Ks
    v = solve_triangular(L, Ks, lower=True)

    # Compute alpha = K^{-1} @ f = L.T^{-1} @ (L^{-1} @ f)
    alpha = solve_triangular(L.T, solve_triangular(L, f, lower=True), lower=False)

    # Posterior mean and covariance
    mu = Ks.T @ alpha
    cov = Kss - v.T @ v

    return mu, cov

# Step 9 - gp_predict
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


def gp_predict(X, y, Xs, kernel, noise_var):
    """
    Computes the noisy-observation GP posterior mean and marginal latent variance
    using the Cholesky recipe.
    
    Returns:
        mu:  posterior mean of shape (Ns,)
        var: posterior marginal latent variance of shape (Ns,)
    """
    X, y, Xs = np.asarray(X), np.asarray(y), np.asarray(Xs)
    N = X.shape[0]

    # 1. K_sigma = K(X, X) + noise_var * I, and L = cholesky(K_sigma)
    K_sigma = kernel(X, X) + noise_var * np.eye(N)
    L = np.linalg.cholesky(K_sigma)

    # 2. alpha = L.T \ (L \ y)
    alpha = solve_triangular(L.T, solve_triangular(L, y, lower=True), lower=False)

    # 3. K_Xs = kernel(X, Xs), mu = K_Xs.T @ alpha
    Ks = kernel(X, Xs)
    mu = Ks.T @ alpha

    # 4. v = L \ K_Xs, var = diag(K_ss) - sum(v^2, axis=0)
    v = solve_triangular(L, Ks, lower=True)
    Kss = kernel(Xs, Xs)
    var = np.diag(Kss) - np.sum(v**2, axis=0)

    # Ensure mu and var are 1D arrays of length N* and variance is non-negative
    return np.squeeze(mu), np.clip(np.squeeze(var), 0.0, None)

# Step 10 - log_marginal_likelihood
def log_marginal_likelihood(X, y, kernel, noise_var):
    """
    Computes the GP log marginal likelihood log p(y | X) using Cholesky factorization,
    returning its three components and their sum as Python floats.
    """
    X, y = np.asarray(X), np.asarray(y).ravel()
    N = y.shape[0]

    # K_sigma = K(X, X) + noise_var * I
    K_sigma = kernel(X, X) + noise_var * np.eye(N)
    L = np.linalg.cholesky(K_sigma)

    # alpha = K_sigma^{-1} y
    alpha = cho_solve((L, True), y)

    # Three components of the log marginal likelihood
    data_fit = float(-0.5 * (y @ alpha))
    complexity = float(-np.sum(np.log(np.diag(L))))
    constant = float(-0.5 * N * np.log(2.0 * np.pi))

    return {
        "data_fit": data_fit,
        "complexity": complexity,
        "constant": constant,
        "lml": data_fit + complexity + constant,
    }

# Step 11 - predictive_scores
def predictive_scores(y, mu, var):
    """
    Scores Gaussian predictive distributions N(y_n | mu_n, var_n) against observed targets.
    
    Returns:
        dict with Python floats for 'nll', 'rmse', and 'coverage95'.
    """
    y = np.asarray(y, dtype=float).ravel()
    mu = np.asarray(mu, dtype=float).ravel()
    var = np.asarray(var, dtype=float).ravel()

    sq_err = (y - mu) ** 2

    nll = float(np.mean(0.5 * np.log(2.0 * np.pi * var) + sq_err / (2.0 * var)))
    rmse = float(np.sqrt(np.mean(sq_err)))
    coverage95 = float(np.mean(np.abs(y - mu) <= 1.96 * np.sqrt(var)))

    return {
        "nll": nll,
        "rmse": rmse,
        "coverage95": coverage95,
    }

# Step 12 - nadaraya_watson
def nadaraya_watson(X, y, Xs, bandwidth):
    """
    Computes Nadaraya-Watson kernel regression predictions using a Gaussian density kernel.
    
    Returns:
        1D array of predictions for test inputs Xs of shape (N*,).
    """
    y = np.asarray(y, dtype=float).ravel()

    # Unnormalized Gaussian weights of shape (N*, N): exp(-||x* - x_n||^2 / (2 * bandwidth^2))
    K = se_kernel(Xs, X, length_scale=bandwidth, signal_var=1.0)

    # Normalize weights across training points (axis=1) for each test point
    weights = K / np.sum(K, axis=1, keepdims=True)

    # Return weighted average of training targets, shape (N*,)
    return weights @ y

# Step 13 - bayes_linreg_predict
def bayes_linreg_predict(Phi, y, Phi_star, Sigma_w, noise_var):
    """
    Computes the weight-space posterior predictive mean and variance for Bayesian linear regression.
    Operates strictly in D x D feature space using Cholesky decomposition.
    
    Returns:
        mean: posterior predictive mean of f*, shape (N*,)
        var:  posterior predictive variance of f*, shape (N*,)
    """
    Phi = as_2d(Phi)
    Phi_star = as_2d(Phi_star)
    y = np.asarray(y, dtype=float).ravel()
    Sigma_w = np.asarray(Sigma_w, dtype=float)
    D = Sigma_w.shape[0]

    # Compute Sigma_w^{-1} via Cholesky of Sigma_w
    L_w = np.linalg.cholesky(Sigma_w)
    Sigma_w_inv = cho_solve((L_w, True), np.eye(D))

    # Precision matrix A = (1 / noise_var) * (Phi^T Phi) + Sigma_w^{-1}  (D x D)
    A = (Phi.T @ Phi) / noise_var + Sigma_w_inv
    L_A = np.linalg.cholesky(A)

    # Posterior weight mean: w_mean = A^{-1} (Phi^T y / noise_var)
    w_mean = cho_solve((L_A, True), (Phi.T @ y) / noise_var)
    mean = Phi_star @ w_mean

    # Posterior predictive variance: diag(Phi_star @ A^{-1} @ Phi_star^T)
    # Using L_A L_A^T = A, let V = L_A^{-1} @ Phi_star^T (D x N*); then diag = sum(V^2, axis=0)
    V = solve_triangular(L_A, Phi_star.T, lower=True)
    var = np.sum(V ** 2, axis=0)

    return np.ravel(mean), np.ravel(var)

# Step 14 - se_kernel_and_grads
def se_kernel_and_grads(log_params, X):
    """
    Computes the squared exponential (RBF) Gram matrix K and its partial derivatives
    with respect to log_ell and log_sigma_f.

    Args:
        log_params: sequence [log_ell, log_sigma_f]
        X: array-like of shape (N,) or (N, D)

    Returns:
        (K, [dK_dlog_ell, dK_dlog_sigma_f]): tuple of the (N, N) Gram matrix and a
        list of two (N, N) gradient matrices.
    """
    log_ell, log_sigma_f = log_params
    ell = np.exp(log_ell)
    ell2 = ell ** 2
    sf2 = np.exp(2.0 * log_sigma_f)

    X_2d = as_2d(X)
    sq_norms = np.sum(X_2d ** 2, axis=1, keepdims=True)
    r2 = np.clip(sq_norms + sq_norms.T - 2.0 * (X_2d @ X_2d.T), 0.0, None)

    K = sf2 * np.exp(-0.5 * r2 / ell2)
    dK_dlog_ell = K * (r2 / ell2)
    dK_dlog_sigma_f = 2.0 * K

    return K, [dK_dlog_ell, dK_dlog_sigma_f]

# Step 15 - lml_and_grad
def lml_and_grad(theta, X, y, kernel_and_grads):
    """
    Computes the GP log marginal likelihood and its gradient with respect to
    log hyperparameters theta = [kernel_log_params..., log_sigma_y].

    Returns:
        (lml, grad): Python float lml and 1-D numpy array grad of shape (len(theta),).
    """
    theta = np.asarray(theta, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    N = y.shape[0]

    # Kernel Gram matrix and derivatives w.r.t. kernel log parameters
    K, dKs = kernel_and_grads(theta[:-1], X)

    # Noise variance sigma_y^2 = exp(2 * log_sigma_y)
    noise_var = np.exp(2.0 * theta[-1])
    K_sigma = K + noise_var * np.eye(N)

    # Cholesky factorization: K_sigma = L @ L.T
    L = np.linalg.cholesky(K_sigma)

    # alpha = K_sigma^{-1} y
    alpha = cho_solve((L, True), y)

    # Log marginal likelihood (eq 17.49)
    lml = float(
        -0.5 * (y @ alpha)
        - np.sum(np.log(np.diag(L)))
        - 0.5 * N * np.log(2.0 * np.pi)
    )

    # W = alpha @ alpha.T - K_sigma^{-1}
    K_sigma_inv = cho_solve((L, True), np.eye(N))
    W = np.outer(alpha, alpha) - K_sigma_inv

    # Gradient: 0.5 * tr(W @ dK_sigma / dtheta_j) = 0.5 * sum(W * dK_j) (since W is symmetric)
    grad = np.empty_like(theta)
    for j, dK_j in enumerate(dKs):
        grad[j] = 0.5 * np.sum(W * dK_j)

    # Noise parameter derivative: dK_sigma / d(log_sigma_y) = 2 * sigma_y^2 * I
    grad[-1] = 0.5 * np.trace(W) * (2.0 * noise_var)

    return lml, grad

# Step 16 - maximize_lml
def maximize_lml(theta0, X, y, kernel_and_grads, bound=5.0, max_iter=500):
    """
    Maximizes the GP log marginal likelihood over log hyperparameters theta
    using L-BFGS-B with box bounds (-bound, bound) per coordinate.

    Returns:
        (theta, lml): optimized numpy array of parameters and maximized log marginal
        likelihood as a Python float.
    """
    theta0 = np.asarray(theta0, dtype=float)

    def neg_lml_and_grad(theta):
        try:
            lml, grad = lml_and_grad(theta, X, y, kernel_and_grads)
            return -lml, -grad
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)

    bounds = [(-bound, bound)] * len(theta0)
    res = minimize(
        neg_lml_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": max_iter},
    )

    return res.x, float(-res.fun)

# Step 17 - lml_surface
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


FIG179_X = [-4.99, -3.82, 0.44, 1.04, 1.26, 2.02, 3.21]
FIG179_Y = [-0.28, -0.77, -0.89, -0.64, -0.47, -1.07, -1.94]


def lml_surface(X, y, length_scales, noise_stds, signal_var=1.0):
    """
    Evaluates the log marginal likelihood over a grid of noise standard deviations
    (rows) and SE length scales (columns), and finds all interior local maxima.

    Returns:
        (G, maxima): 2D numpy array G of shape (len(noise_stds), len(length_scales))
        and a list of (i, j) tuples of Python ints in row-major order.
    """
    length_scales = np.asarray(length_scales, dtype=float)
    noise_stds = np.asarray(noise_stds, dtype=float)

    n_rows = len(noise_stds)
    n_cols = len(length_scales)
    G = np.empty((n_rows, n_cols), dtype=float)

    for i, noise_std in enumerate(noise_stds):
        noise_var = float(noise_std ** 2)
        for j, ell in enumerate(length_scales):
            kernel = lambda x1, x2, l=ell: se_kernel(
                x1, x2, length_scale=l, signal_var=signal_var
            )
            G[i, j] = log_marginal_likelihood(X, y, kernel, noise_var)["lml"]

    maxima = []
    for i in range(1, n_rows - 1):
        for j in range(1, n_cols - 1):
            val = G[i, j]
            patch = G[i - 1 : i + 2, j - 1 : j + 2]
            # Strictly greater than all 8 neighbours (i.e., strictly greater than all
            # other entries in the 3x3 window)
            if np.sum(patch >= val) == 1:
                maxima.append((int(i), int(j)))

    return G, maxima

# Step 18 - fit_with_restarts
def fit_with_restarts(X, y, inits, kernel_and_grads, tol=0.1):
    """
    Runs ML-II hyperparameter optimization from multiple starting points and groups
    converged solutions within L_inf distance `tol` in log-parameter space.

    Returns:
        List of dicts {"theta": np.ndarray, "lml": float, "count": int},
        sorted by descending lml.
    """
    optima = []

    for theta0 in inits:
        theta, lml = maximize_lml(theta0, X, y, kernel_and_grads)
        theta = np.asarray(theta, dtype=float)
        lml = float(lml)

        matched = False
        for opt in optima:
            if np.max(np.abs(opt["theta"] - theta)) < tol:
                opt["count"] += 1
                if lml > opt["lml"]:
                    opt["theta"] = theta
                    opt["lml"] = lml
                matched = True
                break

        if not matched:
            optima.append({"theta": theta, "lml": lml, "count": 1})

    optima.sort(key=lambda opt: opt["lml"], reverse=True)
    return optima

# Step 19 - seasonal_kernel_and_grads
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


# Given: seasonal_series(n_years, per_year, noise_std, seed) returns (t, y), t in years.
#   y = trend 0.6 t + 0.015 t^2, plus a season (yearly and half-yearly sinusoids whose amplitude drifts with a
#   13-year cycle), plus slow irregular sinusoids (periods 3.3 and 1.7 years), plus Gaussian noise.
# Given: seasonal_spec(log_params) returns the kernel spec for kernel_from_spec.

def seasonal_series(n_years=20, per_year=8, noise_std=0.3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_years * per_year) / per_year
    trend = 0.6 * t + 0.015 * t ** 2
    amp = 1.0 + 0.25 * np.sin(2 * np.pi * t / 13.0)
    season = amp * (1.5 * np.sin(2 * np.pi * t) + 0.5 * np.sin(4 * np.pi * t + 0.7))
    irregular = 0.6 * np.sin(2 * np.pi * t / 3.3 + 1.0) + 0.4 * np.sin(2 * np.pi * t / 1.7 + 2.0)
    y = trend + season + irregular + noise_std * rng.standard_normal(len(t))
    return t, y


def seasonal_spec(log_params):
    s1, l1, s2, l2, l3, p, s3, l4, tau = np.exp(np.asarray(log_params, dtype=float))
    return ("+",
            ("se", {"length_scale": l1, "signal_var": s1}),
            ("*", ("se", {"length_scale": l2, "signal_var": s2}), ("periodic", {"length_scale": l3, "period": p})),
            ("se", {"length_scale": l4, "signal_var": s3}),
            ("linear", {"c": 0.0, "tau": tau}))


def seasonal_kernel_and_grads(log_params, X):
    """
    Computes the composite 4-part seasonal Gram matrix K and its 9 partial derivative
    matrices with respect to log_params = log([s1, l1, s2, l2, l3, p, s3, l4, tau]).
    """
    s1, l1, s2, l2, l3, p, s3, l4, tau = np.exp(np.asarray(log_params, dtype=float))
    X_2d = as_2d(X)

    # Pairwise squared distances and Euclidean distances
    sq_norms = np.sum(X_2d ** 2, axis=1, keepdims=True)
    r2 = np.clip(sq_norms + sq_norms.T - 2.0 * (X_2d @ X_2d.T), 0.0, None)
    r = np.sqrt(r2)

    # 1. Long-term trend SE component: K1 = s1 * exp(-r^2 / (2 * l1^2))
    E1 = np.exp(-0.5 * r2 / (l1 ** 2))
    K1 = s1 * E1
    dK_ds1 = K1
    dK_dl1 = K1 * (r2 / (l1 ** 2))

    # 2. Locally periodic seasonal component: K2 = s2 * E2 * P
    E2 = np.exp(-0.5 * r2 / (l2 ** 2))
    arg = np.pi * r / p
    sin_arg = np.sin(arg)
    sin2_arg = sin_arg ** 2
    P = np.exp(-2.0 * sin2_arg / (l3 ** 2))
    K2 = s2 * E2 * P

    dK_ds2 = K2
    dK_dl2 = K2 * (r2 / (l2 ** 2))
    dK_dl3 = K2 * (4.0 * sin2_arg / (l3 ** 2))
    # d/d(log p) [-2 sin^2(pi r / p) / l3^2] = 4 * sin(arg) * cos(arg) * arg / l3^2
    dK_dp = K2 * (4.0 * sin_arg * np.cos(arg) * arg / (l3 ** 2))

    # 3. Medium-term irregular SE component: K3 = s3 * exp(-r^2 / (2 * l4^2))
    E4 = np.exp(-0.5 * r2 / (l4 ** 2))
    K3 = s3 * E4
    dK_ds3 = K3
    dK_dl4 = K3 * (r2 / (l4 ** 2))

    # 4. Linear component: K4 = tau * (X @ X^T)
    K4 = tau * (X_2d @ X_2d.T)
    dK_dtau = K4

    K = K1 + K2 + K3 + K4
    dKs = [
        dK_ds1,
        dK_dl1,
        dK_ds2,
        dK_dl2,
        dK_dl3,
        dK_dp,
        dK_ds3,
        dK_dl4,
        dK_dtau,
    ]
    return K, dKs

# Step 20 - forecast_comparison
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


def forecast_comparison(t, y, split_year=15.0):
    """
    Fits an SE GP and a composite seasonal GP to training data (t < split_year)
    and evaluates both on future test data (t >= split_year).
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    train_mask = t < split_year
    test_mask = t >= split_year

    t_train = t[train_mask]
    t_test = t[test_mask]

    y_mean = float(np.mean(y[train_mask]))
    y_train_centered = y[train_mask] - y_mean
    y_test_centered = y[test_mask] - y_mean

    # 1. SE model
    s = float(np.std(y_train_centered))
    theta0_se = np.log([5.0, s, 0.5])
    theta_se, lml_se = maximize_lml(
        theta0_se, t_train, y_train_centered, se_kernel_and_grads
    )

    ell_se = float(np.exp(theta_se[0]))
    sf2_se = float(np.exp(2.0 * theta_se[1]))
    noise_var_se = float(np.exp(2.0 * theta_se[2]))

    kernel_se = lambda A, B: se_kernel(A, B, length_scale=ell_se, signal_var=sf2_se)
    mu_se, latent_var_se = gp_predict(
        t_train, y_train_centered, t_test, kernel_se, noise_var_se
    )
    scores_se = predictive_scores(
        y_test_centered, mu_se, latent_var_se + noise_var_se
    )

    se_result = {
        **scores_se,
        "lml": lml_se,
        "theta": theta_se,
        "mean": mu_se + y_mean,
    }

    # 2. Composite seasonal model
    theta0_comp = np.log([10.0, 20.0, 2.0, 30.0, 1.0, 1.0, 0.5, 1.0, 0.01, 0.3])
    theta_comp, lml_comp = maximize_lml(
        theta0_comp, t_train, y_train_centered, seasonal_kernel_and_grads
    )

    spec_comp = seasonal_spec(theta_comp[:-1])
    noise_var_comp = float(np.exp(2.0 * theta_comp[-1]))

    kernel_comp = lambda A, B: kernel_from_spec(spec_comp, A, B)
    mu_comp, latent_var_comp = gp_predict(
        t_train, y_train_centered, t_test, kernel_comp, noise_var_comp
    )
    scores_comp = predictive_scores(
        y_test_centered, mu_comp, latent_var_comp + noise_var_comp
    )

    comp_result = {
        **scores_comp,
        "lml": lml_comp,
        "theta": theta_comp,
        "mean": mu_comp + y_mean,
    }

    return {"se": se_result, "composite": comp_result}

# Step 21 - laplace_mode
def laplace_mode(K, y, max_iter=100, tol=1e-10):
    """
    Finds the posterior mode of the latent function f for a GP binary classifier
    using Newton's method (Rasmussen & Williams Algorithm 3.1) and computes the
    Laplace approximation to the log marginal likelihood.

    Returns:
        (f, lml): posterior mode array f of shape (N,) and Python float lml.
    """
    K = np.asarray(K, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    N = K.shape[0]
    eye_N = np.eye(N)

    def log_lik(f_vec):
        # log p(y | f) = y * log(sigma(f)) + (1 - y) * log(1 - sigma(f))
        #              = -y * logaddexp(0, -f) - (1 - y) * logaddexp(0, f)
        return float(np.sum(-y * np.logaddexp(0.0, -f_vec) - (1.0 - y) * np.logaddexp(0.0, f_vec)))

    f = np.zeros(N, dtype=float)
    psi_prev = -0.5 * 0.0 + log_lik(f)

    for _ in range(max_iter):
        # 1. pi = sigma(f), W = pi * (1 - pi), s = sqrt(W)
        pi = 1.0 / (1.0 + np.exp(-f))
        W = pi * (1.0 - pi)
        s = np.sqrt(W)

        # 2. L = cholesky(I + diag(s) K diag(s))
        B = eye_N + (s[:, None] * K) * s[None, :]
        L = np.linalg.cholesky(B)

        # 3. b = W * f + (y - pi), a = b - s * (L^T \ (L \ (s * (K @ b))))
        b = W * f + (y - pi)
        v = cho_solve((L, True), s * (K @ b))
        a = b - s * v

        # 4. f = K @ a, Psi = -0.5 * a^T f + sum_n log p(y_n | f_n)
        f = K @ a
        psi = -0.5 * float(a @ f) + log_lik(f)

        # 5. Stop when Psi changes by less than tol
        if abs(psi - psi_prev) < tol:
            break
        psi_prev = psi

    # Recompute L at the final f
    pi = 1.0 / (1.0 + np.exp(-f))
    W = pi * (1.0 - pi)
    s = np.sqrt(W)
    B = eye_N + (s[:, None] * K) * s[None, :]
    L = np.linalg.cholesky(B)

    lml = float(psi - np.sum(np.log(np.diag(L))))
    return f, lml

