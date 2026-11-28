# Alvyn Engine® GMR — Variant 01 Classical: Conversation archive

> Reconstructed Markdown archive of the Classical implementation exchange, not a verbatim chat export. The original technical README is preserved in full below, with supplemental chat details and file contents.

## User request

With deep search, implement Variant 1: Classical Gaussian Mixture Regression for one-output regression. References: Dempster et al. (1977); Sung (2004); Calinon et al. (2007). Suitability: 93/100. Libraries: gmr, scikit-learn, NumPy, SciPy.

Follow the ten-step methodology: scientific model descriptions; full mathematical formulation; model variant specification; hyperparameter specifications (quantitative and qualitative, ranges and options); universal interactive hyperparameter selection flowchart; complete hyperparameter JSON; complete Python implementation; implementation requirements and downloadable files; scholarly references; development and validation status. No example integration. Include Python, JSON, description TXT and full README files.

## Assistant response — Classical GMR

Distribution 21, variant 01/11. Template references to BNN and MARS are treated as remnants; the implementation is Classical GMR. The score 93/100 is an engineering assessment, not measured accuracy.

# Alvyn Engine® GMR — Classical

## 1. Scientific model descriptions

Mathematical Foundation
Classical Gaussian Mixture Regression (GMR) is a probabilistic regression methodology that constructs a finite Gaussian mixture representation of the joint probability distribution of input variables and a continuous target. Model training uses the Expectation–Maximization (EM) algorithm to estimate mixture weights, component means and covariance matrices through iterative maximum-likelihood estimation. Following training, the Gaussian conditioning theorem transforms each joint Gaussian component into a conditional response distribution. Input-dependent posterior probabilities determine the contribution of each component to the resulting prediction. Although individual components define affine regression functions under full covariance structures, their nonlinear probability-weighted combination enables the approximation of complex nonlinear relationships. Unlike conventional deterministic regression, GMR estimates the entire conditional probability distribution, supporting conditional expectations, predictive variances, quantiles and multimodal predictions within a unified statistical framework.

Regression Characteristics and Applications
Classical GMR is particularly suitable for nonlinear regression problems involving heterogeneous observations, multiple operating regimes and input-dependent response variability. Its probabilistic representation allows the same input configuration to be associated with several plausible output values, making it useful for engineering surrogate modeling, robotics, trajectory generation, industrial process estimation and sensor-based prediction. The regression function naturally interpolates between local statistical components without explicitly imposing a fixed global nonlinear function. Furthermore, the conditional distribution provides uncertainty information that deterministic point estimators generally cannot supply directly. Nevertheless, classical GMR requires careful selection of mixture complexity, covariance structure, initialization and numerical regularization. High-dimensional feature spaces, insufficient training observations and poorly conditioned covariance matrices can reduce estimation reliability. Its uncertainty represents fitted conditional variability rather than full Bayesian parameter uncertainty, and its extrapolation performance must be independently evaluated.

Implementation approach: The recommended Alvyn implementation combines scikit-learn's maximum-likelihood GaussianMixture estimator with a custom NumPy/SciPy conditional inference engine. This architecture supports four covariance structures, stable probability calculations, exact conditional mixture moments, predictive quantiles, likelihood evaluation and a scikit-learn-compatible regression interface. The dedicated gmr package is optional.

## 2. Mathematical formulation

For $x\in\mathbb R^d$, scalar $y$, set $z=[x^T,y]^T$, $D=d+1$. Optional affine scaling is $\tilde z_j=(z_j-a_j)/s_j$, with standard mean/std or robust median/IQR; unit scale for constants.

$$p(z)=\sum_{k=1}^K\pi_k\mathcal N_D(z;\mu_k,\Sigma_k),\quad \sum_k\pi_k=1,\quad\Sigma_k\succ0.$$
$$\mathcal N_D(z;\mu,\Sigma)=\frac{\exp[-(z-\mu)^T\Sigma^{-1}(z-\mu)/2]}{(2\pi)^{D/2}|\Sigma|^{1/2}}.$$
$$\ell(\Theta)=\sum_i\log\sum_k\pi_k\mathcal N_D(z_i;\mu_k,\Sigma_k).$$
$$\gamma_{ik}=\frac{\pi_k\mathcal N_D(z_i;\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N_D(z_i;\mu_j,\Sigma_j)},\quad N_k=\sum_i\gamma_{ik}.$$
$$Q=\sum_{ik}\gamma_{ik}\log[\pi_k\mathcal N_D(z_i;\mu_k,\Sigma_k)].$$
$$\pi_k=N_k/N,\quad\mu_k=\sum_i\gamma_{ik}z_i/N_k,\quad e_{ik}=z_i-\mu_k.$$
Full covariance: $$\Sigma_k=\sum_i\gamma_{ik}e_{ik}e_{ik}^T/N_k+\epsilon I.$$
Tied: $$\Sigma=\sum_{ik}\gamma_{ik}e_{ik}e_{ik}^T/N+\epsilon I.$$
Diagonal: $$\Sigma_k=\operatorname{diag}(\sum_i\gamma_{ik}e_{ik}\odot e_{ik}/N_k)+\epsilon I.$$
Spherical: $$\Sigma_k=(\sum_i\gamma_{ik}\|e_{ik}\|^2/(DN_k)+\epsilon)I.$$
EM stops at tolerance on average lower-bound change or iteration limit, selecting best restart by lower bound. Regularization modifies unregularized MLE; no global optimum guarantee.

Partition each mean into $\mu_x,\mu_y$ and covariance into $\Sigma_{xx},\Sigma_{xy},\Sigma_{yx},\sigma_{yy}$. Solve $\Sigma_{xx,k}b_k=\Sigma_{xy,k}$ using Cholesky.
$$m_k(x)=\mu_{y,k}+b_k^T(x-\mu_{x,k}),\quad v_k=\sigma_{yy,k}-\Sigma_{yx,k}b_k.$$
$$a_k=\log\pi_k+\log\mathcal N_d(x;\mu_{x,k},\Sigma_{xx,k}),\quad h_k=\exp(a_k-\operatorname{LSE}(a)).$$
$$p(y|x)=\sum_kh_k\mathcal N(y;m_k,v_k),\quad \hat y=\sum_kh_km_k.$$
$$V=\sum_kh_k[v_k+(m_k-\hat y)^2],\quad\sigma=\sqrt V.$$
$$F(y|x)=\sum_kh_k\Phi((y-m_k)/\sqrt{v_k}),\quad Q_q=\inf\{y:F(y|x)\ge q\}.$$
Central interval: $[Q_{\alpha/2},Q_{1-\alpha/2}]$. Restore target mean and quantiles by $a_y+s_y\tilde y$, variance by $s_y^2$, density by division by $s_y$. Diagonal and spherical components have constant local conditional means.

Parameter counts: full $(K-1)+KD+KD(D+1)/2$; tied $(K-1)+KD+D(D+1)/2$; diagonal $(K-1)+2KD$; spherical $(K-1)+KD+K$.
$$AIC=2P-2\ell,\quad BIC=P\log N-2\ell.$$
Compare density criteria only under comparable transformations or account for Jacobians. Validate conditional regression separately.
$$RMSE=\sqrt{\sum_i(y_i-\hat y_i)^2/N},\quad MAE=\sum_i|y_i-\hat y_i|/N.$$
$$R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2},\quad NLL=-\sum_i\log p(y_i|x_i)/N.$$
$$PICP=\sum_i I(L_i\le y_i\le U_i)/N,\quad MPIW=\sum_i(U_i-L_i)/N.$$

## 3. Specification
Distribution 21, variant 01, generic ML, batch finite Gaussian mixture, single continuous target, multidimensional numerical input, Python 3.10+, point and distribution predictions. No online or Bayesian parameter inference. Suitability 93/100 is a subjective engineering assessment. Required NumPy, SciPy, scikit-learn; optional gmr reference library. BSD-3-Clause libraries.

## 4. Hyperparameters

| Name | Type | Default | Minimum | Maximum | Options / purpose |
|---|---|---|---|---|---|
| n_components | quantitative | 5 | 1 | 100 | Number of Gaussian mixture components. Must not exceed the number of training observations. |
| covariance_type | qualitative | full | None | None | ['full', 'tied', 'diag', 'spherical']; Covariance structure of the Gaussian mixture components. |
| tol | quantitative | 0.001 | 1e-08 | 0.1 | Convergence tolerance for the average EM lower bound. |
| max_iter | quantitative | 300 | 1 | 10000 | Maximum number of EM iterations per initialization. |
| n_init | quantitative | 5 | 1 | 100 | Number of independent EM initialization runs. |
| init_params | qualitative | kmeans | None | None | ['kmeans', 'k-means++', 'random', 'random_from_data']; Initialization method for mixture estimation. |
| reg_covar | quantitative | 1e-06 | 1e-12 | 1.0 | Nonnegative diagonal covariance regularization for numerical stability. |
| random_state | quantitative | 42 | 0 | 4294967295 | [None]; Random initialization seed. Null permits nondeterministic initialization. |
| x_scaler | qualitative | standard | None | None | ['none', 'standard', 'robust']; Affine feature scaling fitted exclusively on training observations. |
| y_scaler | qualitative | standard | None | None | ['none', 'standard', 'robust']; Affine target scaling with predictions restored to original target units. |
| variance_floor | quantitative | 1e-12 | 1e-15 | 0.01 | Minimum conditional component variance in transformed target units. |
| interval_level | quantitative | 0.95 | 0.5 | 0.999 | Default central predictive interval probability coverage. |
| require_convergence | qualitative | True | None | None | [True, False]; Reject nonconverged EM estimation when enabled. |

## 5. Universal selection process
```mermaid
flowchart TD
 A[Input dataset analysis] --> B[Validation partition]
 B --> C[Preprocessing selection]
 C --> D[Covariance structure]
 D --> E[Mixture complexity]
 E --> F[EM configuration]
 F --> G[Candidate training]
 G --> H{Stable and converged?}
 H -- No --> F
 H -- Yes --> I[Conditional regression evaluation]
 I --> J{Validation criteria satisfied?}
 J -- No --> D
 J -- Yes --> K[Final configuration]
 K --> L[Independent validation]
```
Use training-only scaling, appropriate random/grouped/chronological splits, feasible K, multiple starts, regularization, conditional NLL and point metrics; tune on development folds, not test. Set interval level by application. No automatic selection is implemented.
## 6. Complete JSON
```json
{
  "metadata": {
    "project": "Alvyn Engine®",
    "distribution": "GMR",
    "distribution_number": 21,
    "category": "Generic Machine Learning",
    "variant_number": 1,
    "variant_name": "Classical",
    "full_model_name": "Classical Gaussian Mixture Regression",
    "abbreviation": "GMR",
    "configuration_version": "1.0.0",
    "description": "Hyperparameter configuration for the Classical GMR variant of Alvyn Engine.",
    "mathematical_framework": "Finite Gaussian mixture estimation using Expectation-Maximization and conditional Gaussian inference.",
    "regression_type": "Single-target nonlinear probabilistic regression",
    "implementation": "scikit-learn GaussianMixture with NumPy and SciPy conditional inference",
    "range_policy": "Numerical limits are recommended Alvyn configuration bounds, not universal theoretical limits.",
    "references": [
      "Dempster, Laird and Rubin (1977)",
      "Sung (2004)",
      "Calinon, Guenter and Billard (2007)",
      "Fabisch (2021)"
    ]
  },
  "hyperparameters": {
    "n_components": {
      "group": "Mixture architecture",
      "type": "quantitative",
      "data_type": "integer",
      "default": 5,
      "minimum": 1,
      "maximum": 100,
      "description": "Number of Gaussian mixture components. Must not exceed the number of training observations."
    },
    "covariance_type": {
      "group": "Mixture architecture",
      "type": "qualitative",
      "data_type": "string",
      "default": "full",
      "minimum": null,
      "maximum": null,
      "description": "Covariance structure of the Gaussian mixture components.",
      "options": [
        "full",
        "tied",
        "diag",
        "spherical"
      ]
    },
    "tol": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "float",
      "default": 0.001,
      "minimum": 1e-08,
      "maximum": 0.1,
      "description": "Convergence tolerance for the average EM lower bound."
    },
    "max_iter": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "integer",
      "default": 300,
      "minimum": 1,
      "maximum": 10000,
      "description": "Maximum number of EM iterations per initialization."
    },
    "n_init": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "integer",
      "default": 5,
      "minimum": 1,
      "maximum": 100,
      "description": "Number of independent EM initialization runs."
    },
    "init_params": {
      "group": "EM optimization",
      "type": "qualitative",
      "data_type": "string",
      "default": "kmeans",
      "minimum": null,
      "maximum": null,
      "description": "Initialization method for mixture estimation.",
      "options": [
        "kmeans",
        "k-means++",
        "random",
        "random_from_data"
      ]
    },
    "reg_covar": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "float",
      "default": 1e-06,
      "minimum": 1e-12,
      "maximum": 1.0,
      "description": "Nonnegative diagonal covariance regularization for numerical stability."
    },
    "random_state": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "integer",
      "default": 42,
      "minimum": 0,
      "maximum": 4294967295,
      "description": "Random initialization seed. Null permits nondeterministic initialization.",
      "options": [
        null
      ],
      "nullable": true
    },
    "x_scaler": {
      "group": "Data preprocessing",
      "type": "qualitative",
      "data_type": "string",
      "default": "standard",
      "minimum": null,
      "maximum": null,
      "description": "Affine feature scaling fitted exclusively on training observations.",
      "options": [
        "none",
        "standard",
        "robust"
      ]
    },
    "y_scaler": {
      "group": "Data preprocessing",
      "type": "qualitative",
      "data_type": "string",
      "default": "standard",
      "minimum": null,
      "maximum": null,
      "description": "Affine target scaling with predictions restored to original target units.",
      "options": [
        "none",
        "standard",
        "robust"
      ]
    },
    "variance_floor": {
      "group": "Probabilistic inference",
      "type": "quantitative",
      "data_type": "float",
      "default": 1e-12,
      "minimum": 1e-15,
      "maximum": 0.01,
      "description": "Minimum conditional component variance in transformed target units."
    },
    "interval_level": {
      "group": "Probabilistic inference",
      "type": "quantitative",
      "data_type": "float",
      "default": 0.95,
      "minimum": 0.5,
      "maximum": 0.999,
      "description": "Default central predictive interval probability coverage."
    },
    "require_convergence": {
      "group": "Training reliability",
      "type": "qualitative",
      "data_type": "boolean",
      "default": true,
      "minimum": null,
      "maximum": null,
      "description": "Reject nonconverged EM estimation when enabled.",
      "options": [
        true,
        false
      ]
    }
  }
}
```
## 7. Complete Python implementation
```python
"""Alvyn Engine GMR, variant 01: classical single-target regression."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import logsumexp, ndtr, ndtri
from scipy.optimize import brentq
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class ClassicalGMR(RegressorMixin, BaseEstimator):
    def __init__(self, n_components=5, covariance_type='full', tol=0.001,
                 max_iter=300, n_init=5, init_params='kmeans', reg_covar=1e-6,
                 random_state=42, x_scaler='standard', y_scaler='standard',
                 variance_floor=1e-12, interval_level=0.95,
                 require_convergence=True):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.max_iter = max_iter
        self.n_init = n_init
        self.init_params = init_params
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        self.variance_floor = variance_floor
        self.interval_level = interval_level
        self.require_convergence = require_convergence

    @classmethod
    def from_json(cls, path, overrides=None):
        config = json.loads(Path(path).read_text(encoding='utf-8'))
        values = {name: spec['default'] for name, spec in config['hyperparameters'].items()}
        values.update(overrides or {})
        return cls(**values)

    @staticmethod
    def _scaler(name):
        if name == 'none':
            return None
        if name == 'standard':
            return StandardScaler()
        if name == 'robust':
            return RobustScaler()
        raise ValueError('Unknown scaler: ' + str(name))

    @staticmethod
    def _transform(scaler, data):
        return data if scaler is None else scaler.transform(data)

    def _validate_config(self):
        integers = {'n_components': (1, 100), 'max_iter': (1, 10000),
                    'n_init': (1, 100)}
        if self.random_state is not None:
            integers['random_state'] = (0, 4294967295)
        for name, (lo, hi) in integers.items():
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not lo <= value <= hi:
                raise ValueError(f'{name} must be an integer in [{lo}, {hi}]')
        for name, lo, hi in [('tol', 1e-8, .1), ('reg_covar', 1e-12, 1),
                             ('variance_floor', 1e-15, .01), ('interval_level', .5, .999)]:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not lo <= value <= hi:
                raise ValueError(f'{name} must be numeric in [{lo}, {hi}]')
        if self.covariance_type not in ('full', 'tied', 'diag', 'spherical'):
            raise ValueError('Invalid covariance_type')
        if self.init_params not in ('kmeans', 'k-means++', 'random', 'random_from_data'):
            raise ValueError('Invalid init_params')
        if not isinstance(self.require_convergence, (bool, np.bool_)):
            raise ValueError('require_convergence must be Boolean')

    def fit(self, X, y):
        self._validate_config()
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        if len(X) < max(2, self.n_components):
            raise ValueError('Insufficient training observations')
        xs, ys = self._scaler(self.x_scaler), self._scaler(self.y_scaler)
        y = y.reshape(-1, 1)
        if xs is not None:
            xs.fit(X)
        if ys is not None:
            ys.fit(y)
        z = np.column_stack((self._transform(xs, X), self._transform(ys, y)))
        mixture = GaussianMixture(n_components=self.n_components,
            covariance_type=self.covariance_type, tol=self.tol,
            max_iter=self.max_iter, n_init=self.n_init, init_params=self.init_params,
            reg_covar=self.reg_covar, random_state=self.random_state).fit(z)
        if self.require_convergence and not mixture.converged_:
            raise RuntimeError('EM did not converge; revise configuration')
        d = X.shape[1]
        factors, slopes, variances = [], [], []
        for k in range(self.n_components):
            c = mixture.covariances_
            if self.covariance_type == 'full':
                cov = c[k]
            elif self.covariance_type == 'tied':
                cov = c
            elif self.covariance_type == 'diag':
                cov = np.diag(c[k])
            else:
                cov = np.eye(d + 1) * c[k]
            L = cholesky(cov[:d, :d], lower=True)
            beta = cho_solve((L, True), cov[:d, d])
            v = cov[d, d] - cov[d, :d] @ beta
            factors.append(L)
            slopes.append(beta)
            variances.append(max(float(v), self.variance_floor))
        self.n_features_in_ = d
        self.x_scaler_, self.y_scaler_, self.mixture_ = xs, ys, mixture
        self.factors_ = np.asarray(factors)
        self.slopes_ = np.asarray(slopes)
        self.variances_ = np.asarray(variances)
        self.target_scale_ = 1.0 if ys is None else float(ys.scale_[0])
        self.target_location_ = (0.0 if ys is None else
            float(ys.mean_[0] if isinstance(ys, StandardScaler) else ys.center_[0]))
        self.converged_ = mixture.converged_
        self.n_iter_ = mixture.n_iter_
        return self

    def predict_distribution(self, X):
        check_is_fitted(self, 'mixture_')
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Incorrect number of input features')
        X = self._transform(self.x_scaler_, X)
        g = self.mixture_
        d = self.n_features_in_
        logw = np.empty((len(X), g.n_components))
        means = np.empty_like(logw)
        for k, L in enumerate(self.factors_):
            diff = X - g.means_[k, :d]
            u = solve_triangular(L, diff.T, lower=True)
            logw[:, k] = (np.log(max(g.weights_[k], np.finfo(float).tiny))
                - .5 * (d * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum()
                        + np.sum(u * u, axis=0)))
            means[:, k] = g.means_[k, d] + diff @ self.slopes_[k]
        logw -= logsumexp(logw, axis=1, keepdims=True)
        means = self.target_location_ + self.target_scale_ * means
        variances = np.broadcast_to(self.variances_ * self.target_scale_**2, means.shape).copy()
        return {'weights': np.exp(logw), 'log_weights': logw,
                'means': means, 'variances': variances}

    def predict(self, X):
        p = self.predict_distribution(X)
        return np.sum(p['weights'] * p['means'], axis=1)

    def predict_variance(self, X):
        p = self.predict_distribution(X)
        mean = np.sum(p['weights'] * p['means'], axis=1, keepdims=True)
        return np.sum(p['weights'] * (p['variances'] + (p['means'] - mean)**2), axis=1)

    def predict_std(self, X):
        return np.sqrt(self.predict_variance(X))

    def predict_logpdf(self, X, y):
        p = self.predict_distribution(X)
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(p['means']) or not np.isfinite(y).all():
            raise ValueError('y must be a finite one-dimensional target vector')
        v = p['variances']
        return logsumexp(p['log_weights'] - .5 * (np.log(2*np.pi*v)
                      + (y[:, None] - p['means'])**2/v), axis=1)

    def predict_quantiles(self, X, quantiles=(.025, .975)):
        q = np.asarray(quantiles, dtype=float)
        if q.ndim != 1 or not len(q) or not np.all((q > 0) & (q < 1)):
            raise ValueError('Quantiles must be a vector strictly inside (0, 1)')
        p = self.predict_distribution(X)
        out = np.empty((len(p['means']), len(q)))
        for i, (w, m, v) in enumerate(zip(p['weights'], p['means'], p['variances'])):
            s = np.sqrt(v)
            for j, prob in enumerate(q):
                bounds = m + s * ndtri(prob)
                lo, hi = float(bounds.min()), float(bounds.max())
                if lo == hi:
                    out[i, j] = lo
                    continue
                def f(t):
                    return np.dot(w, ndtr((t-m)/s)) - prob
                if f(lo) >= 0:
                    out[i, j] = lo
                elif f(hi) <= 0:
                    out[i, j] = hi
                else:
                    out[i, j] = brentq(f, lo, hi, xtol=1e-12)
        return out

    def predict_interval(self, X, level=None):
        level = self.interval_level if level is None else float(level)
        if not 0 < level < 1:
            raise ValueError('level must lie strictly inside (0, 1)')
        return self.predict_quantiles(X, ((1-level)/2, (1+level)/2))

    def density_criteria(self, X, y):
        check_is_fitted(self, 'mixture_')
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        z = np.column_stack((self._transform(self.x_scaler_, X),
                             self._transform(self.y_scaler_, y[:, None])))
        return {'aic': self.mixture_.aic(z), 'bic': self.mixture_.bic(z)}

```
## 8. Implementation requirements
Classical.py; Hyperparameters-Classical.JSON; Description-Classical.txt; README.md; requirements.txt. No example integration. API: fit, predict, predict_distribution, predict_variance, predict_std, predict_logpdf, predict_quantiles, predict_interval, density_criteria, inherited score/get_params/set_params, from_json.
## 9. Scholarly references
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum Likelihood from Incomplete Data via the EM Algorithm. JRSS B, 39(1), 1–22. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
- Sung, H. G. (2004). Gaussian Mixture Regression and Classification. PhD thesis, Rice University. https://www.stat.rice.edu/~hgsung/thesis.pdf
- Calinon, S., Guenter, F., & Billard, A. (2007). On Learning, Representing and Generalizing a Task in a Humanoid Robot. IEEE TSMC B, 37(2), 286–298. https://doi.org/10.1109/TSMCB.2006.886952
- Fabisch, A. (2021). gmr: Gaussian Mixture Regression. JOSS, 6(62), 3054. https://doi.org/10.21105/joss.03054
- Ghahramani, Z., & Jordan, M. I. (1994). Supervised learning from incomplete data via an EM approach. Advances in Neural Information Processing Systems 6, 120–127. https://proceedings.neurips.cc/paper/1993/hash/f2201f5191c4e92cc5af043eebfd0946-Abstract.html
- Stulp, F., & Sigaud, O. (2015). Many regression algorithms, one unified model: A review. Neural Networks, 69, 60–79. https://doi.org/10.1016/j.neunet.2015.05.005
## 10. Development and validation status
Synthetic smoke tests passed for full, tied, diagonal and spherical covariance, normalized probabilities, positive variance, ordered intervals, finite log density and estimator cloning. These are not independent accuracy benchmarks. Production integration and broad calibration/stress testing remain pending. The README is a consolidated technical document rather than verbatim chat export.

## Supplemental chat details

### Python implementation architecture

```mermaid
flowchart TD
 A[ClassicalGMR] --> B[JSON configuration loader: 13 hyperparameters]
 B --> C[Input validation and preprocessing]
 C --> D[GaussianMixture.fit: EM optimization]
 D --> E[Gaussian parameter partitioning: Cholesky and Schur complement]
 E --> F[Conditional probability inference]
 F --> G[Point prediction]
 F --> H[Predictive variance]
 F --> I[Mixture density]
 F --> J[Quantiles and intervals]
```

Training complexity for full covariance: $O(RTK(ND^2+D^3))$. Prediction complexity: $O(MKd^2)$.

### Previously reported smoke-test results

| Covariance | Training R² |
|---|---:|
| Full | 0.9898600668 |
| Tied | 0.9898848263 |
| Diagonal | 0.7194022892 |
| Spherical | 0.6426653217 |

Synthetic dataset: 300 observations, two features, one target. These are previously reported in-sample results, not independent benchmarks or newly executed tests.

### Distribution progress

| Variant | Status |
|---|---|
| Classical | Implemented; preliminary tests passed |
| Bayesian | Pending |
| Variational | Pending |
| Dirichlet | Pending |
| Incremental | Pending |
| Online EM | Pending |
| Evolving | Pending |
| Fast IGMN | Pending |
| Moving Window | Pending |
| Just-in-Time | Pending |
| Robust | Pending |

Progress: 1/11 (9.09%). 13 hyperparameters: 8 quantitative, 5 qualitative. Four covariance structures. Six scholarly references. Production integration, independent benchmarks, stress testing and calibration remain pending. Minimum dependency versions have not individually undergone compatibility testing. No subsequent variant initiated.

## Original delivered file contents

### Classical.py

```python
"""Alvyn Engine GMR, variant 01: classical single-target regression."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import logsumexp, ndtr, ndtri
from scipy.optimize import brentq
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class ClassicalGMR(RegressorMixin, BaseEstimator):
    def __init__(self, n_components=5, covariance_type='full', tol=0.001,
                 max_iter=300, n_init=5, init_params='kmeans', reg_covar=1e-6,
                 random_state=42, x_scaler='standard', y_scaler='standard',
                 variance_floor=1e-12, interval_level=0.95,
                 require_convergence=True):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.max_iter = max_iter
        self.n_init = n_init
        self.init_params = init_params
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        self.variance_floor = variance_floor
        self.interval_level = interval_level
        self.require_convergence = require_convergence

    @classmethod
    def from_json(cls, path, overrides=None):
        config = json.loads(Path(path).read_text(encoding='utf-8'))
        values = {name: spec['default'] for name, spec in config['hyperparameters'].items()}
        values.update(overrides or {})
        return cls(**values)

    @staticmethod
    def _scaler(name):
        if name == 'none':
            return None
        if name == 'standard':
            return StandardScaler()
        if name == 'robust':
            return RobustScaler()
        raise ValueError('Unknown scaler: ' + str(name))

    @staticmethod
    def _transform(scaler, data):
        return data if scaler is None else scaler.transform(data)

    def _validate_config(self):
        integers = {'n_components': (1, 100), 'max_iter': (1, 10000),
                    'n_init': (1, 100)}
        if self.random_state is not None:
            integers['random_state'] = (0, 4294967295)
        for name, (lo, hi) in integers.items():
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not lo <= value <= hi:
                raise ValueError(f'{name} must be an integer in [{lo}, {hi}]')
        for name, lo, hi in [('tol', 1e-8, .1), ('reg_covar', 1e-12, 1),
                             ('variance_floor', 1e-15, .01), ('interval_level', .5, .999)]:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not lo <= value <= hi:
                raise ValueError(f'{name} must be numeric in [{lo}, {hi}]')
        if self.covariance_type not in ('full', 'tied', 'diag', 'spherical'):
            raise ValueError('Invalid covariance_type')
        if self.init_params not in ('kmeans', 'k-means++', 'random', 'random_from_data'):
            raise ValueError('Invalid init_params')
        if not isinstance(self.require_convergence, (bool, np.bool_)):
            raise ValueError('require_convergence must be Boolean')

    def fit(self, X, y):
        self._validate_config()
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        if len(X) < max(2, self.n_components):
            raise ValueError('Insufficient training observations')
        xs, ys = self._scaler(self.x_scaler), self._scaler(self.y_scaler)
        y = y.reshape(-1, 1)
        if xs is not None:
            xs.fit(X)
        if ys is not None:
            ys.fit(y)
        z = np.column_stack((self._transform(xs, X), self._transform(ys, y)))
        mixture = GaussianMixture(n_components=self.n_components,
            covariance_type=self.covariance_type, tol=self.tol,
            max_iter=self.max_iter, n_init=self.n_init, init_params=self.init_params,
            reg_covar=self.reg_covar, random_state=self.random_state).fit(z)
        if self.require_convergence and not mixture.converged_:
            raise RuntimeError('EM did not converge; revise configuration')
        d = X.shape[1]
        factors, slopes, variances = [], [], []
        for k in range(self.n_components):
            c = mixture.covariances_
            if self.covariance_type == 'full':
                cov = c[k]
            elif self.covariance_type == 'tied':
                cov = c
            elif self.covariance_type == 'diag':
                cov = np.diag(c[k])
            else:
                cov = np.eye(d + 1) * c[k]
            L = cholesky(cov[:d, :d], lower=True)
            beta = cho_solve((L, True), cov[:d, d])
            v = cov[d, d] - cov[d, :d] @ beta
            factors.append(L)
            slopes.append(beta)
            variances.append(max(float(v), self.variance_floor))
        self.n_features_in_ = d
        self.x_scaler_, self.y_scaler_, self.mixture_ = xs, ys, mixture
        self.factors_ = np.asarray(factors)
        self.slopes_ = np.asarray(slopes)
        self.variances_ = np.asarray(variances)
        self.target_scale_ = 1.0 if ys is None else float(ys.scale_[0])
        self.target_location_ = (0.0 if ys is None else
            float(ys.mean_[0] if isinstance(ys, StandardScaler) else ys.center_[0]))
        self.converged_ = mixture.converged_
        self.n_iter_ = mixture.n_iter_
        return self

    def predict_distribution(self, X):
        check_is_fitted(self, 'mixture_')
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Incorrect number of input features')
        X = self._transform(self.x_scaler_, X)
        g = self.mixture_
        d = self.n_features_in_
        logw = np.empty((len(X), g.n_components))
        means = np.empty_like(logw)
        for k, L in enumerate(self.factors_):
            diff = X - g.means_[k, :d]
            u = solve_triangular(L, diff.T, lower=True)
            logw[:, k] = (np.log(max(g.weights_[k], np.finfo(float).tiny))
                - .5 * (d * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum()
                        + np.sum(u * u, axis=0)))
            means[:, k] = g.means_[k, d] + diff @ self.slopes_[k]
        logw -= logsumexp(logw, axis=1, keepdims=True)
        means = self.target_location_ + self.target_scale_ * means
        variances = np.broadcast_to(self.variances_ * self.target_scale_**2, means.shape).copy()
        return {'weights': np.exp(logw), 'log_weights': logw,
                'means': means, 'variances': variances}

    def predict(self, X):
        p = self.predict_distribution(X)
        return np.sum(p['weights'] * p['means'], axis=1)

    def predict_variance(self, X):
        p = self.predict_distribution(X)
        mean = np.sum(p['weights'] * p['means'], axis=1, keepdims=True)
        return np.sum(p['weights'] * (p['variances'] + (p['means'] - mean)**2), axis=1)

    def predict_std(self, X):
        return np.sqrt(self.predict_variance(X))

    def predict_logpdf(self, X, y):
        p = self.predict_distribution(X)
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(p['means']) or not np.isfinite(y).all():
            raise ValueError('y must be a finite one-dimensional target vector')
        v = p['variances']
        return logsumexp(p['log_weights'] - .5 * (np.log(2*np.pi*v)
                      + (y[:, None] - p['means'])**2/v), axis=1)

    def predict_quantiles(self, X, quantiles=(.025, .975)):
        q = np.asarray(quantiles, dtype=float)
        if q.ndim != 1 or not len(q) or not np.all((q > 0) & (q < 1)):
            raise ValueError('Quantiles must be a vector strictly inside (0, 1)')
        p = self.predict_distribution(X)
        out = np.empty((len(p['means']), len(q)))
        for i, (w, m, v) in enumerate(zip(p['weights'], p['means'], p['variances'])):
            s = np.sqrt(v)
            for j, prob in enumerate(q):
                bounds = m + s * ndtri(prob)
                lo, hi = float(bounds.min()), float(bounds.max())
                if lo == hi:
                    out[i, j] = lo
                    continue
                def f(t):
                    return np.dot(w, ndtr((t-m)/s)) - prob
                if f(lo) >= 0:
                    out[i, j] = lo
                elif f(hi) <= 0:
                    out[i, j] = hi
                else:
                    out[i, j] = brentq(f, lo, hi, xtol=1e-12)
        return out

    def predict_interval(self, X, level=None):
        level = self.interval_level if level is None else float(level)
        if not 0 < level < 1:
            raise ValueError('level must lie strictly inside (0, 1)')
        return self.predict_quantiles(X, ((1-level)/2, (1+level)/2))

    def density_criteria(self, X, y):
        check_is_fitted(self, 'mixture_')
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=True)
        z = np.column_stack((self._transform(self.x_scaler_, X),
                             self._transform(self.y_scaler_, y[:, None])))
        return {'aic': self.mixture_.aic(z), 'bic': self.mixture_.bic(z)}

```

### Hyperparameters-Classical.JSON

```json
{
  "metadata": {
    "project": "Alvyn Engine®",
    "distribution": "GMR",
    "distribution_number": 21,
    "category": "Generic Machine Learning",
    "variant_number": 1,
    "variant_name": "Classical",
    "full_model_name": "Classical Gaussian Mixture Regression",
    "abbreviation": "GMR",
    "configuration_version": "1.0.0",
    "description": "Hyperparameter configuration for the Classical GMR variant of Alvyn Engine.",
    "mathematical_framework": "Finite Gaussian mixture estimation using Expectation-Maximization and conditional Gaussian inference.",
    "regression_type": "Single-target nonlinear probabilistic regression",
    "implementation": "scikit-learn GaussianMixture with NumPy and SciPy conditional inference",
    "range_policy": "Numerical limits are recommended Alvyn configuration bounds, not universal theoretical limits.",
    "references": [
      "Dempster, Laird and Rubin (1977)",
      "Sung (2004)",
      "Calinon, Guenter and Billard (2007)",
      "Fabisch (2021)"
    ]
  },
  "hyperparameters": {
    "n_components": {
      "group": "Mixture architecture",
      "type": "quantitative",
      "data_type": "integer",
      "default": 5,
      "minimum": 1,
      "maximum": 100,
      "description": "Number of Gaussian mixture components. Must not exceed the number of training observations."
    },
    "covariance_type": {
      "group": "Mixture architecture",
      "type": "qualitative",
      "data_type": "string",
      "default": "full",
      "minimum": null,
      "maximum": null,
      "description": "Covariance structure of the Gaussian mixture components.",
      "options": [
        "full",
        "tied",
        "diag",
        "spherical"
      ]
    },
    "tol": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "float",
      "default": 0.001,
      "minimum": 1e-08,
      "maximum": 0.1,
      "description": "Convergence tolerance for the average EM lower bound."
    },
    "max_iter": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "integer",
      "default": 300,
      "minimum": 1,
      "maximum": 10000,
      "description": "Maximum number of EM iterations per initialization."
    },
    "n_init": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "integer",
      "default": 5,
      "minimum": 1,
      "maximum": 100,
      "description": "Number of independent EM initialization runs."
    },
    "init_params": {
      "group": "EM optimization",
      "type": "qualitative",
      "data_type": "string",
      "default": "kmeans",
      "minimum": null,
      "maximum": null,
      "description": "Initialization method for mixture estimation.",
      "options": [
        "kmeans",
        "k-means++",
        "random",
        "random_from_data"
      ]
    },
    "reg_covar": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "float",
      "default": 1e-06,
      "minimum": 1e-12,
      "maximum": 1.0,
      "description": "Nonnegative diagonal covariance regularization for numerical stability."
    },
    "random_state": {
      "group": "EM optimization",
      "type": "quantitative",
      "data_type": "integer",
      "default": 42,
      "minimum": 0,
      "maximum": 4294967295,
      "description": "Random initialization seed. Null permits nondeterministic initialization.",
      "options": [
        null
      ],
      "nullable": true
    },
    "x_scaler": {
      "group": "Data preprocessing",
      "type": "qualitative",
      "data_type": "string",
      "default": "standard",
      "minimum": null,
      "maximum": null,
      "description": "Affine feature scaling fitted exclusively on training observations.",
      "options": [
        "none",
        "standard",
        "robust"
      ]
    },
    "y_scaler": {
      "group": "Data preprocessing",
      "type": "qualitative",
      "data_type": "string",
      "default": "standard",
      "minimum": null,
      "maximum": null,
      "description": "Affine target scaling with predictions restored to original target units.",
      "options": [
        "none",
        "standard",
        "robust"
      ]
    },
    "variance_floor": {
      "group": "Probabilistic inference",
      "type": "quantitative",
      "data_type": "float",
      "default": 1e-12,
      "minimum": 1e-15,
      "maximum": 0.01,
      "description": "Minimum conditional component variance in transformed target units."
    },
    "interval_level": {
      "group": "Probabilistic inference",
      "type": "quantitative",
      "data_type": "float",
      "default": 0.95,
      "minimum": 0.5,
      "maximum": 0.999,
      "description": "Default central predictive interval probability coverage."
    },
    "require_convergence": {
      "group": "Training reliability",
      "type": "qualitative",
      "data_type": "boolean",
      "default": true,
      "minimum": null,
      "maximum": null,
      "description": "Reject nonconverged EM estimation when enabled.",
      "options": [
        true,
        false
      ]
    }
  }
}
```

### Description-Classical.txt

```text
Mathematical Foundation
Classical Gaussian Mixture Regression (GMR) is a probabilistic regression methodology that constructs a finite Gaussian mixture representation of the joint probability distribution of input variables and a continuous target. Model training uses the Expectation–Maximization (EM) algorithm to estimate mixture weights, component means and covariance matrices through iterative maximum-likelihood estimation. Following training, the Gaussian conditioning theorem transforms each joint Gaussian component into a conditional response distribution. Input-dependent posterior probabilities determine the contribution of each component to the resulting prediction. Although individual components define affine regression functions under full covariance structures, their nonlinear probability-weighted combination enables the approximation of complex nonlinear relationships. Unlike conventional deterministic regression, GMR estimates the entire conditional probability distribution, supporting conditional expectations, predictive variances, quantiles and multimodal predictions within a unified statistical framework.

Regression Characteristics and Applications
Classical GMR is particularly suitable for nonlinear regression problems involving heterogeneous observations, multiple operating regimes and input-dependent response variability. Its probabilistic representation allows the same input configuration to be associated with several plausible output values, making it useful for engineering surrogate modeling, robotics, trajectory generation, industrial process estimation and sensor-based prediction. The regression function naturally interpolates between local statistical components without explicitly imposing a fixed global nonlinear function. Furthermore, the conditional distribution provides uncertainty information that deterministic point estimators generally cannot supply directly. Nevertheless, classical GMR requires careful selection of mixture complexity, covariance structure, initialization and numerical regularization. High-dimensional feature spaces, insufficient training observations and poorly conditioned covariance matrices can reduce estimation reliability. Its uncertainty represents fitted conditional variability rather than full Bayesian parameter uncertainty, and its extrapolation performance must be independently evaluated.

Implementation approach: The recommended Alvyn implementation combines scikit-learn's maximum-likelihood GaussianMixture estimator with a custom NumPy/SciPy conditional inference engine. This architecture supports four covariance structures, stable probability calculations, exact conditional mixture moments, predictive quantiles, likelihood evaluation and a scikit-learn-compatible regression interface. The dedicated gmr package is optional.

```

### requirements.txt

```text
numpy>=1.24
scipy>=1.10
scikit-learn>=1.2

```

## Final user request

> also give me full conversetion for classical as .md file
