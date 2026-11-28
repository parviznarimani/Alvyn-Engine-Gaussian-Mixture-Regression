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
