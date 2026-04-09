import numpy as np
from scipy.special import logsumexp

class GBMA:
    """
    Generalized Bayesian Model Averaging (GBMA)
    
    Parameters:
    -----------
    lambda_reg : float
        Parameter of regularization λ
    prior : array-like, shape (K,)
        Prior probabilities p(M_k)
    phi : array-like, shape (K,)
        Penalty functional Φ(M_k, D)
    likelihood : array-like, shape (K,)
        Marginal likelihoods p(D|M_k)
    """
    
    def __init__(self, lambda_reg=1.0, prior=None, phi=None, likelihood=None):
        self.lambda_reg = lambda_reg
        self.prior = np.array(prior) if prior is not None else None
        self.phi = np.array(phi) if phi is not None else None
        self.likelihood = np.array(likelihood) if likelihood is not None else None
        self._weights = None
    
    def _compute_log_weights(self):
        log_prior = np.log(self.prior + 1e-15)
        log_likelihood = np.log(self.likelihood + 1e-15)
        penalty = -self.lambda_reg * self.phi
        return log_prior + log_likelihood + penalty
    
    def weights(self):
        log_w = self._compute_log_weights()
        log_w_norm = log_w - logsumexp(log_w)
        return np.exp(log_w_norm)
    
    def predict(self, X, models_predict):
        w = self.weights()
        ensemble = np.zeros(X.shape[0])
        for i, pred_func in enumerate(models_predict):
            ensemble += w[i] * pred_func(X)
        return ensemble