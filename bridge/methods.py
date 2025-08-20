import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd.functional import hessian
from sklearn.preprocessing import StandardScaler
from sklearn import datasets, cluster
from scipy.stats import norm
from tqdm.auto import tqdm
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
import random

############### Models


class OrdinalLogisticRegression(nn.Module):
    """
    Ordinal Logistic Regression model for multi-category ordinal outcomes with optional covariates.
    Supports regularization and automatic threshold ordering.
    """
    def __init__(self, Zl, K, lambd_reg_cov=0, lambd_reg_base=0, reg_type='l2', x_dim=0):
        """
        Initialize the Ordinal Logistic Regression model.
        
        Args:
            Zl (np.ndarray or torch.Tensor): Input auxiliary features (n_samples, n_U_features).
            K (int): Number of ordinal thresholds (number of classes - 1).
            lambd_reg_cov (float, optional): Regularization strength for covariates (gamma). Default is 0.
            lambd_reg_base (float, optional): Regularization strength for base parameters (alpha, beta). Default is 0.
            reg_type (str, optional): Type of regularization ('l1' or 'l2'). Default is 'l2'.
            x_dim (int, optional): Number of additional covariates (features in X). Default is 0.
        """
        super(OrdinalLogisticRegression, self).__init__()

        self.lambd_reg_cov = lambd_reg_cov
        self.lambd_reg_base = lambd_reg_base
        self.reg_type = reg_type
        self.J = Zl.shape[1]

        if isinstance(Zl, np.ndarray):
            Zl = torch.from_numpy(Zl).double()
        assert Zl.dim()
        
        # Initialize thresholds (α/eta) based on percentiles of Zl for each U-feature.
        alpha_init = np.percentile(Zl.cpu().numpy(), np.linspace(10, 90, K), axis=0).T
        self.alpha = nn.Parameter(torch.tensor(alpha_init).double())
        self.K = K
        
        # β: per-U-feature scale parameter; γ: regression weights for X features (if any).
        self.beta = nn.Parameter(torch.ones((1, self.J)).double())
        self.x_dim = x_dim
        if self.x_dim > 0:
            self.gamma = nn.Parameter(torch.zeros((x_dim, self.J)).double())
        else:
            self.gamma = None
            
        # Sigmoid activation
        self.Sigmoid = nn.Sigmoid()

    def forward(self, Zl, X=None, theta=None, eps=1e-5):
        """
        Forward pass: computes probability tensor for ordinal classes.
        
        Args:
            Zl (torch.Tensor): Auxiliary features, shape (n_samples, n_U_features).
            X (torch.Tensor, optional): Covariate matrix, shape (n_samples, x_dim).
            theta (torch.Tensor, optional): Optional parameters for external optimization (used in inference).
            eps (float): Small value to clamp probabilities and avoid 0/1.
        
        Returns:
            torch.Tensor: Probability tensor of shape (n_samples, n_U_features, K+1).
        """
        if theta is None:
            Zh = (1/self.beta) * Zl
            if self.x_dim > 0:
                Zh -= (1/self.beta) * X @ self.gamma
        else:
            assert self.J == 1
            Zh = (1/theta[0].reshape(self.beta.shape)) * Zl
            if self.x_dim > 0:
                Zh -= (1/theta[0].reshape(self.beta.shape)) * X @ theta[1:-self.K].reshape(self.gamma.shape)
            
        # Cumulative probabilities per threshold using sigmoid function
        if theta is None:
            cum_prob = self.Sigmoid(self.alpha[None, :, :] - Zh[:, :, None])
        else:
            cum_prob = self.Sigmoid(theta[-self.K:].reshape(self.alpha.shape)[None, :, :] - Zh[:, :, None])
            
        # Concatenate boundaries [0, 1] to thresholds
        cum_prob = torch.cat(
            (
                torch.zeros((cum_prob.shape[0], cum_prob.shape[1], 1), device=cum_prob.device),
                cum_prob,
                torch.ones((cum_prob.shape[0], cum_prob.shape[1], 1), device=cum_prob.device)
            ),
            dim=-1
        )
        
        # Class probabilities = difference between adjacent cumulative probabilities
        prob = torch.diff(cum_prob, dim=-1)
        prob = torch.clamp(prob, eps, 1 - eps)
        return prob
        
    def compute_loss(self, Zl, Y_onehot, X, safe_reg = 1e4, safe_eps = .01, regularize=True):
        """
        Compute loss function (cross-entropy + monotonicity/regularization penalties).
        
        Args:
            Zl (torch.Tensor): Auxiliary features.
            Y_onehot (torch.Tensor): One-hot encoded targets (n_samples, K+1).
            X (torch.Tensor): Covariate features.
            reg (float): Regularization for threshold monotonicity.
            regularize (bool): Whether to add parameter regularization terms.
        
        Returns:
            torch.Tensor: Scalar loss value.
        """
        Y_hat = self.forward(Zl, X)
        loss = CELoss(Y_hat, Y_onehot)
        # Enforce monotonic increasing thresholds (α/eta)
        if self.K > 1:
            loss += safe_reg * ((torch.relu(-torch.diff(self.alpha, dim=-1)+safe_eps)) ** 2).mean()
        if regularize:
            eps = .1
            if self.reg_type == 'l1':
                loss += self.lambd_reg_base * (torch.sqrt(torch.square(self.alpha) + eps).mean()+torch.sqrt(torch.square(self.beta) + eps).mean())
            else:
                loss += self.lambd_reg_base * (torch.square(self.alpha).mean()+torch.square(self.beta).mean())
            if self.x_dim > 0:
                if self.reg_type == 'l1':
                    loss += self.lambd_reg_cov * torch.sqrt(torch.square(self.gamma) + eps).mean()
                else:
                    loss += self.lambd_reg_cov * torch.square(self.gamma).mean()
        return loss

    
    def fit(self, Zl, Y, X=None, compute_ste=True, safe_reg=1e5, max_iter=10000):
        """
        Fit the model using LBFGS optimizer and optionally compute standard errors.
        
        Args:
            Zl (np.ndarray or torch.Tensor): Auxiliary features.
            Y (np.ndarray or torch.Tensor): Target ordinal labels (integer indices, n_samples,).
            X (np.ndarray or torch.Tensor, optional): Covariate matrix.
            compute_ste (bool): Whether to compute standard errors and p-values (only for J=1).
            max_iter (int): Maximum number of optimization iterations.
        
        Returns:
            None. Results are stored in self.results (if compute_ste is True).
        """
        # Convert input data to torch tensors (double precision)
        if isinstance(Zl, np.ndarray):
            Zl = torch.from_numpy(Zl)
        if isinstance(Y, np.ndarray):
            Y = torch.from_numpy(Y)
        if X is not None and isinstance(X, np.ndarray):
            X = torch.from_numpy(X)

        Zl = Zl.double()
        Y = Y.long()
        if X is not None:
            X = X.double()
        assert self.J == Zl.shape[1]
        
        optimizer = torch.optim.LBFGS(self.parameters(),
                                      lr=1.,
                                      max_iter=max_iter,
                                      history_size=max_iter,
                                      tolerance_grad=1e-10,
                                      tolerance_change=1e-10,
                                      line_search_fn='strong_wolfe')
        Y_onehot = GetDummies(Y, self.K)
    
        def closure():
            optimizer.zero_grad()
            loss = self.compute_loss(Zl, Y_onehot, X, safe_reg=safe_reg)
            loss.backward()
            # Ensure gradients are contiguous for optimizer stability
            for param in self.parameters():
                if param.grad is not None:
                    param.grad = param.grad.contiguous()
            return loss

        loss = optimizer.step(closure)

        if np.mean(torch.diff(self.alpha, dim=-1).detach().numpy()<0):
            print(self.alpha)
            raise("Increase 'safe_reg'")

        if self.J == 1:
            # Compute parameter standard errors and p-values (optional)
            if self.x_dim > 0:
                theta = torch.hstack((self.beta.squeeze(),
                                      self.gamma.squeeze(),
                                      self.alpha.squeeze())).detach().requires_grad_(True)
            else:
                theta = torch.hstack((self.beta.squeeze(),
                                      self.alpha.squeeze())).detach().requires_grad_(True)
                    
            def loss_hessian(theta):
                return CELoss(self.forward(Zl, X, theta),
                              GetDummies(Y, self.K))
                
            def map_params(theta):
                if self.x_dim > 0:
                    return torch.hstack((1/theta[0],
                                        -theta[1:1+self.x_dim]/theta[0],
                                         theta[1+self.x_dim:]))
                else:
                    return torch.hstack((1/theta[0],
                                         theta[1:]))

            output = {}
            
            if compute_ste:
                H = hessian(loss_hessian, theta)
                cov = torch.linalg.inv(H).detach().numpy()
                ste = np.sqrt(np.diag(cov / Y.shape[0]))
            theta = theta.detach().numpy()
            output['beta_hat'] = {'estimate': np.array([theta[0]])}
            
            if compute_ste:
                output['beta_hat']['std_error'] = np.array([ste[0]])
                zs = [np.abs(x)/s for x,s in zip(output['beta_hat']['estimate'], output['beta_hat']['std_error'])]
                output['beta_hat']['pvals'] = [float(2*norm.cdf(-z)) for z in zs]
            else:
                output['beta_hat']['std_error'] = None
                
            if self.x_dim > 0:
                output['gamma_hat'] = {'estimate': theta[1:1+self.x_dim]}
                if compute_ste:
                    output['gamma_hat']['std_error'] = ste[1:1+self.x_dim]
                    zs = [np.abs(x)/s for x,s in zip(output['gamma_hat']['estimate'], output['gamma_hat']['std_error'])]
                    output['gamma_hat']['pvals'] = [float(2*norm.cdf(-z)) for z in zs]

                    pvals = output['beta_hat']['pvals'] + output['gamma_hat']['pvals']
                    corrected_pvals = multipletests(np.array(pvals), method="fdr_by")[1]

                    output['beta_hat']['pvals_corrected'] = corrected_pvals[:1].tolist()
                    output['gamma_hat']['pvals_corrected'] = corrected_pvals[1:].tolist()
                else:
                    output['gamma_hat']['std_error'] = None
            else:
                output['gamma_hat'] = {'estimate': None, 'std_error': None}

            output['alpha_hat'] = {'estimate': theta[1+self.x_dim:]}
            if compute_ste:
                output['alpha_hat']['std_error'] = ste[1+self.x_dim:]
            else:
                output['alpha_hat']['std_error'] = None

            # Store the results in the model
            self.results = output

    def predict_proba(self, Zl, X):
        """
        Compute predicted class probabilities for new samples.
        
        Args:
            Zl (np.ndarray or torch.Tensor): Auxiliary features.
            X (np.ndarray or torch.Tensor): Covariate matrix.
        
        Returns:
            np.ndarray: Predicted probabilities of shape (n_samples, n_U_features, K+1).
        """
        if isinstance(Zl, np.ndarray):
            Zl = torch.from_numpy(Zl)
        if X is not None and isinstance(X, np.ndarray):
            X = torch.from_numpy(X)

        Zl = Zl.double()
        if X is not None:
            X = X.double()
            
        with torch.no_grad():
            return self.forward(Zl, X).detach().numpy()

def GetLambdasZs(
    P,
    beta = 1e-3,
    num_epochs=10000,
    lr=1e-2,
    tol_loss=1e-10,
    tol_grad=1e-10,
    scheduler_factor=0.999,
    patience=100,
    random_seed=42,
    verbose=True,
    lbfgs_max_iter=10000,        # LBFGS refinement steps
    lbfgs_lr=1.,              # LBFGS step size
):
    """
    Estimate ordinal threshold (lambdas) and latent variable (us) parameters by fitting to a probability matrix.
    This is typically used to fit a univariate ordinal model to soft probabilities (P).
    """
    torch.manual_seed(random_seed)
    scale = .1
    reg = 1e3
    K = P.shape[1]-1
    device = 'cpu'

    P_bar = torch.tensor(P, dtype=torch.float64, device=device)
    # Initialize learnable parameters
    lambds = nn.Parameter(
        torch.tensor(
            np.sort(np.abs(np.random.normal(0, scale, K - 1)))[None, :],
            device=device,
            dtype=torch.float64
        )
    )
    us = nn.Parameter(
        torch.normal(0, scale / 1e3, size=(P_bar.shape[0], 1), dtype=torch.float64, device=device)
    )

    # Set up Adam optimizer and ReduceLROnPlateau scheduler
    optimizer = optim.Adam([lambds, us], lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=scheduler_factor, patience=patience)
    not_converged = True

    for epoch in tqdm(range(num_epochs), desc="Fitting lambdas and Zls"):
        optimizer.zero_grad()
        lambds2 = torch.hstack((torch.tensor([[0]], device=device, dtype=lambds.dtype), lambds))
        cumpred = torch.sigmoid(lambds2 - us)
        pred = torch.diff(torch.hstack((torch.zeros((cumpred.shape[0],1)), cumpred, torch.ones((cumpred.shape[0],1)))), 1)
        loss = F.smooth_l1_loss(pred, P_bar, beta=beta) + reg * ((torch.relu(-torch.diff(lambds2)))**2).mean()
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        final_loss = torch.abs(pred - P_bar).mean()
        grad = np.sqrt(lambds.grad.norm().item()**2 + us.grad.norm().item()**2)
        if final_loss < tol_loss or grad < tol_grad:
            not_converged = False
            break

    # Prepare output
    with torch.no_grad():
        lambds_final = torch.hstack((torch.tensor([[0]], device=device, dtype=lambds.dtype), lambds)).cpu().numpy().reshape(-1)
        us_final = us.cpu().numpy().reshape(-1)
        cumpred = 1/(1 + np.exp(-(lambds_final[None, :] - us_final[:, None])))
        pred = np.diff(np.hstack((np.zeros((cumpred.shape[0], 1)), cumpred, np.ones((cumpred.shape[0], 1)))), 1)
        final_loss = np.abs(pred - P_bar.cpu().numpy()).mean()
        grad = np.sqrt(float((lambds.grad.norm()**2 + us.grad.norm()**2).cpu().item()))

    # ===================== LBFGS Refinement ==========================
    lbfgs_optimizer = optim.LBFGS([lambds, us],
                                  lr=lbfgs_lr,
                                  max_iter=lbfgs_max_iter,
                                  history_size=lbfgs_max_iter,
                                  tolerance_grad=1e-10, tolerance_change=1e-10,
                                  line_search_fn='strong_wolfe')

    def closure():
        lbfgs_optimizer.zero_grad()
        lambds2 = torch.hstack((torch.tensor([[0]], device=device, dtype=lambds.dtype), lambds))
        cumpred = torch.sigmoid(lambds2 - us)
        pred = torch.diff(torch.hstack((torch.zeros((cumpred.shape[0],1)), cumpred, torch.ones((cumpred.shape[0],1)))), 1)
        loss = F.smooth_l1_loss(pred, P_bar, beta=beta) + reg * ((torch.relu(-torch.diff(lambds2)))**2).mean()
        loss.backward()
        return loss

    lbfgs_optimizer.step(closure)

    # Prepare output
    with torch.no_grad():
        lambds_final = torch.hstack((torch.tensor([[0]], device=device, dtype=lambds.dtype), lambds)).cpu().numpy().reshape(-1)
        us_final = us.cpu().numpy().reshape(-1)
        cumpred = 1/(1 + np.exp(-(lambds_final[None, :] - us_final[:, None])))
        pred = np.diff(np.hstack((np.zeros((cumpred.shape[0], 1)), cumpred, np.ones((cumpred.shape[0], 1)))), 1)
        final_loss = np.abs(pred - P_bar.cpu().numpy()).mean()
        grad = np.sqrt(float((lambds.grad.norm()**2 + us.grad.norm()**2).cpu().item()))

    if verbose:
        print("LLM prob reconstruction MAE:", final_loss, "Grad norm:", grad)
    return {'lambdas': lambds_final, 'zs': us_final, 'loss': final_loss, 'grad_norm': grad}

def GetZs(
    P,
    zs, #starting point
    lambds,
    beta = 1e-3,
    num_epochs=10000,
    lr=1e-2,
    tol_loss=1e-10,
    tol_grad=1e-10,
    scheduler_factor=0.999,
    patience=100,
    random_seed=42,
    verbose=True,
    lbfgs_max_iter=10000,        # LBFGS refinement steps
    lbfgs_lr=1.,              # LBFGS step size
):
    """
    Estimate ordinal threshold (lambdas) and latent variable (us) parameters by fitting to a probability matrix.
    This is typically used to fit a univariate ordinal model to soft probabilities (P).
    """
    torch.manual_seed(random_seed)
    scale = 10
    reg = 1e3
    K = P.shape[1]-1
    device = 'cpu'

    if isinstance(lambds, np.ndarray):
        lambds = torch.from_numpy(lambds)
    lambds = lambds.double()

    P_bar = torch.tensor(P, dtype=torch.float64, device=device)
    # Initialize learnable parameters
    if isinstance(zs, np.ndarray):
        zs = torch.from_numpy(zs)
    zs = zs.double().detach().squeeze()[:,None].to(device)
    us = nn.Parameter(zs)

    # Set up Adam optimizer and ReduceLROnPlateau scheduler
    optimizer = optim.Adam([us], lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=scheduler_factor, patience=patience)
    not_converged = True

    for epoch in tqdm(range(num_epochs), desc="Fitting Zls"):
        optimizer.zero_grad()
        cumpred = torch.sigmoid(lambds - us)
        pred = torch.diff(torch.hstack((torch.zeros((cumpred.shape[0],1)), cumpred, torch.ones((cumpred.shape[0],1)))), 1)
        loss = F.smooth_l1_loss(pred, P_bar, beta=beta) 
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        final_loss = torch.abs(pred - P_bar).mean()
        grad = np.sqrt(us.grad.norm().item()**2)
        if final_loss < tol_loss or grad < tol_grad:
            not_converged = False
            break

    # ===================== LBFGS Refinement ==========================
    lbfgs_optimizer = optim.LBFGS([lambds, us],
                                  lr=lbfgs_lr,
                                  max_iter=lbfgs_max_iter,
                                  history_size=lbfgs_max_iter,
                                  tolerance_grad=1e-10, tolerance_change=1e-10,
                                  line_search_fn='strong_wolfe')

    def closure():
        lbfgs_optimizer.zero_grad()
        cumpred = torch.sigmoid(lambds - us)
        pred = torch.diff(torch.hstack((torch.zeros((cumpred.shape[0],1)), cumpred, torch.ones((cumpred.shape[0],1)))), 1)
        loss = F.smooth_l1_loss(pred, P_bar, beta=beta) 
        loss.backward()
        return loss

    lbfgs_optimizer.step(closure)

    # Prepare output
    with torch.no_grad():
        lambds_final = lambds.cpu().numpy().reshape(-1)
        us_final = us.cpu().numpy().reshape(-1)
        cumpred = 1/(1 + np.exp(-(lambds_final[None, :] - us_final[:, None])))
        pred = np.diff(np.hstack((np.zeros((cumpred.shape[0], 1)), cumpred, np.ones((cumpred.shape[0], 1)))), 1)
        final_loss = np.abs(pred - P_bar.cpu().numpy()).mean()
        grad = np.sqrt(float((us.grad.norm()**2).cpu().item()))

    if verbose:
        print("LLM prob reconstruction MAE:", final_loss, "Grad norm:", grad)
    return {'lambdas': lambds_final, 'zs': us_final, 'loss': final_loss, 'grad_norm': grad}

############### Other methods
def GetDummies(Y, K):
    """
    One-hot encoding for ordinal integer targets.
    
    Args:
        Y (torch.Tensor): Ordinal labels of shape (n_samples,).
        K (int): Number of ordinal thresholds (number of classes - 1).
        
    Returns:
        torch.Tensor: One-hot encoded matrix (n_samples, K+1).
    """
    Y_onehot = torch.zeros((Y.shape[0], K+1), device=Y.device)
    for i in range(Y.shape[0]):
        Y_onehot[i, Y[i]] = 1
    return Y_onehot

def CELoss(Y_hat, Y_onehot):
    """
    Cross-entropy loss for ordinal probabilities.
    
    Args:
        Y_hat (torch.Tensor): Predicted probabilities (n_samples, n_classes).
        Y_onehot (torch.Tensor): True one-hot labels (n_samples, n_classes).
    
    Returns:
        torch.Tensor: Scalar cross-entropy loss.
    """
    return -(torch.log(Y_hat) * Y_onehot[:, None, :]).sum(-1).mean()

def Sigmoid(x):
    """
    Numerically-stable sigmoid function (supports clipping to avoid overflow).
    
    Args:
        x (np.ndarray or float): Input value(s).
    
    Returns:
        np.ndarray or float: Sigmoid of input.
    """
    eps = 10
    return 1 / (1 + np.exp(-np.clip(x, -eps, eps)))

def GetPFromLogit(logits, use_torch=False):
    """
    Converts logits to class probabilities, assuming a sequence of logits for cumulative cutoffs.
    
    Args:
        logits (np.ndarray or torch.Tensor): Logit values (n_samples, n_cutoffs).
        use_torch (bool): Use PyTorch or NumPy.
    
    Returns:
        np.ndarray or torch.Tensor: Class probabilities (n_samples, n_classes).
    """
    if use_torch:
        ps = nn.Sigmoid()(logits)
        ps = torch.hstack((ps[:, :1], torch.diff(ps, axis=-1), 1 - ps[:, -1:]))
    else:
        ps = Sigmoid(logits)
        ps = np.hstack((ps[:, :1], np.diff(ps, axis=-1), 1 - ps[:, -1:]))
    return ps

def GetP(U, etas):
    """
    Compute class probabilities given per-sample latent variable U and class cutoffs etas.
    
    Args:
        U (float or np.ndarray): Latent variable(s), shape (n_samples,) or scalar.
        etas (np.ndarray): Class thresholds/cutoffs (shape: (K,)).
    
    Returns:
        np.ndarray: Class probabilities for each sample.
    """
    logits = np.array([eta - U for eta in etas]).T
    return GetPFromLogit(logits)
 
def ClusterFeatures(F_train, feature_names, F_test=None, thresh=.7):
    """
    Cluster features by correlation and reduce each cluster to a single principal component.
    Useful for reducing collinearity in feature sets.
    
    Args:
        F_train (np.ndarray): Training feature matrix.
        feature_names (list): Names of the features.
        F_test (np.ndarray, optional): Test feature matrix.
        thresh (float): Maximum allowed correlation for cluster components.
    
    Returns:
        tuple: (Reduced F_train, reduced F_test [optional], clusters dict mapping cluster idx to feature names)
    """

    D = 1 - np.corrcoef(F_train.T)
    for i in range(1, F_train.shape[1]):
        n_clusters = F_train.shape[1] - i
        agglo = cluster.FeatureAgglomeration(metric='precomputed', linkage='complete', n_clusters=n_clusters)
        agglo.fit(D)
        
        F_train_new = []
        if F_test is not None:
            F_test_new = []
        for c in np.unique(agglo.labels_):
            pca = PCA()
            
            #choosing the sign
            f = F_train[:, agglo.labels_ == c].reshape(F_train.shape[0],-1)
            pc = pca.fit_transform(f)[:, :1]
            corr = np.corrcoef(np.hstack((f,pc)).T)[0,1:]
            sign = np.sign(np.median(corr)) #heuristic
            print(sign.shape)
            F_train_new.append(sign*pc)
            if F_test is not None:
                F_test_new.append(sign*pca.transform(F_test[:, agglo.labels_ == c])[:, :1])
        F_train_new = np.hstack(F_train_new)
        if F_test is not None:
            F_test_new = np.hstack(F_test_new)
        sigma = np.corrcoef(F_train_new.T)
        for c in np.unique(agglo.labels_):
            sigma[c, c] = -99
        if sigma.max() < thresh:
            print("Max corr:", sigma.max())
            break
    
    clusters = {}
    for c in np.unique(agglo.labels_):
        clusters[int(c)] = np.array(feature_names)[agglo.labels_ == c].tolist()
    if F_test is not None:
        return F_train_new, F_test_new, clusters
    else:
        return F_train_new, clusters
