import numpy as np

def feature_scale(cfg):
    depth = np.linspace(0.5, 1.0, cfg.n_layers)
    return np.r_[np.repeat(depth, len(cfg.elements)), np.full(len(cfg.facets), 0.7)]

# Element descriptors: d-band centre (eV vs E_F,
# Hammer-Norskov), Pauling electronegativity, metallic radius (pm).
ELEMENT_PROPS = {
    'Cu': (-2.67, 1.90, 128), 'Ni': (-1.29, 1.91, 124), 'Pd': (-1.83, 2.20, 137), 'Pt': (-2.25, 2.28, 139),
    'Co': (-1.17, 1.88, 125), 'Fe': (-0.92, 1.83, 126), 'Ag': (-4.30, 1.93, 144), 'Au': (-3.56, 2.54, 144),
    'Ru': (-1.41, 2.20, 134), 'Rh': (-1.73, 2.28, 134), 'Ir': (-2.11, 2.20, 136), 'Zn': (-7.5, 1.65, 134),
    'Mo': (-0.6, 2.16, 139), 'Sn': (-9.0, 1.96, 151),
}


def gp_inputs(X, cfg):
    """Surrogate input space: scaled composition features, plus
    composition-weighted element descriptors for the surface and subsurface
    layers and the surface mixing 1 - sum(x^2). Descriptors make slabs with
    similar electronic structure close even when their compositions differ."""
    X = np.asarray(X, float)
    Z = X * feature_scale(cfg)
    missing = [e for e in cfg.elements if e not in ELEMENT_PROPS]
    if missing:
        raise ValueError(f'no descriptors for {missing}; add them to ELEMENT_PROPS')
    P = np.array([ELEMENT_PROPS[e] for e in cfg.elements], float)
    sd = P.std(0)
    P = (P - P.mean(0)) / np.where(sd > 0, sd, 1.0)
    L, E = cfg.n_layers, len(cfg.elements)
    frac = X[:, :L * E].reshape(-1, L, E)
    surf = frac[:, -1] @ P
    sub = frac[:, -2] @ P if L > 1 else surf
    mixing = 1.0 - (frac[:, -1] ** 2).sum(1)
    return np.c_[Z, surf, 0.5 * sub, mixing]


def _base_kernel():
    """Matern signal plus a learned white-noise level. The GP fits its own noise
    instead of trusting per-slab sampling errors, which are badly estimated
    from a few arrangements and probes."""
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    return ConstantKernel(1.0, (0.03, 60.0)) * Matern(1.0, (0.08, 8.0), nu=2.5) + WhiteKernel(0.1, (1e-3, 2.0))


class Surrogate:
    """One GP per adsorbate on composition features plus element descriptors."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.models = [None] * len(cfg.adsorbates)
        self.offset = np.array([sum(cfg.objectives[a]) / 2 for a in cfg.adsorbates])
        if cfg.objective_mode == 'probe_window':
            self.offset[:] = 0.5
        self.scale = np.ones(len(cfg.adsorbates))
        self.kernels = [None] * len(cfg.adsorbates)

    def fit(self, X, Y, counts=None, generation=0):
        """counts[i] is how many evaluations row i averages. The noise level is
        learned once (WhiteKernel), then each row gets noise / counts[i], so a
        re-measured slab's own data outweighs its neighbours'."""
        from sklearn.gaussian_process import GaussianProcessRegressor
        X = gp_inputs(X, self.cfg)
        Y = np.asarray(Y, float)
        counts = np.ones(len(X)) if counts is None else np.maximum(np.asarray(counts, float), 1.0)
        for j in range(len(self.cfg.adsorbates)):
            mask = np.isfinite(Y[:, j])
            if not mask.any():
                self.models[j] = None
                continue
            y = Y[mask, j]
            self.offset[j] = float(y.mean())
            self.scale[j] = max(float(y.std()), 0.2)
            y = (y - self.offset[j]) / self.scale[j]
            alpha = (self.cfg.noise_floor / self.scale[j]) ** 2
            kernel = self.kernels[j]
            if kernel is None or generation % self.cfg.gp_fit_interval == 0:
                kernel = GaussianProcessRegressor(kernel=kernel if kernel is not None else _base_kernel(), alpha=alpha, normalize_y=False, optimizer='fmin_l_bfgs_b', random_state=self.cfg.seed).fit(X[mask], y).kernel_
            self.kernels[j] = kernel
            noise = alpha + kernel.k2.noise_level / counts[mask]
            self.models[j] = GaussianProcessRegressor(kernel=kernel.k1, alpha=noise, normalize_y=False, optimizer=None).fit(X[mask], y)
        return self

    def predict(self, X):
        """Posterior mean and sd of each adsorbate energy (eV). The sd is the
        uncertainty in the mean (the final model has no white-noise term)."""
        X = gp_inputs(X, self.cfg)
        mu = np.tile(self.offset, (len(X), 1))
        sd = np.ones_like(mu)
        for j, model in enumerate(self.models):
            if model is None:
                continue
            m, s = model.predict(X, return_std=True)
            mu[:, j] = m * self.scale[j] + self.offset[j]
            sd[:, j] = s * self.scale[j]
        return (mu, sd)

    def kernel_state(self):
        return [None if k is None else k.theta.tolist() for k in self.kernels]

    def restore_kernels(self, state):
        for j, theta in enumerate(state):
            if theta is not None:
                self.kernels[j] = _base_kernel().clone_with_theta(np.asarray(theta))

def acquisition(mu, sd, cfg):
    mu = np.asarray(mu, float)
    sd = np.asarray(sd, float)
    if cfg.objective_mode == 'probe_window':
        from .objective import balance
        # Common posterior draws keep acquisition deterministic across batches.
        rng = np.random.default_rng(741093)
        z = rng.standard_normal((cfg.window_draws, len(cfg.adsorbates)))
        draws = np.clip(mu[:, None, :] + sd[:, None, :] * z, 0., 1.)
        utility = balance(draws, cfg)
        mean, sigma = utility.mean(axis=1), utility.std(axis=1)
        return mean + cfg.kappa * sigma, mean, sigma
    centers = np.array([sum(cfg.objectives[a]) / 2 for a in cfg.adsorbates])
    widths = np.array([(cfg.objectives[a][1] - cfg.objectives[a][0]) * cfg.window_sigma / 2 for a in cfg.adsorbates])
    w = np.array([cfg.adsorbate_weights[a] for a in cfg.adsorbates], dtype=float)
    w /= w.sum()

    def moment(r):
        t = r * w / (widths * widths)
        den = 1 + t * sd * sd
        return np.exp(np.sum(-0.5 * np.log(den) - 0.5 * t * (mu - centers) ** 2 / den, axis=-1))
    mean = moment(1)
    second = moment(2)
    sigma = np.sqrt(np.maximum(second - mean * mean, 0.0))
    return (mean + cfg.kappa * sigma, mean, sigma)

def distances(X, Y, cfg):
    X = np.asarray(X, float) * feature_scale(cfg)
    Y = np.asarray(Y, float) * feature_scale(cfg)
    return np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=-1)

def validity_prediction(X, rows, cfg):
    if not rows:
        return np.ones(len(X))
    ref = np.array([r['features'] for r in rows])
    d = distances(X, ref, cfg)
    k = min(5, len(rows))
    near = np.argsort(d, axis=1)[:, :k]
    rates = np.array([min(((r['stats'][a]['n'] + 2) / (r['stats'][a]['attempted'] + 3) for a in cfg.adsorbates)) for r in rows])
    weights = np.exp(-np.take_along_axis(d, near, axis=1) ** 2 / 0.5)
    return (np.sum(weights * rates[near], axis=1) + 0.9) / (weights.sum(1) + 1)

def select_batch(X, quality, n, cfg, initial=()):
    X = np.asarray(X, float)
    quality = np.asarray(quality, float)
    if not len(X) or n <= 0:
        return []
    selected = list(dict.fromkeys((int(i) for i in initial)))[:min(n, len(X))]
    available = np.ones(len(X), bool)
    if any((i < 0 or i >= len(X) for i in selected)):
        raise ValueError('invalid reserved index')
    available[selected] = False
    d = distances(X, X[selected], cfg).min(1) if selected else np.zeros(len(X))
    for _ in range(min(n, len(X)) - len(selected)):
        score = quality + cfg.batch_diversity * d
        score = np.where(available, score, -np.inf)
        i = int(np.argmax(score))
        selected.append(i)
        available[i] = False
        di = distances(X, X[i:i + 1], cfg)[:, 0]
        d = di if len(selected) == 1 else np.minimum(d, di)
    return selected
