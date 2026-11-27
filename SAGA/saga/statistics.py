from collections import Counter
import numpy as np

def boltzmann_energy(group, kT):
    """Empirical weighted energy, centered to avoid exponential overflow."""
    w = np.exp(-(group - group.min()) / kT)
    return float(np.dot(group, w) / w.sum())

def boltzmann_sampling_variance(group, cfg):
    """Regularized delete-one jackknife variance of a finite-probe estimate.

    This measures sensitivity to observed probes, not uncertainty in undiscovered
    basins or MACE error. The placement prior remains when only one site is seen.
    """
    n = len(group)
    df = n - 1
    jackknife = 0.0
    if n > 1:
        leave_one_out = np.array([boltzmann_energy(np.delete(group, i), cfg.site_kT)
                                  for i in range(n)])
        jackknife = df / n * float(np.sum((leave_one_out - leave_one_out.mean()) ** 2))
    return (df * jackknife + 2 * cfg.placement_sd_prior ** 2 / n) / (df + 2)

def empty_observations(cfg):
    return {ads: {'groups': [], 'attempted': 0, 'rejections': {}} for ads in cfg.adsorbates}

def merge_observations(total, result, cfg):
    for ads in cfg.adsorbates:
        dst = total[ads]
        src = result[ads]
        groups = []
        for group in src['groups']:
            vals = [float(v) for v in group]
            if not np.isfinite(vals).all():
                raise ValueError('nonfinite valid observation')
            groups.append(vals)
        attempted = int(src['attempted'])
        if attempted < sum(map(len, groups)):
            raise ValueError('valid samples exceed attempts')
        rejected = sum((int(n) for n in src.get('rejections', {}).values()))
        if rejected != attempted - sum(map(len, groups)):
            raise ValueError('every rejected attempt must have a recorded reason')
        dst['groups'].extend(groups)
        dst['attempted'] += attempted
        dst['rejections'] = dict(Counter(dst['rejections']) + Counter(src.get('rejections', {})))

def summarize_ads(obs, cfg):
    groups = [np.asarray(g, float) for g in obs['groups'] if len(g)]
    n = sum((len(g) for g in groups))
    c = len(groups)
    attempted = int(obs['attempted'])
    base = {'mean': None, 'se': None, 'sd_config': None, 'sd_probe': None, 'n': n, 'n_configs': c, 'attempted_configs': len(obs['groups']), 'attempted': attempted, 'valid_fraction': n / attempted if attempted else 0.0, 'rejections': dict(obs['rejections'])}
    if not groups:
        return base
    sizes = np.array([len(g) for g in groups])
    if cfg.objective_mode == 'boltzmann':
        means = np.array([boltzmann_energy(g, cfg.site_kT) for g in groups])
        sampling = np.array([boltzmann_sampling_variance(g, cfg) for g in groups])
        between_raw = max(float(means.var(ddof=1)) - float(sampling.mean()), 0.0) if c > 1 else 0.0
        between = ((c - 1) * between_raw + 2 * cfg.arrangement_sd_prior ** 2) / (c + 1)
        var_mean = between / c + float(sampling.sum()) / (c * c)
        base.update(mean=float(means.mean()), se=float(np.sqrt(var_mean)),
                    sd_config=float(np.sqrt(between)),
                    sd_probe=float(np.sqrt(np.mean(sampling * sizes))),
                    sampling_variance_by_config=sampling.tolist(),
                    uncertainty_method='regularized_delete_one_jackknife')
        return base
    means = np.array([g.mean() for g in groups])
    df = sum((max(len(g) - 1, 0) for g in groups))
    ss = sum((float(((g - g.mean()) ** 2).sum()) for g in groups))
    within = (ss + 2 * cfg.placement_sd_prior ** 2) / (df + 2)
    between_raw = max(float(means.var(ddof=1)) - within * float(np.mean(1 / sizes)), 0.0) if c > 1 else 0.0
    between = ((c - 1) * between_raw + 2 * cfg.arrangement_sd_prior ** 2) / (c + 1)
    var_mean = between / c + within * float(np.sum(1 / sizes)) / (c * c)
    base.update(mean=float(means.mean()), se=float(np.sqrt(var_mean)), sd_config=float(np.sqrt(between)), sd_probe=float(np.sqrt(within)))
    return base

def summarize(observations, cfg):
    result = {ads: summarize_ads(observations[ads], cfg) for ads in cfg.adsorbates}
    if cfg.objective_mode == 'probe_window':
        for ads, stats in result.items():
            obs = observations[ads]
            groups = obs['groups']
            attempts = obs['attempted']
            # Both evaluator phases allocate the same number of starts to each
            # arrangement within a phase. Empty groups retain all their misses.
            n = len(groups)
            if not n or attempts <= 0 or attempts % n:
                raise ValueError('probe_window requires equal scheduled probes per arrangement')
            per_group = attempts // n
            lo, hi = cfg.objectives[ads]
            width = (hi - lo) / 4
            scores, hits = [], 0
            for g in groups:
                e = np.asarray(g, dtype=float)
                if len(e) > per_group:
                    raise ValueError('valid probes exceed starts for an arrangement')
                distance = np.maximum(np.maximum(lo - e, e - hi), 0.)
                scores.append(float(np.exp(-0.5 * (distance / width)**2).sum()) / per_group)
                hits += int(np.count_nonzero((lo <= e) & (e <= hi)))
            # Shrink arrangement variance with one conservative pseudo-df.
            se = np.sqrt((np.sum((scores - np.mean(scores))**2) + 0.25) / n**2)
            stats.update(probe_score=float(np.mean(scores)), probe_score_se=float(se),
                         hits=hits, hit_rate=hits / attempts)
    return result
