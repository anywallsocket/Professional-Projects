from collections import Counter
from itertools import combinations

def support(cand):
    return tuple(sorted({e for layer in cand.counts.values() for e, n in layer.items() if n}))

def coverage_counts(rows, cfg):
    elements = {e: 0 for e in cfg.elements}
    facets, subsets, pairs = (Counter(), Counter(), Counter())
    for row in rows:
        cand = row['cand']
        present = support(cand)
        for e in present:
            elements[e] += 1
        facets[int(cand.facet)] += 1
        subsets[int(cand.facet), present] += 1
        pairs.update(((int(cand.facet), *pair) for pair in combinations(present, 2)))
    return dict(elements=elements, facets=facets, subsets=subsets, pairs=pairs)
