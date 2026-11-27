"""Validated execution and analysis settings for SAGA -> NEB."""
from dataclasses import dataclass, asdict
from typing import Optional
import math

@dataclass
class NebConfig:
    reaction: str = 'nh3'
    gas_height: float = 6.5
    gas_min_height: float = 5.5
    fragment_separation: float = 3.2
    elements: tuple = ('Ag','Au','Cu','Fe','Mo','Ni','Pd','Pt','Sn','Zn')
    facets: tuple = (111,)
    n_hea: int = 10
    arrangements: int = 2
    slab_size: tuple = (3,3,3)
    fix_layers: Optional[int] = None
    vacuum: float = 10.
    model_path: Optional[str] = None
    device: str = 'auto'
    precision: str = 'auto'
    engine: str = 'mace'
    enable_cueq: bool = False
    restrict_elements: bool = False
    max_batch_atoms: int = 1024
    max_batch_edges: int = 100000
    n_images: int = 7
    n_trials: int = 10
    fmax: float = .05
    steps: int = 400
    neb_steps: int = 500
    neb_method: str = 'improvedtangent'
    interpolation: str = 'idpp'
    climb_after: int = 20
    relax_cell: bool = True
    barrier_lo: float = 0.
    barrier_hi: float = 8.
    min_distance_ratio: float = .60
    min_cell_ratio: float = .70
    max_cell_ratio: float = 1.30
    embedding_tolerance: float = .20
    # Which plane decides "embedded":
    #   top_max      highest atom of the slab (the original behaviour)
    #   top_layer    the TOP LAYER's mean plane
    #   second_layer the SECOND layer's mean plane, as saga.validation uses
    # "top_max" sits up to ~1.8 A above the top layer's mean on a buckled HEA
    # plane, so it rejects legitimate 3-fold hollow sites (measured on R2: it
    # rejected isolated N* on a slab the earlier code accepted it on, and it
    # failed the NH3 N_NH stage everywhere). The other two fix that but shift
    # E_ads, so the original behaviour stays the DEFAULT and callers opt in.
    embedding_reference: str = "top_max"
    max_adsorbate_height: float = 5.
    molecular_bond_cutoff: float = 1.5
    nitrogen_bond_cutoff: float = 1.8
    force_ceiling: float = 100.
    energy_bounds: tuple = (-10.,5.)
    temperature: float = 600.
    total_pressure: float = 150.
    h2_n2_ratio: float = 3.
    nh3_fraction: float = .001
    reference_surface: Optional[str] = 'Fe'
    reference_facet: int = 111
    max_tof: float = 1e6
    descriptor_abs_max: float = 20.
    seed: int = 0
    out_dir: str = 'runs/neb'
    checkpoint: Optional[str] = None
    saga_collect: Optional[str] = None
    candidate_source: str = 'validation'
    allow_rebuild: bool = False
    collect_neb: bool = True
    collect_all_trials: bool = True
    collect_dir: str = 'collect'
    progress: bool = True
    def __post_init__(self):
        from .reactions import family
        self.reaction=family(self.reaction)
        if not all(math.isfinite(v) for v in (self.gas_height,self.gas_min_height,self.fragment_separation)): raise ValueError('nonfinite endpoint distances')
        if not 0 < self.gas_min_height < self.gas_height or self.fragment_separation <= 0: raise ValueError('invalid endpoint distances')
        self.slab_size=tuple(self.slab_size); self.facets=tuple(self.facets)
        if self.fix_layers is None: self.fix_layers=1 if self.slab_size[2]<=3 else 2
        for name in ('n_images','n_trials','steps','neb_steps','n_hea','arrangements','max_batch_atoms','max_batch_edges'):
            if not isinstance(getattr(self,name),int) or getattr(self,name)<1: raise ValueError(name+' must be a positive integer')
        if len(self.slab_size)!=3 or any(not isinstance(n,int) or n<1 for n in self.slab_size): raise ValueError('invalid slab_size')
        if not 1<=self.fix_layers<self.slab_size[2]: raise ValueError('fix_layers must leave free layers')
        if not set(self.facets)<={100,110,111}: raise ValueError('unsupported facet')
        for name in ('fmax','vacuum','temperature','total_pressure','barrier_hi','force_ceiling'):
            if not math.isfinite(getattr(self,name)) or getattr(self,name)<=0: raise ValueError(name+' must be positive and finite')
        if not 0<=self.nh3_fraction<1 or self.h2_n2_ratio<=0: raise ValueError('invalid feed composition')
        if self.neb_method not in ('aseneb','improvedtangent'): raise ValueError('unsupported NEB method')
        if self.interpolation not in ('idpp','linear'): raise ValueError('invalid interpolation')
        if self.climb_after<0 or self.barrier_lo<0 or self.barrier_hi<=self.barrier_lo: raise ValueError('invalid barrier/climbing settings')
        if self.candidate_source not in ('validation','search'): raise ValueError('invalid candidate source')
        if self.embedding_reference not in ('top_max','top_layer','second_layer'):
            raise ValueError('embedding_reference must be top_max, top_layer or second_layer')
    @property
    def n_layers(self): return self.slab_size[2]
    def to_dict(self): return asdict(self)
