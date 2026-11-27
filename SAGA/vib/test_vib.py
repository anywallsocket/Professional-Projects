"""Synthetic harmonic and provenance checks; no production potential needed."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from ase import Atoms, units
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.calculators.calculator import Calculator, all_changes
from ase.thermochemistry import HarmonicThermo, IdealGasThermo
from volcano.records import atomic_json, file_hash
from vib.vib_thermo import harmonic, physical_modes, gas_enthalpy
from vib.run_vib import spectrum, gas_internal_modes, common_slab_indices, ADS, STEPS, GAS
from vib.corrections import load_corrections
class Quadratic(Calculator):
    implemented_properties=['energy','forces']
    def __init__(self,k):super().__init__();self.k=np.asarray(k)
    def calculate(self,atoms=None,properties=None,system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        self.results=dict(energy=float(.5*(self.k*atoms.positions**2).sum()),forces=-self.k*atoms.positions)
class Tests(unittest.TestCase):
    def test_harmonic(self):
        for t in (100,600,1000):
            e=[.015,.08,.4]
            self.assertAlmostEqual(harmonic(e,t)['free_energy_eV'],HarmonicThermo(e).get_helmholtz_energy(t,verbose=False),delta=1e-6)
        self.assertTrue(np.isfinite(harmonic([1e-15,10],600)['free_energy_eV']))
    def test_rejections(self):
        for e in ([-.1,.2],[float('nan')],[0]):
            with self.assertRaises(ValueError):physical_modes(e)
        np.testing.assert_allclose(physical_modes([-.1,.2],saddle=True),[.2])
        for e in ([.1],[-.1,-.2]):
            with self.assertRaises(ValueError):physical_modes(e,saddle=True)
        with self.assertRaises(ValueError):physical_modes([-.1],floor_cm1=50)
        self.assertGreater(physical_modes([0],floor_cm1=50)[0],0)
    def test_hessian_cache_and_saddle(self):
        with TemporaryDirectory() as d:
            args=SimpleNamespace(out=d,delta=.01,precision='float64')
            at=Atoms('NiH',positions=np.zeros((2,3)));at.set_constraint(FixAtoms(indices=[0]))
            calc=Quadratic([[1,1,1],[2,3,4]])
            r=spectrum(at,[1],calc,args,'model')
            factor=units._hbar*1e10/np.sqrt(units._e*units._amu)
            np.testing.assert_allclose(r['energies_eV'],np.sqrt(np.array([2,3,4])/at.get_masses()[1])*factor,rtol=1e-9)
            self.assertEqual(r,spectrum(at,[1],calc,args,'model'))
            self.assertNotEqual(r['cache_key'],spectrum(at,[1],calc,args,'other')['cache_key'])
            with self.assertRaises(ValueError):spectrum(at,[0],calc,args,'model')
            at=Atoms('H',positions=[[0,0,0]])
            r=spectrum(at,[0],Quadratic([[-2,3,4]]),args,'model')
            self.assertEqual(len(physical_modes(r['energies_eV'],saddle=True)),2)
    def test_gas_modes_and_enthalpy(self):
        for sp,nl,n in [('H2',False,1),('N2',False,1),('NH3',True,6)]:
            at=molecule(sp);h=np.diag(np.repeat(at.get_masses()*2,3))
            e=gas_internal_modes(at,h,nl);self.assertEqual(len(e),n)
            expected=IdealGasThermo(e,geometry='nonlinear' if nl else 'linear',atoms=at,symmetrynumber=1,spin=0).get_enthalpy(600,verbose=False)
            self.assertAlmostEqual(gas_enthalpy(e,600,nl),expected,delta=1e-6)
        at=Atoms('H2',positions=[[0,0,0],[0,0,1]])
        h=np.zeros((6,6));h[2,2]=h[5,5]=2;h[2,5]=h[5,2]=-2
        factor=units._hbar*1e10/np.sqrt(units._e*units._amu)
        self.assertAlmostEqual(gas_internal_modes(at,h)[0],np.sqrt(4/at.get_masses()[0])*factor)
    def test_mobile_block(self):
        clean=Atoms('Ni2',positions=[[0,0,0],[0,0,2]]);clean.set_constraint(FixAtoms(indices=[0]))
        at=clean+Atoms('H',positions=[[0,0,.5]])
        self.assertEqual(common_slab_indices(clean,[at],3),[1])
        self.assertEqual(common_slab_indices(clean,[at],0),[])
    def test_export_provenance_and_completeness(self):
        with TemporaryDirectory() as d:
            root=Path(d);row=dict(reaction='nh3',schema_version=3,run_id='run',surface_id='surface',model_sha256='model')
            source=root/'neb'/'surface_full.json';atomic_json(source,row)
            blob=dict(schema_version=1,run_id='run',surface_id='surface',model_sha256='model',source_sha256=file_hash(source),temperature=600,states={},gas={},errors={})
            for group,names in [('adsorbate',ADS),('transition_state',STEPS)]:
                for name in names:blob['states'][group+':'+name]=dict(correction_eV=.1)
            for name in GAS:blob['gas'][name]=dict(correction_eV=.2)
            output=root/'vib'/'vib.json';atomic_json(output,blob)
            corr,rows,skip=load_corrections(root/'vib',root/'neb',600);self.assertEqual(len(corr),1);self.assertFalse(skip)
            with self.assertRaises(ValueError):load_corrections(root/'vib',root/'neb',673)
            del blob['states']['transition_state:N_NH'];atomic_json(output,blob)
            corr,rows,skip=load_corrections(root/'vib',root/'neb',600);self.assertFalse(corr);self.assertEqual(len(skip),1)
            row['extra']='changed';atomic_json(source,row)
            with self.assertRaises(ValueError):load_corrections(root/'vib',root/'neb',600)
if __name__=='__main__':unittest.main()
