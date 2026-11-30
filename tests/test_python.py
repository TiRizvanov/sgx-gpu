"""Check python/sgx_gpu.py and libsgx_gpu.so against the exported references and pyscf.sgx.

Needs a GPU node, make libsgx_gpu.so, and a Python with PySCF. The CuPy and
GPU4PySCF tests are skipped where those are not installed.

    srun --gres=gpu:1 .venv/bin/python tests/test_python.py
"""

import ctypes
from pathlib import Path
import sys
import unittest

import numpy as np
from pyscf import dft, scf
from pyscf.sgx import sgx, sgx_jk

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools")]
import sgx_gpu
from systems import build_molecule

K_TOL = 1e-9        # max |K - K_ref|, as in the C++ drivers
ENERGY_TOL = 1e-8   # Ha, SCF energies against pyscf.sgx (proposal, section 5)
CONV_TOL = 1e-10
SYSTEMS = sorted(path.name for path in (ROOT / "data").iterdir() if path.is_dir())

try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
    CUPY_SKIP = None
except (ImportError, RuntimeError) as error:  # RuntimeError: CuPy found no GPU
    CUPY_SKIP = f"CuPy not available: {error}"
try:
    import gpu4pyscf.scf
    GPU4PYSCF_SKIP = None
except (ImportError, RuntimeError) as error:  # RuntimeError: CuPy found no GPU
    GPU4PYSCF_SKIP = f"GPU4PySCF not available: {error}"


def read_system(name):
    """Molecule, grid, density matrix and K_ref of data/<name>/."""
    path = ROOT / "data" / name
    mol = build_molecule(name)
    grid = np.fromfile(path / "grid.bin", dtype="<f8").reshape(-1, 4)
    dm = np.fromfile(path / "density.bin", dtype="<f8").reshape(mol.nao, mol.nao)
    k_ref = np.fromfile(path / "k_ref.bin", dtype="<f8").reshape(mol.nao, mol.nao)
    return mol, grid, dm, k_ref


def read_basis(name):
    """(l, nprim, ao_offset), center, exponents and coefficients of each shell in basis.txt."""
    shells = []
    lines = (ROOT / "data" / name / "basis.txt").read_text().splitlines()
    for i, line in enumerate(lines):
        fields = line.split()
        if fields and fields[0] == "shell":
            l, nprim, ao_offset = map(int, fields[1:4])
            prims = np.array([lines[i + 1 + p].split() for p in range(nprim)], dtype=float)
            shells.append(((l, nprim, ao_offset), np.array(fields[4:7], dtype=float), prims[:, 0], prims[:, 1]))
    return shells


def pyscf_sgx_k(mol, dm, level=2):
    """K from pyscf.sgx without overlap fitting: the algorithm of src/ on the same grid."""
    ref = sgx.SGX(mol)
    ref.fit_ovlp = False
    ref.build(level=level)
    return sgx_jk.get_jk_favorj(ref, dm, hermi=1, with_j=False, with_k=True)[1]


def pyscf_sgx_scf(mf, level=2):
    """mf with pyscf.sgx: no overlap fitting, no P-junction screening, exact J."""
    mf = sgx.sgx_fit(mf, pjs=False)
    mf.with_df.fit_ovlp = False
    mf.with_df.direct_j = True
    mf.with_df.grids_level_i = mf.with_df.grids_level_f = level
    return mf


def converged_energy(test, mf):
    mf.conv_tol = CONV_TOL
    energy = mf.kernel()
    test.assertTrue(mf.converged, f"{mf.__class__.__name__} did not converge")
    return energy


class Inputs(unittest.TestCase):
    def test_shells_match_basis_txt(self):
        for name in SYSTEMS:
            with self.subTest(system=name):
                shells, centers, exponents, coefficients = sgx_gpu.cartesian_shells(build_molecule(name))
                expected = read_basis(name)
                self.assertEqual([tuple(row) for row in shells], [shell[0] for shell in expected])
                np.testing.assert_allclose(centers, [shell[1] for shell in expected], rtol=1e-15)
                np.testing.assert_allclose(exponents, np.concatenate([shell[2] for shell in expected]), rtol=1e-15)
                np.testing.assert_allclose(coefficients, np.concatenate([shell[3] for shell in expected]),
                                           rtol=1e-15)

    def test_grid_matches_grid_bin(self):
        for name in SYSTEMS:
            with self.subTest(system=name):
                _, grid, _, _ = read_system(name)
                coords, weights = sgx_gpu.sgx_grid(build_molecule(name))
                np.testing.assert_allclose(np.column_stack([coords, weights]), grid, rtol=1e-12, atol=1e-14)


class ExchangeMatrix(unittest.TestCase):
    def test_k_ref_of_every_system(self):
        for name in SYSTEMS:
            with self.subTest(system=name):
                mol, grid, dm, k_ref = read_system(name)
                k = sgx_gpu.SGXGPU(mol, grid=(grid[:, :3], grid[:, 3])).get_k(dm)
                self.assertLessEqual(np.abs(k - k_ref).max(), K_TOL)

    def test_spherical_basis_against_pyscf(self):
        mol = build_molecule("water4_631gs")
        mol.cart = False
        mol.build()
        dm = scf.RHF(mol).get_init_guess()
        k = sgx_gpu.SGXGPU(mol).get_k(dm)
        self.assertLessEqual(np.abs(k - pyscf_sgx_k(mol, dm)).max(), K_TOL)

    def test_stack_of_density_matrices(self):
        mol, grid, dm, _ = read_system("water1_631gs")
        builder = sgx_gpu.SGXGPU(mol, grid=(grid[:, :3], grid[:, 3]))
        dms = np.stack([dm, 0.5 * (dm + np.eye(mol.nao))])
        k = builder.get_k(dms)
        self.assertEqual(k.shape, dms.shape)
        for i in range(2):
            self.assertLessEqual(np.abs(k[i] - builder.get_k(dms[i])).max(), 1e-12)

    @unittest.skipIf(CUPY_SKIP, CUPY_SKIP)
    def test_cupy_density_matrix_stays_on_the_gpu(self):
        mol, grid, dm, k_ref = read_system("water4_631gs")
        k = sgx_gpu.SGXGPU(mol, grid=(grid[:, :3], grid[:, 3])).get_k(cupy.asarray(dm))
        self.assertIsInstance(k, cupy.ndarray)
        self.assertLessEqual(np.abs(k.get() - k_ref).max(), K_TOL)

    def test_skipped_fraction(self):
        mol, grid, dm, _ = read_system("water4_631gs")
        builder = sgx_gpu.SGXGPU(mol, grid=(grid[:, :3], grid[:, 3])).build()
        with self.assertRaisesRegex(RuntimeError, "has not built a K yet"):
            builder._context.skipped_fraction()
        self.assertEqual(builder.skipped_fraction(np.zeros_like(dm)), 1.0)
        fraction = builder.skipped_fraction(dm)
        self.assertGreater(fraction, 0.0)
        self.assertLess(fraction, 1.0)
        self.assertGreater(builder.skipped_fraction(1e-6 * dm), fraction)

    def test_geometry_changed_in_place_rebuilds_the_context(self):
        mol = build_molecule("water1_631gs")
        dm = scf.RHF(mol).get_init_guess()
        builder = sgx_gpu.SGXGPU(mol)
        builder.get_k(dm)
        mol.set_geom_(mol.atom_coords() * 1.02, unit="Bohr")
        k_fresh = sgx_gpu.SGXGPU(mol).get_k(dm)
        self.assertLessEqual(np.abs(builder.get_k(dm) - k_fresh).max(), 1e-12)

    def test_library_errors_become_python_exceptions(self):
        mol, grid, dm, _ = read_system("water1_631gs")
        context = sgx_gpu.SGXGPU(mol, grid=(grid[:, :3], grid[:, 3])).build()._context
        library = sgx_gpu.library()
        k = np.empty_like(dm)
        context.build_k(dm, k)
        with self.assertRaisesRegex(RuntimeError, "nao is 20, the context has 19"):
            sgx_gpu._check(library.sgx_build_k(context._handle, 20, dm.ctypes.data, k.ctypes.data, None))
        with self.assertRaisesRegex(RuntimeError, "has not built a K yet"):  # the failed build counts
            context.skipped_fraction()
        shells, centers, exponents, coefficients = sgx_gpu.cartesian_shells(mol)
        shells[0, 0] = 3
        handle = ctypes.c_void_p()
        with self.assertRaisesRegex(RuntimeError, "shell 0: l must be 0, 1 or 2"):
            sgx_gpu._check(library.sgx_create(mol.nao, len(shells), shells, centers, len(exponents), exponents,
                                              coefficients, len(grid), np.ascontiguousarray(grid),
                                              ctypes.byref(handle)))
        self.assertFalse(handle)


class SelfConsistentField(unittest.TestCase):
    def check_against_pyscf_sgx(self, make_mf):
        e_gpu = converged_energy(self, sgx_gpu.sgx_gpu_fit(make_mf()))
        e_ref = converged_energy(self, pyscf_sgx_scf(make_mf()))
        self.assertLess(abs(e_gpu - e_ref), ENERGY_TOL)

    def test_rhf_water4(self):
        self.check_against_pyscf_sgx(lambda: scf.RHF(build_molecule("water4_631gs")))

    def test_uhf_water1_cation(self):
        def make_mf():
            mol = build_molecule("water1_631gs")
            mol.charge, mol.spin = 1, 1
            mol.build()
            return scf.UHF(mol)
        self.check_against_pyscf_sgx(make_mf)

    def test_b3lyp_water1(self):
        self.check_against_pyscf_sgx(lambda: dft.RKS(build_molecule("water1_631gs"), xc="B3LYP"))

    @unittest.skipIf(GPU4PYSCF_SKIP, GPU4PYSCF_SKIP)
    def test_gpu4pyscf_rhf_water4(self):
        mol = build_molecule("water4_631gs")
        e_gpu4pyscf = converged_energy(self, sgx_gpu.sgx_gpu_fit(gpu4pyscf.scf.RHF(mol)))
        e_pyscf = converged_energy(self, sgx_gpu.sgx_gpu_fit(scf.RHF(mol)))
        self.assertLess(abs(e_gpu4pyscf - e_pyscf), ENERGY_TOL)

    def test_incremental_builds_follow_rebuild_nsteps(self):
        # Idea 6 (py2). A full water density matrix has elements near 2 (the O 1s
        # function); the changes between SCF steps here stay below 1.
        mol = build_molecule("water1_631gs")
        energies = {}
        for nsteps in (1, 5, 0):
            with self.subTest(rebuild_nsteps=nsteps):
                mf = sgx_gpu.sgx_gpu_fit(scf.RHF(mol))
                mf.rebuild_nsteps = nsteps
                energies[nsteps] = converged_energy(self, mf)
                full_builds = [build.density_max > 1.0 for build in mf.with_sgx.k_builds]
                expected = [i % nsteps == 0 if nsteps else i == 0 for i in range(len(full_builds))]
                self.assertEqual(full_builds, expected)
        self.assertLess(abs(energies[5] - energies[1]), ENERGY_TOL)
        self.assertLess(abs(energies[0] - energies[1]), ENERGY_TOL)

    def test_fitting_twice_replaces_the_k_builder(self):
        mol = build_molecule("water1_631gs")
        mf = sgx_gpu.sgx_gpu_fit(sgx_gpu.sgx_gpu_fit(scf.RHF(mol)), grids_level=1)
        self.assertEqual(mf.with_sgx.grids_level, 1)
        converged_energy(self, mf)


class DensityFittedJ(unittest.TestCase):
    """J stays with the SCF class, here density fitting; K comes from libsgx_gpu."""

    def check_j(self, make_mf, to_numpy):
        mf_df = make_mf()
        dm = mf_df.get_init_guess()
        mf = sgx_gpu.sgx_gpu_fit(make_mf())
        vj_df = to_numpy(mf_df.get_j(mf_df.mol, dm))
        self.assertLessEqual(np.abs(to_numpy(mf.get_j(mf.mol, dm)) - vj_df).max(), 1e-12)
        vj, vk = mf.get_jk(mf.mol, dm)
        self.assertLessEqual(np.abs(to_numpy(vj) - vj_df).max(), 1e-12)
        k_gpu = to_numpy(vk)
        self.assertLessEqual(np.abs(k_gpu - mf.with_sgx.get_k(to_numpy(dm))).max(), 1e-12)

    def test_pyscf(self):
        self.check_j(lambda: scf.RHF(build_molecule("water1_631gs")).density_fit(), np.asarray)

    @unittest.skipIf(GPU4PYSCF_SKIP, GPU4PYSCF_SKIP)
    def test_gpu4pyscf(self):
        self.check_j(lambda: gpu4pyscf.scf.RHF(build_molecule("water1_631gs")).density_fit(), cupy.asnumpy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
