"""Seminumerical exchange (sgX) on the GPU inside PySCF and GPU4PySCF SCF runs.

    import sgx_gpu                                  # with python/ on sys.path
    mf = sgx_gpu.sgx_gpu_fit(scf.RHF(mol))          # or dft.RKS(mol, xc="B3LYP"), scf.UHF(mol), ...
    mf.kernel()

K comes from libsgx_gpu.so (make libsgx_gpu.so; C API in src/sgx_lib.h): the four
steps of docs/problem.md with the screening of docs/optimization_ideas.md, on the
grid pyscf.sgx builds. J and the XC potential come from the SCF object's own code.
A GPU4PySCF object (gpu4pyscf.scf.RHF(mol), ...) works the same way, and its density
matrices stay on the GPU.

Supported: s, p and d shells, Cartesian or spherical (spherical density matrices
are transformed to Cartesian functions and back), symmetric density matrices,
Hartree-Fock and global hybrids. Range-separated exchange (omega != 0) is not.

The library is read from the repository root, or from $SGX_GPU_LIB.
"""

import ctypes
import os
from typing import NamedTuple

import numpy as np
from pyscf import gto, lib, scf
from pyscf.lib import logger
from pyscf.sgx import sgx

LIBRARY_PATH = os.environ.get(
    "SGX_GPU_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "libsgx_gpu.so"))

# The values of tools/export_system.py: libcint multiplies s and p functions by
# these angular factors (CINTcommon_fac_sp), and folding them into the
# coefficients leaves one formula for every shell.
SP_FACTOR = {0: 0.282094791773878143, 1: 0.488602511902919921}
LMAX = 2  # src/common.h


class StepTimes(ctypes.Structure):
    """Milliseconds per step of one K build (SgxTimes in src/sgx_lib.h)."""
    _fields_ = [(name, ctypes.c_double) for name in
                ("upload", "eval_basis", "apply_density", "contract_potential", "build_k", "download", "total")]


_library = None


def library():
    """libsgx_gpu.so with the argument types of src/sgx_lib.h, loaded on first use."""
    global _library
    if _library is None:
        if not os.path.exists(LIBRARY_PATH):
            raise OSError(f"{LIBRARY_PATH} not found: build it with make libsgx_gpu.so, or set SGX_GPU_LIB")
        so = ctypes.CDLL(LIBRARY_PATH)
        ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        so.sgx_create.argtypes = [ctypes.c_int, ctypes.c_int, ints, doubles, ctypes.c_int, doubles, doubles,
                                  ctypes.c_int, doubles, ctypes.POINTER(ctypes.c_void_p)]
        so.sgx_create.restype = ctypes.c_int
        so.sgx_build_k.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(StepTimes)]
        so.sgx_build_k.restype = ctypes.c_int
        so.sgx_skipped_fraction.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        so.sgx_skipped_fraction.restype = ctypes.c_int
        so.sgx_destroy.argtypes = [ctypes.c_void_p]
        so.sgx_destroy.restype = None
        so.sgx_last_error.argtypes = []
        so.sgx_last_error.restype = ctypes.c_char_p
        _library = so
    return _library


def _check(status):
    if status != 0:
        raise RuntimeError("libsgx_gpu: " + library().sgx_last_error().decode())


def cartesian_shells(mol):
    """The basis of mol as sgx_create takes it: Cartesian functions, one contraction per shell.

    Returns shells (nshells x 3 int32: l, nprim, ao_offset in Cartesian numbering),
    centers (nshells x 3), and the exponents and coefficients of all primitives, shell
    after shell. These are the numbers tools/export_system.py writes to basis.txt.
    """
    ao_loc = mol.ao_loc_nr(cart=True)
    shells, centers, exponents, coefficients = [], [], [], []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        if l > LMAX:
            raise NotImplementedError(f"shell {ib} has l = {l}; libsgx_gpu supports s, p and d shells only")
        nprim, nctr = mol.bas_nprim(ib), mol.bas_nctr(ib)
        ptr = mol._bas[ib, gto.PTR_COEFF]
        coeffs = mol._env[ptr:ptr + nprim * nctr].reshape(nctr, nprim) * SP_FACTOR.get(l, 1.0)
        ncart = (l + 1) * (l + 2) // 2
        for ic in range(nctr):
            shells.append((l, nprim, ao_loc[ib] + ic * ncart))
            centers.append(mol.bas_coord(ib))
            exponents.append(mol.bas_exp(ib))
            coefficients.append(coeffs[ic])
    return (np.array(shells, dtype=np.int32), np.array(centers, dtype=np.float64),
            np.concatenate(exponents), np.concatenate(coefficients))


def sgx_grid(mol, level=2):
    """The grid pyscf.sgx uses at this level, without its zero-weight padding.

    The same construction as tools/export_system.py, so for the systems in data/
    it gives grid.bin.
    """
    grids = sgx.SGX(mol).build(level=level).grids
    keep = grids.weights > 0
    return grids.coords[keep], grids.weights[keep]


def _array_module(dm):
    """cupy for a cupy array (or a list of them), numpy for anything else."""
    try:
        import cupy
    except ImportError:
        return np
    first = dm[0] if isinstance(dm, (list, tuple)) else dm
    return cupy if isinstance(first, cupy.ndarray) else np


def _address(array, nao):
    """Data pointer of a C-contiguous nao x nao float64 numpy or cupy array."""
    if array.shape != (nao, nao) or array.dtype != np.float64 or not array.flags.c_contiguous:
        raise ValueError(f"expected a C-contiguous {nao} x {nao} float64 array, got {array.shape} {array.dtype}")
    return array.ctypes.data if isinstance(array, np.ndarray) else array.data.ptr


class _Context:
    """One libsgx_gpu context (basis, grid and work arrays on the GPU); freed with the object."""

    def __init__(self, mol, coords, weights):
        shells, centers, exponents, coefficients = cartesian_shells(mol)
        grid = np.ascontiguousarray(np.column_stack([coords, weights]), dtype=np.float64)
        self.nao = mol.nao_cart()
        self.ngrid = len(weights)
        self._library = library()
        self._handle = ctypes.c_void_p()
        _check(self._library.sgx_create(self.nao, len(shells), shells, centers, len(exponents), exponents,
                                        coefficients, self.ngrid, grid, ctypes.byref(self._handle)))

    def __del__(self):
        handle = getattr(self, "_handle", None)  # absent if __init__ failed before it
        if handle:
            self._library.sgx_destroy(handle)

    def build_k(self, density, k):
        """k = K of density, both Cartesian nao x nao (numpy or cupy)."""
        times = StepTimes()
        _check(self._library.sgx_build_k(self._handle, self.nao, _address(density, self.nao),
                                         _address(k, self.nao), ctypes.byref(times)))
        return times

    def skipped_fraction(self):
        """Share of the step 3 tasks that density screening skipped in the last build_k."""
        fraction = ctypes.c_double()
        _check(self._library.sgx_skipped_fraction(self._handle, ctypes.byref(fraction)))
        return fraction.value


class KBuild(NamedTuple):
    """One K build of SGXGPU.get_k."""
    times: StepTimes
    density_max: float      # largest |element| of the Cartesian density matrix it was given
    density: object = None  # that matrix as a numpy array, with SGXGPU.keep_densities


class SGXGPU(lib.StreamObject):
    """Builds K for one molecule on one grid with libsgx_gpu.

    grids_level: the pyscf.sgx grid level (2 is PySCF's default and the level of data/).
    grid: (coords, weights) to use instead, e.g. data/<system>/grid.bin.
    Every K build appends a KBuild to k_builds; with keep_densities it holds the
    density matrix too, for skipped_fraction after a timed run.
    """

    def __init__(self, mol, grids_level=2, grid=None):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.grids_level = grids_level
        self.grid = grid
        self.keep_densities = False
        self.k_builds = []
        self._context = None
        self._cart2sph = None
        self._built_for = None

    def _molecule_key(self):
        """What the context depends on: geometry, basis and Cartesian or spherical functions."""
        mol = self.mol
        return mol._atm.tobytes(), mol._bas.tobytes(), mol._env.tobytes(), bool(mol.cart)

    def build(self):
        t0 = (logger.process_clock(), logger.perf_counter())
        coords, weights = self.grid if self.grid is not None else sgx_grid(self.mol, self.grids_level)
        self._context = _Context(self.mol, coords, weights)
        self._cart2sph = None if self.mol.cart else self.mol.cart2sph_coeff()
        self._built_for = self._molecule_key()
        self.k_builds = []
        logger.info(self, "sgX on the GPU: %d grid points, %d Cartesian basis functions",
                    self._context.ngrid, self._context.nao)
        logger.timer(self, "sgX GPU setup", *t0)
        return self

    def build_if_stale(self):
        """build() unless the context was built for the molecule as it is now (set_geom_ changes it in place)."""
        if self._context is None or self._built_for != self._molecule_key():
            self.build()
        return self

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._context = None
        self._cart2sph = None
        self._built_for = None
        return self

    def get_k(self, dm, hermi=1):
        """K of a density matrix or a stack of them; numpy in, numpy out, cupy in, cupy out."""
        if hermi != 1:
            raise NotImplementedError("libsgx_gpu symmetrizes K, so it takes symmetric density matrices only")
        self.build_if_stale()
        xp = _array_module(dm)
        dms = xp.asarray(dm)
        if xp.iscomplexobj(dms):
            raise NotImplementedError("libsgx_gpu takes real density matrices only")
        dms = dms.astype(np.float64, copy=False)
        shape = dms.shape
        dms = dms.reshape(-1, shape[-2], shape[-1])
        c = None if self._cart2sph is None else xp.asarray(self._cart2sph)
        vk = xp.empty_like(dms)
        for i, d in enumerate(dms):
            d_cart = xp.ascontiguousarray(d if c is None else c @ d @ c.T)
            k_cart = xp.empty_like(d_cart)
            if xp is not np:
                # libsgx_gpu works on the default stream; d_cart may still be in flight on cupy's.
                xp.cuda.get_current_stream().synchronize()
            times = self._context.build_k(d_cart, k_cart)
            # self.k_builds.append(times)  # py1
            density = (d_cart.get() if xp is not np else d_cart.copy()) if self.keep_densities else None
            self.k_builds.append(KBuild(times, float(abs(d_cart).max()), density))
            logger.debug(self, "sgX GPU K build %.1f ms, step 3 %.1f ms", times.total, times.contract_potential)
            vk[i] = k_cart if c is None else c.T @ k_cart @ c
        return vk.reshape(shape)

    def skipped_fraction(self, density):
        """Share of step 3's (grid block, shell pair) tasks that density screening skips for
        this Cartesian density matrix (a KBuild.density). Builds K again, outside any timing."""
        self.build_if_stale()
        density = np.ascontiguousarray(density, dtype=np.float64)
        self._context.build_k(density, np.empty_like(density))
        return self._context.skipped_fraction()


def _exchange_scale(mol, omega, lr_factor, sr_factor):
    """The factor on K of the full-range operator a caller asks for.

    PySCF passes no factors and scales K itself (dft.rks.get_veff). GPU4PySCF passes
    the hybrid fraction as lr_factor = sr_factor with omega 0
    (gpu4pyscf.scf.jk._check_rsh_factors).
    """
    if omega is None:
        omega = mol.omega
    factors = {f for f in (lr_factor, sr_factor) if f is not None}
    if omega != 0 or len(factors) > 1:
        raise NotImplementedError("libsgx_gpu computes full-range exchange only (omega = 0)")
    return factors.pop() if factors else 1


def _is_gpu4pyscf(mf):
    return any(cls.__module__.startswith("gpu4pyscf") for cls in type(mf).__mro__)


def sgx_gpu_fit(mf, grids_level=2, grid=None):
    """mf with its exchange matrix built by libsgx_gpu, as pyscf.sgx.sgx_fit does with pyscf.sgx.

    mf is a PySCF or GPU4PySCF SCF object; J and the XC potential stay with its class.
    grids_level and grid are those of SGXGPU.
    """
    with_sgx = SGXGPU(mf.mol, grids_level, grid)
    with_sgx.stdout = mf.stdout
    with_sgx.verbose = mf.verbose
    if isinstance(mf, _SGXGPUSCF):  # already fitted: a copy with the new K builder, as sgx_fit does
        mf = mf.copy()
        mf.with_sgx = with_sgx
        return mf
    return lib.set_class(_SGXGPUSCF(mf, with_sgx), (_SGXGPUSCF, mf.__class__))


class _SGXGPUSCF:
    """The class sgx_gpu_fit puts in front of the SCF class: K from with_sgx."""

    __name_mixin__ = "SGXGPU"
    # _keys = {"with_sgx"}  # py1
    _keys = {"with_sgx", "rebuild_nsteps"}

    def __init__(self, mf, with_sgx):
        self.__dict__.update(mf.__dict__)
        # No 4-index integrals in memory: PySCF builds J and K from mf._eri when it is set.
        self._eri = None
        self.with_sgx = with_sgx
        self._on_gpu4pyscf = _is_gpu4pyscf(mf)
        # Idea 6 (py2): SCF steps from one K build of the full density matrix to
        # the next; the steps in between build K(dm - dm_last) only. 1 builds every
        # K from the full matrix (py1), 0 only the first. 5 is pyscf.sgx's default.
        self.rebuild_nsteps = 5
        self._steps_since_full_k = 0

    def build(self, mol=None, **kwargs):
        if mol is not None and mol is not self.with_sgx.mol:
            self.with_sgx.reset(mol)
        self.with_sgx.build_if_stale()
        self._steps_since_full_k = 0
        return super().build(mol, **kwargs)

    def reset(self, mol=None):
        self.with_sgx.reset(mol)
        self._steps_since_full_k = 0
        return super().reset(mol)

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        if mol is None:
            mol = self.mol
        if dm is None:
            dm = self.make_rdm1()
        vj = self._class_j(mol, dm, hermi, omega) if with_j else None
        vk = self.get_k(mol, dm, hermi, omega) if with_k else None
        return vj, vk

    def get_j(self, mol=None, dm=None, hermi=1, omega=None):
        if mol is None:
            mol = self.mol
        if dm is None:
            dm = self.make_rdm1()
        if self._on_gpu4pyscf:
            # The J engine; with density fitting, get_jk(with_k=False), which is _class_j.
            return super().get_j(mol, dm, hermi, omega)
        return self._class_j(mol, dm, hermi, omega)

    def _class_j(self, mol, dm, hermi, omega):
        """J as the SCF class computes it, without coming back to get_j or get_jk of this class."""
        if self._on_gpu4pyscf or getattr(self, "with_df", None) is not None:
            return super().get_jk(mol, dm, hermi, True, False, omega)[0]
        # PySCF without density fitting: direct J from the SCF base class.
        # RHF.get_jk would store the 4-index integrals for a small molecule.
        return scf.hf.SCF.get_jk(self, mol, dm, hermi, True, False, omega)[0]

    def get_k(self, mol=None, dm=None, hermi=1, omega=None, lr_factor=None, sr_factor=None):
        if mol is None:
            mol = self.mol
        if dm is None:
            dm = self.make_rdm1()
        scale = _exchange_scale(mol, omega, lr_factor, sr_factor)
        vk = self.with_sgx.get_k(dm, hermi)
        return vk if scale == 1 else vk * scale

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        # py1: every K from the full density matrix, as the sgx_gpu driver builds it.
        # return super().get_veff(mol, dm, None, None, hermi)
        # Idea 6 (py2): given dm_last and vhf_last, the SCF class builds J and K of
        # dm - dm_last only and adds them to vhf_last (its direct-SCF path). The
        # change shrinks as the SCF converges, so density screening (ideas 2 and
        # 3) skips more of step 3 every step. What screening drops adds up from
        # step to step, so every rebuild_nsteps steps K starts again from the
        # full density matrix, as in pyscf.sgx (_SGXHF.get_veff). With
        # density-fitted J the SCF class always passes the full matrix (PySCF's
        # density_fit turns direct_scf off; GPU4PySCF's ignores dm_last).
        if dm_last is None or vhf_last is None or self._steps_since_full_k == 0:
            dm_last = vhf_last = None
            self._steps_since_full_k = 0
        veff = super().get_veff(mol, dm, dm_last, vhf_last, hermi)
        self._steps_since_full_k += 1
        if 0 < self.rebuild_nsteps <= self._steps_since_full_k:
            self._steps_since_full_k = 0
        return veff
