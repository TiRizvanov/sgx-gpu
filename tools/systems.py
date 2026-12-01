"""Test systems shared by the export and baseline scripts.

A system name has the form <molecule>_<basis>, for example water16_631gs.
water<N> is N rigid water molecules on a cubic lattice with 3.1 Angstrom
spacing, filled in x, y, z order with z fastest. water16 is the cluster used
in the project proposal. The other molecules are read from tools/structures
(STRUCTURES).
"""

from pathlib import Path

from pyscf import gto

BASIS_TAGS = {
    "sto3g": "sto-3g",
    "631gs": "6-31g*",
    "ccpvdz": "cc-pvdz",
    "def2svp": "def2-svp",
}

# Water geometry in Angstrom (the PySCF example geometry).
WATER = [
    ("O", (0.0, 0.0, 0.1173)),
    ("H", (0.0, 0.7572, -0.4692)),
    ("H", (0.0, -0.7572, -0.4692)),
]
SPACING = 3.1

# Molecules from structure files: name -> (xyz file in tools/structures, charge).
STRUCTURES = {
    # The 10-residue protein chignolin (138 atoms), model 1 of the NMR ensemble
    # with the hydrogens as deposited: NH3+ N-terminus, Asp3, Glu5 and the
    # C-terminus deprotonated, so charge -2.
    "chignolin": ("chignolin_1uao.xyz", -2),
}
STRUCTURE_DIR = Path(__file__).resolve().parent / "structures"


def water_cluster(n):
    side = 1
    while side**3 < n:
        side += 1
    sites = [(ix, iy, iz) for ix in range(side) for iy in range(side) for iz in range(side)][:n]
    atoms = []
    for ix, iy, iz in sites:
        for symbol, (x, y, z) in WATER:
            atoms.append((symbol, (x + SPACING * ix, y + SPACING * iy, z + SPACING * iz)))
    return atoms


# py2:
# def parse_name(name):
#     """'water16_631gs' -> (16, '6-31g*')."""
#     molecule, _, tag = name.partition("_")
#     if not molecule.startswith("water") or tag not in BASIS_TAGS:
#         raise ValueError(f"unknown system '{name}': expected water<N>_<basis>, basis one of {sorted(BASIS_TAGS)}")
#     return int(molecule[len("water"):]), BASIS_TAGS[tag]
def parse_name(name):
    """'water16_631gs' -> ('water16', '6-31g*'), 'chignolin_631gs' -> ('chignolin', '6-31g*')."""
    molecule, _, tag = name.partition("_")
    is_water = molecule.startswith("water") and molecule[len("water"):].isdigit()
    if not (is_water or molecule in STRUCTURES) or tag not in BASIS_TAGS:
        raise ValueError(f"unknown system '{name}': expected water<N>_<basis> or <molecule>_<basis>, "
                         f"molecule one of {sorted(STRUCTURES)}, basis one of {sorted(BASIS_TAGS)}")
    return molecule, BASIS_TAGS[tag]


def read_xyz(path):
    """Atoms of an xyz file, in Angstrom."""
    lines = path.read_text().splitlines()
    natoms = int(lines[0])
    atoms = []
    for line in lines[2:2 + natoms]:
        symbol, x, y, z = line.split()
        atoms.append((symbol, (float(x), float(y), float(z))))
    return atoms


def build_molecule(name):
    # nwater, basis = parse_name(name)  # py2
    molecule, basis = parse_name(name)
    if molecule in STRUCTURES:
        filename, charge = STRUCTURES[molecule]
        atoms = read_xyz(STRUCTURE_DIR / filename)
    else:
        atoms, charge = water_cluster(int(molecule[len("water"):])), 0
    # cart=True: d shells have 6 Cartesian functions (xx, xy, xz, yy, yz, zz),
    # so no spherical transformation is needed anywhere in the C++ code.
    # return gto.M(atom=water_cluster(nwater), basis=basis, cart=True, unit="Angstrom", verbose=0)  # py2
    return gto.M(atom=atoms, charge=charge, basis=basis, cart=True, unit="Angstrom", verbose=0)
