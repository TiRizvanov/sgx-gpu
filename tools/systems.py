"""Test systems shared by the export and baseline scripts.

A system name has the form water<N>_<basis>, for example water16_631gs.
water<N> is N rigid water molecules on a cubic lattice with 3.1 Angstrom
spacing, filled in x, y, z order with z fastest. water16 is the cluster used
in the project proposal.
"""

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


def parse_name(name):
    """'water16_631gs' -> (16, '6-31g*')."""
    molecule, _, tag = name.partition("_")
    if not molecule.startswith("water") or tag not in BASIS_TAGS:
        raise ValueError(f"unknown system '{name}': expected water<N>_<basis>, basis one of {sorted(BASIS_TAGS)}")
    return int(molecule[len("water"):]), BASIS_TAGS[tag]


def build_molecule(name):
    nwater, basis = parse_name(name)
    # cart=True: d shells have 6 Cartesian functions (xx, xy, xz, yy, yz, zz),
    # so no spherical transformation is needed anywhere in the C++ code.
    return gto.M(atom=water_cluster(nwater), basis=basis, cart=True, unit="Angstrom", verbose=0)
