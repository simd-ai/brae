"""fix3's rows (SIM-107 phase 2): atmNutkWallFunction's boundNut over a restart. rows.py reads TYPES here (unit_types).

The row is atmNutkWallFunction's nut_walls_unbounded arm turned round: boundNut true on every wall, with the z0 whose
law gives a negative wall nut (z0 uniform 1e-300, which OpenFOAM's tokenizer reads as 0, Scalar.C:104-109, so its
unbounded wall nut is exactly -nu), and the wrong form the same walls with boundNut false. The restart arm carries the
switch through brae's own write: OpenFOAM writes `boundNut 1;` only when it is true (atmNutkWallFunctionFvPatchScalarField
.C:115, writeEntryIfDifferent against false) and the dictionary's default is false (.C:160), so a writer that drops it,
or a reader that does not take `1`, restarts unbounded.
"""
import rows


def b_atm_nutk_bound_nut(fx, base):
    """atmNutkWallFunction with boundNut true where the law's wall nut is negative: max(nutw, 0)
    (atmNutkWallFunctionFvPatchScalarField.C:101-104), carried over a restart. Wrong: boundNut false, the wall nut left
    negative"""
    walls_ = rows.walls(fx)
    bounded = [('nut', p, 'type atmNutkWallFunction; z0 uniform 1e-300; boundNut true; value uniform 0;')
               for p in walls_]
    unbounded = [('nut', p, 'type atmNutkWallFunction; z0 uniform 1e-300; boundNut false; value uniform 0;')
                 for p in walls_]
    return [rows.arm('nut_walls_bounded', 'nut', walls_[0], bounded, unbounded)]


TYPES = {
    'atmNutkWallFunction-boundNut': ('ras', b_atm_nutk_bound_nut, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', True),
}
