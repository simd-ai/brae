"""rotatingWallVelocity across a restart (unit WALLWRITE): rotatingWallVelocityFvPatchVectorField's dictionary
constructor requires `origin`, `axis` and `omega` (rotatingWallVelocityFvPatchVectorField.C:59-61), and its write gives
all three before the value (:140-147, omega as its Function1 writes itself: `omega constant <v>;`). brae's field writer
wrote type and value alone, so a restart from brae's own output stopped in both codes: OpenFOAM with "Entry 'origin' not
found", brae with "needs `origin`, a non-zero `axis` and `omega`".

  rotatingWallVelocity-restart  rows.py's rotatingWallVelocity arm (the wall turning about the z axis, its velocity
                                projected onto the wall; wrong: the axis reversed), restarted half way from each code's
                                own write

rows.py reads TYPES here (unit_types).
"""
import rows

TYPES = {
    'rotatingWallVelocity-restart': ('any', rows.b_rotating_wall,
                                     'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
}
