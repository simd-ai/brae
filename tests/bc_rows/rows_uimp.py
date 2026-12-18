"""Variant rows of `useImplicit true` where OpenFOAM's answer does not depend on it (unit UIMP): rows.py reads TYPES here
(unit_types). Every behaviour cited is OpenFOAM v2412's.

fvPatchFieldBase::readDict reads the flag (fvPatchFieldBase.C:106-110), but only a constructor that calls it, directly
or through its base's dictionary constructor, ever sees it; fvMatrix::checkImplicit then reads it on the patches of the
field a matrix SOLVES (fvMatrix.C:321-352). So two forms are inert in OpenFOAM, and brae runs them as OpenFOAM does:
  - a type whose constructor bypasses the dictionary (frozen_bc_guard.cuh, openFoamNeverReadsUseImplicit): arm
    <condition>_useImplicit on atmBoundaryLayerInletK (k), wallHeatTransfer (T), constantAlphaContactAngle (alpha),
    freestreamPressure (p, p_rgh), fixedJumpAMI (p, p_rgh), advective (U);
  - a field no matrix solves: nut (nutkWallFunction), rhoCentralFoam's p (plenumPressure; p = rho/psi,
    rhoCentralFoam.C:284-287).
Each row is the condition's own row (its fixture, arm and nearest wrong form) with `useImplicit true;` added to the
condition's entry, so the gate's premise and control still discriminate the condition, and the gate pins brae against
OpenFOAM's own run with the flag.

PREMISE, OpenFOAM with the flag against OpenFOAM without it (Arrhenius 6892426, the probe of each family): k on
atmBoundaryLayerInletK (pimpleFoam, interFoam) 0, T on wallHeatTransfer (rhoSimpleFoam, rhoCentralFoam) 0, alpha on
constantAlphaContactAngle (interFoam) 0, nut on nutkWallFunction (simpleFoam) 0, p on plenumPressure (rhoCentralFoam)
0, and no lduPrimitiveAssembly in any log. A row keeps its condition's restart arm: each code restarts from its own
write (OpenFOAM's carries the entry back on a type that reads it, fvPatchField.C:387-390; brae's does not, and the field
is unsolved either way).
Where OpenFOAM stops on the flag (a solved field's patch on a patch or wall polyPatch, or U when solved), brae stops
with OpenFOAM's message: tests/use_implicit_vs_openfoam.py.
"""
import rows


def flag(entry):
    return 'useImplicit true; ' + entry


def flagged(typ):
    """typ's own row, its first arm, with the flag on the condition's entry. Its wrong form is the row's own, without
    the flag: a wrong form whose type reads the flag (a fixedValue) would stop OpenFOAM on it"""
    def build(fx, base):
        closure, builder, solvers, restart = rows.unit_types()[typ]
        built = builder(fx, base)
        arms, extra = built if isinstance(built, tuple) else (built, {})
        a = dict(arms[0])
        on = (a['field'], a['patch'])
        a['name'] = a['name'] + '_useImplicit'
        a['edits'] = [(f, p, flag(e)) if (f, p) == on and isinstance(e, str) else (f, p, e) for f, p, e in a['edits']]
        return [a], extra
    build.__doc__ = ('%s with `useImplicit true` on its entry: OpenFOAM does not read the flag here (rows_uimp.py), '
                     'so the condition is gated as its own row, against OpenFOAM run with the flag' % typ)
    return build


# the last element: the condition's own row's restart (rows.unit_types()[type][3]; read at import it would recurse)
TYPES = {
    'atmBoundaryLayerInletK-useImplicit': ('ras', flagged('atmBoundaryLayerInletK'),
                                           'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'constantAlphaContactAngle-useImplicit': ('any', flagged('constantAlphaContactAngle'), 'interFoam', True),
    'freestreamPressure-useImplicit': ('any', flagged('freestreamPressure'), 'rhoSimpleFoam interFoam', False),
    'fixedJumpAMI-useImplicit': ('any', flagged('fixedJumpAMI'), 'simpleFoam interFoam', True),
    'advective-useImplicit': ('lam', flagged('advective'), 'interFoam', True),
    'wallHeatTransfer-useImplicit': ('any', flagged('wallHeatTransfer'), 'rhoSimpleFoam rhoCentralFoam', False),
    'nutkWallFunction-useImplicit': ('ras', flagged('nutkWallFunction'),
                                     'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'plenumPressure-useImplicit': ('any', flagged('plenumPressure'), 'rhoCentralFoam', True),
}
