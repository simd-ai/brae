"""The energy conditions written on T (unit ENERGYT): fixedEnergy, gradientEnergy and mixedEnergy are he's conditions,
the types basicThermo::heBoundaryTypes gives he from T's (basicThermo.C:197-231). Written on T itself they are T's
patches, and the first energy assembly asks he's for its coefficients: he's condition evaluates T's patch (Tw.evaluate(),
fixedEnergyFvPatchScalarField.C:108, gradientEnergyFvPatchScalarField.C:109, mixedEnergyFvPatchScalarField.C:118), which
is the same type and evaluates T's patch again, itself, before anything is updated (fvPatchField.C:328): OpenFOAM recurses
until the stack is gone. MEASURED with local OpenFOAM v2412 on rhoSimpleFoam's fixture (2026-12-22): each of the three on
T's top wall ends the run with a segmentation fault (exit 139) at the first EEqn, after the first U solve, with no
message; gdb shows gradientEnergyFvPatchScalarField::updateCoeffs -> basicThermo::lookupThermo at the top of the stack.
brae built the three as their base classes (a fixedValue, a fixedGradient, a mixed) and ran a converged answer OpenFOAM
never gives; it refuses them by name on rhoSimpleFoam's T. rhoCentralFoam refuses them as types its T does not take.
Each row is one REFUSAL arm (row_gate.py): brae alone, on the case as OpenFOAM meshes it. rows.py reads TYPES here.
"""
import rows

SOLVERS = 'rhoSimpleFoam rhoCentralFoam'

ENTRY = {
    'fixedEnergy': 'type fixedEnergy; value uniform 330;',
    'gradientEnergy': 'type gradientEnergy; gradient uniform 100; value uniform 330;',
    'mixedEnergy': 'type mixedEnergy; refValue uniform 330; refGradient uniform 0; valueFraction uniform 0.5; '
                   'value uniform 330;',
}


def energy_on_t(typ):
    def b(fx, base):
        a = rows.arm('T_top', 'T', 'top', [('T', 'top', ENTRY[typ])], [])
        a['refused'] = r"T patch '?top'? is `%s`" % typ
        return [a]
    b.__doc__ = '%s written on T\'s top wall: OpenFOAM recurses through Tw.evaluate() and dies; brae refuses it' % typ
    return b


TYPES = {
    'fixedEnergy-T': ('any', energy_on_t('fixedEnergy'), SOLVERS, False),
    'gradientEnergy-T': ('any', energy_on_t('gradientEnergy'), SOLVERS, False),
    'mixedEnergy-T': ('any', energy_on_t('mixedEnergy'), SOLVERS, False),
}
