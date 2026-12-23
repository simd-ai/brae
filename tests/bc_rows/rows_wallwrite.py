"""Conditions across a restart from each code's own write (unit WALLWRITE): entries a dictionary constructor requires, or
reads with a default the case overrode, which brae's field writer dropped, so a restart from brae's output stopped, or ran
another condition.

  rotatingWallVelocity-restart       rows.py's rotatingWallVelocity arm (the wall turning about the z axis, its velocity
                                     projected onto the wall; wrong: the axis reversed). The constructor requires origin,
                                     axis and omega (rotatingWallVelocityFvPatchVectorField.C:59-61), its write gives all
                                     three before the value (:140-147, omega as `omega constant <v>;`). brae wrote type
                                     and value alone: OpenFOAM stopped on brae's write ("Entry 'origin' not found"), brae
                                     too ("needs `origin`, a non-zero `axis` and `omega`")
  uniformNormalFixedValue-restart    rows.py's uniformNormalFixedValue arm. The constructor requires uniformValue
                                     (PatchFunction1::New, uniformNormalFixedValueFvPatchVectorField.C:57), its write gives
                                     it (:172-181, ConstantField's `constant v`). brae wrote type and value alone
  swirlFlowRateInletVelocity-thermoRhoRestart
                                     rows_smisc.py's swirlFlowRateInletVelocity-thermoRho arm (`rho thermo:rho`, rho
                                     relaxed so the registered rho is another field). OpenFOAM writes rho where it is not
                                     `rho` (swirlFlowRateInletVelocityFvPatchVectorField.C:208); brae dropped it, so its
                                     restart read the mass flux with `rho`

Each restarts both codes half way from their own write and compares the end. rows.py reads TYPES here (unit_types).
"""
import rows
import rows_smisc
import rows_vin

ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'rotatingWallVelocity-restart': ('any', rows.b_rotating_wall, ALL, True),
    'uniformNormalFixedValue-restart': ('any', rows.b_normal_fixed('uniformNormalFixedValue'), ALL, True),
    'swirlFlowRateInletVelocity-thermoRhoRestart': ('any', rows_smisc.with_thermo_rho(rows_vin.b_swirl_flow_rate),
                                                    'rhoSimpleFoam', True),
}
