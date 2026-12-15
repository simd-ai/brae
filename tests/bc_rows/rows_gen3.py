"""Rows of the gen3 unit (Phase 2): rows.py reads TYPES here (unit_types). Every behaviour cited is OpenFOAM v2412's
(src/finiteVolume/fields/fvPatchFields/basic/directionMixed/directionMixedFvPatchField.C unless another file is named).
"""
import rows


# ---------------------------------------------------------------------------------------------------------------------
# directionMixed on the outlet, its fixed component NOT the patch normal: valueFraction (0 0 0 1 0 0) holds the transverse
# velocity at refValue's 0 and leaves the normal one zero-gradient. rows_gen.py's directionMixed row fixes the inlet's
# normal component, so a fault that only moves the tangential components of HbyA's patch value carries no flux there.
# Here the normal component is the free one: constrainHbyA takes U's patch value on every component of a non-assignable
# patch (constrainHbyA.C:56-69; directionMixedFvPatchField.H:133), U_c on the normal one, where HbyA's own would be
# HbyA_c, and phiHbyA carries the difference through the outlet

def b_direction_mixed_outlet(fx, base):
    """U on the outlet with its y component held at 0 (valueFraction (0 0 0 1 0 0)), x and z zero-gradient. Wrong:
    zeroGradient, the transverse component left free"""
    u = rows.u_speed(fx)
    return [rows.arm('U_outlet', 'U', 'outlet',
                     [('U', 'outlet', 'type directionMixed; refValue uniform (0 0 0); refGradient uniform (0 0 0); '
                                      'valueFraction uniform (0 0 0 1 0 0); value uniform (%r 0 0);' % u)],
                     [('U', 'outlet', 'type zeroGradient;')])]


TYPES = {
    'directionMixed-outlet': ('any', b_direction_mixed_outlet, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
}
