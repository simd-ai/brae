"""Rows for conditions brae runs that had no row of their own (Phase 2, unit IMAP part 1): pressureInletOutletVelocity
on the four single-phase solvers and on interFoam (its fixture's own top), and
constantAlphaContactAngle on interFoam (rows_multiphase.py uses it only as the wrong form of the moving angles). rows.py
reads TYPES here (unit_types). Every behaviour cited is OpenFOAM v2412's, under src/finiteVolume/fields/fvPatchFields/
derived/ and src/transportModels/.
"""
import fixtures
import rows
import rows_multiphase


# ---------------------------------------------------------------------------------------------------------------------
# pressureInletOutletVelocity: directionMixed, refValue 0 (no tangentialVelocity, .C:93-96), refGrad 0, and
# valueFraction neg(phi)*(I - n n) at every updateCoeffs (pressureInletOutletVelocityFvPatchVectorField.C:170-184): on
# an outflow face every component is zeroGradient, on an inflow face the two tangential components are fixed at zero
# and the normal one is zeroGradient, so the pressure sets the inflow's speed

def top_level(fx):
    """the pressure level of the fixture's outlet (incompressible kinematic 0, the compressible fixtures 1 bar)"""
    return 0.0 if fx['fluid'] == 'incompressible' else 100000.0


def top_swing(fx):
    """half the pressure difference along the opened top: the inlet's dynamic head (kinematic, or at rho 1.16), a fifth
    of the stream's pressure at Mach 1.7 (at a tenth, 2 of the top's 40 faces took the flow in at step 200)"""
    u = rows.u_speed(fx)
    if fx['fluid'] == 'incompressible':
        return 0.5 * u * u
    if fx['fluid'] == 'compressible':
        return 0.5 * 1.16 * u * u
    return 20000.0


def top_pressure(fx):
    """p along the opened top, falling linearly from level + swing over the inlet to level - swing over the outlet:
    above the channel's own pressure at the upstream end, so the flow comes in there, and below it at the downstream
    end, so it leaves there"""
    lv = top_level(fx)
    sw = top_swing(fx)

    def entry(centres):
        p = fixtures.nonuniform([lv + sw * (1.0 - 2.0 * c[0] / fixtures.L) for c in centres])
        return 'type fixedValue; value %s;' % p
    return entry


def b_piov(fx, base):
    """the top opened (a patch) with p fixed along it, falling from above the channel's pressure at the inlet end to
    below it at the outlet end, so the flow comes in through some of the top's faces and leaves through others: both of
    the condition's branches act (interFoam: the fixture's own top, the atmosphere under a total pressure). Wrong form:
    inletOutlet with a zero inletValue, which on an inflow face fixes the normal component too, where
    pressureInletOutletVelocity leaves it zeroGradient"""
    u_entry = 'type pressureInletOutletVelocity; value uniform (0 0 0);'
    w = [('U', 'top', 'type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);')]
    # the variant tangentialVelocity (.C:86-92): the inflow's tangential components fixed at the entry's, refValue
    # tv - n*(n & tv) formed once at construction (:130-136), where without it they are fixed at zero (:93-96). Half the
    # inlet's speed along the channel. Wrong: the key's default, no entry. MEASURED on simpleFoam (local OpenFOAM
    # v2412): premise 1.955e+00 (k internal); OpenFOAM against itself with the tangential velocity moved by 1e-12
    # (relative) 1.6e-12, and at 0.55 of the inlet's speed (nearby) 1.5e-01
    tv = 'type pressureInletOutletVelocity; tangentialVelocity uniform (%r 0 0); value uniform (0 0 0);' % (
        0.5 * rows.u_speed(fx))
    if fx['fluid'] == 'twoPhase':
        return [rows.arm('U_top', 'U', 'top', [('U', 'top', u_entry)], w),
                rows.arm('U_top_tangential', 'U', 'top', [('U', 'top', tv)], [('U', 'top', u_entry)])]
    e = rows.freestream_top(fx, base, u_entry, top_pressure(fx))
    et = rows.freestream_top(fx, base, tv, top_pressure(fx))
    return [rows.arm('U_top', 'U', 'top', e, w, {'top': 'patch'}),
            rows.arm('U_top_tangential', 'U', 'top', et, [('U', 'top', u_entry)], {'top': 'patch'})]


# ---------------------------------------------------------------------------------------------------------------------
# constantAlphaContactAngle: alphaContactAngleTwoPhase's fixedGradient with theta = theta0 on every face
# (constantAlphaContactAngleFvPatchScalarField.C:103-111). interfaceProperties::correctContactAngle turns the wall's
# interface normal to that angle and sets the gradient from it at every curvature pass (interfaceProperties.C:47-105);
# `limit` is mandatory and picks one of four evaluate() bodies (alphaContactAngleTwoPhaseFvPatchScalarField.C:71,
# :126-151)

def b_constant_angle(fx, base):
    """on the floor under the dam of rows_multiphase.py, whose front runs along the floor within the run: theta0 45
    degrees, so the wall pulls the contact line ahead where 90 would leave the interface square to it. One arm per
    limit. Wrong: zeroGradient, the condition's normal correction and gradient left out"""
    arms = []
    for lim in rows_multiphase.LIMITS:
        e = [('alpha.water', 'bottom', 'type constantAlphaContactAngle; theta0 45; limit %s; value uniform 0;' % lim)]
        w = [('alpha.water', 'bottom', 'type zeroGradient;')]
        arms.append(rows.arm('alpha_bottom_' + lim, 'alpha.water', 'bottom', e, w))
    return arms, {'set_box': rows_multiphase.DAM}


TYPES = {
    # restart: the condition keeps no state, but it writes its tangentialVelocity (pressureInletOutletVelocity
    # FvPatchVectorField.C:187-199) and a restart builds the refValue again from that write (:86-92), so a write that
    # left it out would restart the inflow's tangential velocity at zero
    'pressureInletOutletVelocity': ('any', b_piov, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                                    True),
    # the gradient correctContactAngle set is the state a restart reads back
    # (alphaContactAngleTwoPhaseFvPatchScalarField.C:73-77), as for the moving angles of rows_multiphase.py
    'constantAlphaContactAngle': ('any', b_constant_angle, 'interFoam', True),
}
