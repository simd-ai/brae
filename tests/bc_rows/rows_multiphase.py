"""The interFoam multiphase conditions of U10 (Phase 2): the p_rgh conditions that turn a pressure into p_rgh at the
patch, the phase-fraction-blended hydrostatic outlet, the interstitial inlet, and the two contact angles whose angle
moves. rows.py reads TYPES here (unit_types). Every behaviour cited is OpenFOAM v2412's, under src/finiteVolume/fields/
fvPatchFields/derived/ and src/transportModels/twoPhaseProperties/.

WHERE EACH ACTS. A pressure condition goes on the outlet the water leaves by (prghTotalPressure: on the inlet, which it
drives, its p0 the water's level below the free surface and zero above, so the water enters under the dynamic head and
the air stands still). The interstitial inlet goes on the inlet with the phase fraction there held at 0.5. A contact
angle goes on the floor under a dam of water reaching x = 1 m, 0.6 H high, whose front runs along the floor within the
run: the contact line is on the patch from the first step (on rows.py's own 0.2 H layer the floor is wet everywhere and
the angle has no interface to act on).

THE WRONG FORMS (the user's decision D5, 2026-12-14): a p_rgh condition with its rho*gh term left out (fixedValue at p,
or totalPressure at p0), with its ghRef left out (alphaFixedPressure for prghPressure, the other way about; both rows
carry a constant/hRef so ghRef is not zero), and with its dynamic head left out (prghPressure at p0); the hydrostatic
outlet without its phase fraction (zeroGradient where the phase never fixes it); the interstitial inlet without its
division by the phase fraction; a moving contact angle frozen at its static angle (constantAlphaContactAngle at theta0,
or at thetaT0), one arm per `limit`, since the limit is four different evaluate() bodies
(alphaContactAngleTwoPhaseFvPatchScalarField.C:126-151). The variant row prghPermeableAlphaTotalPressure-alphaNone is
that condition with no `alpha`, whose valueFraction then stays the constructor's 0 (prghPermeableAlphaTotalPressure
FvPatchScalarField.C:74-76, :219-226): wrong form prghTotalPressure, the reading of `none` as a plain total pressure.

permeableAlphaPressureInletOutletVelocity-massFlux is rhoCentralFoam's: the condition on a mass flux, on a top pushed in
by a pressure above the stream's, where the sign of the flux it switches on is the push's and not rounding noise.
"""
import fixtures
import rows

HREF = 0.1


def href_file(h):
    """constant/hRef (readhRef.H, READ_IF_PRESENT): ghRef = g & (cmptMag(g)/mag(g))*hRef, -9.81*h with g (0 -9.81 0)
    (gh.H:2-7), so p_rgh = p - rho*((g & C) - ghRef) is zero in water at rest below a surface at height h"""
    return (fixtures.header('uniformDimensionedScalarField', 'hRef')
            + 'dimensions [0 1 0 0 0 0 0];\nvalue %r;\n' % h)


def piov():
    return 'type pressureInletOutletVelocity; value uniform (0 0 0);'


# ---------------------------------------------------------------------------------------------------------------------
# prghPressure: fixedValue p - rho_p*((g & Cf) - ghRef) at every updateCoeffs (prghPressureFvPatchScalarField.C:136-162);
# alphaFixedPressure: fixedValue p - rho_p*(g & Cf), no ghRef (alphaFixedPressureFvPatchScalarField.C:133-148). Both read
# rho's patch field as it stands, the mixture's

def b_prgh_pressure(fx, base):
    """p = 0 at the outlet the water layer leaves by: in the water p_rgh_b = rho_w*9.81*(y - hRef), so the layer
    drains as a free outfall. Wrong: fixedValue 0, the rho*gh term left out (p_rgh = p, which holds the layer at
    rest); and alphaFixedPressure at the same p, the ghRef left out"""
    e = [('p_rgh', 'outlet', 'type prghPressure; p uniform 0; value uniform 0;'),
         ('U', 'outlet', piov())]
    return ([rows.arm('p_rgh_outlet', 'p_rgh', 'outlet', e,
                      [('p_rgh', 'outlet', 'type fixedValue; value uniform 0;')]),
             rows.arm('p_rgh_outlet_ghRef', 'p_rgh', 'outlet', e,
                      [('p_rgh', 'outlet', 'type alphaFixedPressure; p uniform 0; value uniform 0;')])],
            {'constant': {'hRef': href_file(HREF)}})


def b_alpha_fixed_pressure(fx, base):
    """p = 0 at the outlet, p_rgh_b = -rho_p*(g & Cf) with no ghRef. Wrong: fixedValue 0, the rho*g term left out;
    and prghPressure at the same p, a ghRef taken where this condition has none"""
    e = [('p_rgh', 'outlet', 'type alphaFixedPressure; p uniform 0; value uniform 0;'),
         ('U', 'outlet', piov())]
    return ([rows.arm('p_rgh_outlet', 'p_rgh', 'outlet', e,
                      [('p_rgh', 'outlet', 'type fixedValue; value uniform 0;')]),
             rows.arm('p_rgh_outlet_ghRef', 'p_rgh', 'outlet', e,
                      [('p_rgh', 'outlet', 'type prghPressure; p uniform 0; value uniform 0;')])],
            {'constant': {'hRef': href_file(HREF)}})


# ---------------------------------------------------------------------------------------------------------------------
# prghTotalPressure: fixedValue p0 - 0.5*rho_p*neg(phi_p)*magSqr(U_p) - rho_p*((g & Cf) - ghRef) at every updateCoeffs
# (prghTotalPressureFvPatchScalarField.C:142-179)

LAYER = 0.2 * fixtures.H
# the water layer's p_rgh at rest (ghRef 0): rho_w*9.81*LAYER, and the head above it that drives the inflow
P_LAYER = 1000 * 9.81 * LAYER
P_DRIVE = 50.0


def inlet_water(centres):
    return 'type fixedValue; value %s;' % fixtures.nonuniform([1.0 if c[1] < LAYER else 0.0 for c in centres])


def p0_profile(centres):
    return [P_LAYER + P_DRIVE if c[1] < LAYER else 0.0 for c in centres]


def prgh_total(centres):
    p0 = fixtures.nonuniform(p0_profile(centres))
    return 'type prghTotalPressure; p0 %s; value %s;' % (p0, p0)


def prgh_static(centres):
    p0 = fixtures.nonuniform(p0_profile(centres))
    return 'type prghPressure; p %s; value %s;' % (p0, p0)


def total_plain(centres):
    p0 = fixtures.nonuniform(p0_profile(centres))
    return 'type totalPressure; p0 %s; value %s;' % (p0, p0)


def b_prgh_total_pressure(fx, base):
    """the inlet driven by a total pressure: water below the layer's height, its p0 the layer's p_rgh plus 50 Pa, the
    air above at p0 = 0, so the water enters under the dynamic head and the air stands. Wrong: prghPressure at the
    same p0, the dynamic head left out; and totalPressure at the same p0, the rho*gh term left out"""
    e = [('alpha.water', 'inlet', inlet_water),
         ('U', 'inlet', piov()),
         ('p_rgh', 'inlet', prgh_total)]
    return [rows.arm('p_rgh_inlet', 'p_rgh', 'inlet', e, [('p_rgh', 'inlet', prgh_static)]),
            rows.arm('p_rgh_inlet_gh', 'p_rgh', 'inlet', e, [('p_rgh', 'inlet', total_plain)])]


def b_prgh_permeable_alpha_none(fx, base):
    """prghPermeableAlphaTotalPressure with no `alpha`: its valueFraction stays the constructor's 0
    (prghPermeableAlphaTotalPressureFvPatchScalarField.C:74-76; .C:219-226 sets it only with a field named), so it is
    the flux-consistent gradient constrainPressure hands it, whatever the phase; U beside it the permeable outlet with
    no `alpha` either. Wrong: prghTotalPressure at the same p, `none` read as a plain total pressure"""
    e = [('p_rgh', 'outlet', 'type prghPermeableAlphaTotalPressure; p uniform 0; value uniform 0;'),
         ('U', 'outlet', 'type permeableAlphaPressureInletOutletVelocity; value uniform (0 0 0);')]
    return [rows.arm('p_rgh_outlet', 'p_rgh', 'outlet', e,
                     [('p_rgh', 'outlet', 'type prghTotalPressure; p0 uniform 0; value uniform 0;')])]


# ---------------------------------------------------------------------------------------------------------------------
# phaseHydrostaticPressure: mixed, valueFraction clamp(alpha_p, 0, 1), refValue pRefValue + rho*((g & Cf) -
# (g & pRefPoint)), refGrad 0, at every updateCoeffs (phaseHydrostaticPressureFvPatchScalarField.C:130-153)

def b_phase_hydrostatic(fx, base):
    """on the outlet the water layer leaves by: where the face is water the hydrostatic pressure of a surface at the
    layer's height is fixed, where it is air p_rgh is zeroGradient. Wrong: zeroGradient everywhere, the phase
    fraction's blend never fixing it"""
    e = [('p_rgh', 'outlet', 'type phaseHydrostaticPressure; phaseFraction alpha.water; rho 1000; pRefValue 0; '
                             'pRefPoint (%r %r %r); value uniform 0;' % (fixtures.L, LAYER, 0.5 * fixtures.D)),
         ('U', 'outlet', piov())]
    return [rows.arm('p_rgh_outlet', 'p_rgh', 'outlet', e, [('p_rgh', 'outlet', 'type zeroGradient;')])]


# ---------------------------------------------------------------------------------------------------------------------
# interstitialInletVelocity: fixedValue inletVelocity/alpha_p at every updateCoeffs, alpha the field its `alpha` names
# (interstitialInletVelocityFvPatchVectorField.C:131-142); the dictionary constructor reads `value` (:73)

def b_interstitial(fx, base):
    """the inlet with the phase fraction held at 0.5 there and inletVelocity the fixture's 0.2 m/s, so the face
    velocity is 0.4 m/s; its `value` the undivided velocity, which only createPhi's flux reads. Wrong: fixedValue at
    inletVelocity, the division left out"""
    u = rows.u_speed(fx)
    e = [('alpha.water', 'inlet', 'type fixedValue; value uniform 0.5;'),
         ('U', 'inlet', 'type interstitialInletVelocity; inletVelocity uniform (%r 0 0); alpha alpha.water; '
                        'value uniform (%r 0 0);' % (u, u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


# ---------------------------------------------------------------------------------------------------------------------
# the moving contact angles: alphaContactAngleTwoPhase's fixedGradient, whose gradient interfaceProperties'
# correctContactAngle sets from theta at every curvature pass (interfaceProperties.C:47-105), theta the class's own:
# theta0 + (thetaA - thetaR)*tanh(uwall/uTheta) (dynamicAlphaContactAngleFvPatchScalarField.C:117-146), a ramp in time
# (timeVaryingAlphaContactAngleFvPatchScalarField.C:104-128)

LIMITS = ('gradient', 'none', 'zeroGradient', 'alpha')
DAM = (-1, -1, 1.0, 0.6 * fixtures.H)


def b_dynamic_angle(fx, base):
    """on the floor under the dam's front: theta0 90, thetaA 120, thetaR 60, uTheta 0.05 m/s, the front's speed many
    times uTheta. One arm per limit. Wrong: constantAlphaContactAngle at theta0, the velocity left out"""
    arms = []
    for lim in LIMITS:
        e = [('alpha.water', 'bottom', 'type dynamicAlphaContactAngle; theta0 90; uTheta 0.05; thetaA 120; thetaR 60; '
                                       'limit %s; value uniform 0;' % lim)]
        w = [('alpha.water', 'bottom', 'type constantAlphaContactAngle; theta0 90; limit %s; value uniform 0;' % lim)]
        arms.append(rows.arm('alpha_bottom_' + lim, 'alpha.water', 'bottom', e, w))
    return arms, {'set_box': DAM}


def b_time_varying_angle(fx, base):
    """on the floor under the dam's front: 90 degrees to t0 = 0.05 s, ramped to 30 by te = 0.15 s, the run 0.2 s and its
    restart at 0.1 s, inside the ramp. One arm per limit. Wrong: constantAlphaContactAngle at thetaT0, the ramp left out"""
    arms = []
    for lim in LIMITS:
        e = [('alpha.water', 'bottom', 'type timeVaryingAlphaContactAngle; t0 0.05; thetaT0 90; te 0.15; thetaTe 30; '
                                       'limit %s; value uniform 0;' % lim)]
        w = [('alpha.water', 'bottom', 'type constantAlphaContactAngle; theta0 90; limit %s; value uniform 0;' % lim)]
        arms.append(rows.arm('alpha_bottom_' + lim, 'alpha.water', 'bottom', e, w))
    return arms, {'set_box': DAM}


def b_permeable_mass_flux(fx, base):
    """rhoCentralFoam's form of permeableAlphaPressureInletOutletVelocity (`alpha none`): on its MASS flux the refValue
    is (phi/(rho_b*magSf))*n (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C:142-147), the valueFraction
    neg(phi). The top opened and held at 1.2 bar over the 1 bar stream: the first step's phi there is exactly 0
    (valueFraction 0, U_b the cells'), and from the second on the push sets every face's sign (inflow, U_b the normal
    flux velocity, -6 to -9 m/s at step 200). rows.py's own row, the top at the stream's 1 bar, is a knife-edge for this
    condition: the stream runs along the top, phi there is rounding noise (|phi| <= 3.3e-16 at steps 3-5 of OpenFOAM's
    own run) whose sign takes a face between the cell's 600 m/s and 0, and OpenFOAM against itself with the start
    velocity moved by 1.7e-13 (relative) is 0.30 apart in U at step 200. Here the same OpenFOAM control moves U by
    5.7e-12. Wrong: zeroGradient"""
    e = rows.open_patch(base, fx, 'top', 'type permeableAlphaPressureInletOutletVelocity; value uniform (0 0 0);')
    e = [x for x in e if x[0] != 'p'] + [('p', 'top', 'type fixedValue; value uniform 120000;')]
    return [rows.arm('U_top', 'U', 'top', e, [('U', 'top', 'type zeroGradient;')], {'top': 'patch'})]


# Every row restarts: each condition's written entries are what the restart's constructor reads (p or p0, phaseFraction,
# rho, pRefValue, pRefPoint, inletVelocity, alpha, the contact angles' scalars and limit), and its written `value` is
# what stands until the first update -- the p_rgh assembly, the momentum assembly, or U.correctBoundaryConditions() at
# rhoCentralFoam.C:232 -- and what createPhi's flux and the first interpolations read before it.
TYPES = {
    'prghPressure': ('any', b_prgh_pressure, 'interFoam', True),
    'alphaFixedPressure': ('any', b_alpha_fixed_pressure, 'interFoam', True),
    'prghTotalPressure': ('any', b_prgh_total_pressure, 'interFoam', True),
    'prghPermeableAlphaTotalPressure-alphaNone': ('any', b_prgh_permeable_alpha_none, 'interFoam', True),
    'phaseHydrostaticPressure': ('any', b_phase_hydrostatic, 'interFoam', True),
    'interstitialInletVelocity': ('any', b_interstitial, 'interFoam', True),
    # ...and the gradient correctContactAngle set is the state a restart reads back
    # (alphaContactAngleTwoPhaseFvPatchScalarField.C:73-77), and the time-varying angle's ramp is the clock's
    'dynamicAlphaContactAngle': ('any', b_dynamic_angle, 'interFoam', True),
    'timeVaryingAlphaContactAngle': ('any', b_time_varying_angle, 'interFoam', True),
    'permeableAlphaPressureInletOutletVelocity-massFlux': ('any', b_permeable_mass_flux, 'rhoCentralFoam', True),
}
