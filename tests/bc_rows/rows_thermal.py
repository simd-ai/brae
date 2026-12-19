"""Rows of the thermal and compressible-flow conditions (Phase 2, unit U09) on rhoSimpleFoam and rhoCentralFoam: rows.py
reads TYPES here (unit_types). Every behaviour cited is OpenFOAM v2412's: src/thermoTools/derivedFvPatchFields/<type>/ for
the wall-heat conditions and outletMachNumberPressure, src/finiteVolume/fields/fvPatchFields/derived/<type>/ for the total
temperatures and supersonicFreestream.

The wall-heat conditions are mixed conditions on T whose coefficients take kappa from the turbulence model
(temperatureCoupledBase.C:268-282, kappaEff(patchi) = Cp*(alpha_b + alphat_b), heThermo.C:847-864) at every update, so
each arm's wall moves the fixture's T measurably: the fixture's walls are a fixed 350 K over a 300 K inflow, and every
condition below puts another wall temperature or another heat flux there. The scale of each arm is the fixture's: the
subsonic fixture's wall diffusivity is the RAS model's (alphat from the wall function), the supersonic fixture's the
laminar one of its mu 0.5 (kappa = Cp mu/Pr = 718 W/m/K), so a coefficient that moves one barely moves the other.
"""
import fixtures
import rows


def sup(fx):
    return fx['fluid'] == 'supersonic'


# ---------------------------------------------------------------------------------------------------------------------
# externalWallHeatFluxTemperature: the three modes and the coefficient mode's layers and radiation
# (externalWallHeatFluxTemperatureFvPatchScalarField.C:302-458). The row of rows.py holds the flux mode; these arms the
# other two and the coefficient mode's optional entries.

def ewhf(entries, kappa='kappaMethod fluidThermo;'):
    return 'type externalWallHeatFluxTemperature; %s %s value uniform 350;' % (kappa, entries)


def kappa_function(fx):
    """temperatureCoupledBase's kappaMethod function (temperatureCoupledBase.C:169-182, :397-402): kappa the kappaValue
    PatchFunction1 in place of the thermo's. A quarter of the wall's kappaEff or so on each fixture: the supersonic
    fixture's laminar kappa is 718 W/m/K, the subsonic one's a few W/m/K with the wall function's alphat"""
    return 'kappaMethod function; kappaValue constant %r; alphaValue constant 1;' % (200.0 if sup(fx) else 0.5)


def b_ewhf_modes(fx, base):
    """power: refGrad = (Q/sum(magSf))/kappa (:328-338). Wrong: the power read as a flux, Q not divided by the patch's
    area. coefficient: refValue Ta, valueFraction hp/(hp + kappa deltaCoeffs) (:350-452). Wrong: fixedValue at Ta, the
    wall's resistance left out. layers: the solid layers' resistance l/kappa summed into hp (:358-369, :424). Wrong: the
    same coefficient without them. emissivity: the radiative coefficient eSig((Ta^3 + Ts^3) + Ta Ts (Ta + Ts)) added to
    h, iterated on the layers' surface temperature (:374-422). Wrong: the same without it"""
    p = 'top'
    area = fixtures.L * fixtures.D
    if sup(fx):
        q_power = 2.0e5 * area
        h = 2.0e4
        layers = 'thicknessLayers (1e-05 2e-05); kappaLayers (1 2);'
    else:
        q_power = 2.0e3 * area
        h = 500.0
        layers = 'thicknessLayers (0.0002 0.0004); kappaLayers (1 2);'
    coeff = 'mode coefficient; h uniform %r; Ta constant 400;' % h
    # the radiative coefficient is ~12 W/m2/K at 400 K: beside the supersonic fixture's h it moved the wall by 4.1e-06
    # (local premise), so that arm radiates from 1500 K through h 1000
    radiating = 'mode coefficient; h uniform 1000; Ta constant 1500;' if sup(fx) else coeff
    return [
        rows.arm('T_top_power', 'T', p,
                 [('T', p, ewhf('mode power; Q constant %r;' % q_power))],
                 [('T', p, ewhf('mode flux; q uniform %r;' % q_power))]),
        rows.arm('T_top_coefficient', 'T', p,
                 [('T', p, ewhf(coeff))],
                 [('T', p, 'type fixedValue; value uniform 400;')]),
        rows.arm('T_top_layers', 'T', p,
                 [('T', p, ewhf(coeff + ' ' + layers))],
                 [('T', p, ewhf(coeff))]),
        rows.arm('T_top_emissivity', 'T', p,
                 [('T', p, ewhf(radiating + ' ' + layers + ' emissivity 0.8;'))],
                 [('T', p, ewhf(radiating + ' ' + layers))]),
    ]


def b_ewhf_relaxation(fx, base):
    """relaxation: each update's refValue and valueFraction lerped from the last update's (:311-312, :455-456), in every
    mode, from the constructor's refValue (the value), valueFraction 1 (:151-162). The coefficient mode writes it below 1
    (:498-506) beside refValue, refGradient and valueFraction (:532-535), which a restart reads back (:151-162,
    mixedFvPatchField.C:34-80); the other modes do not write it, so their restart runs at relaxation 1. Wrong:
    relaxation 1"""
    p = 'top'
    h = 2.0e4 if sup(fx) else 500.0
    q = 2.0e5 if sup(fx) else 2.0e3
    coeff = 'mode coefficient; h uniform %r; Ta constant 400;' % h
    flux = 'mode flux; q uniform %r;' % q
    return [
        rows.arm('T_top_coefficient', 'T', p, [('T', p, ewhf(coeff + ' relaxation 0.2;'))], [('T', p, ewhf(coeff))]),
        rows.arm('T_top_flux', 'T', p, [('T', p, ewhf(flux + ' relaxation 0.2;'))], [('T', p, ewhf(flux))]),
    ]


def b_ewhf_flux(fx, base):
    """a heat flux into the gas through the wall, kappa from the thermo (externalWallHeatFluxTemperature
    FvPatchScalarField.C:339-349). The subsonic fixture's flux: 2 kW/m2, the supersonic one's 200 kW/m2 (rows.py's
    row). Wrong: zeroGradient, the flux left out"""
    p = 'top'
    q = 2.0e5 if sup(fx) else 2.0e3
    return [rows.arm('T_top', 'T', p, [('T', p, ewhf('mode flux; q uniform %r;' % q))], [('T', p, 'type zeroGradient;')])]


def b_ewhf_kappa_function(fx, base):
    """the flux mode with kappa a kappaValue of the case's (refGrad = q/kappa, :339-349). Wrong: the same flux with the
    thermo's kappaEff"""
    p = 'top'
    q = 2.0e5 if sup(fx) else 2.0e3
    flux = 'mode flux; q uniform %r;' % q
    return [rows.arm('T_top', 'T', p, [('T', p, ewhf(flux, kappa_function(fx)))], [('T', p, ewhf(flux))])]


# ---------------------------------------------------------------------------------------------------------------------
# wallHeatTransfer: mixed, refValue Tinf, valueFraction 1/(1 + kappaEff deltaCoeffs/alphaWall) at every update
# (wallHeatTransferFvPatchScalarField.C:139-166)

def b_wall_heat_transfer(fx, base):
    """the wall's outside at 400 K through a heat-transfer coefficient. Wrong: fixedValue at Tinf, the coefficient
    left out"""
    p = 'top'
    h = 2.0e4 if sup(fx) else 500.0
    return [rows.arm('T_top', 'T', p,
                     [('T', p, 'type wallHeatTransfer; Tinf uniform 400; alphaWall uniform %r; value uniform 350;' % h)],
                     [('T', p, 'type fixedValue; value uniform 400;')])]


# ---------------------------------------------------------------------------------------------------------------------
# lumpedMassWallTemperature: the wall a lumped mass whose temperature moves by the heat it gives the gas, once a time
# step (lumpedMassWallTemperatureFvPatchScalarField.C:153-212). State: the patch's own value, written and read back as
# `value` (:87-90)

def b_lumped_mass(fx, base):
    """the heated wall a mass that cools as it heats the gas, Tp -= Q deltaT/(mass Cp). Wrong: fixedValue at its
    start, the mass's temperature never moved"""
    p = 'top'
    mc = 'Cp 1000; mass 0.1;' if sup(fx) else 'Cp 100; mass 1;'
    # kappaMethod function has no arm: OpenFOAM v2412 stops at its first update ("Attempted non-const reference to const
    # object", tkappa.ref() on the tmp the PatchFunction1 returns, :166-168; local premise, both solvers), and brae
    # refuses it by name (thermal_patch_fields.cuh)
    return [rows.arm('T_top', 'T', p,
                     [('T', p, 'type lumpedMassWallTemperature; kappaMethod fluidThermo; %s value uniform 350;' % mc)],
                     [('T', p, 'type fixedValue; value uniform 350;')])]


# ---------------------------------------------------------------------------------------------------------------------
# totalFlowRateAdvectiveDiffusive: mixed, refValue massFluxFraction, valueFraction 1/(1 + alphaEff deltaCoeffs magSf/
# |phi|) (totalFlowRateAdvectiveDiffusiveFvPatchScalarField.C:145-190), here on T at the inlet

def b_total_flow_rate_ad(fx, base):
    """T at the inlet held at 320 by advection against the diffusion out of the domain. Wrong: fixedValue at 320,
    the diffusive share left out"""
    return [rows.arm('T_inlet', 'T', 'inlet',
                     [('T', 'inlet', 'type totalFlowRateAdvectiveDiffusive; massFluxFraction 320; value uniform 300;')],
                     [('T', 'inlet', 'type fixedValue; value uniform 320;')])]


# ---------------------------------------------------------------------------------------------------------------------
# the total temperatures: T0/(1 + 0.5 psi_b (gamma - 1)/gamma neg(phi) |U_b|^2) at every update
# (totalTemperatureFvPatchScalarField.C:146-170, inletOutletTotalTemperatureFvPatchScalarField.C:159-182). On the
# supersonic fixture's inlet the static temperature is 300 K under a total of 362.7 K

def t0(fx):
    return 362.7 if sup(fx) else 310.0


def b_total_temperature(fx, base):
    """T at the inlet from a total temperature. Wrong: fixedValue at T0, the dynamic part left out"""
    v = t0(fx)
    return [rows.arm('T_inlet', 'T', 'inlet',
                     [('T', 'inlet', 'type totalTemperature; T0 uniform %r; gamma 1.4; value uniform %r;' % (v, v))],
                     [('T', 'inlet', 'type fixedValue; value uniform %r;' % v)])]


def b_inlet_outlet_total_temperature(fx, base):
    """T at the inlet from a total temperature on inflow, zeroGradient on outflow. Wrong: inletOutlet at T0, the
    dynamic part left out"""
    v = t0(fx)
    return [rows.arm('T_inlet', 'T', 'inlet',
                     [('T', 'inlet', 'type inletOutletTotalTemperature; T0 uniform %r; gamma 1.4; value uniform %r;'
                       % (v, v))],
                     [('T', 'inlet', 'type inletOutlet; inletValue uniform %r; value uniform %r;' % (v, v))])]


# ---------------------------------------------------------------------------------------------------------------------
# outletMachNumberPressure: p at the outlet from the patch's mean Mach number, p.oldTime()'s and U's patch values
# (outletMachNumberPressureFvPatchScalarField.C:142-242)

def b_outlet_mach(fx, base):
    """choked: p = ptot/(1 + (gamma-1)/2 M^2)^(gamma/(gamma-1)) at a given M; not choked: M from pBack/ptot and the
    throat's c1 A1. Wrong: fixedValue at the outlet's level"""
    lvl = '100000'
    area = fixtures.H * fixtures.D
    e = 'type outletMachNumberPressure; %s value uniform ' + lvl + ';'
    w = [('p', 'outlet', 'type fixedValue; value uniform %s;' % lvl)]
    if not sup(fx):
        choked = 'choked true; M 0.05; pBack 100000;'
        free = 'choked false; pBack 99000; c1 1; A1 %r;' % (0.5 * area)
        return [rows.arm('p_outlet_choked', 'p', 'outlet', [('p', 'outlet', e % choked)], w),
                rows.arm('p_outlet_unchoked', 'p', 'outlet', [('p', 'outlet', e % free)], w)]
    # the supersonic outflow's own Mach number is 1.73 at the start and 1.53 at the end (the walls' layers): p_b is the
    # last step's times ((1 + (gamma-1)/2 Mb^2)/(1 + (gamma-1)/2 M^2))^(gamma/(gamma-1)) at every step, 1.2 at M 1.5,
    # and OpenFOAM's run stopped on a negative temperature at step 7 (local premise). relax 0.95 keeps 0.95 of the last
    # step's p_b (:236) and M 1.6 sits inside the run's range
    choked = rows.arm('p_outlet_choked', 'p', 'outlet', [('p', 'outlet', e % 'choked true; M 1.6; pBack 100000; relax 0.95;')], w)
    # not choked is the subsonic outlet (outletMachNumberPressureFvPatchScalarField.H:30-40): on the supersonic stream
    # every pBack tried (3e4, 3e5, 4.1e5, 4.5e5) put NaN in OpenFOAM's run by step 70 (local premise). The arm makes the
    # channel subsonic, 200 m/s (Mach 0.58) from inlet to outlet with p free at the inlet; pBack 1e5 under ptot 1.25e5 is
    # r 0.8, where M = A1/(c1 area) sqrt(5 (r^(1/0.7) - r^(1.2/0.7))) falls as r rises, 0.47 at A1 the outlet's area
    u = 200.0
    sub = [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u), ('p', 'inlet', 'type zeroGradient;')]
    free = rows.arm('p_outlet_unchoked', 'p', 'outlet',
                    sub + [('p', 'outlet', e % ('choked false; pBack 100000; c1 1; A1 %r;' % area))],
                    sub + w)
    free['internal'] = {'U': 'uniform (%r 0 0)' % u}
    return [choked, free]


# ---------------------------------------------------------------------------------------------------------------------
# supersonicFreestream: U on the top made a far field, turned by a Prandtl-Meyer expansion or an oblique wave from the
# free stream's direction (supersonicFreestreamFvPatchVectorField.C:155-285)

def b_supersonic_freestream(fx, base):
    """the top a supersonic far field at the inflow's state. Wrong: slip, the turning left out (at p_b = pInf the
    condition is the slip's projection)"""
    p = 'top'
    u = 600.0
    # rhoSimpleFoam's fixture starts p at 100000: pInf there puts pp == pInf on the first update, the edge of the
    # `pp >= pInf_` branch (supersonicFreestreamFvPatchVectorField.C:222), where OpenFOAM against itself with pInf moved
    # by 1e-12 gave 3.086e-06 (k). 100100 leaves the edge: premise 3.904e-04, OpenFOAM against itself 1.0e-12 (pInf)
    # and 3.5e-13 (UInf), brae 1.989e-13 (job 6808106). rhoCentralFoam's supersonic fixture keeps 100000 (1.2e-12)
    p_inf = 100100 if fx['fluid'] == 'compressible' else 100000
    e = rows.open_patch(base, fx, p, 'type supersonicFreestream; UInf (%r 0 0); pInf %r; TInf 300; gamma 1.4; '
                                     'value uniform (%r 0 0);' % (u, p_inf, rows.u_speed(fx)))
    return [rows.arm('U_top', 'U', p, e, [('U', p, 'type slip;')], {p: 'patch'})]


# ---------------------------------------------------------------------------------------------------------------------
# convectiveHeatTransfer: a fixedValue whose updateCoeffs sets a flat-plate heat-transfer coefficient
# (convectiveHeatTransferFvPatchScalarField.C:106-158). It acts where a solver evaluates the field it is put on; of the
# fields these solvers read only alphat's patches are evaluated with a compressible turbulence model (correctNut's
# alphat_.correctBoundaryConditions()), so the row puts it on alphat

def b_convective_heat_transfer(fx, base):
    """alphat on the heated wall a flat-plate coefficient over a 2 m plate. Wrong: the fixture's alphatWallFunction"""
    p = 'top'
    return [rows.arm('alphat_top', 'alphat', p,
                     [('alphat', p, 'type convectiveHeatTransfer; L 2; value uniform 0;')],
                     [('alphat', p, 'type compressible::alphatWallFunction; value uniform 0;')])]


# ---------------------------------------------------------------------------------------------------------------------
# maxwellSlipU's thermal creep on rhoSimpleFoam (maxwellSlipUFvPatchVectorField.C:170-180): the row of rows.py holds the
# slip with thermalCreep off. Its curvature term reads tauMC, which only rhoCentralFoam registers: OpenFOAM's rhoSimpleFoam
# stops at the patch's first update ("failed lookup of tauMC", local run), so curvature has no arm here

def b_maxwell_creep(fx, base):
    """the rarefied wall's slip with the thermal creep along the wall's temperature gradient, refValue -= 3 nu/(4 T_b)
    (I - nn) & grad(T)_b. Wrong: the same slip without it (OpenFOAM's U 1.5e-03 apart on the wall, 1.6e-04 inside, at
    iteration 20; local premise)"""
    p = rows.wall(fx)
    e = ('type maxwellSlipU; accommodationCoeff 1; Uwall uniform (0 0 0); thermalCreep %s; curvature off; '
         'value uniform (0 0 0);')
    arms = rows.rarefied(base, fx, [rows.arm('U_' + p, 'U', p, [('U', p, e % 'on')], [('U', p, e % 'off')])])
    # the rarefied-gas conditions are built with rhoCentralFoam, librhoCentralFoam (rows.py's own rarefied rows load it
    # by their type's name)
    return arms, {'libs': ['rhoCentralFoam']}


TYPES = {
    'externalWallHeatFluxTemperature-modes': ('any', b_ewhf_modes, 'rhoSimpleFoam rhoCentralFoam', False),
    'externalWallHeatFluxTemperature-flux': ('any', b_ewhf_flux, 'rhoSimpleFoam', False),
    'externalWallHeatFluxTemperature-relaxation': ('any', b_ewhf_relaxation, 'rhoSimpleFoam rhoCentralFoam', True),
    'externalWallHeatFluxTemperature-kappaFunction': ('any', b_ewhf_kappa_function, 'rhoSimpleFoam rhoCentralFoam', False),
    'wallHeatTransfer': ('any', b_wall_heat_transfer, 'rhoSimpleFoam rhoCentralFoam', False),
    'lumpedMassWallTemperature': ('any', b_lumped_mass, 'rhoSimpleFoam rhoCentralFoam', True),
    'totalFlowRateAdvectiveDiffusive': ('any', b_total_flow_rate_ad, 'rhoSimpleFoam rhoCentralFoam', False),
    'totalTemperature': ('any', b_total_temperature, 'rhoSimpleFoam', False),
    'inletOutletTotalTemperature': ('any', b_inlet_outlet_total_temperature, 'rhoSimpleFoam rhoCentralFoam', False),
    'outletMachNumberPressure': ('any', b_outlet_mach, 'rhoSimpleFoam rhoCentralFoam', True),
    'supersonicFreestream': ('any', b_supersonic_freestream, 'rhoSimpleFoam rhoCentralFoam', False),
    'convectiveHeatTransfer': ('ras', b_convective_heat_transfer, 'rhoSimpleFoam rhoCentralFoam', False),
    'maxwellSlipU-thermalCreep': ('lam', b_maxwell_creep, 'rhoSimpleFoam', False),
}
