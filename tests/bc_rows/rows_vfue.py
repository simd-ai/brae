"""Variant rows of rhoCentralFoam's kappaMethod lookup of its energy fields, e, rhoE and rhoE_0 (Phase 2, item (f), unit
VFUE): rows.py reads TYPES here (unit_types). Every behaviour cited is OpenFOAM v2412's.

  <type>-kappaLookupEnergy     temperatureCoupledBase's kappaMethod lookup (temperatureCoupledBase.C:355-364) of e, rhoE
                               and rhoE_0: kappa the field's patch values as the registry holds them when the condition
                               updates, inside :265's e.correctBoundaryConditions() and at the e matrix's construction
                               (rhoCentralFoam.C:264-279). e: what a patch last held where :265's pass has not reached it
                               (mixedEnergy ignores :264's assignment, mixedFvPatchField.H:303-305), mixedEnergy's evaluate
                               where it has, :265-266's at the matrix; rhoE: :281's of the step before at :265, :267's at
                               the matrix; rhoE_0: the copy :257 stored, at both. Wrong: kappaMethod fluidThermo
  <type>-kappaLookupEnergyInviscid
                               the same on the inviscid step (transport mu 0, createFieldRefs.H:5-8: no e matrix): :265
                               alone, e_b and rhoE_b as :265-267 of the step before left them

THE ENERGY REFERENCE. Every row here runs the fixture's gas with hConst's `Tref 0` (hConstThermo.C:40): Es = Cp T - p/rho
= Cv T, 2.2e5 to 3.8e5 J/kg on this fixture. Under the fixture's own Tref (Tstd, 298.15 K) Es = Cp (T - Tstd) - R T is 0
at 417.7 K and the viscous run's T spans 300 to 527 K, so a looked-up energy crosses 0 and a valueFraction
KDeltaNbr/(KDeltaNbr + KDelta), or externalWallHeatFluxTemperature's q/kappa, passes through a pole. MEASURED there
(local OpenFOAM v2412, step 200, the other side fluidThermo): OpenFOAM against itself, the looked-up side's initial T
moved by 1e-12, 1.2e-04 apart (kappa e on the master); compressible::turbulentTemperatureCoupledBaffleMixed and
humidityTemperatureCoupledMixed, the same arithmetic on this plate (3.3e-15 to 5.7e-15 apart under Tref 0, below),
1.4e-04 apart; kappa rhoE NaN at step 163 (turbulentTemperatureRadCoupledMixed) and 174 (humidity); beside a negative
constant kappa (-65000) NaN from step 34. Tref shifts e by the constant Cp Tstd, which moves neither T, p, rho nor U
beyond rounding: rhoE's equation gains the constant times the continuity equation's terms, and the limiter sees only
differences of e. MEASURED: the externalWallHeatFluxTemperature row's wrong form (fluidThermo, whose kappa reads no e)
under Tref 0 and under Tstd, step 200: T 1.5e-13, p 4.8e-13, U 3.8e-13, rho 3.6e-13 apart.
"""
import fixtures
import rows
import rows_tbaf
import rows_thermal
import rows_vtp


TTCBM = 'compressible::turbulentTemperatureCoupledBaffleMixed'
TTRCM = 'compressible::turbulentTemperatureRadCoupledMixed'
HUMIDITY = 'humidityTemperatureCoupledMixed'
EWHF = 'externalWallHeatFluxTemperature'

# the energy fields rhoCentralFoam registers at both updates (objectRegistry debug on the rcf fixture, unit VFUT)
ENERGY = ['e', 'rhoE', 'rhoE_0']

# the other side's kappa in the coupled arms: a constant of the looked-up energy's own size (Cv T, 2.2e5 to 3.8e5), so
# that both valueFractions sit near 1/2, where a change of the looked-up kappa moves them most; beside the fluid's
# 718 W/m/K (fluidThermo) the looked-up side, 400 times as conductive, would hold them within 3e-3 of 0 and 1
OTHER_KAPPA = 'kappaMethod function; kappaValue constant 300000; alphaValue constant 1;'

# the flux each externalWallHeatFluxTemperature arm imposes: rows_vfut.b_ewhf_lookup's rule, 280 K/m times the looked-up
# field's decade (1e5 for Cv T and rho Cv T here), without its 2e5 W/m2 cap
EWHF_Q = 2.8e7


def energy_constant(fx, inviscid=False):
    """the fixture's thermophysicalProperties with hConst's Tref 0 (THE ENERGY REFERENCE above) and, inviscid, transport
    mu 0: rhoCentralFoam then runs inviscid (createFieldRefs.H:5-8), without the U and e correctors"""
    props = fixtures.constant_files(fx)['thermophysicalProperties']
    assert 'thermodynamics { Cp 1005; Hf 0; }' in props and 'transport { mu 0.5; Pr 0.7; }' in props
    props = props.replace('thermodynamics { Cp 1005; Hf 0; }', 'thermodynamics { Cp 1005; Hf 0; Tref 0; }')
    if inviscid:
        props = props.replace('transport { mu 0.5; Pr 0.7; }', 'transport { mu 0; Pr 0.7; }')
    return {'thermophysicalProperties': props}


def coupled_energy_arms(fx, base, typ):
    """on each side in turn, kappaMethod lookup of each name, the other side OTHER_KAPPA; wrong, the looked-up side's
    kappaMethod fluidThermo"""
    other = rows_vtp.coupled_entry(typ, OTHER_KAPPA)
    wrong = rows_vtp.coupled_entry(typ, 'kappaMethod fluidThermo;')
    arms = []
    for name in ENERGY:
        look = rows_vtp.coupled_entry(typ, 'kappaMethod lookup; kappa %s;' % name)
        for side, tag in ((rows_tbaf.MASTER, ''), (rows_tbaf.SLAVE, '_slave')):
            a = rows_tbaf.plate_arm(fx, base, 'T_plate_kappa_' + name + tag, 'mappedWall', other, other)
            a['edits'] = [x if x[1] != side else ('T', side, look) for x in a['edits']]
            a['wrong'] = [x if x[1] != side else ('T', side, wrong) for x in a['wrong']]
            a['patch'] = side
            arms.append(a)
    return arms


def coupled_energy_builder(typ):
    """kappaMethod lookup of e, rhoE and rhoE_0 on one side of the plate, the other side's kappa OTHER_KAPPA, under Tref
    0 (THE ENERGY REFERENCE): the looked-up side's kappa its own patch values, the other side's KDeltaNbr the looked-up
    side's through nbrField.kappa(nbrField) (turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:325, :350;
    turbulentTemperatureRadCoupledMixed...C:472, :496; humidityTemperatureCoupledMixed...C:461, :465-471). Arms
    T_plate_kappa_<name>: the master (the lower patch index, createBaffles) looks up, so at :265 the slave reads the
    master's e as the master's mixedEnergy has just evaluated it in the pass; _slave: the slave looks up, so at :265 the
    master reads the slave's e as the slave last held it, the pass not having reached it. Wrong: the looked-up side's
    kappaMethod fluidThermo. A restart row: rhoE is never written (createFields.H:53-64, NO_WRITE) and a restart builds
    it again from rho, e and U

    MEASURED, premise on local CPU OpenFOAM v2412 (Arrhenius' the same to the digits shown), gate and restart at step 100
    on one GH200 (job 6842287), step 200:
    compressible::turbulentTemperatureCoupledBaffleMixed e 1.591e-01, e_slave 1.024e-01, rhoE 1.827e-01, rhoE_slave
    1.023e-01, rhoE_0 1.827e-01, rhoE_0_slave 1.023e-01; the other two types the same to four digits. GATE (restart the
    same to two digits) TTCBM 3.9e-14 to 1.9e-13, TTRCM 4.6e-14 to 2.2e-13, humidity 4.1e-14 to 1.9e-13. Fail-proofs, one
    GH200 each, the three types alike: BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_FIELD_AS_T=1 (job 6842288) every arm's GATE red,
    1.027e-01 to 1.834e-01; BRAE_CONTROL_RCF_KAPPA_LOOKUP_RHOE0_CURRENT=1 (job 6842290) the rhoE_0 arms red, 9.365e-05
    and 4.341e-05, OpenFOAM's own rhoE/rhoE_0 distances, every other arm at its plain figure;
    BRAE_CONTROL_RCF_KAPPA_LOOKUP_ENERGY_AT_265=1 (job 6842291) the e arms red, 3.021e-05 and 3.278e-05, and the rhoE arms,
    9.365e-05 and 4.341e-05, the rhoE_0 arms green. BRAE_CONTROL_RCF_KAPPA_LOOKUP_E_NEIGHBOUR_UNEVALUATED=1 (job 6842289)
    leaves these rows at their plain figures to every digit shown: on the viscous step the other side's :265 update, the
    one that reads the looked-up side's fresh evaluate, sets only its own coefficients and T_b, which the e matrix's
    update sets again (fvMatrix.C:396) before anything reads them, its kappa not being looked up; the inviscid row, with no
    e matrix, witnesses it (b_coupled_energy_inviscid). OpenFOAM against
    itself, the looked-up side's initial T moved by 1e-12: 3.3e-15 to 7.5e-15. humidityTemperatureCoupledMixed's results
    3.3e-15 to 5.7e-15 from TTCBM's; compressible::turbulentTemperatureRadCoupledMixed's 6.0e-10 to 1.0e-09, its alpha =
    kappaTp (1 + KDeltaNbr/KDeltaC) deltaCoeffs with KDeltaC GREAT, 1e15 (turbulentTemperatureRadCoupledMixed...C:509-536,
    doubleScalar.H:58), about 1e-7 above KDelta at kappa 3e5. A nearby setting, the other side's kappa 200000: 1.268e-01
    to 1.954e-01. Every pair of arms more than 1e-8 apart, the nearest rhoE and rhoE_0, 9.4e-05 (master) and 4.3e-05
    (slave), which the e matrix's update alone tells apart; e and rhoE 3.0e-02 (master) and 4.1e-03 (slave); a master
    arm and a slave arm 7.5e-03 to 3.7e-02"""
    def build(fx, base):
        return coupled_energy_arms(fx, base, typ), dict(rows_tbaf.PLATE, constant=energy_constant(fx))
    build.__doc__ = coupled_energy_builder.__doc__
    return build


def ewhf_energy_arms(wrong_kappa):
    flux = 'mode flux; q uniform %r;' % EWHF_Q
    arms = []
    for name in ENERGY:
        look = 'kappaMethod lookup; kappa %s;' % name
        arms.append(rows.arm('T_top_kappa_' + name, 'T', 'top', [('T', 'top', rows_thermal.ewhf(flux, look))],
                             [('T', 'top', rows_thermal.ewhf(flux, wrong_kappa))]))
    return arms


def b_ewhf_energy(fx, base):
    """externalWallHeatFluxTemperature's flux mode with kappaMethod lookup of e, rhoE and rhoE_0, under Tref 0 (THE
    ENERGY REFERENCE): refGrad = q/kappa (externalWallHeatFluxTemperatureFvPatchScalarField.C:338-348), kappa the field's
    patch values on the wall (temperatureCoupledBase.C:355-364). Its T does not fix the value
    (externalWallHeatFluxTemperatureFvPatchScalarField.H:255-258), so thermo.correct() never resets e_b there
    (hePsiThermo.C:120-136): at :265 the wall's e is the e solve's evaluate of the step before. Wrong: the same flux with
    the thermo's kappaEff. A restart row, as coupled_energy_builder's

    MEASURED, premise on local CPU OpenFOAM v2412 (Arrhenius' the same), gate and restart at step 100 on one GH200 (job
    6842287), step 200: 7.379e+00 on each arm (the wrong form's q/kappaEff 3.9e4 K/m against about 1e2 K/m). GATE (restart
    the same) e 6.0e-12, rhoE 4.4e-13, rhoE_0 1.1e-12. OpenFOAM against itself, q moved by 1e-12: 1.5e-12 (e), 3.1e-14
    (rhoE), 1.0e-13 (rhoE_0). A nearby setting, q 1 % higher: 7.482e+00. e and rhoE 9.9e-04 apart, e and rhoE_0 9.9e-04,
    rhoE and rhoE_0 2.0e-05, which the e matrix's update alone tells apart. Fail-proofs, one GH200 each:
    BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_FIELD_AS_T=1 (job 6842288) every arm red, 2.964e+00;
    BRAE_CONTROL_RCF_KAPPA_LOOKUP_RHOE0_CURRENT=1 (job 6842290) the rhoE_0 arm red, 1.978e-05;
    BRAE_CONTROL_RCF_KAPPA_LOOKUP_ENERGY_AT_265=1 (job 6842291) e red, 1.424e-05, and rhoE, 1.978e-05, rhoE_0 green"""
    return ewhf_energy_arms('kappaMethod fluidThermo;'), {'constant': energy_constant(fx)}


def b_coupled_energy_inviscid(fx, base):
    """coupled_energy_builder's arms on compressible::turbulentTemperatureCoupledBaffleMixed on the inviscid step
    (transport mu 0): at :265 the looked-up side reads its own e as it last held it (:266's reset of the step before,
    hePsiThermo.C:106-119), the other side the looked-up side's as the pass leaves it. With alphaEff 0 the plate's T_b
    reaches the cells only through the limited reconstruction: vanLeer's limiter takes the cells' Gauss gradients of
    rho and e (LimitedScheme.C:54, :66-78), which hold rho_b = psi_b p_b and e_b. fluidThermo's kappa is 0 there
    (alphah = mu/Pr), the wrong form: the looked-up side's valueFraction then 1, the other side's 0. At :265 rhoE_0 is
    rhoE's copy, patches included, and the inviscid step has no other update, so the rhoE and rhoE_0 arms are 0 apart by
    construction. Lookup on both sides is no arm: T_b is continuous across the plate, so both sides' e_b, reset to
    HE(p_b, T_b), are the same and the valueFractions 1/2 whatever the name (local OpenFOAM v2412: 4.6e-06 from lookup of
    T on both). 100 steps, a restart at 50: at 200 OpenFOAM against itself, the looked-up side's initial T moved by
    1e-12, is up to 2.8e-09 apart (rhoE_slave; local OpenFOAM v2412), the flow included (p 1.8e-09), against 5.7e-13 at
    step 100, the plate's feedback through the limiter growing the difference as the front passes its downstream end

    MEASURED, premise on local CPU OpenFOAM v2412 (Arrhenius' the same), gate and restart at step 50 on one GH200 (job
    6842287), step 100: e 5.181e-02, e_slave 5.171e-02, rhoE 5.405e-02, rhoE_slave 5.357e-02, rhoE_0 and rhoE_0_slave
    rhoE's. GATE (restart the same) 1.231e-12 to 1.835e-12. OpenFOAM against itself, the looked-up side's initial T moved
    by 1e-12: 2.7e-13 to 5.7e-13. Every pair of arms more than 1e-8 apart but rhoE and rhoE_0 (0): the nearest e_slave
    and rhoE_slave, 1.8e-03; e and rhoE 2.4e-03. Fail-proofs, one GH200 each:
    BRAE_CONTROL_RCF_KAPPA_LOOKUP_E_NEIGHBOUR_UNEVALUATED=1 (job 6842289) e red, 3.808e-05 against 1.770e-12, every other
    arm at its plain figure (the slave reads the master's fresh evaluate only where the master looks up e);
    BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_FIELD_AS_T=1 (job 6842288) every arm red, 5.158e-02 to 5.393e-02; the e matrix's
    two controls (RHOE0_CURRENT, ENERGY_AT_265, jobs 6842290 and 6842291) leave it green, as they must"""
    return coupled_energy_arms(fx, base, TTCBM), dict(rows_tbaf.PLATE, constant=energy_constant(fx, True), steps=100,
                                                      restart=50)


def b_ewhf_energy_inviscid(fx, base):
    """b_ewhf_energy's arms on the inviscid step (transport mu 0): at :265 the wall's e is :265's evaluate of the step
    before. fluidThermo's kappa is 0 there (q/0), so the wrong form is kappaMethod lookup of T. A restart row

    MEASURED, premise on local CPU OpenFOAM v2412 (Arrhenius' the same), gate and restart at step 100 on one GH200 (job
    6842287), step 200: e 1.742e+00, rhoE and rhoE_0 1.745e+00. GATE 1.3e-15 to 2.1e-15, restart 1.8e-15 to 2.3e-15.
    OpenFOAM against itself, q moved by 1e-12: 5.6e-15 to 7.0e-15. e and rhoE 8.8e-04 apart; rhoE and rhoE_0 0 apart by
    construction (b_coupled_energy_inviscid). Fail-proof BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_FIELD_AS_T=1 (job 6842288) every
    arm red, 1.742e+00 and 1.745e+00; the e matrix's two controls (jobs 6842290 and 6842291) leave it green"""
    return ewhf_energy_arms('kappaMethod lookup; kappa T;'), {'constant': energy_constant(fx, True)}


TYPES = {
    TTCBM + '-kappaLookupEnergy': ('any', coupled_energy_builder(TTCBM), 'rhoCentralFoam', True),
    TTRCM + '-kappaLookupEnergy': ('any', coupled_energy_builder(TTRCM), 'rhoCentralFoam', True),
    HUMIDITY + '-kappaLookupEnergy': ('any', coupled_energy_builder(HUMIDITY), 'rhoCentralFoam', True),
    EWHF + '-kappaLookupEnergy': ('any', b_ewhf_energy, 'rhoCentralFoam', True),
    TTCBM + '-kappaLookupEnergyInviscid': ('any', b_coupled_energy_inviscid, 'rhoCentralFoam', True),
    EWHF + '-kappaLookupEnergyInviscid': ('any', b_ewhf_energy_inviscid, 'rhoCentralFoam', True),
}
