"""Variant rows of the coupled thermal conditions left class B after unit VTP (Phase 2, item (f), unit VFUT): rows.py
reads TYPES here (unit_types). Every behaviour cited is OpenFOAM v2412's.

  <type>-kappaLookupFields     temperatureCoupledBase's kappaMethod lookup of a registered field other than T
                               (temperatureCoupledBase.C:355-364): kappa that field's patch values as the registry holds
                               them when the condition updates. An arm for every name lookup_names gives (every field
                               the solver registers but T, and on rhoCentralFoam but e, rhoE and rhoE_0, refused by
                               name), and one for T on the two types rows_vtp.py has no `kappa T` row for:
                               compressible::turbulentTemperatureRadCoupledMixed and humidityTemperatureCoupledMixed.
                               Wrong: kappaMethod fluidThermo
  compressible::turbulentTemperatureRadCoupledMixed-thermalInertia
                               thermalInertia true (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:563-644): the
                               wall's heat capacity Cp rho/deltaCoeffs/deltaT on both sides, pulling the face towards T's
                               old-time value. Wrong: thermalInertia false. A restart row: T.oldTime() is state
  compressible::turbulentTemperatureRadCoupledMixed-thermalInertiaPsi
                               the same arms on rhoSimpleFoam under hePsiThermo, whose thermo->rho(patchi) is p_b psi_b
"""
import math

import fixtures
import rows
import rows_tbaf
import rows_thermal
import rows_vtp


TTCBM = 'compressible::turbulentTemperatureCoupledBaffleMixed'
TTRCM = 'compressible::turbulentTemperatureRadCoupledMixed'
HUMIDITY = 'humidityTemperatureCoupledMixed'


def lookup_names(fx):
    """every field other than T each solver's registry holds when the condition updates, as measured on the fixture
    (local OpenFOAM v2412, objectRegistry debug): rhoSimpleFoam (kOmegaSST, heRhoThermo, sensibleInternalEnergy, p and rho
    relaxed) at the EEqn's construction, rhoCentralFoam (laminar, hePsiThermo) at :265. rhoCentralFoam's e, rhoE and
    rhoE_0 are refused by name and have no arm"""
    if rows_thermal.sup(fx):
        return ['p', 'rho', 'rho_0', 'thermo:psi', 'thermo:mu', 'thermo:alpha', 'muEff', 'rPsi', 'c']
    return ['p', 'rho', 'thermo:rho', 'thermo:psi', 'thermo:mu', 'thermo:alpha', 'e', 'alphat', 'nut', 'k', 'omega',
            'pPrevIter', 'rhoPrevIter']


def arm_suffix(name):
    return name.replace(':', '_')


# ---------------------------------------------------------------------------------------------------------------------
# kappaMethod lookup of the registered fields

def rho_relaxed_solution(fx):
    """the fixture's fvSolution with rho relaxed by 0.5 in place of 1: rhoSimpleFoam's registered rho is then pEqn.H's
    relaxed one, apart from the thermo's (thermo:rho), which the fixture's factor 1 makes the same values"""
    text = fixtures.solution(fx, None)
    assert 'rho 1;' in text
    return text.replace('rho 1;', 'rho 0.5;')


def coupled_lookup_builder(typ, with_t=False, with_relaxed=False):
    """kappaMethod lookup of each field of lookup_names (and of T where with_t: the types rows_vtp.py has no `kappa T` row
    for) on the master side only, as rows_vtp.py's `kappa T` row: the master's kappa the field's patch values there
    (patch_.patchField(*ptr), temperatureCoupledBase.C:355-364), the slave's KDeltaNbr the master's through
    nbrField.kappa(nbrField) (turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:350,
    turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:496, humidityTemperatureCoupledMixedFvPatchScalarField.C:471).
    p ~1e5 W/m/K makes the master side a near-perfect conductor, rho ~1.2 and psi ~1.2e-5 a poor one beside the fluid's
    kappaEff. Wrong: the master's kappaMethod fluidThermo

    MEASURED, premise on local CPU OpenFOAM v2412 (Arrhenius' OpenFOAM gave every one to the digits shown) and gate on
    one GH200 (job 6838864), the compressible::turbulentTemperatureCoupledBaffleMixed row; the other two types' premises
    are the same to four digits and their gates at most 4.1e-13 (rhoSimpleFoam) and 4.5e-10 (rhoCentralFoam):
      rhoSimpleFoam, iteration 20: p 7.099e-02 / 2.3e-13, rho 1.590e-02 / 1.9e-13, thermo:rho 1.590e-02 / 1.9e-13,
      thermo:psi 8.199e-02 / 2.3e-13, thermo:mu 8.199e-02 / 2.0e-13, thermo:alpha 8.198e-02 / 3.0e-13, e 7.099e-02 /
      3.2e-13, alphat 8.183e-02 / 2.4e-13, nut 8.187e-02 / 3.8e-13, k 3.529e-02 / 2.6e-13, omega 7.077e-02 / 2.1e-13,
      pPrevIter 7.099e-02 / 2.3e-13, rhoPrevIter 1.590e-02 / 1.9e-13; T (with_t) 7.074e-02 / 1.8e-13.
      rhoCentralFoam, step 200: p 9.044e-02 / 2.4e-13, rho 1.837e-01 / 7.1e-12, rho_0 1.837e-01 / 7.1e-12, thermo:psi
      1.861e-01 / 4.5e-10, thermo:mu 1.855e-01 / 3.9e-10, thermo:alpha 1.852e-01 / 9.5e-12, muEff 1.855e-01 / 3.9e-10,
      rPsi 8.997e-02 / 2.3e-13, c 3.291e-02 / 1.9e-13; T (with_t) 3.105e-02 / 5.8e-14.
    OpenFOAM against itself with the master's initial T moved by 1e-12: kappa p 1.8e-13 and 1.7e-14; on rhoCentralFoam
    kappa thermo:psi 2.6e-13 and thermo:mu 1.5e-11, the arms whose gates are largest. A nearby setting, kappa rho on the
    master and kappa p on the slave, against fluidThermo: 8.199e-02 and 1.861e-01. Arms that cannot be told apart
    because OpenFOAM holds the same values under both names at this update (their results 0 apart): p and pPrevIter, rho
    and rhoPrevIter (nothing moves either between simpleControl's copy at the iteration's top and the EEqn), rho and
    thermo:rho under the fixture's rho factor 1, rho and rho_0, thermo:mu and muEff (laminar); every other pair of arms is
    more than 1e-8 apart. The _relaxed arms (rhoSimpleFoam, this type only) tell rho from thermo:rho: premise 1.589e-02
    each, OpenFOAM's two results 6.480e-06 apart (alphat outlet), so a gate at 1e-8 on both holds brae to each name:
    GATE 3.5e-13 and 2.4e-13 (job 6840317, the final build, where the row's other 13 arms gave 1.9e-13 to 3.8e-13 again).
    Fail-proof BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_FIELD_AS_T=1 (job 6838868): every field's GATE red, 3.3e-05 (omega) to
    1.6e-01 on rhoSimpleFoam and 2.5e-03 (c) to 1.5e-01 on rhoCentralFoam; the T arms stay green; the _relaxed arms red
    5.910e-02 each (job 6840318)"""
    def build(fx, base):
        fluid = rows_vtp.coupled_entry(typ, 'kappaMethod fluidThermo;')
        arms = []
        for name in (['T'] if with_t else []) + lookup_names(fx):
            look = rows_vtp.coupled_entry(typ, 'kappaMethod lookup; kappa %s;' % name)
            a = rows_tbaf.plate_arm(fx, base, 'T_plate_kappa_' + arm_suffix(name), 'mappedWall', fluid, fluid)
            a['edits'] = [x if x[1] != rows_tbaf.MASTER else ('T', rows_tbaf.MASTER, look) for x in a['edits']]
            arms.append(a)
        # rho and thermo:rho under rho relaxed by 0.5 (rho_relaxed_solution), both forms: the arms that tell the two apart
        for name in (['rho', 'thermo:rho'] if with_relaxed and not rows_thermal.sup(fx) else []):
            look = rows_vtp.coupled_entry(typ, 'kappaMethod lookup; kappa %s;' % name)
            a = rows_tbaf.plate_arm(fx, base, 'T_plate_kappa_' + arm_suffix(name) + '_relaxed', 'mappedWall', fluid,
                                    fluid)
            a['edits'] = [x if x[1] != rows_tbaf.MASTER else ('T', rows_tbaf.MASTER, look) for x in a['edits']]
            a['system'] = dict(a.get('system') or {}, fvSolution=rho_relaxed_solution(fx))
            arms.append(a)
        return arms, dict(rows_tbaf.PLATE)
    build.__doc__ = coupled_lookup_builder.__doc__
    return build


# each looked-up field's size on the fixture's walls (local OpenFOAM v2412 writes), for the flux each ewhf arm imposes
KAPPA_SIZE = {
    'supersonic': {'p': 1e5, 'rho': 1.16, 'rho_0': 1.16, 'thermo:psi': 1.16e-05, 'thermo:mu': 0.5, 'thermo:alpha': 0.714,
                   'muEff': 0.5, 'rPsi': 8.6e4, 'c': 347.0},
    'compressible': {'p': 1e5, 'rho': 1.16, 'thermo:rho': 1.16, 'thermo:psi': 1.16e-05, 'thermo:mu': 1.8e-05,
                     'thermo:alpha': 2.6e-05, 'e': 2.2e5, 'alphat': 6e-04, 'nut': 5e-04, 'k': 1.5, 'omega': 350.0,
                     'pPrevIter': 1e5, 'rhoPrevIter': 1.16},
}


def b_ewhf_lookup(fx, base):
    """externalWallHeatFluxTemperature's flux mode with kappaMethod lookup of each field of lookup_names: refGrad = q/kappa
    (externalWallHeatFluxTemperatureFvPatchScalarField.C:339-349), kappa the field's patch values on the wall
    (temperatureCoupledBase.C:355-364). The flux is rows_vtp.b_ewhf_kappa_lookup's (2e5 and 2e3 W/m2) where the field is
    large, and scaled down by the field's decade where it is not, so that q/kappa stays at or below the gradient the
    thermo's kappaEff gives under the full flux (~280 K/m supersonic, ~3e3 K/m subsonic): at the full flux kappa rho
    (1.16 W/m/K) drove rhoCentralFoam's wall to 1.7e5 K/m and OpenFOAM stopped (local). The decade, not the field's size:
    q scaled by the size itself gave every uniform field the same gradient, so the arms of thermo:mu, thermo:alpha and
    muEff wrote the same fields on rhoCentralFoam (0 apart, job 6838864) and could not tell one name from another.
    Wrong: the same flux with the thermo's kappaEff

    MEASURED, premise on local CPU OpenFOAM v2412:
      rhoSimpleFoam, iteration 20: p 1.647e-01, rho 5.484e-02, thermo:rho 5.484e-02, thermo:psi 1.416e-01, thermo:mu
      8.373e-02, thermo:alpha 6.018e-02, e 1.647e-01, alphat 2.270e-02, nut 2.998e-02, k 1.023e-01, omega 1.644e-01,
      pPrevIter 1.647e-01, rhoPrevIter 5.484e-02 (T top).
      rhoCentralFoam, step 200: p 4.952e-02, rho 4.916e-02, rho_0 4.916e-02, thermo:psi 5.507e-02, thermo:mu 1.154e-02,
      thermo:alpha 8.253e-03, muEff 1.154e-02, rPsi 4.952e-02, c 6.041e-03 (T top).
    OpenFOAM against itself with q moved by 1e-12 (kappa p): 2.3e-13 and 1.1e-14. A nearby setting, kappa rho with q 1 %
    larger: 5.543e-02 and 4.959e-02. GATE on one GH200 (job 6840068): 1.5e-13 to 3.9e-13 on rhoSimpleFoam, 1.1e-13 to
    8.3e-13 on rhoCentralFoam. Fail-proof BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_FIELD_AS_T=1 (job 6840069): every arm's GATE
    red, 9.0e-05 (omega) to 1.4e-01 (thermo:psi) on rhoSimpleFoam, 2.2e-04 (c) to 7.9e-02 (p) on rhoCentralFoam. Arms 0
    apart by construction as in coupled_lookup_builder"""
    p = 'top'
    sup = rows_thermal.sup(fx)
    q_full = 2.0e5 if sup else 2.0e3
    grad = 280.0 if sup else 3.0e3
    sizes = KAPPA_SIZE[fx['fluid']]
    arms = []
    for name in lookup_names(fx):
        q = float('%.3g' % min(q_full, grad * 10.0 ** math.floor(math.log10(sizes[name]))))
        flux = 'mode flux; q uniform %r;' % q
        look = 'kappaMethod lookup; kappa %s;' % name
        arms.append(rows.arm('T_top_kappa_' + arm_suffix(name), 'T', p, [('T', p, rows_thermal.ewhf(flux, look))],
                             [('T', p, rows_thermal.ewhf(flux))]))
    return arms


# ---------------------------------------------------------------------------------------------------------------------
# thermalInertia

def b_rad_inertia(fx, base):
    """compressible::turbulentTemperatureRadCoupledMixed with thermalInertia true (:563-644): alpha = KDeltaNbr + mCpDt +
    mCpDtNbr, valueFraction alpha/(alpha + KDelta), refValue (KDeltaNbr TcNbr + (mCpDt + mCpDtNbr) TpOld)/alpha, with
    mCpDt = Cp(p_b, Tp) thermo.rho(patchi)/deltaCoeffs/deltaT on each side and TpOld T.oldTime()'s patch values. Arms:
    T_plate_thermalInertia, both sides; T_plate_thermalInertia_master, the master alone (on rhoCentralFoam the slave then
    never asks for T.oldTime(), so the copy the master reads at the e matrix is the one thermo.correct() stored at :266,
    not the slave's store at :265: GeometricField.C:904-975); T_plate_thermalInertia_lowKappa, both sides with a
    kappaValue of 1e-3 W/m/K (kappaMethod function), so the heat capacity, not the conduction, sets the wall: on the
    steady rhoSimpleFoam fixture deltaT is 1 and the inertia only slows the plate's way to the fixed point, which
    T_plate_thermalInertia moves by 8.3e-05 at iteration 20. Wrong: each without thermalInertia. A restart row: T_0 is
    never written (created NO_WRITE, GeometricField.C:949-958, with no old level of its own, :935-938), so a restart
    has none to read (:130-166) and its first step builds it again

    MEASURED, premise on local CPU OpenFOAM v2412 (Arrhenius' the same), gate and restart on one GH200 (job 6838864):
      rhoSimpleFoam, iteration 20: _thermalInertia 8.257e-05 (k bottom) / 4.1e-13 / 2.5e-13, _master 8.161e-05 /
      2.5e-13 / 2.0e-13, _lowKappa 7.689e-02 (T plate_master) / 2.5e-13 / 3.5e-13.
      rhoCentralFoam, step 200: _thermalInertia 9.264e-02 (T plate_master) / 2.2e-13 / 2.1e-13, _master 5.099e-02 /
      4.2e-13 / 4.2e-13, _lowKappa 4.656e-01 (T plate_slave) / 6.0e-13 / 6.0e-13.
    OpenFOAM against itself with the plate's initial T moved by 1e-12 (both sides inert): 2.0e-13 and 4.1e-13. A nearby
    setting, _lowKappa with kappaValue 2e-3: 7.280e-02 and 4.656e-01. Fail-proofs: BRAE_CONTROL_THERMAL_INERTIA_OFF=1
    (job 6838869) red at each premise's figure on both solvers, GATE and RESTART;
    BRAE_CONTROL_THERMAL_INERTIA_TPOLD_CURRENT=1, each side's own Tp for T.oldTime() (job 6838870, rhoCentralFoam): GATE
    red 5.302e-02, 3.102e-02, 1.094e-06"""
    plain = rows_vtp.coupled_entry(TTRCM, 'kappaMethod fluidThermo;')
    inert = rows_vtp.coupled_entry(TTRCM, 'kappaMethod fluidThermo;', 'thermalInertia true; ')
    low = 'kappaMethod function; kappaValue constant 0.001; alphaValue constant 1;'
    low_plain = rows_vtp.coupled_entry(TTRCM, low)
    low_inert = rows_vtp.coupled_entry(TTRCM, low, 'thermalInertia true; ')
    both = rows_tbaf.plate_arm(fx, base, 'T_plate_thermalInertia', 'mappedWall', inert, plain)
    master = rows_tbaf.plate_arm(fx, base, 'T_plate_thermalInertia_master', 'mappedWall', plain, plain)
    master['edits'] = [x if x[1] != rows_tbaf.MASTER else ('T', rows_tbaf.MASTER, inert) for x in master['edits']]
    lowk = rows_tbaf.plate_arm(fx, base, 'T_plate_thermalInertia_lowKappa', 'mappedWall', low_inert, low_plain)
    return [both, master, lowk], dict(rows_tbaf.PLATE)


def b_rad_inertia_psi(fx, base):
    """b_rad_inertia's arms on rhoSimpleFoam under hePsiThermo in place of the fixture's heRhoThermo: thermo->rho(patchi)
    is then psiThermo's p_b psi_b at the update (psiThermo.C:156-159), not rhoThermo's stored rho_ boundary
    (rhoThermo.C:239-242), which b_rad_inertia's row runs

    MEASURED at iteration 20, premise on local CPU OpenFOAM v2412 (Arrhenius' the same), gate and restart on one GH200
    (job 6840356): _thermalInertia 8.220e-05 (k bottom) / 3.2e-13 / 2.7e-13, _master 8.115e-05 / 3.5e-13 / 3.3e-13,
    _lowKappa 7.688e-02 (T plate_slave) / 2.8e-13 / 3.3e-13. Fail-proof BRAE_CONTROL_THERMAL_INERTIA_OFF=1 (job
    6840357): GATE and RESTART red at each premise's figure"""
    arms, extra = b_rad_inertia(fx, base)
    props = fixtures.constant_files(fx)['thermophysicalProperties']
    assert 'type heRhoThermo;' in props
    return arms, dict(extra, constant={'thermophysicalProperties': props.replace('type heRhoThermo;',
                                                                                 'type hePsiThermo;')})


TYPES = {
    TTCBM + '-kappaLookupFields': ('any', coupled_lookup_builder(TTCBM, False, True), rows_tbaf.SOLVERS, False),
    TTRCM + '-kappaLookupFields': ('any', coupled_lookup_builder(TTRCM, True), rows_tbaf.SOLVERS, False),
    HUMIDITY + '-kappaLookupFields': ('any', coupled_lookup_builder(HUMIDITY, True), rows_tbaf.SOLVERS, False),
    'externalWallHeatFluxTemperature-kappaLookupFields': ('any', b_ewhf_lookup, rows_tbaf.SOLVERS, False),
    TTRCM + '-thermalInertia': ('any', b_rad_inertia, rows_tbaf.SOLVERS, True),
    TTRCM + '-thermalInertiaPsi': ('any', b_rad_inertia_psi, 'rhoSimpleFoam', True),
}
