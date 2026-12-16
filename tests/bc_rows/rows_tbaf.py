"""The coupled thermal baffles and fixedRho of unit U09 (Phase 2, unit TBAF): rows.py reads TYPES here (unit_types). Every
behaviour cited is OpenFOAM v2412's, src/thermoTools/derivedFvPatchFields/<type>/ for the baffles and
applications/solvers/compressible/rhoCentralFoam/BCs/rho/ for fixedRho.

THE PLATE. createBaffles -overwrite, as heatTransfer/buoyantSimpleFoam/circuitBoardCooling's Allrun runs it, with a
searchableSurface plate as rows_baffles.py cuts one: a horizontal plate at y = 0.0626 from the inlet to x = 1 crosses
every cell-centre segment through the third face row, so the 20 faces at y = 0.0625, x < 1 become the pair
`plate_master` / `plate_slave` (createBaffles.C:711-743: master and slave of the group `plate`, the slave added second,
so the higher patch index). Under it a gap two cells high runs along the fixture's heated floor (fixedValue 350 K), and
the inflow is split at the plate's leading edge, 350 K into the gap and 300 K into the core (split_inflow): what crosses
the plate is the condition's to decide, and an adiabatic plate leaves the gap's heat in the gap. (Over the fixture's
uniform 300 K inflow the floor warmed the gap's cells by 0.1 to 5 K, and the plate's coupling moved OpenFOAM's fields by
1.9e-06 from the adiabatic plate's, below the premise's 1e-05: local premise.) The pair is a wall pair, the fields other
than T what circuitBoardCooling's wallBafflePatches gives a baffle (U fixed at rest, the wall functions under the RAS
closure, p as on the fixture's walls).

The conditions that couple through the MESH patch (turbulentTemperatureCoupledBaffleMixed,
turbulentTemperatureRadCoupledMixed, humidityTemperatureCoupledMixed) stop unless it is a mappedPatchBase
(turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:109-117,
turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:226-234,
humidityTemperatureCoupledMixedFvPatchScalarField.C:241-250): their pair is a mappedWall, sampleMode nearestPatchFace,
as circuitBoardCooling's 3-D baffle is (its createBafflesDict, baffleFacesThermoBaffle3D), the sample patch the other
patch of the couple group createBaffles writes on both (sameGroup, the default: createBaffles.C:719-731, :909-943).
thermalBaffle1D carries its own mappedPatchBase (thermalBaffle1DFvPatchScalarField.C:98, NEARESTPATCHFACE, the couple
group from its dictionary, where createBaffles puts it): its pair is a plain wall pair, as circuitBoardCooling's 1-D
baffle (baffleFacesThermoBaffle1D).

THE WRONG FORM of every baffle arm is BC-specific (decision D5): the plate adiabatic (zeroGradient on both sides, the
coupling left out), or the same coupling without the one entry the arm adds (the solid layers, the solid's heat source,
its kappa's temperature dependence). Two of them carry state across an iteration, so their rows restart half way
(rows.py). thermalBaffle1D: the master reads the slave's T on the patch as the last thermo.correct() left it (the slave
updates after it, in patch order, thermalBaffle1DFvPatchScalarField.C:378-380), which a restart takes from the written
`value` (MEASURED: read as the slave's fresh value instead, brae is 1.4e-04 to 1.7e-04 from OpenFOAM,
BRAE_CONTROL_THERMAL_BAFFLE_NEIGHBOUR_LAST_ITERATION, Arrhenius 6801174). Not the hPower one: OpenFOAM v2412 cannot
restart it from its own write, which leaves out the solid's `thermodynamics` (hPowerThermo declares no write(), so its
operator<< writes the equation of state's, hPowerThermo.C:50-58, and the constructor reads that sub-dictionary, :34-43):
"Entry 'thermodynamics' not found in dictionary 10/T/boundaryField/plate_master" (Arrhenius 6801209). fixedRho: the
registered rho's patch keeps the value read from the file for the whole run, so a restart holds what the stopped run
wrote, its type included. The other three recompute refValue and valueFraction from the cells and kappa at every update
and read no patch value of the neighbour's, so their rows do not restart.
"""
import fixtures
import rows

GROUP = 'plate'
MASTER = GROUP + '_master'
SLAVE = GROUP + '_slave'


def sup(fx):
    return fx['fluid'] == 'supersonic'


def plate_dict(fx, base, mesh_type, t_entry):
    """createBaffles' dictionary: the plate, every field's entry on it (the fixture's floor's for the wall functions)"""
    entries = []
    for f in sorted(base):
        if f == 'T':
            e = t_entry
        elif f == 'U':
            e = 'type fixedValue; value uniform (0 0 0);'
        else:
            e = base[f]['patches']['bottom']
        entries.append('                %s { %s }' % (f, e))
    sample = 'sampleMode      nearestPatchFace;\n            ' if mesh_type == 'mappedWall' else ''
    return fixtures.header('dictionary', 'createBafflesDict') + """
internalFacesOnly true;

baffles
{
    %s
    {
        type        searchableSurface;
        surface     plate;
        origin      (-1 0.0626 -1);
        span        (2 0 3);

        patchPairs
        {
            type            %s;
            %spatchFields
            {
%s
            }
        }
    }
}
""" % (GROUP, mesh_type, sample, '\n'.join(entries))


def split_inflow(centres):
    """T at the inlet: the gap's stream hot (350 K, the floor's temperature), the core's cold (300 K), the step at the
    plate's leading edge"""
    return 'type fixedValue; value %s;' % fixtures.nonuniform([350.0 if c[1] < 0.0625 else 300.0 for c in centres])


def plate_arm(fx, base, name, mesh_type, right, wrong):
    """the arm: `right` on T on both sides of the plate, `wrong` in its place in the wrong form. The inflow's T is split
    at the plate (split_inflow), written once the mesh gives the inlet's face centres; row_gate.stage then writes 0/T
    again from the fixture's entries, so T's plate entries are edits as well as createBaffles' patchFields"""
    on_t = lambda e: [('T', MASTER, e), ('T', SLAVE, e)]
    a = rows.arm(name, 'T', MASTER, [('T', 'inlet', split_inflow)] + on_t(right), on_t(wrong))
    a['system'] = {'createBafflesDict': plate_dict(fx, base, mesh_type, right)}
    a['wrong_system'] = {'createBafflesDict': plate_dict(fx, base, mesh_type, wrong)}
    return a


PLATE = {'mesh_utils': ['createBaffles -overwrite']}
ADIABATIC = 'type zeroGradient;'


# ---------------------------------------------------------------------------------------------------------------------
# thermalBaffle1D: a 1-D solid of `thickness` between the two sides, refValue (KDeltaSolid*nbrTp + qs/2)/alpha and
# valueFraction alpha/(alpha + kappaEff deltaCoeffs), alpha = KDeltaSolid = kappa_solid((Tp + nbrTp)/2)/thickness, nbrTp the
# OTHER side's patch values (thermalBaffle1DFvPatchScalarField.C:333-420); the thickness, qs and the solid are the owner's,
# the lower patch index (:190-291). The scale: the RAS fixture's plate has kappaEff deltaCoeffs ~ 40 W/m2/K from the wall
# function's alphat, the supersonic laminar one's ~ 5e4 (kappa = Cp mu/Pr = 718 W/m/K), so the solid's kappa/thickness is
# set to about each

def solid_const(fx):
    k = 1000.0 if sup(fx) else 1.0
    return ('specie { molWeight 20; } transport { kappa %r; } thermodynamics { Hf 0; Cp 10; } '
            'equationOfState { rho 10; }' % k)


def solid_power(fx, n0):
    k = 1000.0 if sup(fx) else 1.0
    return ('specie { molWeight 20; } transport { kappa0 %r; n0 %r; Tref 300; } thermodynamics { C0 10; n0 0; Tref 300; '
            'Hf 0; } equationOfState { rho 10; }' % (k, n0))


def tb1d(typ, solid, qs=0.0, active=True):
    """the entry, with the couple group createBaffles writes into it (createBaffles.C:919-929), from which its own
    mappedPatchBase finds the other side; `baffleActivated false` where active is False"""
    on = '' if active else 'baffleActivated false; '
    return 'type %s; coupleGroup %s; %sthickness uniform 0.02; qs uniform %r; %s value uniform 300;' % (typ, GROUP, on, qs,
                                                                                                       solid)


def inactive_arm(fx, base, typ, solid):
    """baffleActivated false (thermalBaffle1DFvPatchScalarField.C:101): the constructor sets refValue the value entry,
    refGrad 0, valueFraction 0 (:126-135) and updateCoeffs skips the solid (:345), so the plate stays adiabatic, its T
    the face cells'. Wrong: the same baffle active (the default). OpenFOAM's write leaves baffleActivated out (:422-440),
    so its restart from its own write runs the baffle active, as brae's does. MEASURED (Arrhenius job 6831238): premise /
    gate rhoSimpleFoam hConst 5.625e-02 / 3.166e-13 (restart 2.398e-13), hPower 6.026e-02 / 3.166e-13; rhoCentralFoam
    hConst 1.590e-01 / 1.288e-13 (restart 1.366e-13), hPower 1.762e-01 / 1.288e-13"""
    return plate_arm(fx, base, 'T_plate_inactive', 'wall', tb1d(typ, solid, active=False), tb1d(typ, solid))


def b_tb1d_const(fx, base):
    """compressible::thermalBaffle1D<hConstSolidThermoPhysics>: a solid of constant kappa (constIsoSolidTransport) between
    the gap and the core. Arm T_plate: wrong, the plate adiabatic. Arm T_plate_qs: the solid's own heat source qs, half to
    each side (:398); wrong, the same solid without it. Arm T_plate_inactive: baffleActivated false (inactive_arm);
    wrong, the baffle active"""
    typ = 'compressible::thermalBaffle1D<hConstSolidThermoPhysics>'
    qs = 1.0e6 if sup(fx) else 1.0e3
    return [plate_arm(fx, base, 'T_plate', 'wall', tb1d(typ, solid_const(fx)), ADIABATIC),
            plate_arm(fx, base, 'T_plate_qs', 'wall', tb1d(typ, solid_const(fx), qs), tb1d(typ, solid_const(fx))),
            inactive_arm(fx, base, typ, solid_const(fx))], PLATE


def b_tb1d_power(fx, base):
    """compressible::thermalBaffle1D<hPowerSolidThermoPhysics>: the solid's kappa kappa0 (T/Tref)^n0 at the mean of the two
    sides' patch temperatures (exponentialSolidTransportI.H:73-79, :389). Arm T_plate: wrong, the plate adiabatic. Arm
    T_plate_n0: n0 3; wrong, n0 0, kappa held at kappa0, the temperature dependence left out. Arm T_plate_qs: the solid's
    heat source, as the hConst row's (the same template code, :398); wrong, without it. Arm T_plate_inactive:
    baffleActivated false (inactive_arm); wrong, the baffle active. T_plate_qs MEASURED (Arrhenius job 6831238): premise
    / gate rhoSimpleFoam 3.825e-02 / 3.696e-13, rhoCentralFoam 5.683e-02 / 1.066e-12"""
    typ = 'compressible::thermalBaffle1D<hPowerSolidThermoPhysics>'
    qs = 1.0e6 if sup(fx) else 1.0e3
    return [plate_arm(fx, base, 'T_plate', 'wall', tb1d(typ, solid_power(fx, 3.0)), ADIABATIC),
            plate_arm(fx, base, 'T_plate_n0', 'wall', tb1d(typ, solid_power(fx, 3.0)), tb1d(typ, solid_power(fx, 0.0))),
            plate_arm(fx, base, 'T_plate_qs', 'wall', tb1d(typ, solid_power(fx, 3.0), qs), tb1d(typ, solid_power(fx, 3.0))),
            inactive_arm(fx, base, typ, solid_power(fx, 3.0))], PLATE


# ---------------------------------------------------------------------------------------------------------------------
# turbulentTemperatureCoupledBaffleMixed: refValue the other side's cells, refGrad 0, valueFraction nbrKDelta/(nbrKDelta +
# myKDelta), KDelta kappa(Tp) deltaCoeffs, kappa the thermo's kappaEff made harmonic with the solid layers' l/kappa
# (turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:263-403)

def layers(fx):
    """one layer whose resistance l/kappa is about the fluid side's 1/(kappaEff deltaCoeffs)"""
    return 'thicknessLayers (2e-05); kappaLayers (1);' if sup(fx) else 'thicknessLayers (0.02); kappaLayers (1);'


def b_coupled(fx, base):
    """compressible::turbulentTemperatureCoupledBaffleMixed: the plate a conjugate wall of no thickness. Arm T_plate:
    wrong, the plate adiabatic. Arm T_plate_layers (RAS fixture): a solid layer's resistance added to kappa harmonically
    (:273-299); wrong, the same coupling without it"""
    typ = 'type compressible::turbulentTemperatureCoupledBaffleMixed; Tnbr T; kappaMethod fluidThermo; '
    v = 'value uniform 300;'
    arms = [plate_arm(fx, base, 'T_plate', 'mappedWall', typ + v, ADIABATIC)]
    # the layers enter both sides' KDelta alike (nbrField.kappa(nbrField), :350), so where the two sides' kappaEff
    # deltaCoeffs are equal the valueFraction is 1/2 with or without them: on the supersonic fixture's laminar plate
    # (constant kappa, a uniform mesh) the arm left OpenFOAM's two runs 1.1e-14 apart (local premise). Under the RAS
    # closure the wall function's alphat differs between the gap and the core
    if not sup(fx):
        arms.append(plate_arm(fx, base, 'T_plate_layers', 'mappedWall', typ + layers(fx) + ' ' + v, typ + v))
    else:
        # ...so there the layer goes on one side only (unit VTP): the master's KDelta takes it (:273-299), the slave's
        # nbrKDelta reads the master's own layered kappa (:350), and the two sides' valueFractions part. MEASURED (Arrhenius
        # job 6831238): premise 3.947e-02, gate 5.729e-14
        a = plate_arm(fx, base, 'T_plate_layers_master', 'mappedWall', typ + v, typ + v)
        a['edits'] = [x if x[1] != MASTER else ('T', MASTER, typ + layers(fx) + ' ' + v) for x in a['edits']]
        arms.append(a)
    return arms, PLATE


# ---------------------------------------------------------------------------------------------------------------------
# turbulentTemperatureRadCoupledMixed: refValue the other side's cells, refGrad (qr + qrNbr)/kappa, valueFraction
# KDeltaNbr/(KDeltaNbr + alpha), alpha = kappa (1 + KDeltaNbr/KDeltaC) deltaCoeffs, KDeltaC the layers' 1/(sum l/kappa +
# SMALL) or GREAT (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:447-666)

def b_rad_coupled(fx, base):
    """compressible::turbulentTemperatureRadCoupledMixed: the plate a conjugate wall, no radiation (qr, qrNbr none, as
    these solvers have no radiation model). Arm T_plate: wrong, the plate adiabatic. Arm T_plate_layers: a solid layer
    (:510-536); wrong, the same coupling without it"""
    typ = 'type compressible::turbulentTemperatureRadCoupledMixed; Tnbr T; qrNbr none; qr none; kappaMethod fluidThermo; '
    v = 'value uniform 300;'
    return [plate_arm(fx, base, 'T_plate', 'mappedWall', typ + v, ADIABATIC),
            plate_arm(fx, base, 'T_plate_layers', 'mappedWall', typ + layers(fx) + ' ' + v, typ + v)], PLATE


# ---------------------------------------------------------------------------------------------------------------------
# humidityTemperatureCoupledMixed: valueFraction alpha/(alpha + myKDelta), refValue (KDeltaNbr nbrIntFld + mpCpdt TpOld +
# dmHfg)/alpha, alpha = KDeltaNbr + mpCpdt (humidityTemperatureCoupledMixedFvPatchScalarField.C:420-732). Without `mode`
# the side is not a fluid (fluid_ false, :254-257): mpCpdt and dmHfg are the neighbour's, zero when it is not a fluid
# either (:695-705), and the side couples as a conjugate wall. The modes do not run in these solvers. constantMass stops
# at construction: its wall density is the entry `rho`, a scalarField (:272), which the constructor has already read as
# the density field's NAME (getOrDefault<word>("rho", "rho"), :219), "Entry 'rho' has 1 excess tokens in stream
# 2(uniform 50)" (local premise, rhoCentralFoam and rhoSimpleFoam). The condensing modes look up the specie's mass
# fraction field (:505-515), which a pureMixture thermo does not have

def b_humidity(fx, base):
    """humidityTemperatureCoupledMixed, both sides without a mode. Arm T_plate: the conjugate coupling; wrong, the plate
    adiabatic. Arm T_plate_layers: the solid layers made harmonic into this side's myKDelta only (:474-484; the
    neighbour's KDeltaNbr is its kappa deltaCoeffs, :471); wrong, the same coupling without them"""
    typ = 'type humidityTemperatureCoupledMixed; kappaMethod fluidThermo; '
    v = 'value uniform 300;'
    return [plate_arm(fx, base, 'T_plate', 'mappedWall', typ + v, ADIABATIC),
            plate_arm(fx, base, 'T_plate_layers', 'mappedWall', typ + layers(fx) + ' ' + v, typ + v)], PLATE


# ---------------------------------------------------------------------------------------------------------------------
# fixedRho: a fixedValue on the solver's rho whose updateCoeffs sets psi_b p_b (fixedRhoFvPatchScalarField.C:73-86),
# built in librhoCentralFoam (its BCs/Make/files). rhoSimpleFoam reads 0/rho when it is there (createFields.H:13-24,
# READ_IF_PRESENT), so the condition goes in that file; the fixture has none, so the row writes one beside the case's
# system files and copies it in after blockMesh

def rho_file(entry):
    return fixtures.header('volScalarField', 'rho') + """
dimensions [1 -3 0 0 0 0 0];
internalField uniform 1.16;
boundaryField
{
    inlet { %s }
    outlet { type calculated; value uniform 1.16; }
    top { type calculated; value uniform 1.16; }
    bottom { type calculated; value uniform 1.16; }
    frontAndBack { type empty; }
}
""" % entry


def b_fixed_rho(fx, base):
    """rho on the inlet psi_b p_b, its `value` a density the inflow does not have (1.5 where p/(R T) gives 1.16). Wrong:
    calculated, the thermo's rho_b"""
    a = rows.arm('rho_inlet', 'rho', 'inlet', [], [])
    a['system'] = {'rho.orig': rho_file('type fixedRho; value uniform 1.5;')}
    a['wrong_system'] = {'rho.orig': rho_file('type calculated; value uniform 1.5;')}
    return [a], {'mesh_utils': ['cp system/rho.orig 0/rho'], 'libs': ['rhoCentralFoam'],
                 'compare': sorted(base) + ['rho']}


SOLVERS = 'rhoSimpleFoam rhoCentralFoam'

TYPES = {
    'compressible::thermalBaffle1D<hConstSolidThermoPhysics>': ('any', b_tb1d_const, SOLVERS, True),
    'compressible::thermalBaffle1D<hPowerSolidThermoPhysics>': ('any', b_tb1d_power, SOLVERS, False),
    'compressible::turbulentTemperatureCoupledBaffleMixed': ('any', b_coupled, SOLVERS, False),
    'compressible::turbulentTemperatureRadCoupledMixed': ('any', b_rad_coupled, SOLVERS, False),
    'humidityTemperatureCoupledMixed': ('any', b_humidity, SOLVERS, False),
    'fixedRho': ('any', b_fixed_rho, 'rhoSimpleFoam', True),
}
