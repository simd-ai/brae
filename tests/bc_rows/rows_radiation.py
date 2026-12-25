"""Rows of the P1 radiation model on rhoSimpleFoam (the user's decision of 2026-12-18): rows.py reads TYPES here
(unit_types). Every behaviour cited is OpenFOAM v2412's: src/thermophysicalModels/radiation/ for the model, its
submodels and the G conditions, src/fvOptions/sources/derived/radiation/ for the fvOption that couples it to the energy.

THE FIXTURE is the subsonic rhoSimpleFoam channel (a 300 K inflow between 350 K walls) with the `radiation` fvOption
(radiation.C:48-88): radiationModel P1, constantAbsorptionEmission a = e = 0.5 1/m, no scatter, and a G field whose
patches are all MarshakRadiation (T from T) unless an arm says otherwise; each patch's emissivity from
boundaryRadiationProperties (lookup), the top wall's 0.6, the others' 1. The G equation solves tight with PCG and DIC, its
solver in every stock P1 case. The model's source Sh enters the EEqn before its relaxation, so every arm moves T, rho and
the flow through it, and every field (G and qr included) is compared.

THE T PATCH ROWS: the model reads T_b as this EEqn's Tw.evaluate() gave it (mixedEnergyFvPatchScalarField.C:118,
gradientEnergyFvPatchScalarField.C:109). MarshakRadiation-outletInletTInflow and -outletInletTInflowLiquid under an inflow
outletInlet T, and -zeroGradientTLiquid, -fixedGradientTLiquid and -mixedTLiquid under squareBendLiq's thermo.
"""
import fixtures
import rows
import rows_rhothermo
import rows_tbaf


SIGMA = 5.670374e-08


def radiation_properties(solver_freq=1, emissivity=0.5, absorptivity=0.5, scatter=None):
    """constant/radiationProperties: P1 with constantAbsorptionEmission (constantAbsorptionEmission.C:58-61), noScatter
    or constantScatter (constantScatter.C:67-76), no soot"""
    sc = 'scatterModel none;\n'
    if scatter:
        sc = ('scatterModel constantScatter;\nconstantScatterCoeffs { sigma sigma [0 -1 0 0 0 0 0] %r; C C [0 0 0 0 0 0 0] '
              '%r; }\n' % scatter)
    return fixtures.header('dictionary', 'radiationProperties') + """
radiation on;
radiationModel P1;
solverFreq %d;
absorptionEmissionModel constantAbsorptionEmission;
constantAbsorptionEmissionCoeffs
{
    absorptivity absorptivity [0 -1 0 0 0 0 0] %r;
    emissivity emissivity [0 -1 0 0 0 0 0] %r;
    E E [1 -1 -3 0 0 0 0] 0;
}
%ssootModel none;
""" % (solver_freq, absorptivity, emissivity, sc)


def boundary_radiation_properties(more=()):
    """constant/boundaryRadiationProperties, lookup on every patch (boundaryRadiationPropertiesPatch.C:56, lookup.C:64-76);
    `more` the plate's two sides, which MarshakRadiation's emissivity lookup stops without ("Patch : plate_master is not
    found in the boundaryRadiationProperties", boundaryRadiationProperties.C:202)"""
    out = fixtures.header('dictionary', 'boundaryRadiationProperties') + '\n'
    for patch, e in (('inlet', 1), ('outlet', 1), ('top', 0.6), ('bottom', 1)) + tuple(more):
        out += '%s { type lookup; emissivity %r; absorptivity 0; }\n' % (patch, e)
    return out


FV_OPTIONS = fixtures.header('dictionary', 'fvOptions') + """
radiation
{
    type radiation;
    libs (radiationModels);
}
"""

G_SOLVER = ('solvers\n{\n    G { solver PCG; preconditioner DIC; tolerance 1e-13; relTol 0; maxIter 5000; }\n}\n')


def constant_files(**kw):
    return {'radiationProperties': radiation_properties(**kw),
            'boundaryRadiationProperties': boundary_radiation_properties(),
            'fvOptions': FV_OPTIONS}


def marshak():
    return 'type MarshakRadiation; value uniform 0;'


def g_field():
    """G MUST_READ (P1.C:53-64), [kg/s^3]; every patch MarshakRadiation"""
    return dict(cls='volScalarField', dims='[1 0 -3 0 0 0 0]', internal='uniform 0', patches={
        'inlet': marshak(), 'outlet': marshak(), 'top': marshak(), 'bottom': marshak(), 'frontAndBack': 'type empty;'})


def extra(fx, **kw):
    """the row's model, fields and comparison: G and the model's written qr and a beside the fixture's fields"""
    base = fixtures.base_fields(fx)
    return {'constant': constant_files(**kw), 'solution': G_SOLVER, 'fields': {'G': g_field()},
            'compare': sorted(list(base.keys()) + ['G', 'qr', 'a']), 'balance': True}


def g_fixed(T):
    """G fixed at the black-body 4 sigma T^4 of T"""
    return 'type fixedValue; value uniform %r;' % (4.0 * SIGMA * T ** 4)


# ---------------------------------------------------------------------------------------------------------------------

def b_marshak(fx, base):
    """MarshakRadiation (MarshakRadiationFvPatchScalarField.C:121-165): refValue 4 sigma T_b^4 of T's patch value as
    this EEqn's assembly evaluated it, valueFraction 1/(1 + gammaRad deltaCoeffs/Ep), Ep = e/(2(2 - e)) with the patch's
    boundaryRadiationProperties emissivity. top: a fixed 350 K wall of emissivity 0.6; wrong: zeroGradient, no exchange
    with the wall. outlet: T zeroGradient there, so T_b is the cell's at the assembly; wrong: G fixed at 4 sigma 300^4.
    outlet under an inletOutlet T: T_b as inletOutlet holds it at the assembly; wrong: the same fixed G. top with
    useImplicit true, which the condition never reads (its dictionary constructor bypasses fvPatchFieldBase::readDict,
    MarshakRadiationFvPatchScalarField.C:77, fvPatchFieldBase.C:106-109): brae takes it as OpenFOAM does; wrong:
    zeroGradient"""
    io = 'type inletOutlet; inletValue uniform 300; value uniform 300;'
    return [
        rows.arm('G_top_wall', 'G', 'top',
                 [('G', 'top', marshak())],
                 [('G', 'top', 'type zeroGradient;')]),
        rows.arm('G_outlet_zeroGradientT', 'G', 'outlet',
                 [('G', 'outlet', marshak())],
                 [('G', 'outlet', g_fixed(300.0))]),
        rows.arm('G_outlet_inletOutletT', 'G', 'outlet',
                 [('T', 'outlet', io), ('G', 'outlet', marshak())],
                 [('G', 'outlet', g_fixed(300.0))]),
        rows.arm('G_top_useImplicit', 'G', 'top',
                 [('G', 'top', 'type MarshakRadiation; useImplicit true; value uniform 0;')],
                 [('G', 'top', 'type zeroGradient;')]),
    ], extra(fx)


def b_marshak_fixed_temperature(fx, base):
    """MarshakRadiationFixedTemperature (MarshakRadiationFixedTemperatureFvPatchScalarField.C:136-170): refValue 4 sigma
    Trad^4 of its own Trad, the value its constructor sets from it (:80-85). bottom: Trad 1000 K, a hot radiating wall
    under a 350 K wall temperature; wrong: Trad 900 K. The same with useImplicit true, never read (its dictionary
    constructor bypasses fvPatchFieldBase::readDict, MarshakRadiationFixedTemperatureFvPatchScalarField.C:77)"""
    right = 'type MarshakRadiationFixedTemperature; Trad uniform 1000; value uniform 0;'
    wrong = 'type MarshakRadiationFixedTemperature; Trad uniform 900; value uniform 0;'
    implicit = 'type MarshakRadiationFixedTemperature; Trad uniform 1000; useImplicit true; value uniform 0;'
    return [
        rows.arm('G_bottom_Trad', 'G', 'bottom',
                 [('G', 'bottom', right)],
                 [('G', 'bottom', wrong)]),
        rows.arm('G_bottom_useImplicit', 'G', 'bottom',
                 [('G', 'bottom', implicit)],
                 [('G', 'bottom', wrong)]),
    ], extra(fx)


def b_coupling(fx, base):
    """the model coupled to the energy: Sh = Ru - fvm::Sp(4 Rp T^3/Cpv, he) - Rp T^3 (T - 4 he/Cpv) in the EEqn before its
    relaxation (radiationModel.C:247-262, radiation.C:76-87). energy: wrong, the medium's emission dropped (e = 0: no
    -4 e sigma T^4 in the G equation, Rp = 0 in Sh). solverFreq: the G equation solved at the first call and every third
    iteration after it (radiationModel.C:227-244); wrong: every iteration"""
    a = rows.arm('energy', 'T', None, [], [])
    a['wrong_constant'] = constant_files(emissivity=0.0)
    f = rows.arm('solverFreq', 'G', None, [], [])
    f['constant'] = constant_files(solver_freq=3)
    f['wrong_constant'] = constant_files(solver_freq=1)
    return [a, f], extra(fx)


def skew_schemes(fx, g_entry):
    """the fixture's fvSchemes with laplacian(gammaRad,G) named (P1.C:224-231 looks it up named-then-default)"""
    s = fixtures.schemes(fx, None)
    lap = 'laplacianSchemes\n{\n    default Gauss linear corrected;\n%s}\n' % (
        '    laplacian(gammaRad,G) %s;\n' % g_entry if g_entry else '')
    old = 'laplacianSchemes { default Gauss linear corrected; }\n'
    assert old in s
    return s.replace(old, lap)


def b_laplacian_scheme(fx, base):
    """G's own laplacian entry, named-then-default, on the sheared channel whose internal faces are non-orthogonal.
    G_uncorrected: `Gauss linear uncorrected` for G beside a corrected default (every other laplacian corrected);
    wrong: G corrected too. G_corrected: G on the default, the non-orthogonal correction's -V div(gammaMagSf correction)
    in its source (gaussLaplacianSchemes.C); wrong: `Gauss linear orthogonal` for G"""
    u = rows.arm('G_uncorrected', 'G', None, [], [])
    u['system'] = {'fvSchemes': skew_schemes(fx, 'Gauss linear uncorrected')}
    u['wrong_system'] = {'fvSchemes': skew_schemes(fx, None)}
    c = rows.arm('G_corrected', 'G', None, [], [])
    c['system'] = {'fvSchemes': skew_schemes(fx, None)}
    c['wrong_system'] = {'fvSchemes': skew_schemes(fx, 'Gauss linear orthogonal')}
    out = extra(fx)
    out['geometry'] = 'skew'
    return [u, c], out


def incident(kappa, qr, extra=''):
    return ('type fixedIncidentRadiation; %s qrIncident uniform %r; %sgradient uniform 0; value uniform 350;'
            % (kappa, qr, extra))


def b_fixed_incident_radiation(fx, base):
    """fixedIncidentRadiation on T (fixedIncidentRadiationFvPatchScalarField.C:145-169): a fixedGradient whose gradient
    is e (qrIncident - sigma T_b^4)/kappa(T_b), e the radiation model's absorption-emission e() on the patch (0.5 here),
    kappa temperatureCoupledBase's. top wall, qrIncident 1000 W/m2 against sigma 350^4 = 851: fluidThermo, the turbulence
    model's kappaEff; wrong: qrIncident 900. kappaFunction: kappaValue 0.5 W/m/K (temperatureCoupledBase.C:397-402); wrong:
    fluidThermo. kappaLookup of T (temperatureCoupledBase.C:347-389); wrong: fluidThermo. kappaTable: kappaValue a table
    of time, 0.2 at 0 to 1.0 at 20, evaluated at runTime.timeOutputValue() at every update (temperatureCoupledBase.C:
    397-402); wrong: held at its value at 0. useImplicit true, which the condition never reads (its dictionary
    constructor bypasses fvPatchFieldBase::readDict, fixedIncidentRadiationFvPatchScalarField.C:76): OpenFOAM's run with
    it and without it is the same to the last digit (MEASURED 0.0, every field), so its wrong form is the qrIncident one"""
    p = 'top'
    ft = 'kappaMethod fluidThermo;'
    fn = 'kappaMethod function; kappaValue constant 0.5; alphaValue constant 1;'
    tab = 'kappaMethod function; kappaValue table ((0 0.2) (20 1.0)); alphaValue constant 1;'
    tab0 = 'kappaMethod function; kappaValue constant 0.2; alphaValue constant 1;'
    lk = 'kappaMethod lookup; kappa T;'
    return [
        rows.arm('T_top_fluidThermo', 'T', p, [('T', p, incident(ft, 1000.0))], [('T', p, incident(ft, 900.0))]),
        rows.arm('T_top_kappaFunction', 'T', p, [('T', p, incident(fn, 1000.0))], [('T', p, incident(ft, 1000.0))]),
        rows.arm('T_top_kappaLookup', 'T', p, [('T', p, incident(lk, 1000.0))], [('T', p, incident(ft, 1000.0))]),
        rows.arm('T_top_kappaTable', 'T', p, [('T', p, incident(tab, 1000.0))], [('T', p, incident(tab0, 1000.0))]),
        rows.arm('T_top_useImplicit', 'T', p, [('T', p, incident(ft, 1000.0, 'useImplicit true; '))],
                 [('T', p, incident(ft, 900.0, 'useImplicit true; '))]),
    ], extra(fx)


def ewhf(entries):
    return 'type externalWallHeatFluxTemperature; kappaMethod fluidThermo; %s value uniform 350;' % entries


def b_ewhf_qr(fx, base):
    """externalWallHeatFluxTemperature reading the radiation model's qr on its patch
    (externalWallHeatFluxTemperatureFvPatchScalarField.C:98, :313-322): qr = lerp(qrPrevious, qr_b, qrRelaxation), then
    qrPrevious = qr, the flux mode's refGrad (q + qr)/kappa (:338-348), the coefficient mode's refValue and valueFraction
    by the sign of qr (:425-446). qrPrevious is written beside qrRelaxation and read back (:139-149, :524-530); it starts
    at zero. top: flux, q 0, so the wall's whole flux is the radiation's; wrong: qr none, qr ignored. top under the
    coefficient mode, h 10 W/m2/K to 400 K; wrong: qr none. top, flux, qrRelaxation 0.3: the state carried from one
    update to the next and across the restart; wrong: qrRelaxation 1. MEASURED premises (OpenFOAM, qr top, Arrhenius
    6896490): flux 8.860e-02, coefficient 9.293e-02, qrRelaxation 1.026e-04"""
    p = 'top'
    flux = 'mode flux; q uniform 0;'
    coeff = 'mode coefficient; h uniform 10; Ta constant 400;'
    return [
        rows.arm('T_top_flux', 'T', p, [('T', p, ewhf(flux + ' qr qr;'))], [('T', p, ewhf(flux + ' qr none;'))]),
        rows.arm('T_top_coefficient', 'T', p, [('T', p, ewhf(coeff + ' qr qr;'))], [('T', p, ewhf(coeff + ' qr none;'))]),
        rows.arm('T_top_qrRelaxation', 'T', p,
                 [('T', p, ewhf(flux + ' qr qr; qrRelaxation 0.3;'))],
                 [('T', p, ewhf(flux + ' qr qr; qrRelaxation 1;'))]),
    ], extra(fx)


# ---------------------------------------------------------------------------------------------------------------------
# The coupled conditions on rows_tbaf.py's plate (createBaffles -overwrite through the channel's third face row, the gap
# under it fed hot), with the radiation model: G on both sides of the plate is the fixture's bottom wall's, MarshakRadiation,
# so createBaffles writes it there, and the radiation model's qr on the plate is -gammaRad snGrad(G) of each side

def plate_extra(fx):
    out = extra(fx)
    out.update(rows_tbaf.PLATE)
    out['constant']['boundaryRadiationProperties'] = boundary_radiation_properties(
        ((rows_tbaf.MASTER, 0.8), (rows_tbaf.SLAVE, 0.8)))
    return out


def plate_base(base):
    return dict(base, G=g_field())


def tb1d_qr(fx, typ, entries):
    """thermalBaffle1D, hConst's constant-kappa solid (rows_tbaf.solid_const) or hPower's kappa0 (T/Tref)^3"""
    solid = rows_tbaf.solid_const(fx) if 'hConst' in typ else rows_tbaf.solid_power(fx, 3.0)
    return 'type %s; coupleGroup %s; thickness uniform 0.02; qs uniform 0; %s %s value uniform 300;' % (
        typ, rows_tbaf.GROUP, entries, solid)


def b_tb1d_qr(typ):
    def b(fx, base):
        """thermalBaffle1D reading the radiation model's qr on its side of the plate
        (thermalBaffle1DFvPatchScalarField.C:111, :366-374): qr = qrRelaxation qr_b + (1 - qrRelaxation) qrPrevious, then
        qrPrevious = qr, alpha = KDeltaSolid - qr/Tp (:394); qrPrevious is written and read back (:125-128, :435-437),
        zero at the start. qrRelaxation is read as an INTEGER: getOrDefaultCompat's default is the literal 1 (:109), so
        OpenFOAM v2412 stops on 0.3 ("Expected integral (int32), found non-integral value ... double 0.3", MEASURED,
        Arrhenius 6896433). T_plate_qr: wrong, qr none, qr ignored. T_plate_qrRelaxation2: qrRelaxation 2, qr = 2 qr_b -
        qrPrevious, the state carried from one update to the next; wrong: qrRelaxation 1. T_plate_qrPrevious:
        qrRelaxation 0 and qrPrevious 500, qr the state read from the entry and held; wrong: qrRelaxation 0 without it,
        zero. MEASURED premises (OpenFOAM, Arrhenius 6896490): hConst 1.773e-01, 1.065e+00, 2.617e+00; hPower
        2.103e-01, 1.143e+00, 1.994e+00 (qr on the plate)"""
        b0 = plate_base(base)
        return [
            rows_tbaf.plate_arm(fx, b0, 'T_plate_qr', 'wall', tb1d_qr(fx, typ, 'qr qr;'), tb1d_qr(fx, typ, 'qr none;')),
            rows_tbaf.plate_arm(fx, b0, 'T_plate_qrRelaxation2', 'wall', tb1d_qr(fx, typ, 'qr qr; qrRelaxation 2;'),
                                tb1d_qr(fx, typ, 'qr qr; qrRelaxation 1;')),
            rows_tbaf.plate_arm(fx, b0, 'T_plate_qrPrevious', 'wall',
                                tb1d_qr(fx, typ, 'qr qr; qrRelaxation 0; qrPrevious uniform 500;'),
                                tb1d_qr(fx, typ, 'qr qr; qrRelaxation 0;')),
        ], plate_extra(fx)
    return b


def b_rad_coupled_qr(fx, base):
    """compressible::turbulentTemperatureRadCoupledMixed reading qr on its own side and qrNbr, the neighbour's, mapped
    (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:218-219, :538-559): refGrad (qr + qrNbr)/kappa (:643-662).
    T_plate_qr: both; wrong: qr none and qrNbr none, the radiation ignored. T_plate_qrOwn: qr only; wrong: none.
    MEASURED premises (OpenFOAM, qr plate_slave, Arrhenius 6896490): 4.041e-01, 1.086e-01"""
    typ = 'type compressible::turbulentTemperatureRadCoupledMixed; Tnbr T; kappaMethod fluidThermo; '
    v = 'value uniform 300;'
    b0 = plate_base(base)
    return [
        rows_tbaf.plate_arm(fx, b0, 'T_plate_qr', 'mappedWall', typ + 'qr qr; qrNbr qr; ' + v,
                            typ + 'qr none; qrNbr none; ' + v),
        rows_tbaf.plate_arm(fx, b0, 'T_plate_qrOwn', 'mappedWall', typ + 'qr qr; qrNbr none; ' + v,
                            typ + 'qr none; qrNbr none; ' + v),
    ], plate_extra(fx)


def b_humidity_qr(fx, base):
    """humidityTemperatureCoupledMixed without a mode, reading qr on its own side and qrNbr, the neighbour's, mapped
    (humidityTemperatureCoupledMixedFvPatchScalarField.C:222-223, :707-726): alpha = KDeltaNbr + mpCpdt - (qr + qrNbr)/Tp.
    T_plate_qr: both; wrong: none. MEASURED premise (OpenFOAM, qr plate_slave, Arrhenius 6896490): 4.041e-01"""
    typ = 'type humidityTemperatureCoupledMixed; kappaMethod fluidThermo; '
    v = 'value uniform 300;'
    return [
        rows_tbaf.plate_arm(fx, plate_base(base), 'T_plate_qr', 'mappedWall', typ + 'qr qr; qrNbr qr; ' + v,
                            typ + 'qr none; qrNbr none; ' + v),
    ], plate_extra(fx)


def reversed_flow(fx, a):
    """the arm with the channel's flow reversed, the cells too, so every outlet face is inflow"""
    rev = 'uniform (%r 0 0)' % -rows.u_speed(fx)
    a['edits'] = [('U', 'inlet', 'type fixedValue; value %s;' % rev)] + a['edits']
    a['internal'] = {'U': rev}
    return a


def b_marshak_oi_inflow(fx, base):
    """MarshakRadiation under an inflow outletInlet T: T_b is the pre-solve cell (mixedEnergyFvPatchScalarField.C:118).
    Wrong: T zeroGradient"""
    oi = 'type outletInlet; outletValue uniform 350;'
    return [reversed_flow(fx, rows.arm('G_outlet', 'G', 'outlet', [('T', 'outlet', oi), ('G', 'outlet', marshak())],
                                       [('T', 'outlet', 'type zeroGradient;'), ('G', 'outlet', marshak())]))], extra(fx)


def b_marshak_oi_inflow_liquid(fx, base):
    """the same under squareBendLiq's thermo, outletValue 330. Wrong: T fixed at the outletValue"""
    oi = 'type outletInlet; outletValue uniform 330;'
    a = reversed_flow(fx, rows.arm('G_outlet', 'G', 'outlet', [('T', 'outlet', oi), ('G', 'outlet', marshak())],
                                   [('T', 'outlet', 'type fixedValue; value uniform 330;'), ('G', 'outlet', marshak())]))
    a['constant'] = {'thermophysicalProperties': rows_rhothermo.LIQUID}
    return [a], extra(fx)


def b_marshak_zg_liquid(fx, base):
    """MarshakRadiation on the outlet under a zeroGradient T and squareBendLiq's thermo, the flow forward and reversed: T_b
    is the pre-solve cell (gradientEnergyFvPatchScalarField.C:109). Wrong: G fixed at 4 sigma 300^4"""
    arms = []
    for name, rev in (('G_outlet', False), ('G_outlet_inflow', True)):
        a = rows.arm(name, 'G', 'outlet', [('G', 'outlet', marshak())], [('G', 'outlet', g_fixed(300.0))])
        a = reversed_flow(fx, a) if rev else a
        a['constant'] = {'thermophysicalProperties': rows_rhothermo.LIQUID}
        arms.append(a)
    return arms, extra(fx)


def b_marshak_fg_liquid(fx, base):
    """MarshakRadiation on the outlet under a fixedGradient 20 T and squareBendLiq's thermo, the flow forward and reversed:
    T_b is the cell plus the gradient over deltaCoeffs, in T (gradientEnergyFvPatchScalarField.C:109). Wrong: G fixed at 4
    sigma 300^4"""
    fg = ('T', 'outlet', 'type fixedGradient; gradient uniform 20;')
    arms = []
    for name, rev in (('G_outlet', False), ('G_outlet_inflow', True)):
        a = rows.arm(name, 'G', 'outlet', [fg, ('G', 'outlet', marshak())], [fg, ('G', 'outlet', g_fixed(300.0))])
        a = reversed_flow(fx, a) if rev else a
        a['constant'] = {'thermophysicalProperties': rows_rhothermo.LIQUID}
        arms.append(a)
    return arms, extra(fx)


def b_marshak_mixed_liquid(fx, base):
    """...and under a mixed T (valueFraction 0.3, refValue 350), the blend in T (mixedEnergyFvPatchScalarField.C:118).
    Wrong: G fixed at 4 sigma 300^4"""
    mx = ('T', 'outlet', 'type mixed; refValue uniform 350; refGradient uniform 0; valueFraction uniform 0.3; '
          'value uniform 300;')
    a = rows.arm('G_outlet', 'G', 'outlet', [mx, ('G', 'outlet', marshak())], [mx, ('G', 'outlet', g_fixed(300.0))])
    a['constant'] = {'thermophysicalProperties': rows_rhothermo.LIQUID}
    return [a], extra(fx)


TYPES = {
    'compressible::thermalBaffle1D<hConstSolidThermoPhysics>-qr':
        ('ras', b_tb1d_qr('compressible::thermalBaffle1D<hConstSolidThermoPhysics>'), 'rhoSimpleFoam', True),
    'compressible::thermalBaffle1D<hPowerSolidThermoPhysics>-qr':
        ('ras', b_tb1d_qr('compressible::thermalBaffle1D<hPowerSolidThermoPhysics>'), 'rhoSimpleFoam', False),
    'compressible::turbulentTemperatureRadCoupledMixed-qr': ('ras', b_rad_coupled_qr, 'rhoSimpleFoam', False),
    'humidityTemperatureCoupledMixed-qr': ('ras', b_humidity_qr, 'rhoSimpleFoam', False),
    'externalWallHeatFluxTemperature-qr': ('ras', b_ewhf_qr, 'rhoSimpleFoam', True),
    'fixedIncidentRadiation': ('ras', b_fixed_incident_radiation, 'rhoSimpleFoam', True),
    'MarshakRadiation': ('ras', b_marshak, 'rhoSimpleFoam', True),
    'MarshakRadiationFixedTemperature': ('ras', b_marshak_fixed_temperature, 'rhoSimpleFoam', True),
    'MarshakRadiation-outletInletTInflow': ('ras', b_marshak_oi_inflow, 'rhoSimpleFoam', False),
    'MarshakRadiation-outletInletTInflowLiquid': ('ras', b_marshak_oi_inflow_liquid, 'rhoSimpleFoam', False),
    'MarshakRadiation-zeroGradientTLiquid': ('ras', b_marshak_zg_liquid, 'rhoSimpleFoam', False),
    'MarshakRadiation-fixedGradientTLiquid': ('ras', b_marshak_fg_liquid, 'rhoSimpleFoam', True),
    'MarshakRadiation-mixedTLiquid': ('ras', b_marshak_mixed_liquid, 'rhoSimpleFoam', True),
    'radiationP1-coupling': ('ras', b_coupling, 'rhoSimpleFoam', True),
    'radiationP1-laplacianScheme': ('ras', b_laplacian_scheme, 'rhoSimpleFoam', False),
}
