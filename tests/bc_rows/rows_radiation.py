"""Rows of the P1 radiation model on rhoSimpleFoam (the user's decision of 2026-12-18): rows.py reads TYPES here
(unit_types). Every behaviour cited is OpenFOAM v2412's: src/thermophysicalModels/radiation/ for the model, its
submodels and the G conditions, src/fvOptions/sources/derived/radiation/ for the fvOption that couples it to the energy.

THE FIXTURE is the subsonic rhoSimpleFoam channel (a 300 K inflow between 350 K walls) with the `radiation` fvOption
(radiation.C:48-88): radiationModel P1, constantAbsorptionEmission a = e = 0.5 1/m, no scatter, and a G field whose
patches are all MarshakRadiation (T from T) unless an arm says otherwise; each patch's emissivity from
boundaryRadiationProperties (lookup), the top wall's 0.6, the others' 1. The G equation solves tight with PCG and DIC, its
solver in every stock P1 case. The model's source Sh enters the EEqn before its relaxation, so every arm moves T, rho and
the flow through it, and every field (G and qr included) is compared.
"""
import fixtures
import rows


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


def boundary_radiation_properties():
    """constant/boundaryRadiationProperties, lookup on every patch (boundaryRadiationPropertiesPatch.C:56, lookup.C:64-76)"""
    out = fixtures.header('dictionary', 'boundaryRadiationProperties') + '\n'
    for patch, e in (('inlet', 1), ('outlet', 1), ('top', 0.6), ('bottom', 1)):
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


TYPES = {
    'fixedIncidentRadiation': ('ras', b_fixed_incident_radiation, 'rhoSimpleFoam', True),
    'MarshakRadiation': ('ras', b_marshak, 'rhoSimpleFoam', True),
    'MarshakRadiationFixedTemperature': ('ras', b_marshak_fixed_temperature, 'rhoSimpleFoam', True),
    'radiationP1-coupling': ('ras', b_coupling, 'rhoSimpleFoam', True),
    'radiationP1-laplacianScheme': ('ras', b_laplacian_scheme, 'rhoSimpleFoam', False),
}
