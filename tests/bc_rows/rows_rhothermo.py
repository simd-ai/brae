"""rhoSimpleFoam's thermo at start-up and the energy equation's scheme names (unit RHOTHERMO).

  energyDivSchemeName   refusal, on the laminar rho fixture (divSchemes default none). EEqn.H builds fvm::div(phi, he)
                        with fvc::div(phi, K) for sensibleEnthalpy, fvc::div(phi, Ekp) for sensibleInternalEnergy, and
                        looks each up by that name (schemesLookupDetail.C:76-89). e_hNames: sensibleInternalEnergy with
                        div(phi,h) and div(phi,K) in place of div(phi,e) and div(phi,Ekp); h_eNames: sensibleEnthalpy
                        (fvSolution's h entries) with the fixture's e entries. OpenFOAM v2412 measured there: it stops at
                        Time = 1, "Entry 'div(phi,e)' not found in dictionary system/fvSchemes/divSchemes", and on
                        'div(phi,h)'. brae must refuse each by name at start-up
  energyDivSchemeQuoted gate: the same names as quoted keys, "div(phi,e)" and "div(phi,Ekp)" (e_quoted), "div(phi,h)"
                        and "div(phi,K)" (h_quoted). A quoted key is hashed by its own text as well as kept as a pattern
                        (dictionary.C:684-693), and csearch looks the name up in that table first
                        (dictionarySearch.C:272-278), so OpenFOAM v2412 runs both. Wrong: the energy's entry linear
  calculated-T, extrapolatedCalculated-T
                        stop: T's outlet calculated (extrapolatedCalculated), value 300. he keeps T's type
                        (basicThermo::heBoundaryTypes, basicThermo.C:198-233), and OpenFOAM v2412 stops at Time = 1 when
                        the first energy assembly asks it for coefficients, "cannot be called for a
                        calculatedFvPatchField" (calculatedFvPatchField.C:138-197). brae must stop with that text
  fixedGradient-negativeTStop
                        stop: T's top wall fixedGradient -1e5, so T_b = 300 - 1e5/64 = -1262.5 at start-up beside
                        cells at 300. heRhoThermo's constructor inverts T_b on a patch that does not fix T, seeded
                        with T_b (heRhoThermo.C:102-142), and OpenFOAM v2412 stops there, before the first Time, on
                        "Negative initial temperature T0: -1262.4999999999945" (thermoI.H:55-60). brae must stop there
  fixedGradient-negativeTStopLiquid
                        stop: the same on the kEpsilon fixture with squareBendLiq's thermo (properties liquid, H2O),
                        whose T(he) carries the same negative-seed stop
  inletOutlet-TStartLiquid, outletInlet-TStartLiquid
                        gate: squareBendLiq's thermo, the flow reversed so every outlet face is inflow; T's outlet
                        inletOutlet (inletValue 330) or outletInlet (outletValue 330), `value` 320. The thermo is
                        built on the stored value (heThermo.C:79, heRhoThermo.C:112), where the liquid's fixed-type
                        faces took the inletValue or outletValue. Wrong: `value` 330. Not the forward flow: there
                        OpenFOAM's T is NaN by step 20 under outletInlet, and inletOutlet's start was 4.0e-07 from its
                        wrong form
  outletInlet-TInflowLiquid
                        gate: the same, outletInlet at 330 with no `value`: on inflow T_b is the pre-solve cell
                        (mixedEnergyFvPatchScalarField.C:118), not the outletValue. Wrong: zeroGradient
  fixedGradient-TLiquid, mixed-TLiquid, uniformFixedGradient-TLiquid, uniformMixed-TLiquid
                        gate: squareBendLiq's thermo, T's outlet fixedGradient 20 (the flow forward and reversed) or
                        mixed (valueFraction 0.3, refValue 350, refGradient 0 or 20), or their uniform forms. he's
                        gradientEnergy and mixedEnergy take T's evaluate, in T, and Cpv(p_b, Tw) and he(p_b, Tref) from it
                        at every EEqn (mixedEnergyFvPatchScalarField.C:118-128); the thermo starts on the constructor's
                        evaluate, or on the uniform forms' `value` when given (uniformMixedFvPatchField.C:111-118).
                        Wrong: zeroGradient
  fixedGradient-TLiquidWall, mixed-TLiquidWall
                        gate: the same on the top wall, fixedGradient 2000 or mixed (valueFraction 0.3, refValue 350,
                        refGradient 20). Wrong: zeroGradient

rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows


def b_energy_names(fx, base):
    """sensibleInternalEnergy with the h-form's div entries, and sensibleEnthalpy with the e-form's: OpenFOAM stops at
    Time = 1 on the missing entry, brae must refuse it by name"""
    h_names = fixtures.schemes(fx, None).replace('div(phi,e)', 'div(phi,h)').replace('div(phi,Ekp)', 'div(phi,K)')
    a = rows.arm('e_hNames', 'T', None, [], [])
    a['system'] = {'fvSchemes': h_names}
    a['refused'] = r"fvSchemes divSchemes has (no '|`default none` and no `)div\(phi,e\)['`] entry"
    tp, sol = h_form(fx)
    b = rows.arm('h_eNames', 'T', None, [], [])
    b['constant'] = {'thermophysicalProperties': tp}
    b['system'] = {'fvSolution': sol}
    b['refused'] = r"fvSchemes divSchemes has (no '|`default none` and no `)div\(phi,h\)['`] entry"
    return [a, b]


NEGATIVE_T0 = r'Negative initial temperature T0: (?P<value>-?\d+(?:\.\d*)?(?:e[-+]?\d+)?)'


def b_negative_start_t(fx, base):
    """T's top wall fixedGradient -1e5, T_b -1262.5 at start-up: OpenFOAM stops in the thermo's constructor on that seed,
    brae must stop there with its message. Wrong: the gradient 0"""
    a = rows.arm('T_top', 'T', 'top', [('T', 'top', 'type fixedGradient; gradient uniform -1e5;')],
                 [('T', 'top', 'type fixedGradient; gradient uniform 0;')])
    a['stop'] = (NEGATIVE_T0, "species::thermo::T's negative initial temperature, from T_b at the thermo's construction")
    a['stop_time'] = True
    return [a]


def h_form(fx):
    """sensibleEnthalpy in place of the fixture's sensibleInternalEnergy: thermophysicalProperties and fvSolution"""
    tp = fixtures.constant_files(fx)['thermophysicalProperties'].replace('sensibleInternalEnergy', 'sensibleEnthalpy')
    sol = fixtures.solution(fx, None).replace('"(U|e|k|omega|epsilon)"', '"(U|h|k|omega|epsilon)"').replace(
        ' e 0.7;', ' h 0.7;')
    return tp, sol


def b_energy_quoted(fx, base):
    """each energy form's two div entries under quoted keys: OpenFOAM finds them by name and runs, brae must run them.
    Wrong: the energy's entry linear"""
    e = fixtures.schemes(fx, None).replace('div(phi,e) ', '"div(phi,e)" ').replace('div(phi,Ekp) ', '"div(phi,Ekp)" ')
    a = rows.arm('e_quoted', 'T', None, [], [])
    a['system'] = {'fvSchemes': e}
    a['wrong_system'] = {'fvSchemes': e.replace('"div(phi,e)" bounded Gauss upwind;', '"div(phi,e)" bounded Gauss linear;')}
    h = e.replace('"div(phi,e)"', '"div(phi,h)"').replace('"div(phi,Ekp)"', '"div(phi,K)"')
    tp, sol = h_form(fx)
    b = rows.arm('h_quoted', 'T', None, [], [])
    b['constant'] = {'thermophysicalProperties': tp}
    b['system'] = {'fvSolution': sol, 'fvSchemes': h}
    b['wrong_system'] = {'fvSchemes': h.replace('"div(phi,h)" bounded Gauss upwind;', '"div(phi,h)" bounded Gauss linear;')}
    return [a, b]


CALCULATED_STOP = r'cannot be called for a calculatedFvPatchField'


def b_calculated_t(typ):
    def b(fx, base):
        a = rows.arm('T_outlet', 'T', 'outlet', [('T', 'outlet', 'type %s; value uniform 300;' % typ)],
                     [('T', 'outlet', 'type zeroGradient;')])
        a['stop'] = (CALCULATED_STOP, "he's %s patch asked for its coefficients at the first energy assembly" % typ)
        return [a]
    b.__doc__ = '%s on T\'s outlet: OpenFOAM stops at Time = 1, brae must stop with its text' % typ
    return b


LIQUID = fixtures.header('dictionary', 'thermophysicalProperties') + """
thermoType { type heRhoThermo; mixture pureMixture; properties liquid; energy sensibleInternalEnergy; }
mixture { H2O; }
"""


def b_negative_start_t_liquid(fx, base):
    """the gas row's T_b -1262.5 under H2O: OpenFOAM stops in the thermo's constructor on that seed, brae must stop
    there with its message. Wrong: the gradient 0"""
    arms = b_negative_start_t(fx, base)
    for a in arms:
        a['constant'] = {'thermophysicalProperties': LIQUID}
    return arms


def liquid_arm(fx, name, cond, wrong, reverse=False):
    """T's outlet under the liquid thermo, the flow reversed when asked so every outlet face is inflow"""
    a = rows.arm(name, 'T', 'outlet', [('T', 'outlet', cond)], [('T', 'outlet', wrong)])
    a['constant'] = {'thermophysicalProperties': LIQUID}
    if reverse:
        rev = 'uniform (%r 0 0)' % -rows.u_speed(fx)
        a['edits'] = [('U', 'inlet', 'type fixedValue; value %s;' % rev)] + a['edits']
        a['internal'] = {'U': rev}
    return a


def b_io_start_liquid(fx, base):
    """inletOutlet at 330 with every face inflow, starting at its `value` 320. Wrong: `value` 330"""
    io = 'type inletOutlet; inletValue uniform 330;'
    return [liquid_arm(fx, 'T_outlet', io + ' value uniform 320;', io + ' value uniform 330;', reverse=True)]


def b_oi_start_liquid(fx, base):
    """outletInlet at 330 with every face inflow, starting at its `value` 320. Wrong: `value` 330"""
    oi = 'type outletInlet; outletValue uniform 330;'
    return [liquid_arm(fx, 'T_outlet', oi + ' value uniform 320;', oi + ' value uniform 330;', reverse=True)]


def b_oi_inflow_liquid(fx, base):
    """outletInlet at 330 with every face inflow, no `value`. Wrong: zeroGradient"""
    oi = 'type outletInlet; outletValue uniform 330;'
    return [liquid_arm(fx, 'T_outlet', oi, 'type zeroGradient;', reverse=True)]


def b_fg_liquid(fx, base):
    """fixedGradient 20 with the flow forward and reversed, and with a `value` its constructor does not read
    (fixedGradientFvPatchField.C:88). Wrong: zeroGradient"""
    fg = 'type fixedGradient; gradient uniform 20;'
    return [liquid_arm(fx, 'T_outlet', fg, 'type zeroGradient;'),
            liquid_arm(fx, 'T_outlet_inflow', fg, 'type zeroGradient;', reverse=True),
            liquid_arm(fx, 'T_outlet_value', fg + ' value uniform 320;', 'type zeroGradient;')]


def b_mixed_liquid(fx, base):
    """mixed at valueFraction 0.3 and refValue 350, refGradient 0, or 20 with the flow forward and reversed.
    Wrong: zeroGradient"""
    mx = 'type mixed; refValue uniform 350; refGradient uniform %s; valueFraction uniform 0.3; value uniform 300;'
    return [liquid_arm(fx, 'T_outlet', mx % 0, 'type zeroGradient;'),
            liquid_arm(fx, 'T_outlet_refGradient', mx % 20, 'type zeroGradient;'),
            liquid_arm(fx, 'T_outlet_refGradient_inflow', mx % 20, 'type zeroGradient;', reverse=True)]


def b_ufg_liquid(fx, base):
    """uniformFixedGradient 20 with the flow forward and reversed, and starting on its `value` 320. Wrong: zeroGradient"""
    ufg = 'type uniformFixedGradient; uniformGradient constant 20;'
    return [liquid_arm(fx, 'T_outlet', ufg, 'type zeroGradient;'),
            liquid_arm(fx, 'T_outlet_inflow', ufg, 'type zeroGradient;', reverse=True),
            liquid_arm(fx, 'T_outlet_value', ufg + ' value uniform 320;', 'type zeroGradient;')]


def b_umx_liquid(fx, base):
    """uniformMixed at uniformValueFraction 0.3 and uniformValue 350, and starting on its `value` 320. Wrong: zeroGradient"""
    umx = ('type uniformMixed; uniformValue constant 350; uniformGradient constant 0; '
           'uniformValueFraction constant 0.3;')
    return [liquid_arm(fx, 'T_outlet', umx, 'type zeroGradient;'),
            liquid_arm(fx, 'T_outlet_value', umx + ' value uniform 320;', 'type zeroGradient;')]


def wall_arm(cond):
    """T's top wall under the liquid thermo. Wrong: zeroGradient"""
    a = rows.arm('T_top', 'T', 'top', [('T', 'top', cond)], [('T', 'top', 'type zeroGradient;')])
    a['constant'] = {'thermophysicalProperties': LIQUID}
    return a


def b_fg_liquid_wall(fx, base):
    """fixedGradient 2000 on the top wall. Wrong: zeroGradient"""
    return [wall_arm('type fixedGradient; gradient uniform 2000;')]


def b_mixed_liquid_wall(fx, base):
    """mixed at valueFraction 0.3, refValue 350 and refGradient 20 on the top wall. Wrong: zeroGradient"""
    return [wall_arm('type mixed; refValue uniform 350; refGradient uniform 20; valueFraction uniform 0.3; '
                     'value uniform 300;')]


TYPES = {
    'energyDivSchemeName': ('lam', b_energy_names, 'rhoSimpleFoam', False),
    'energyDivSchemeQuoted': ('lam', b_energy_quoted, 'rhoSimpleFoam', False),
    'calculated-T': ('lam', b_calculated_t('calculated'), 'rhoSimpleFoam', False),
    'extrapolatedCalculated-T': ('lam', b_calculated_t('extrapolatedCalculated'), 'rhoSimpleFoam', False),
    'fixedGradient-negativeTStop': ('any', b_negative_start_t, 'rhoSimpleFoam', False),
    'fixedGradient-negativeTStopLiquid': ('ke', b_negative_start_t_liquid, 'rhoSimpleFoam', False),
    'inletOutlet-TStartLiquid': ('ras', b_io_start_liquid, 'rhoSimpleFoam', False),
    'outletInlet-TStartLiquid': ('ras', b_oi_start_liquid, 'rhoSimpleFoam', False),
    'outletInlet-TInflowLiquid': ('ras', b_oi_inflow_liquid, 'rhoSimpleFoam', False),
    'fixedGradient-TLiquid': ('ras', b_fg_liquid, 'rhoSimpleFoam', True),
    'mixed-TLiquid': ('ras', b_mixed_liquid, 'rhoSimpleFoam', True),
    'uniformFixedGradient-TLiquid': ('ras', b_ufg_liquid, 'rhoSimpleFoam', True),
    'uniformMixed-TLiquid': ('ras', b_umx_liquid, 'rhoSimpleFoam', True),
    'fixedGradient-TLiquidWall': ('ras', b_fg_liquid_wall, 'rhoSimpleFoam', True),
    'mixed-TLiquidWall': ('ras', b_mixed_liquid_wall, 'rhoSimpleFoam', True),
}
