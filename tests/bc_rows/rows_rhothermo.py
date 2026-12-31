"""rhoSimpleFoam's thermo at start-up and the energy equation's scheme names (unit RHOTHERMO).

  energyDivSchemeName   refusal, on the laminar rho fixture (divSchemes default none). EEqn.H builds fvm::div(phi, he)
                        with fvc::div(phi, K) for sensibleEnthalpy, fvc::div(phi, Ekp) for sensibleInternalEnergy, and
                        looks each up by that name (schemesLookupDetail.C:76-89). e_hNames: sensibleInternalEnergy with
                        div(phi,h) and div(phi,K) in place of div(phi,e) and div(phi,Ekp); h_eNames: sensibleEnthalpy
                        (fvSolution's h entries) with the fixture's e entries. OpenFOAM v2412 measured there: it stops at
                        Time = 1, "Entry 'div(phi,e)' not found in dictionary \"system/fvSchemes/divSchemes\"", and on
                        'div(phi,h)'. brae must refuse each by name at start-up
  energyKineticName     stop, on the laminar rho fixture: the kinetic term under the other form's name, div(phi,K) beside
                        div(phi,e) (e_K), div(phi,Ekp) beside div(phi,h) (h_Ekp). OpenFOAM stops at Time = 1, "Entry
                        'div(phi,Ekp)' not found in dictionary \"system/fvSchemes/divSchemes\"" (dictionary.C:363-366),
                        and on 'div(phi,K)'. brae must stop with that text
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


def kinetic_stop(name, key, fx):
    return ('Entry \'%s\' not found in dictionary "system/fvSchemes/divSchemes"' % key.replace('(', r'\(').replace(')', r'\)'),
            'the %s energy equation looking up %s' % (name, key))


def b_energy_kinetic_names(fx, base):
    """the kinetic term under the other energy form's name: OpenFOAM stops at Time = 1 on the missing entry, brae must
    stop with its message"""
    s = fixtures.schemes(fx, None)
    a = rows.arm('e_K', 'T', None, [], [])
    a['system'] = {'fvSchemes': s.replace('div(phi,Ekp)', 'div(phi,K)')}
    a['stop'] = kinetic_stop('e', 'div(phi,Ekp)', fx)
    tp, sol = h_form(fx)
    b = rows.arm('h_Ekp', 'T', None, [], [])
    b['constant'] = {'thermophysicalProperties': tp}
    b['system'] = {'fvSolution': sol, 'fvSchemes': s.replace('div(phi,e)', 'div(phi,h)')}
    b['stop'] = kinetic_stop('h', 'div(phi,K)', fx)
    return [a, b]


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


TYPES = {
    'energyDivSchemeName': ('lam', b_energy_names, 'rhoSimpleFoam', False),
    'energyDivSchemeQuoted': ('lam', b_energy_quoted, 'rhoSimpleFoam', False),
    'energyKineticName': ('lam', b_energy_kinetic_names, 'rhoSimpleFoam', False),
    'calculated-T': ('lam', b_calculated_t('calculated'), 'rhoSimpleFoam', False),
    'extrapolatedCalculated-T': ('lam', b_calculated_t('extrapolatedCalculated'), 'rhoSimpleFoam', False),
    'fixedGradient-negativeTStop': ('any', b_negative_start_t, 'rhoSimpleFoam', False),
    'fixedGradient-negativeTStopLiquid': ('ke', b_negative_start_t_liquid, 'rhoSimpleFoam', False),
}
