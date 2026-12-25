"""rhoSimpleFoam's thermo at start-up and the energy equation's scheme names (unit RHOTHERMO).

  energyDivSchemeName   refusal, on the laminar rho fixture (divSchemes default none). EEqn.H builds fvm::div(phi, he)
                        with fvc::div(phi, K) for sensibleEnthalpy, fvc::div(phi, Ekp) for sensibleInternalEnergy, and
                        looks each up by that name (schemesLookupDetail.C:76-89). e_hNames: sensibleInternalEnergy with
                        div(phi,h) and div(phi,K) in place of div(phi,e) and div(phi,Ekp); h_eNames: sensibleEnthalpy
                        (fvSolution's h entries) with the fixture's e entries. OpenFOAM v2412 measured there: it stops at
                        Time = 1, "Entry 'div(phi,e)' not found in dictionary system/fvSchemes/divSchemes", and on
                        'div(phi,h)'. brae's default path ran both to the end, reading either form's entry; it refuses
                        each by name at start-up
  fixedGradient-negativeTStop
                        stop: T's top wall fixedGradient -1e5, so T_b = 300 - 1e5/64 = -1262.5 at start-up beside
                        cells at 300. heRhoThermo's constructor inverts T_b on a patch that does not fix T, seeded
                        with T_b (heRhoThermo.C:102-142), and OpenFOAM v2412 stops there, before the first Time, on
                        "Negative initial temperature T0: -1262.4999999999945" (thermoI.H:55-60). brae must stop there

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
    tp = fixtures.constant_files(fx)['thermophysicalProperties'].replace('sensibleInternalEnergy', 'sensibleEnthalpy')
    sol = fixtures.solution(fx, None).replace('"(U|e|k|omega|epsilon)"', '"(U|h|k|omega|epsilon)"').replace(
        ' e 0.7;', ' h 0.7;')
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


TYPES = {
    'energyDivSchemeName': ('lam', b_energy_names, 'rhoSimpleFoam', False),
    'fixedGradient-negativeTStop': ('any', b_negative_start_t, 'rhoSimpleFoam', False),
}
