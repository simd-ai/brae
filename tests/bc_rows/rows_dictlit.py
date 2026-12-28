"""One entry per keyword and literal switches (unit DICTLIT). OpenFOAM keeps one entry per keyword, the one written last
(dictionary.C:641-670), and Switch::getOrAddToDict looks its key up literally (Switch.C:174-182), so a pattern keyword
does not answer it. brae kept an earlier p0's form beside a later one and refused both orders, asked for a <field>Final
factor under BRAE_SIMPLEFOAM_V2's SIMPLE, and let a pattern answer decayControl and useSigma.

  uniformTotalPressure-p0TwoForms  the inlet's p0 (uniformTotalPressureFvPatchScalarField.C:68) as a table then a
                                 constant block (OpenFOAM: the block), and as a constant block then a table (OpenFOAM:
                                 the table). Wrong: the other one
  uniformTotalPressure-p0CoeffsUnused  p0Coeffs beside p0, in either order: a number is a constant (wrong: the table);
                                 an inline table is built from p0Coeffs (Function1New.C:76-128, Table.C:44-82; wrong: the
                                 inline one); `constant` reads p0Coeffs' value (Constant.C:51-76), and a table beside a
                                 p0Coeffs with no values stops OpenFOAM: brae refuses both
  fvSolution-finalTableGamg      simpleFoam with GAMG on U, k and omega and `".*Final"` a table, which SIMPLE never asks
                                 for (fvMatrix.C:1250-1263). Under BRAE_SIMPLEFOAM_V2=1 the turbulence preconditioner's
                                 choice asked for kFinal and refused the table. Wrong: ".*" 0.7
  turbulenceProperties-decayPattern  kOmegaSSTCoeffs { "decayContro." on; omegaInf ..; kInf ..; }: decayControl is
                                 looked up literally (kOmegaSSTBase.C:408-416), so OpenFOAM runs with it off. Wrong:
                                 decayControl on, written literally
  turbulenceProperties-desSigmaPattern  kOmegaSSTDDES with kOmegaSSTDDESCoeffs { "useSigm." on; }: useSigma is looked up
                                 literally (kOmegaSSTDES.C:195-199), so it is off. Wrong: useSigma on, written literally
  turbulenceProperties-iddesFeCdt2  kOmegaSSTIDDES with `fe false` and with Cdt2 5 (kOmegaSSTIDDES.C:84-130,
                                 :168-175, :195-202): brae carries neither, so it refuses both by name

SpalartAllmarasDES's lowReCorrection and useSigma and SpalartAllmarasIDDES's fe are read the same way, literally
(SpalartAllmarasDES.C:195-217, SpalartAllmarasIDDES.C:203-207); the fixtures hold no nuTilda, so no row runs them.

The controls: BRAE_CONTROL_P0_EARLIER_KEPT=1 keeps an earlier p0's form beside the later (both arms refused);
BRAE_CONTROL_P0_COEFFS_ALWAYS=1 takes p0Coeffs' table whatever p0's form, as written (p0CoeffsUnused runs it);
BRAE_CONTROL_IDDES_FE_CDT2_IGNORED=1 runs kOmegaSSTIDDES with neither refused;
BRAE_CONTROL_RELAX_FINAL_SIMPLE=1 with BRAE_SIMPLEFOAM_V2=1 asks for kFinal under SIMPLE (refused);
BRAE_CONTROL_SWITCH_PATTERN_KEYS=1 lets a pattern answer a switch (decayControl and useSigma refused).
rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows
import rows_dictget
import rows_dictswitch
import rows_prs
import rows_schemekeys
import rows_smisc


def b_p0_two_forms(fx, base):
    """uniformTotalPressure's p0 a table then a constant block, and a constant block then a table. Wrong: the other"""
    pf = rows.pressure(fx)
    patch, p0, _ = rows_prs.total_site(fx)
    rise = 0.3 * (p0 - rows_prs.level(fx))
    table = 'p0 table ((0 %r) (%r %r));' % (p0, rows_smisc.t_end(fx), p0 + rise)
    block = 'p0 { type constant; value %r; }' % p0
    tail = 'value uniform %r;' % rows_prs.level(fx)
    entry = lambda body: 'type uniformTotalPressure; %s %s' % (body, tail)
    arms = []
    for name, right, wrong in (('tableThenBlock', table + ' ' + block, table),
                               ('blockThenTable', block + ' ' + table, 'p0 constant %r;' % p0)):
        e, types = rows_prs.total_edits(fx, base, entry(right))
        arms.append(rows.arm(name, pf, patch, e, [(pf, patch, entry(wrong))], types))
    return arms


def b_p0_coeffs_unused(fx, base):
    """p0Coeffs beside p0: a number is a constant and p0Coeffs unused; `table` with its points is built from p0Coeffs
    alone; `constant` reads its value from p0Coeffs (Function1New.C:76-128, Table.C:44-82, Constant.C:51-76), which
    brae refuses, as it does a table beside a p0Coeffs with no values. Wrong: the other table"""
    pf = rows.pressure(fx)
    patch, p0, _ = rows_prs.total_site(fx)
    rise = 0.3 * (p0 - rows_prs.level(fx))
    t1 = rows_smisc.t_end(fx)
    ramp = '((0 %r) (%r %r))' % (p0, t1, p0 + rise)
    coeffs = 'p0Coeffs { values %s; }' % ramp
    tail = 'value uniform %r;' % rows_prs.level(fx)
    entry = lambda body: 'type uniformTotalPressure; %s %s' % (body, tail)
    as_ramp = entry('p0 table %s;' % ramp)
    as_constant = entry('p0 %r;' % p0)
    arms = []
    for name, right, wrong in (('numberThenCoeffs', 'p0 %r; %s' % (p0, coeffs), as_ramp),
                               ('coeffsThenNumber', '%s p0 %r;' % (coeffs, p0), as_ramp),
                               ('inlineThenCoeffs', 'p0 table ((0 %r) (%r %r)); %s' % (p0, t1, p0, coeffs), as_constant),
                               ('coeffsThenInline', '%s p0 table ((0 %r) (%r %r));' % (coeffs, p0, t1, p0), as_constant)):
        e, types = rows_prs.total_edits(fx, base, entry(right))
        arms.append(rows.arm(name, pf, patch, e, [(pf, patch, wrong)], types))
    for name, right, said in (('constantBeside', 'p0 constant %r; %s' % (p0, coeffs), 'constant'),
                              ('inlineNoValues', 'p0 table %s; p0Coeffs { outOfBounds clamp; }' % ramp, 'table')):
        e, types = rows_prs.total_edits(fx, base, entry(right))
        a = rows.arm(name, pf, patch, e, [], types)
        a['refused'] = r'p0 `%s` beside a p0Coeffs dictionary' % said
        arms.append(a)
    return arms


SOLV = ('"(U|k|omega|epsilon)(|Final)" { solver smoothSolver; smoother symGaussSeidel; nSweeps 1; tolerance 1e-13; '
        'relTol 0; maxIter 5000; }')
GAMG = '"(U|k|omega|epsilon)(|Final)" { solver GAMG; smoother GaussSeidel; tolerance 1e-13; relTol 0; maxIter 5000; }'


def b_final_table_gamg(fx, base):
    """GAMG on U, k and omega, the equations relaxed 0.9 beside `".*Final"` a table SIMPLE never asks for. Wrong:
    ".*" 0.7"""
    v = rows_dictget.one(rows_dictget.solution(fx), SOLV, GAMG)
    line = rows_dictget.relax_line(v)
    at = lambda eq: {'fvSolution': v.replace(line, 'relaxationFactors { equations { %s } }' % eq)}
    final = '".*Final" { type table; values ((0 1) (100 1)); }'
    return [rows_dictget.system_arm('finalTable', 'k', at('U 0.9; ".*" 0.9; %s' % final), at('U 0.9; ".*" 0.7;'))]


def inlet_value(base, field):
    return float(re.search(r'uniform (\S+);', base[field]['patches']['inlet']).group(1))


def b_decay_pattern(fx, base):
    """decayControl answered by a pattern, with omegaInf and kInf the inlet's: off. Wrong: decayControl on"""
    sources = 'omegaInf %r; kInf %r;' % (inlet_value(base, 'omega'), inlet_value(base, 'k'))
    turb = lambda coeffs: {'turbulenceProperties': rows_dictswitch.turbulence(fx, 'on', 'kOmegaSSTCoeffs { %s %s } '
                                                                              % (coeffs, sources))}
    a = rows.arm('decayPattern', 'k', None, [], [])
    a['constant'] = turb('"decayContro." on;')
    a['wrong_constant'] = turb('decayControl on;')
    return [a]


def ddes(coeffs):
    return rows_schemekeys.DDES.replace('cubeRootVolCoeffs { deltaCoeff 1; } }',
                                        'cubeRootVolCoeffs { deltaCoeff 1; } kOmegaSSTDDESCoeffs { %s } }' % coeffs)


def b_des_sigma_pattern(fx, base):
    """kOmegaSSTDDES's useSigma answered by a pattern: off. Wrong: useSigma on"""
    sk = rows_schemekeys
    s = sk.sub(sk.schemes(fx), sk.turb_lines(fx), '    %s %s;\n' % (sk.turb_pattern(fx), sk.ll(fx)))
    a = rows.arm('sigmaPattern', 'k', None, [], [])
    a['system'] = {'fvSchemes': s}
    a['wrong_system'] = {'fvSchemes': s}
    a['constant'] = {'turbulenceProperties': ddes('"useSigm." on;')}
    a['wrong_constant'] = {'turbulenceProperties': ddes('useSigma on;')}
    return [a]


def iddes(coeffs):
    return rows_schemekeys.DDES.replace('LESModel kOmegaSSTDDES; turbulence on; printCoeffs off; delta cubeRootVol;\n'
                                        '    cubeRootVolCoeffs { deltaCoeff 1; } }',
                                        'LESModel kOmegaSSTIDDES; turbulence on; printCoeffs off; delta IDDESDelta;\n'
                                        '    IDDESDeltaCoeffs { hmax maxDeltaxyz; maxDeltaxyzCoeffs { deltaCoeff 2; } }\n'
                                        '    kOmegaSSTIDDESCoeffs { %s } }' % coeffs)


def b_iddes_fe_cdt2(fx, base):
    """kOmegaSSTIDDES with `fe false` and with Cdt2 5: OpenFOAM runs the simplified length scale and fdt's power 5
    (kOmegaSSTIDDES.C:84-130), which brae does not carry, so it must refuse them by name"""
    sk = rows_schemekeys
    schemes = sk.sub(sk.schemes(fx), sk.turb_lines(fx), '    %s %s;\n' % (sk.turb_pattern(fx), sk.ll(fx)))
    arms = []
    for name, coeffs, said in (('feOff', 'fe false;', r'kOmegaSSTIDDES with `fe false` is not ported'),
                               ('cdt2', 'Cdt2 5;', r'kOmegaSSTIDDES with `Cdt2 5\.0+` is not ported')):
        a = rows.arm(name, 'k', None, [], [])
        a['system'] = {'fvSchemes': schemes}
        a['constant'] = {'turbulenceProperties': iddes(coeffs)}
        a['refused'] = said
        arms.append(a)
    return arms


TYPES = {
    'uniformTotalPressure-p0TwoForms': ('any', b_p0_two_forms, 'simpleFoam pimpleFoam', False),
    'uniformTotalPressure-p0CoeffsUnused': ('any', b_p0_coeffs_unused, 'simpleFoam pimpleFoam', False),
    'fvSolution-finalTableGamg': ('ras', b_final_table_gamg, 'simpleFoam', False),
    'turbulenceProperties-decayPattern': ('ras', b_decay_pattern, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'turbulenceProperties-desSigmaPattern': ('ras', b_des_sigma_pattern, 'pimpleFoam', False),
    'turbulenceProperties-iddesFeCdt2': ('ras', b_iddes_fe_cdt2, 'pimpleFoam', False),
}
