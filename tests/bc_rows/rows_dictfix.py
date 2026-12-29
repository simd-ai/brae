"""A pattern written again, a path value's own `$` names, a value in a re-opened block, switch tokens and `select`
(unit DICTFIX).

  controlDict-replacedPattern  `"delt.*" 2; "deltaT.*" 2; "delt.*" 1;`: Time reads controlDict in place, where a pattern
                            written again is tried first (dictionary.C:641-697): deltaT 1. Wrong: deltaT 2, the pattern
                            listed last, as a copy tries it (dictionary.C:111-125). unknownDictionary: transportProperties
                            `"n." 1e-05; "n.*" 2e-05; "n." 1e-05;`, a dictionary brae does not sort into read in place or
                            copied: refused by name
  controlDict-pathValueScope  deltaT `$_f/e2`, where e2's own `$` name is expanded where e2 is read, in _f
                            (primitiveEntry.C:127-167): parentPath `_g 1; _f { e2 $../_g; }`, reopenedPath `_f { e 1; }
                            _f { e2 $../_f/e; }`, shadowedAfter `_f { e 1; e2 $e; } e 2;`: deltaT 1. Wrong: deltaT 2
  controlDict-reopenedValue  `_f { e 1; } _f { e2 $e; } deltaT $_f/e2;`: the re-opened _f is read as a new dictionary
                            (entryIO.C:364-370), which holds no e, and OpenFOAM stops: "Illegal dictionary entry or
                            environment variable name e" (primitiveEntry.C:160-166). brae stops with that message,
                            written after meshing
  fvSolution-switchToken    momentumPredictor written `"yes"` (a string), `+1` (`+` is punctuation, ISstream.C:586-593)
                            and `2147483648` (past a 32-bit label, read as a scalar, ISstream.C:765-780): Switch stops on
                            each, "Wrong token - expected bool/switch, found ..." (Switch.C:74-77, :227-246), and brae
                            stops with that message
  fvSchemes-select, fvSolution-select  `select alt;` at the top level, alt holding the file's entries and one more:
                            OpenFOAM reads alt in place of the top level (schemesLookup.C:105-112, solution.C:149-158).
                            Refused by name, written after meshing. selectAlt (rows_selstop): alt holding other
                            settings (fvSchemes: div(phi,U) upwind; fvSolution: the equations relaxed by 0.5), written
                            before meshing, refused by name

The controls: BRAE_CONTROL_DICT_PATTERN_ORDER_COPIED=1 tries a replaced pattern at its place in every dictionary
(replacedPattern goes red); BRAE_CONTROL_DICT_PATH_VALUE_RAW=1 substitutes a path value as written (pathValueScope);
BRAE_CONTROL_DICT_CONTROL_REOPENED_UNREAD=1 lets a re-opened block hold the earlier one's entries (reopenedValue);
BRAE_CONTROL_SWITCH_STRINGS_READ=1 reads the three tokens as switches (switchToken); BRAE_CONTROL_SELECT_UNREAD=1 reads
the top level (the select rows).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictdup
import rows_selstop


def one(text, old, new):
    if text.count(old) != 1:
        raise SystemExit('rows_dictfix: the fixture has %d `%s`, not 1' % (text.count(old), old.strip()))
    return text.replace(old, new)


def control_arms(fx, cases):
    c, wrong = rows_dictdup.control_base(fx)
    return [rows_dictdup.system_arm(name, 'U', {'controlDict': one(c, 'deltaT 1;\n', text)}, {'controlDict': wrong})
            for name, text in cases]


def b_replaced_pattern(fx, base):
    """a pattern written again, in controlDict, which Time reads in place (dictionary.C:641-697): deltaT 1. Wrong:
    deltaT 2, the copy's order (dictionary.C:111-125). In transportProperties: refused by name"""
    arms = control_arms(fx, [('inPlace', '"delt.*" 2;\n"deltaT.*" 2;\n"delt.*" 1;\n')])
    t = fixtures.header('dictionary', 'transportProperties') + ('transportModel Newtonian;\n"n." 1e-05;\n"n.*" 2e-05;\n'
                                                               '"n." 1e-05;\n')
    a = rows.arm('unknownDictionary', 'U', None, [], [])
    a['constant'] = {'transportProperties': t}
    a['refused'] = r'`nu` is matched by the pattern "n\.", written again after the pattern "n\.\*" listed after it'
    return arms + [a]


def b_path_value_scope(fx, base):
    """deltaT `$_f/e2`, e2's `$` name expanded where e2 is read (primitiveEntry.C:127-167): deltaT 1. Wrong: deltaT 2"""
    return control_arms(fx, [('parentPath', '_g 1;\n_f { e2 $../_g; }\ndeltaT $_f/e2;\n'),
                             ('reopenedPath', '_f { e 1; }\n_f { e2 $../_f/e; }\ndeltaT $_f/e2;\n'),
                             ('shadowedAfter', '_f { e 1; e2 $e; }\ne 2;\ndeltaT $_f/e2;\n')])


def stop_arm(name, field, stop, what, system=None, late=None):
    """an arm OpenFOAM stops on with `stop`, and brae must stop with OpenFOAM's message"""
    a = rows.arm(name, field, None, [], [])
    if system:
        a['system'] = system
    if late:
        a['system_late'] = late
    a['stop'] = (stop, what)
    return a


def b_reopened_value(fx, base):
    """`$e` in a re-opened block, which OpenFOAM reads as a new dictionary (entryIO.C:364-370) and stops on
    (primitiveEntry.C:160-166): brae stops with its message, written after meshing"""
    c, _ = rows_dictdup.control_base(fx)
    return [stop_arm('reopened', 'U', r'Illegal dictionary entry or environment variable name e\b',
                     'a re-opened block holds no e (primitiveEntry.C:160-166)',
                     late={'controlDict': one(c, 'deltaT 1;\n', '_f { e 1; }\n_f { e2 $e; }\ndeltaT $_f/e2;\n')})]


def b_switch_token(fx, base):
    """momentumPredictor written as a string, with a `+`, and past a 32-bit label: Switch stops (Switch.C:74-77)"""
    v = fixtures.solution(fx, None)
    algo = 'PIMPLE { ' if fx['transient'] else 'SIMPLE { '
    out = []
    # OpenFOAM's message names the token after its line (`found on line 17: string "yes"`), which brae does not
    # count: brae must say the message's start, OpenFOAM must say the token
    for name, word, found in (('quoted', '"yes"', 'string "yes"'), ('plusSign', '+1', "punctuation '\\+'"),
                              ('pastLabel', '2147483648', 'double 2147483648')):
        out.append(stop_arm(name, 'p', r'Wrong token - expected bool/switch, found(?= on line \d+: %s)' % found,
                            'Switch stops on a %s (Switch.C:74-77)' % found.split()[0],
                            system={'fvSolution': one(v, algo, algo + 'momentumPredictor %s; ' % word)}))
    return out


def selected(text):
    """`text` with `select alt;` and alt, its entries and one more, before them"""
    head, sep, body = text.partition('}\n')
    if not sep:
        raise SystemExit('rows_dictfix: the fixture file has no header')
    return head + sep + 'select alt;\nalt\n{\n' + body + '\n_alt 1;\n}\n' + body


SELECT = r"the top level's `select` names `alt`"


def also_alt(arms, theirs):
    """`arms` and rows_selstop's arm for the same `select`, its alt holding other settings, as `selectAlt`"""
    for a in theirs:
        a['name'] = 'selectAlt'
    return arms + theirs


def b_schemes_select(fx, base):
    """fvSchemes' `select alt;` (schemesLookup.C:105-112): refused by name; and with alt's div(phi,U) upwind, refused
    by name (rows_selstop)"""
    return also_alt([rows_dictdup.late_refusal_arm('select', {'fvSchemes': selected(rows_dictdup.schemes(fx))}, SELECT)],
                    rows_selstop.b_schemes_select(fx, base))


def b_solution_select(fx, base):
    """fvSolution's `select alt;` (solution.C:149-158): refused by name; and with alt's equations relaxed by 0.5,
    refused by name (rows_selstop)"""
    return also_alt([rows_dictdup.late_refusal_arm('select', {'fvSolution': selected(fixtures.solution(fx, None))},
                                                   SELECT)],
                    rows_selstop.b_solution_select(fx, base))


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'controlDict-replacedPattern': ('any', b_replaced_pattern, 'simpleFoam', False),
    'controlDict-pathValueScope': ('any', b_path_value_scope, 'simpleFoam', False),
    'controlDict-reopenedValue': ('any', b_reopened_value, 'simpleFoam', False),
    'fvSolution-switchToken': ('any', b_switch_token, 'simpleFoam pimpleFoam', False),
    'fvSchemes-select': ('any', b_schemes_select, ALL, False),
    'fvSolution-select': ('any', b_solution_select, ALL, False),
}

UNDER = {
    'simpleFoam/fvSchemes-select': ('BRAE_SIMPLEFOAM_V2', 'the opt-in driver reads fvSchemes through its own envelope'),
    'simpleFoam/fvSolution-select': ('BRAE_SIMPLEFOAM_V2', 'the opt-in driver reads fvSolution through its own envelope'),
}
