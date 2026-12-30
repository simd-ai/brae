"""Keywords as patterns, numbers read through a prefix or from a string, a substituted block's #remove, an #eval's first
name, and steady endTime (unit DICTQUEUE).

  fvSolution-unquotedPattern  a keyword written as a word is literal, a quoted one a pattern (keyTypeI.H:198-209,
                            entryIO.C:57-68): `equations { ".*" f; U.* g; }` relaxes U by f. Wrong: `"U.*" g`, U by g,
                            which brae read for the word too
  transportProperties-quotedNumber  a number read from a quoted string stops OpenFOAM, "Wrong token type - expected scalar
                            value, found" (Scalar.C:158-172), and brae stops with that message. Wrong: brae read nu
                            1e-05 from `"1e-05"` and ran
  fvSolution-quotedLabel    ...and a label, "Wrong token type - expected label (int32), found" (int32IO.C:157-170), on
                            `nCorrectors "2";`. Wrong: brae read 2 and ran
  U-numberPrefix            a vector's component written `0,` or `1/2` is the number and then `,` or `/` to OpenFOAM's
                            tokenizer, which the next component's read stops on (VectorSpace.C:78-93, Scalar.C:158-172):
                            brae stops with that message. Wrong: brae read each through strtod's prefix and ran
  transportProperties-spliceRemove  `$_b;` adds the entries of `_b` as read, its own `#remove` already run
                            (removeEntry.C:53-90, dictionary.C:415-444): nu 2e-05 stays. Wrong: 1e-05. brae ran the
                            `#remove` again at the keyword, dropped the nu before it and stopped, "no nu entry"
  fvSolution-spliceRemove   ...and in fvSolution, which brae refused: carried, `$_defaults` whose `#remove equations` ran
                            inside it, after relaxationFactors' own equations, which stay. Wrong: the second
                            relaxationFactors left out. consistent, `$_b;` in SIMPLE whose `_b` holds `#remove
                            consistent`: SIMPLEC. Wrong: consistent no
  transportProperties-evalSplice  `#eval{ $nuS }` after `$_b;` replaced nuS: the value read so far, 1e-05 (evalEntry.C:105,
                            primitiveEntry.C:127-167). Wrong: 2e-05, the write before the substitution, which brae read
                            for the body's first name, taken as a keyword
  controlDict-endTimeScalar steady endTime is a scalar to Time (TimeIO.C:346, Time.C:785): `endTime 2e1;` runs 20
                            iterations. Wrong: 2, its integer prefix, which steady simpleFoam read
  controlDict-endTimeFraction  `endTime 20.7;` runs 21 iterations of 1 (Time.C:785). Wrong: 20, the integer brae read

The controls: BRAE_CONTROL_DICT_UNQUOTED_PATTERN=1 (a word keyword tried as a pattern), BRAE_CONTROL_DICT_QUOTED_NUMBER=1
(a quoted number read as the number), BRAE_CONTROL_DICT_NUMBER_PREFIX=1 (a token read through its number prefix),
BRAE_CONTROL_DICT_SPLICE_REMOVE_RERUN=1 (the `#remove` run again at the keyword), BRAE_CONTROL_DICT_EVAL_FIRST_KEYWORD=1
(an #eval body's first name read as a keyword), BRAE_CONTROL_STEADY_END_PREFIX=1 (endTime counted from its integer
prefix): each turns its rows red.
rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows
import rows_dictdup
import rows_dictfix
import rows_dictscope
import rows_dictsign

WRONG_SCALAR = r'Wrong token type - expected scalar value, found'
WRONG_LABEL = r'Wrong token type - expected label \(int32\), found'


def equations(v, body):
    """fvSolution `v` with its relaxationFactors' equations block holding `body`"""
    m = re.findall(r'equations \{[^}]*\}', v)
    if len(m) != 1:
        raise SystemExit('rows_dictqueue: the fixture\'s fvSolution has %d equations blocks, not 1' % len(m))
    return v.replace(m[0], 'equations { %s }' % body)


def b_solution_unquoted_pattern(fx, base):
    """`U.*` unquoted: U relaxed by `".*"`. Wrong: `"U.*"`, U relaxed by the pattern"""
    v = fixtures.solution(fx, None)
    f = '0.7' if fx['fluid'] == 'compressible' else '0.9'
    right = equations(v, '".*" %s; U.* 0.5;' % f)
    wrong = equations(v, '".*" %s; "U.*" 0.5;' % f)
    return [rows_dictdup.system_arm('wordKey', 'U', {'fvSolution': right}, {'fvSolution': wrong})]


def b_transport_quoted_number(fx, base):
    """nu `"1e-05"`: OpenFOAM stops reading a scalar from a string"""
    return [rows_dictsign.nu_stop('quotedNu', 'nu "1e-05";\n', WRONG_SCALAR,
                                  'a scalar read stops on a string token (Scalar.C:158-172)')]


def b_solution_quoted_label(fx, base):
    """nCorrectors `"2"`: OpenFOAM stops reading a label from a string"""
    v = fixtures.solution(fx, None)
    return [rows_dictfix.stop_arm('quotedCorrectors', 'p', WRONG_LABEL,
                                  'a label read stops on a string token (int32IO.C:157-170)',
                                  system={'fvSolution': rows_dictfix.one(v, 'nCorrectors 2;', 'nCorrectors "2";')})]


def b_u_number_prefix(fx, base):
    """U's internal value `(0, 0, 0)` and `(0/2 0 0)`: OpenFOAM stops on the punctuation after the first number"""
    internal = base['U']['internal']
    m = re.search(r'\(([^()]*)\)', internal)
    if not m or len(m.group(1).split()) != 3:
        raise SystemExit('rows_dictqueue: the fixture\'s U internal field `%s` is no uniform vector' % internal)
    c = m.group(1).split()
    arms = []
    for name, text in (('comma', '(%s, %s, %s)' % tuple(c)), ('slash', '(%s/2 %s %s)' % tuple(c))):
        a = rows_dictfix.stop_arm(name, 'U', WRONG_SCALAR, 'a vector component read stops on the punctuation the '
                                  'tokenizer reads after a number (VectorSpace.C:78-93, Scalar.C:158-172)')
        a['internal'] = {'U': internal.replace(m.group(0), text)}
        arms.append(a)
    return arms


def b_transport_splice_remove(fx, base):
    """`$_b;` whose `_b` holds `#remove nu`: nu 2e-05 stays. Wrong: 1e-05"""
    wrong = {'transportProperties': rows_dictscope.transport('nu 1e-05;\n')}
    cases = [('removeWord', 'nu 2e-05;\n_b { #remove nu; }\n$_b;\n'),
             ('removePattern', 'nu 2e-05;\n_b { x 1; #remove "n.*"; }\n$_b;\n'),
             ('removeAfter', '_c { nu 1e-05; }\nnu 2e-05;\n_b { $_c; #remove nu; }\n$_b;\n')]
    return [rows_dictscope.constant_arm(n, 'U', {'transportProperties': rows_dictscope.transport(t)}, wrong)
            for n, t in cases]


def b_solution_splice_remove(fx, base):
    """a substituted block's #remove run where it was read, in fvSolution: relaxationFactors' equations and SIMPLE's
    consistent stay. Wrong: the substitution's block left out, and consistent no"""
    v = fixtures.solution(fx, None)
    simple = 'SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; pRefCell 0; pRefValue 0; }'
    carried = (v + '_defaults { equations { k 1; } #remove equations }\n'
               'relaxationFactors { equations { ".*" 0.5; } $_defaults; }\n')
    consistent = rows_dictfix.one(v, simple, '_b { #remove consistent; }\n' + simple.replace(' }', ' $_b; }'))
    return [rows_dictdup.system_arm('carried', 'U', {'fvSolution': carried}, {'fvSolution': v}),
            rows_dictdup.system_arm('consistent', 'U', {'fvSolution': consistent},
                                    {'fvSolution': rows_dictfix.one(v, 'consistent yes;', 'consistent no;')})]


def b_transport_eval_splice(fx, base):
    """`#eval{ $nuS }` after `$_b;` replaced nuS: 1e-05. Wrong: 2e-05"""
    wrong = {'transportProperties': rows_dictscope.transport('nu 2e-05;\n')}
    cases = [('evalFirst', 'nuS 2e-05;\n_b { nuS 1e-05; }\n$_b;\nnu #eval{ $nuS };\n'),
             ('evalGlued', 'nuS 2e-05;\n_b { nuS 1e-05; }\n$_b;\nnu #eval{$nuS*1};\n')]
    return [rows_dictscope.constant_arm(n, 'U', {'transportProperties': rows_dictscope.transport(t)}, wrong)
            for n, t in cases]


def b_control_end_scalar(fx, base):
    """endTime `2e1`: 20 iterations. Wrong: 2 iterations, written at 20"""
    c, _ = rows_dictdup.control_base(fx)
    right = rows_dictfix.one(c, 'endTime 20;\n', 'endTime 2e1;\n')
    wrong = rows_dictfix.one(c, 'deltaT 1;\n', 'deltaT 10;\n')
    return [rows_dictdup.system_arm('exponent', 'U', {'controlDict': right}, {'controlDict': wrong})]


def b_control_end_fraction(fx, base):
    """endTime `20.7`: 21 iterations, written at 21. Wrong: 20 iterations, written at 21"""
    c = fixtures.control_dict(fx, 21, [21], 1)
    right = rows_dictfix.one(c, 'endTime 21;\n', 'endTime 20.7;\n')
    wrong = rows_dictfix.one(rows_dictfix.one(c, 'deltaT 1;\n', 'deltaT 1.05;\n'),
                             'writeInterval 21;\n', 'writeInterval 20;\n')
    return [rows_dictdup.system_arm('fraction', 'U', {'controlDict': right}, {'controlDict': wrong})], {'steps': 21}


TYPES = {
    'fvSolution-unquotedPattern': ('any', b_solution_unquoted_pattern, 'simpleFoam rhoSimpleFoam', False),
    'transportProperties-quotedNumber': ('any', b_transport_quoted_number, 'simpleFoam pimpleFoam', False),
    'fvSolution-quotedLabel': ('lam', b_solution_quoted_label, 'pimpleFoam', False),
    'U-numberPrefix': ('any', b_u_number_prefix, 'simpleFoam pimpleFoam', False),
    'transportProperties-spliceRemove': ('any', b_transport_splice_remove, 'simpleFoam pimpleFoam', False),
    'fvSolution-spliceRemove': ('any', b_solution_splice_remove, 'simpleFoam', False),
    'transportProperties-evalSplice': ('any', b_transport_eval_splice, 'simpleFoam pimpleFoam', False),
    'controlDict-endTimeScalar': ('any', b_control_end_scalar, 'simpleFoam', False),
    'controlDict-endTimeFraction': ('any', b_control_end_fraction, 'simpleFoam rhoSimpleFoam', False),
}
