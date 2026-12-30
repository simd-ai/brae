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
  fvSolution-spliceRemoveMode  ...refused where the mode in force where the block is written resolves its repeat
                            otherwise than merge: under `#inputMode protect`, `_defaults { U 0.3; U 0.6; #remove x; }`
                            substituted into equations relaxes U by 0.3, and under warn and error OpenFOAM stops on the
                            repeat, "Attempt to add entry U which already exists" then "Unexpected '}'", and "duplicate
                            entry: U" (foamDictionary, entryIO.C:317-360, dictionary.C:700-707): refused by name. Wrong:
                            brae read it under merge, U 0.6
  fvSolution-spliceRemoveMerge  ...and read where that mode reads it as merge does or as brae follows it: `#inputMode
                            merge` relaxes U by 0.6, the later write; `#inputMode protect` written after the block leaves
                            it read under merge, U 0.6; under `#inputMode overwrite` `equations { U 0.3; } equations {
                            ".*" 0.6; }` is the second block alone, U by 0.6 (foamDictionary, entryIO.C:345-360). Wrong:
                            U 0.3, the first write, and the two blocks merged, which brae refused for any mode the file
                            set
  fvSolution-spliceTwiceMode  ...and where it writes a keyword as a value and then as a block: under `#inputMode protect`,
                            `_defaults { U 0.3; U { a 1; } }` substituted into equations keeps U 0.3, under merge the
                            block, and warn and error stop as above (foamDictionary, entryIO.C:317-360): refused by name.
                            Wrong: brae read it under merge, U the block
  fvSolution-spliceTwiceMerge  ...and read where the mode reads it as merge does: `_defaults { equations 0.3; equations {
                            U 0.6; ".*" 0.6; } }` substituted into relaxationFactors is the block under `#inputMode`
                            merge, default and overwrite (the value is no dictionary to clear, entryIO.C:345-360), under
                            protect written after the block, and beside a one-entry `#overwrite` on another entry, which
                            is spent on that entry (inputMode.C:146-186): U relaxed by 0.6 (foamDictionary). Wrong: U by 0.9, the
                            substitution left out, which brae refused for any mode the file set
  transportProperties-repeatQuoting  a keyword written twice keeps the first write's keyword, quoted or not
                            (entryIO.C:314-315): `"n.*" 1e-05; n.* 2e-05;` is the pattern, nu 2e-05. Wrong: 1e-05. brae
                            took the second write's quoting, held no nu and stopped
  fvSolution-quotedResidual a residualControl target read from a string stops OpenFOAM's get<scalar> (solutionControl.C:73,
                            Scalar.C:158-172), and brae stops with that message. Wrong: brae dropped the criterion
  controlDict-endTimeScalar steady endTime is a scalar to Time (TimeIO.C:346, Time.C:785): `endTime 2e1;` runs 20
                            iterations. Wrong: 2, its integer prefix, which steady simpleFoam read
  controlDict-endTimeFraction  `endTime 20.7;` runs 21 iterations of 1 (Time.C:785). Wrong: 20, the integer brae read

The controls: BRAE_CONTROL_DICT_UNQUOTED_PATTERN=1 (a word keyword tried as a pattern), BRAE_CONTROL_DICT_QUOTED_NUMBER=1
(a quoted number read as the number), BRAE_CONTROL_DICT_NUMBER_PREFIX=1 (a token read through its number prefix),
BRAE_CONTROL_DICT_SPLICE_REMOVE_RERUN=1 (the `#remove` run again at the keyword), BRAE_CONTROL_DICT_SPLICE_REMOVE_MERGED=1
(the substituted block read under merge), BRAE_CONTROL_DICT_SPLICE_TWICE_MERGED=1 (spliceTwiceMode's block alike),
BRAE_CONTROL_DICT_SPLICE_MODE_ANY=1 (refused for any mode the file sets: spliceRemoveMerge and spliceTwiceMerge),
BRAE_CONTROL_DICT_REPEAT_QUOTING_LAST=1 (the later write's quoting), BRAE_CONTROL_DICT_EVAL_FIRST_KEYWORD=1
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


def relax_line(v):
    """fvSolution `v`'s one relaxationFactors line"""
    relax = [l for l in v.splitlines() if l.startswith('relaxationFactors')]
    if len(relax) != 1:
        raise SystemExit('rows_dictqueue: the fixture\'s fvSolution has %d relaxationFactors lines, not 1' % len(relax))
    return relax[0]


def b_solution_splice_remove_mode(fx, base):
    """a substituted block's repeat under protect, warn and error: refused by name"""
    v = fixtures.solution(fx, None)
    relax = relax_line(v)
    said = (r'substitutes a dictionary holding a `#remove` and a keyword written twice, under #inputMode protect, warn or '
            r'error')
    arms = []
    for mode in ('protect', 'warn', 'error'):
        text = v.replace(relax, '#inputMode %s\n_defaults { U 0.3; U 0.6; #remove x; }\n' % mode
                         + equations(relax, '$_defaults;'))
        arms.append(rows_dictdup.refusal_arm(mode + 'Repeat', {'fvSolution': text}, said))
    return arms


def b_solution_splice_remove_merge(fx, base):
    """a substituted block's repeat read where its mode reads it as merge does, or as overwrite does: U 0.6. Wrong: 0.3"""
    v = fixtures.solution(fx, None)
    relax = relax_line(v)
    block = '_defaults { U 0.3; U 0.6; ".*" 0.9; #remove x; }\n'
    wrong = {'fvSolution': v.replace(relax, equations(relax, 'U 0.3; ".*" 0.9;'))}
    merge = v.replace(relax, '#inputMode merge\n' + block + equations(relax, '$_defaults;'))
    after = v.replace(relax, block + '#inputMode protect\n' + equations(relax, '$_defaults;'))
    overwrite = v.replace(relax, '#inputMode overwrite\n_defaults { equations { U 0.3; } equations { ".*" 0.6; } '
                          '#remove x; }\nrelaxationFactors { $_defaults; }')
    merged = {'fvSolution': v.replace(relax, 'relaxationFactors { equations { U 0.3; ".*" 0.6; } }')}
    return [rows_dictdup.system_arm('mergeRepeat', 'U', {'fvSolution': merge}, wrong),
            rows_dictdup.system_arm('protectAfter', 'U', {'fvSolution': after}, wrong),
            rows_dictdup.system_arm('overwriteBlocks', 'U', {'fvSolution': overwrite}, merged)]


def b_solution_splice_twice_mode(fx, base):
    """a substituted block writing U as a value and then as a block, under protect, warn and error: refused by name"""
    v = fixtures.solution(fx, None)
    relax = relax_line(v)
    said = (r'substitutes a dictionary that writes `U` as a value and then as a block, written under #inputMode '
            r'protect, warn or error')
    arms = []
    for mode in ('protect', 'warn', 'error'):
        text = v.replace(relax, '#inputMode %s\n_defaults { U 0.3; U { a 1; } }\n' % mode
                         + equations(relax, '$_defaults;'))
        arms.append(rows_dictdup.refusal_arm(mode + 'ValueBlock', {'fvSolution': text}, said))
    return arms


def b_solution_splice_twice_merge(fx, base):
    """`equations` written as a value and then as a block, substituted where the mode reads it as merge: the block, U
    relaxed by 0.6. Wrong: the fixture's 0.9"""
    v = fixtures.solution(fx, None)
    relax = relax_line(v)
    block = '_defaults { equations 0.3; equations { U 0.6; ".*" 0.6; } }\n'
    splice = 'relaxationFactors { $_defaults; }'
    cases = [('inputMerge', '#inputMode merge\n' + block + splice),
             ('inputDefault', '#inputMode default\n' + block + splice),
             ('inputOverwrite', '#inputMode overwrite\n' + block + splice),
             ('protectAfter', block + '#inputMode protect\n' + splice)]
    arms = [rows_dictdup.system_arm(n, 'U', {'fvSolution': v.replace(relax, t)}, {'fvSolution': v}) for n, t in cases]
    one = v.replace(relax, '#overwrite _other { x 1; }\n' + block + splice)
    arms.append(rows_dictdup.system_arm('oneEntry', 'U', {'fvSolution': one}, {'fvSolution': v}))
    return arms


def b_transport_repeat_quoting(fx, base):
    """`"n.*" 1e-05; n.* 2e-05;`: the pattern, nu 2e-05. Wrong: 1e-05"""
    return [rows_dictscope.constant_arm('firstQuoted', 'U', {'transportProperties': rows_dictscope.transport(
        '"n.*" 1e-05;\nn.* 2e-05;\n')}, {'transportProperties': rows_dictscope.transport('nu 1e-05;\n')})]


def b_solution_quoted_residual(fx, base):
    """residualControl `U|k|epsilon "1e-4";`: OpenFOAM stops reading the target"""
    v = fixtures.solution(fx, None)
    rc = rows_dictfix.one(v, 'SIMPLE { ', 'SIMPLE { residualControl { p 1e-20; U|k|epsilon "1e-4"; } ')
    return [rows_dictfix.stop_arm('quotedTarget', 'U', WRONG_SCALAR, 'a residualControl target read stops on a string '
                                  'token (solutionControl.C:73, Scalar.C:158-172)', system={'fvSolution': rc})]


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
    'fvSolution-spliceRemoveMode': ('any', b_solution_splice_remove_mode, 'simpleFoam', False),
    'fvSolution-spliceTwiceMode': ('any', b_solution_splice_twice_mode, 'simpleFoam', False),
    'fvSolution-spliceRemoveMerge': ('any', b_solution_splice_remove_merge, 'simpleFoam', False),
    'fvSolution-spliceTwiceMerge': ('any', b_solution_splice_twice_merge, 'simpleFoam', False),
    'transportProperties-repeatQuoting': ('any', b_transport_repeat_quoting, 'simpleFoam pimpleFoam', False),
    'fvSolution-quotedResidual': ('any', b_solution_quoted_residual, 'simpleFoam rhoSimpleFoam', False),
    'controlDict-endTimeScalar': ('any', b_control_end_scalar, 'simpleFoam', False),
    'controlDict-endTimeFraction': ('any', b_control_end_fraction, 'simpleFoam rhoSimpleFoam', False),
}
