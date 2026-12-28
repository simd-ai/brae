"""`$name` in the dictionaries outside fvSchemes, fvSolution and controlDict, and a controlDict `$name;` keyword
(unit DICTSCOPE). OpenFOAM substitutes the entry it has read where the value stands, in that dictionary or one above
(primitiveEntry.C:127-167, dictionarySearch.C:89-350), and a keyword adds the dictionary it finds there, or nothing
(entryIO.C:265-274, dictionary.C:415-444).

  transportProperties-scopedValue  nu through `$`: sibling `nuS 1e-05; _f { nu2 $nuS; } _h { nuS 2e-05; } nu $nuS;`,
                            later `nuS 1e-05; nu $nuS; nuS 2e-05;`, path `_f { a 1e-05; } _g { a 2e-05; } nu $_f/a;`,
                            parent `_g 1e-05; _k { x $../_g; } nu $_k/x;`, nested `nuS 2e-05; _f { nuS 1e-05; x $nuS; }
                            nu $_f/x;`, colon `_r { s { t 1e-05; } } nu $:_r.s.t;`: nu 1e-05 (foamDictionary -entry nu).
                            Wrong: nu 2e-05, the flat map's last write
  U-scopedSplice            the inlet `{ $_inl; }`, `_inl { type fixedValue; v uniform (10 0 0); value $v; }` at the top
                            and `v uniform (20 0 0);` in the outlet's entry: OpenFOAM adds _inl as it read it, value
                            (10 0 0); path: the inlet `{ $/_w/inl; }` and `_w { v uniform (10 0 0); inl { type
                            fixedValue; value $v; } }`, value (10 0 0). Wrong: the inlet at (20 0 0)
  thermophysicalProperties-scopedValue  `muS 1.8e-05; _h { muS 3.6e-05; }` and `transport { mu $muS; Pr 0.7; }`: mu
                            1.8e-05. Wrong: mu 3.6e-05
  turbulenceProperties-scopedValue  `bs 0.09; _h { bs 0.18; }` and `kOmegaSSTCoeffs { betaStar $bs; }`: betaStar 0.09.
                            Wrong: betaStar 0.18
  controlDict-keywordUnplaced  `_f { _s { e 1; } } _f { $_s; e2 $e; }`: the re-opened _f is read as a new dictionary
                            (entryIO.C:364-370), `$_s;` finds nothing there or above and is dropped, and `$e` stops
                            OpenFOAM: "Illegal dictionary entry or environment variable name e". brae stops with that
                            message, written after meshing. otherBlock: `_s { e 1; } _f { _s { e 2; } } _f { $_s; e2
                            $e; } deltaT $_f/e2;`, where OpenFOAM adds the top-level _s to the re-opened _f and runs
                            deltaT 1 (foamDictionary -expand). Wrong: deltaT 2, _f/_s's e
  transportProperties-includeTag  tag: `nu 2e-05; #include "<constant>/nuValue"`, constant/nuValue `nu 1e-05;`:
                            OpenFOAM expands the leading tag to the case's constant/ (stringOps.C:67-120) and runs nu
                            1e-05. Wrong: nu 2e-05, the include skipped. missing: `#include "nuMissing"`, which no file
                            holds: OpenFOAM stops, "Cannot open include file" (includeEntry.C:179-183), and brae stops
                            with that message

The controls: BRAE_CONTROL_DICT_PLAIN_FLAT=1 reads the plain dictionaries' `$name` values through the flat map (the four
scopedValue and scopedSplice rows go red); BRAE_CONTROL_DICT_KEYWORD_UNPLACED=1 splices the block brae's map holds and
leaves the values after it unchecked (keywordUnplaced runs on), and BRAE_CONTROL_DICT_SPLICED_NAME_REFUSED=1 refuses
otherBlock's `$e`; BRAE_CONTROL_DICT_INCLUDE_TAG_UNEXPANDED=1 leaves the
tag as written and BRAE_CONTROL_DICT_INCLUDE_MISSING_SKIPPED=1 skips a missing include with a warning (includeTag).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictdup
import rows_dictfix


def constant_arm(name, field, right, wrong):
    a = rows.arm(name, field, None, [], [])
    a['constant'] = right
    a['wrong_constant'] = wrong
    return a


def transport(body):
    return fixtures.header('dictionary', 'transportProperties') + 'transportModel Newtonian;\n' + body


def b_transport_scoped(fx, base):
    """nu through `$` as OpenFOAM scopes it (primitiveEntry.C:127-167): 1e-05. Wrong: 2e-05, the flat map's last write"""
    wrong = {'transportProperties': transport('nu 2e-05;\n')}
    cases = [('sibling', 'nuS 1e-05;\n_f { nu2 $nuS; }\n_h { nuS 2e-05; }\nnu $nuS;\n'),
             ('later', 'nuS 1e-05;\nnu $nuS;\nnuS 2e-05;\n'),
             ('path', '_f { a 1e-05; }\n_g { a 2e-05; }\nnu $_f/a;\n'),
             ('parent', '_g 1e-05;\n_k { x $../_g; }\n_g2 2e-05;\nnu $_k/x;\n'),
             ('nested', 'nuS 2e-05;\n_f { nuS 1e-05; x $nuS; }\nnu $_f/x;\n'),
             ('colon', '_r { s { t 1e-05; } }\n_s { t 2e-05; }\nnu $:_r.s.t;\n')]
    return [constant_arm(n, 'U', {'transportProperties': transport(t)}, wrong) for n, t in cases]


def b_u_scoped_splice(fx, base):
    """the inlet `{ $_inl; }`, _inl's `value $v` read where _inl is written (dictionary.C:415-444): (10 0 0). Wrong: the
    inlet at (20 0 0), the outlet entry's v"""
    u = fixtures.speed(fx['fluid'])
    inl = '_inl { type fixedValue; v uniform (%r 0 0); value $v; }' % u
    a = rows.arm('inlet', 'U', 'inlet', [('U', 'inlet', '$_inl;'),
                                         ('U', 'outlet', base['U']['patches']['outlet'] + ' v uniform (%r 0 0);' % (2 * u))],
                 [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % (2 * u))])
    a['internal'] = {'U': '%s;\n%s\n_pad 0' % (base['U']['internal'], inl)}
    b = rows.arm('path', 'U', 'inlet', [('U', 'inlet', '$/_w/inl;'),
                                        ('U', 'outlet', base['U']['patches']['outlet'] + ' v uniform (%r 0 0);' % (2 * u))],
                 [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % (2 * u))])
    b['internal'] = {'U': '%s;\n_w { v uniform (%r 0 0); inl { type fixedValue; value $v; } }\n_pad 0'
                          % (base['U']['internal'], u)}
    return [a, b]


def b_thermo_scoped(fx, base):
    """mu `$muS` beside `_h { muS 3.6e-05; }`: 1.8e-05. Wrong: 3.6e-05"""
    t = fixtures.constant_files(fx)['thermophysicalProperties']
    old = 'transport { mu 1.8e-05; Pr 0.7; }'
    right = rows_dictfix.one(t, old, 'transport { mu $muS; Pr 0.7; }').replace(
        '\nmixture\n', '\nmuS 1.8e-05;\n_h { muS 3.6e-05; }\nmixture\n', 1)
    return [constant_arm('mu', 'U', {'thermophysicalProperties': right},
                         {'thermophysicalProperties': rows_dictfix.one(t, old, 'transport { mu 3.6e-05; Pr 0.7; }')})]


def b_turbulence_scoped(fx, base):
    """betaStar `$bs` beside `_h { bs 0.18; }`: 0.09. Wrong: 0.18"""
    def turb(pre, bs):
        return (fixtures.header('dictionary', 'turbulenceProperties') + 'simulationType RAS;\n' + pre +
                'RAS { RASModel kOmegaSST; turbulence on; printCoeffs off; kOmegaSSTCoeffs { betaStar %s; } }\n' % bs)
    return [constant_arm('betaStar', 'k', {'turbulenceProperties': turb('bs 0.09;\n_h { bs 0.18; }\n', '$bs')},
                         {'turbulenceProperties': turb('', '0.18')})]


def b_keyword_unplaced(fx, base):
    """`$_s;` in a re-opened block, where OpenFOAM finds nothing and drops it, then `$e`: OpenFOAM stops
    (primitiveEntry.C:160-166), and brae stops with its message, written after meshing. otherBlock: deltaT 1. Wrong: 2"""
    c, wrong = rows_dictdup.control_base(fx)
    return [rows_dictfix.stop_arm('reopened', 'U', r'Illegal dictionary entry or environment variable name e\b',
                                  'the re-opened _f holds no _s, and no e (primitiveEntry.C:160-166)',
                                  late={'controlDict': rows_dictfix.one(c, 'deltaT 1;\n', 'deltaT 1;\n_f { _s { e 1; } }\n'
                                                                        '_f { $_s; e2 $e; }\n')}),
            rows_dictdup.system_arm('otherBlock', 'U', {'controlDict': rows_dictfix.one(
                c, 'deltaT 1;\n', '_s { e 1; }\n_f { _s { e 2; } }\n_f { $_s; e2 $e; }\ndeltaT $_f/e2;\n')},
                {'controlDict': wrong})]


def b_include_tag(fx, base):
    """an #include of `<constant>/nuValue`: nu 1e-05 (wrong: 2e-05); an #include of a missing file: OpenFOAM stops"""
    tag = constant_arm('tag', 'U', {'transportProperties': transport('nu 2e-05;\n#include "<constant>/nuValue"\n'),
                                    'nuValue': 'nu 1e-05;\n'},
                       {'transportProperties': transport('nu 2e-05;\n')})
    missing = rows_dictfix.stop_arm('missing', 'U', r'Cannot open include file',
                                    'a missing #include file stops OpenFOAM (includeEntry.C:179-183)')
    missing['constant'] = {'transportProperties': transport('nu 1e-05;\n#include "nuMissing"\n')}
    return [tag, missing]


TYPES = {
    'transportProperties-includeTag': ('any', b_include_tag, 'simpleFoam pimpleFoam', False),
    'transportProperties-scopedValue': ('any', b_transport_scoped, 'simpleFoam pimpleFoam', False),
    'U-scopedSplice': ('any', b_u_scoped_splice, 'simpleFoam', False),
    'thermophysicalProperties-scopedValue': ('any', b_thermo_scoped, 'rhoSimpleFoam', False),
    'turbulenceProperties-scopedValue': ('any', b_turbulence_scoped, 'simpleFoam', False),
    'controlDict-keywordUnplaced': ('any', b_keyword_unplaced, 'simpleFoam', False),
}
