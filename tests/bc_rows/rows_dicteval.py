"""An #eval whose words hold parentheses, an #eval glued to a list's `(`, a name a `$block;` keyword added, and names
OpenFOAM does not find, in the dictionaries outside fvSchemes and fvSolution (unit DICTEVAL). OpenFOAM reads an #eval's
`{ }` to its balancing `}` whatever its words hold (evalEntry.C:194-225, ISstream.C:434-541), and an entry's brackets
by punctuation only (primitiveEntryIO.C:128-196).

  transportProperties-evalParen  `nuS 2e-05; _b { x #eval{ cos(cos(1 )) }; nuS 1e-05; z $nuS; } nu $_b/z;` and
                            `nuS 2e-05; _b { x #eval{ sqrt(sqrt( 16 )) }; } _c { nuS 1e-05; z $nuS; } nu $_c/z;`: nu
                            1e-05 (foamDictionary -expand). Wrong: nu 2e-05, the name read outside its block
  U-evalParen               0/U: `Uin 2u; scale #eval{ sqrt(sqrt( 1 )) };` at the top and the inlet `Uin u; type
                            fixedValue; value uniform ($Uin 0 0);`: the inlet at u. wallK: `_wall { type kqRWallFunction;
                            value uniform #eval{ k*sqrt( 4 )/2 }; }` in k's boundaryField, the walls `{ $_wall; }`.
                            gluedEval: the inlet `value uniform (#eval{ $Uin*1 } 0 0);`, Uin u at the top: the inlet at
                            u. Wrong: the inlet at 2u; the walls at fixedValue k
  controlDict-evalParen     `deltaT 2; _f1 { t #eval{ 2*sqrt( 1 ) }; deltaT 1; } $_f1;`: deltaT 1. Wrong: deltaT 2
  transportProperties-splicedName  `nuS 2e-05; _a { nuS 1e-05; } _c { $_a; z $nuS; } nu $_c/z;`: the name _a added to
                            _c, nu 1e-05. Wrong: nu 2e-05
  transportProperties-climbValue  `nuS 2e-05; _w { nuS 1e-05; _o { nuS 3e-05; z $..nuS; } } nu $_w/_o/z;`: `..` is _o's
                            parent (dictionarySearch.C:84-122), nu 1e-05. Wrong: nu 2e-05
  U-climbSplice             `_w { type fixedValue; value uniform (u/2 0 0); }` at the top, `_w { type noSlip; }` in
                            boundaryField and the top wall `{ $.._w; }`: boundaryField's _w, noSlip. Wrong: the wall at
                            (u/2 0 0)
  transportProperties-unfoundName  dotted `_b { x 1e-05; } _c { y $_b.x; }`, patternKey `"_f.*" 1e-05; _c { y $_foo; }`,
                            patternBlock `_c { "_b.*" { y 1e-05; } _d { z $_b; } }`: a dotted name's first part is looked
                            up in its own dictionary only, and a `$` name matches no pattern (dictionarySearch.C:71-163,
                            primitiveEntry.C:127-167): OpenFOAM stops, "Illegal dictionary entry or environment variable
                            name ...", and brae stops with that message

The controls: BRAE_CONTROL_DICT_EVAL_BODY_COUNTED=1 counts an #eval body's parentheses in its entry's brackets (the
evalParen rows go red); BRAE_CONTROL_DICT_GLUED_EVAL_SCOPE=1 reads `(#eval{` as a dictionary (U-evalParen's gluedEval);
BRAE_CONTROL_DICT_SPLICED_NAME_REFUSED=1 refuses a name a `$block;` keyword added (splicedName);
BRAE_CONTROL_DICT_CLIMB_UNREAD=1 leaves `$..name` unread (climbValue, climbSplice); BRAE_CONTROL_DICT_UNFOUND_KEPT=1
keeps such a value as written (unfoundName runs on).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictfix
import rows_dictscope


def transport(body):
    return rows_dictscope.transport(body)


def nu_arms(cases):
    wrong = {'transportProperties': transport('nu 2e-05;\n')}
    return [rows_dictscope.constant_arm(n, 'U', {'transportProperties': transport(t)}, wrong) for n, t in cases]


def b_transport_eval_paren(fx, base):
    """an #eval with a parenthesis inside its words before the entries of its block: nu 1e-05. Wrong: 2e-05"""
    return nu_arms([('innerParen', 'nuS 2e-05;\n_b { x #eval{ cos(cos(1 )) }; nuS 1e-05; z $nuS; }\nnu $_b/z;\n'),
                    ('siblingParen', 'nuS 2e-05;\n_b { x #eval{ sqrt(sqrt( 16 )) }; }\n_c { nuS 1e-05; z $nuS; }\n'
                                     'nu $_c/z;\n')])


def top(base, field, text):
    """`text` at the top of the field's file, after internalField and before boundaryField"""
    return {field: '%s;\n%s\n_pad 0' % (base[field]['internal'], text)}


def b_u_eval_paren(fx, base):
    """the inlet's own Uin after a top-level #eval with parentheses in its words, the walls through a `$_wall;` block
    holding one, and an #eval glued to the inlet's `(`: as OpenFOAM reads them. Wrong: the inlet at 2u"""
    u = fixtures.speed(fx['fluid'])
    wrong = [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % (2 * u))]
    vu = rows.arm('vU', 'U', 'inlet', [('U', 'inlet', 'Uin %r; type fixedValue; value uniform ($Uin 0 0);' % u)], wrong)
    vu['internal'] = top(base, 'U', 'Uin %r;\nscale #eval{ sqrt(sqrt( 1 )) };' % (2 * u))
    glued = rows.arm('gluedEval', 'U', 'inlet', [('U', 'inlet', 'type fixedValue; value uniform (#eval{ $Uin*1 } 0 0);')],
                     wrong)
    glued['internal'] = top(base, 'U', 'Uin %r;' % u)
    arms = [vu, glued]
    if 'k' in base:
        k = float(base['k']['internal'].split()[-1])
        outlet = base['k']['patches']['outlet']
        arms.append(rows.arm('wallK', 'k', 'top', [
            ('k', 'outlet', outlet + '\n    }\n    _wall\n    {\n        type kqRWallFunction; value uniform '
                                     '#eval{ %r*sqrt( 4 )/2 };' % k),
            ('k', 'top', '$_wall;'), ('k', 'bottom', '$_wall;')],
            [('k', 'top', 'type fixedValue; value uniform %r;' % k),
             ('k', 'bottom', 'type fixedValue; value uniform %r;' % k)]))
    return arms


def b_control_eval_paren(fx, base):
    """`$_f1;` at the top, _f1 holding an #eval with a parenthesis inside its words: deltaT 1. Wrong: deltaT 2"""
    return rows_dictfix.control_arms(fx, [('topSplice', 'deltaT 2;\n_f1 { t #eval{ 2*sqrt( 1 ) }; deltaT 1; }\n$_f1;\n')])


def b_transport_spliced_name(fx, base):
    """`$nuS` in _c, which `$_a;` gave nuS (dictionary.C:415-444): nu 1e-05. Wrong: 2e-05, the top level's"""
    return nu_arms([('splicedName', 'nuS 2e-05;\n_a { nuS 1e-05; }\n_c { $_a; z $nuS; }\nnu $_c/z;\n')])


def b_transport_climb_value(fx, base):
    """`$..nuS` in _o, its parent _w's nuS (dictionarySearch.C:84-122): nu 1e-05. Wrong: 2e-05"""
    return nu_arms([('climbValue', 'nuS 2e-05;\n_w { nuS 1e-05; _o { nuS 3e-05; z $..nuS; } }\nnu $_w/_o/z;\n')])


def b_u_climb_splice(fx, base):
    """the top wall `{ $.._w; }`, boundaryField's _w noSlip, the top level's a moving wall: noSlip. Wrong: the wall at
    (u/2 0 0)"""
    u = fixtures.speed(fx['fluid'])
    moving = 'type fixedValue; value uniform (%r 0 0);' % (0.5 * u)
    outlet = base['U']['patches']['outlet']
    a = rows.arm('climbSplice', 'U', 'top', [('U', 'outlet', outlet + '\n    }\n    _w\n    {\n        type noSlip;'),
                                             ('U', 'top', '$.._w;')], [('U', 'top', moving)])
    a['internal'] = top(base, 'U', '_w { %s }' % moving)
    return [a]


def b_transport_unfound(fx, base):
    """`$` names no dictionary open there holds: OpenFOAM stops (primitiveEntry.C:127-167), and brae stops with its
    message"""
    arms = []
    for name, text, found in (('dotted', '_b { x 1e-05; }\n_c { y $_b.x; }\n', r'_b\.x'),
                              ('patternKey', '"_f.*" 1e-05;\n_c { y $_foo; }\n', '_foo'),
                              ('patternBlock', '_c { "_b.*" { y 1e-05; } _d { z $_b; } }\n', '_b')):
        a = rows_dictfix.stop_arm(name, 'U', r'Illegal dictionary entry or environment variable name %s\b' % found,
                                  'no dictionary open there holds the name (primitiveEntry.C:160-166)')
        a['constant'] = {'transportProperties': transport(text + 'nu 1e-05;\n')}
        arms.append(a)
    return arms


TYPES = {
    'transportProperties-evalParen': ('any', b_transport_eval_paren, 'simpleFoam pimpleFoam', False),
    'U-evalParen': ('any', b_u_eval_paren, 'simpleFoam', False),
    'controlDict-evalParen': ('any', b_control_eval_paren, 'simpleFoam', False),
    'transportProperties-splicedName': ('any', b_transport_spliced_name, 'simpleFoam pimpleFoam', False),
    'transportProperties-climbValue': ('any', b_transport_climb_value, 'simpleFoam', False),
    'U-climbSplice': ('any', b_u_climb_splice, 'simpleFoam', False),
    'transportProperties-unfoundName': ('any', b_transport_unfound, 'simpleFoam', False),
}
