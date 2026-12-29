"""A `${name:-word}` naming an entry up a dictionary or holding words apart, an #eval's `$..name`, an #eval inside an
#eval, and a file name's tag where it is not the name's start (unit DICTEXP).

  transportProperties-alternativeClimb  `nuT 1e-05; _s { nuT 2e-05; n ${..nuT:-2e-05}; } nu $_s/n;`, the entry a
                            dictionary up (primitiveEntry.C:87-139, dictionarySearch.C:84-122), and `${..nuMissing:-1e-05}`,
                            the word where none is held there (:152-169): nu 1e-05. Wrong: nu 2e-05
  transportProperties-alternativeWords  `nu ${_nuUnset:-[0 2 -1 0 0 0 0] 1e-05};` and `${_nuUnset:- 1e-05 }`, the word
                            read as tokens (ITstream::parse, primitiveEntry.C:171-175): nu 1e-05. Wrong: nu 2e-05
  transportProperties-evalClimb  `nuS 1e-05; nu #eval{ $.nuS * 1 };`, the body expanded in the #eval's dictionary, its
                            own entry there only (evalEntry.C:105, stringOps.C:377-420, dictionarySearch.C:84-122): nu
                            1e-05. Wrong: nu 2e-05
  transportProperties-climbSplice  `_bC { $_sC; c { n ${..nuC:-1e-05}; } }` and `_bE { nuE 3e-05; $_sE; x #eval{
                            $.nuE * 1 }; }`: the `$_sC;` and `$_sE;` keywords add or replace the entry the name finds
                            (entryIO.C:215-274), which brae's record of writes does not see: refused by name. Wrong:
                            brae read n 1e-05 and x 3e-05, where OpenFOAM reads 2e-05 for both
  U-evalClimb               the inlet `value uniform ( #eval{ $...Um * 1 } 0 0 );`, Um u at the top, two dictionaries
                            up from the inlet's: the inlet at u. Wrong: the inlet at 2u
  transportProperties-evalNested  `nu #eval{ 1e-05 * #eval{ 1 } };`: the expression scanner has no `#`, OpenFOAM stops,
                            "Parse error while scanning in expression" (evalEntry.C:105, :150-155, fieldExprScanner.rl:
                            592), and brae stops with that message
  fanPressure-fileNameTag   the fan curve's file `"<case>/constant/fanCurveFile"`, a name without a `$` its leading tag
                            expanded (Table.C:59-64, stringOps.C:75-126, :186-219): the file's curve. Wrong: the inline
                            curve alone
  solidBodyMotionDisplacement-fileNameTag  the paddle's `timeDataFileName "$_sixTag/motion6DoF.dat"`, _sixTag
                            `<constant>`: the `$` names first, then the leading tag (stringOps.C:75-126, :186-219, :685):
                            the table. Wrong: the table negated

An arm's `env` is set for both codes' runs (row_gate.py). The controls: BRAE_CONTROL_DICT_ALTERNATIVE_CLIMB_REFUSED=1
refuses `${..name:-word}` as a path (alternativeClimb); BRAE_CONTROL_DICT_ALTERNATIVE_WORDS_REFUSED=1 refuses a word
holding white space (alternativeWords); BRAE_CONTROL_DICT_EVAL_CLIMB_UNREAD=1 leaves an #eval body's `$.name` as
written (evalClimb); BRAE_CONTROL_DICT_CLIMB_SPLICE_UNSEEN=1 does not look for a `$name;` keyword in the dictionary
a climbed name is read in (climbSplice); BRAE_CONTROL_DICT_EVAL_NESTED=1 evaluates the inner #eval (evalNested);
BRAE_CONTROL_FILE_NAME_TAGS_ANYWHERE=1 expands a file name's tags before its `$` names, and a fan curve's `<constant>`
alone wherever it stands (fileNameTag).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dicteval
import rows_dictscope
import rows_dictsign
import rows_fancurve
import rows_point


def b_transport_alternative_climb(fx, base):
    """`${..nuT:-2e-05}` (nuT 1e-05 a dictionary up) and `${..nuMissing:-1e-05}`: nu 1e-05. Wrong: nu 2e-05"""
    return rows_dicteval.nu_arms([('held', 'nuT 1e-05;\n_s { nuT 2e-05; n ${..nuT:-2e-05}; }\nnu $_s/n;\n'),
                                  ('word', '_s { n ${..nuMissing:-1e-05}; }\nnu $_s/n;\n')])


def b_transport_alternative_words(fx, base):
    """`${_nuUnset:-[0 2 -1 0 0 0 0] 1e-05}` and `${_nuUnset:- 1e-05 }`: nu 1e-05. Wrong: nu 2e-05"""
    return rows_dicteval.nu_arms([('dimensioned', 'nu ${_nuUnset:-[0 2 -1 0 0 0 0] 1e-05};\n'),
                                  ('spaced', 'nu ${_nuUnset:- 1e-05 };\n')])


def b_transport_eval_climb(fx, base):
    """`nu #eval{ $.nuS * 1 }`, nuS 1e-05: nu 1e-05. Wrong: nu 2e-05"""
    return rows_dicteval.nu_arms([('own', 'nuS 1e-05;\nnu #eval{ $.nuS * 1 };\n')])


def b_transport_climb_splice(fx, base):
    """a climbed name in a dictionary a `$name;` keyword changes before it: refused by name"""
    out = []
    for name, text, refused in (
            ('alternative', '_sC { nuC 2e-05; }\n_bC { $_sC; c { n ${..nuC:-1e-05}; } }\nnu 1e-05;\n',
             r"`\$\{\.\.nuC:-1e-05\}` climbs to a dictionary holding a `\$name;` keyword before it"),
            ('eval', '_sE { nuE 2e-05; }\n_bE { nuE 3e-05; $_sE; x #eval{ $.nuE * 1 }; }\nnu 1e-05;\n',
             r"`\$\.nuE` in an #eval's expression names an entry of a dictionary holding a `\$name;` keyword")):
        a = rows.arm(name, 'U', None, [], [])
        a['constant'] = {'transportProperties': rows_dictscope.transport(text)}
        a['refused'] = refused
        out.append(a)
    return out


def b_u_eval_climb(fx, base):
    """the inlet `( #eval{ $...Um * 1 } 0 0 )`, Um u at the top: the inlet at u. Wrong: the inlet at 2u"""
    u = fixtures.speed(fx['fluid'])
    a = rows_dictsign.inlet_arm(fx, 'up', '( #eval{ $...Um * 1 } 0 0 )')
    a['internal'] = rows_dicteval.top(base, 'U', 'Um %r;' % u)
    return [a]


def b_transport_eval_nested(fx, base):
    """`nu #eval{ 1e-05 * #eval{ 1 } }`: OpenFOAM stops, "Parse error while scanning in expression" """
    return [rows_dictsign.nu_stop('nested', 'nu #eval{ 1e-05 * #eval{ 1 } };\n',
                                  r'Parse error while scanning in expression',
                                  'the expression scanner has no `#` (evalEntry.C:150-155, fieldExprScanner.rl:592)')]


def b_fan_file_tag(fx, base):
    """the fan curve's file `"<case>/constant/fanCurveFile"`: the file's curve. Wrong: the inline curve alone"""
    curve = rows_fancurve.fan(fx, 'fanCurve { type table; file "<case>/constant/fanCurveFile"; }')
    wrong = rows_fancurve.fan(fx, 'fanCurve table (%s);' % rows_fancurve.long_points(fx))
    extra = {'constant': {'fanCurveFile': '(\n%s\n)\n' % rows_fancurve.short_points(fx)}}
    return [rows_fancurve.gate_arm(fx, base, 'caseTag', curve, wrong)], extra


def b_six_dof_file_tag(fx, base):
    """the paddle's `"$_sixTag/motion6DoF.dat"`, _sixTag `<constant>`: the table. Wrong: the table negated"""
    a = rows_point.paddle_arm('variableTag', rows_dictsign.six_dof('$_sixTag/motion6DoF.dat'),
                              rows_dictsign.six_dof('$FOAM_CASE/constant/motion6DoF_wrong.dat'))
    return ([rows_dictsign.with_env(a, {'_sixTag': '<constant>'})],
            rows_point.tank({'motion6DoF.dat': rows_point.six_dof_table(1),
                             'motion6DoF_wrong.dat': rows_point.six_dof_table(-1)}))


TYPES = {
    'transportProperties-alternativeClimb': ('any', b_transport_alternative_climb, 'simpleFoam pimpleFoam', False),
    'transportProperties-alternativeWords': ('any', b_transport_alternative_words, 'simpleFoam pimpleFoam', False),
    'transportProperties-evalClimb': ('any', b_transport_eval_climb, 'simpleFoam pimpleFoam', False),
    'transportProperties-climbSplice': ('any', b_transport_climb_splice, 'simpleFoam pimpleFoam', False),
    'U-evalClimb': ('any', b_u_eval_climb, 'simpleFoam', False),
    'transportProperties-evalNested': ('any', b_transport_eval_nested, 'simpleFoam pimpleFoam', False),
    'fanPressure-fileNameTag': ('any', b_fan_file_tag, 'simpleFoam pimpleFoam', False),
    'solidBodyMotionDisplacement-fileNameTag': ('lam', b_six_dof_file_tag, 'interFoam', False),
}


# the paddle row runs brae under the case's pressure solver, as rows_dictsign's paddle rows do
CASE_SOLVER = {
    'interFoam/solidBodyMotionDisplacement-fileNameTag': ('BRAE_PRESSURE_CASE_SOLVER', rows_dictsign._SIX_DOF_WHY),
}
