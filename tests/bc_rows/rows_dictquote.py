"""A `$` inside a quoted string, #remove in the dictionaries outside fvSchemes, fvSolution and controlDict, a name's
`:-` and `:+` alternatives, and a sign glued to an #eval (unit DICTQUOTE).

  fvSolution-quotedName     `_mp yes;` and the algorithm's `momentumPredictor "$_mp";`: a quoted string is one token, its
                            `$` its own text (ISstream.C:909-990), which an entry does not expand (primitiveEntryIO.C:79-93):
                            Switch stops on the string, "Wrong token - expected bool/switch, found ... string \"$_mp\""
                            (Switch.C:74-77), and brae stops with that message
  fanPressure-quotedFile    the quoted file name reaches the fan as written, and its table expands it where it opens the
                            file (Table.C:59-64, fileName::expand), where brae opened `./$FOAM_CASE/...`. caseVariable:
                            `fanCurve { type table; file "$FOAM_CASE/constant/fanCurveFile"; }`: the file's curve. Wrong:
                            the inline curve alone. unsetVariable: `file "$_fanDir/fanCurveFile"`, a name the environment
                            does not hold: OpenFOAM stops, "Unknown variable '_fanDir'" (stringOps.C:418-441), and brae
                            stops with that message
  transportProperties-removeRead  #remove drops the entries it names as the file is read (removeEntry.C:53-90), each `$`
                            name then looked up in what is left (primitiveEntry.C:127-167): removeOwn `nuS 1e-05; _b { nuS
                            2e-05; #remove nuS z $nuS; } nu $_b/z;`, removeAbsent `nuS 1e-05; _b { #remove nuS z $nuS; }
                            nu $_b/z;`, removeThenSet `nu 2e-05; #remove nu nu 1e-05;`: nu 1e-05 (foamDictionary -expand).
                            Wrong: nu 2e-05. removedName: `nuS 1e-05; #remove nuS nu $nuS;`: OpenFOAM stops, "Illegal
                            dictionary entry or environment variable name nuS", and brae stops with that message
  transportProperties-alternativeName  `${name:-word}` takes the word where the name is neither an entry nor in the
                            environment, or empty; `${name:+word}` where it is (primitiveEntry.C:36-70, :136-210):
                            unsetDefault `nu ${_nuMissing:-1e-05};`, setDefault `nuS 1e-05; nu ${nuS:-2e-05};`,
                            setAlternative `nuS 3e-05; nu ${nuS:+1e-05};`: nu 1e-05. Wrong: nu 2e-05. unsetAlternative
                            `nu ${_nuMissing:+1e-05};`: OpenFOAM stops, "Illegal dictionary entry or environment variable
                            name _nuMissing" (primitiveEntry.C:152-169), and brae stops with that message
  controlDict-alternativeName  unsetDefault `deltaT ${_dt:-1};`, setDefault `_dt 1; deltaT ${_dt:-2};`, setAlternative
                            `_dt 2; deltaT ${_dt:+1};`: deltaT 1. Wrong: deltaT 2
  U-evalSign                the inlet `value uniform (-#eval{ -$Uin } 0 0);`, Uin u at the top: the sign is a token of
                            its own, `-` and `-u` (ISstream.C:712-775), which a scalar's read takes as 0 - (-u)
                            (Scalar.C:145-163): the inlet at u. Wrong: the inlet at 2u

The controls: BRAE_CONTROL_DICT_QUOTED_EXPANDED=1 expands a `$` inside a quoted string (quotedName goes red);
BRAE_CONTROL_FAN_FILE_UNEXPANDED=1 opens the fan's file name as written (quotedFile); BRAE_CONTROL_DICT_REMOVE_UNREAD=1
leaves #remove unread in these dictionaries (removeRead); BRAE_CONTROL_DICT_ALTERNATIVE_UNREAD=1 leaves `${name:-word}`
and `${name:+word}` unread (the alternativeName rows); BRAE_CONTROL_DICT_EVAL_SIGN_GLUED=1 glues the sign to the #eval's
result as text, `--u` (evalSign).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dicteval
import rows_dictfix
import rows_dictscope
import rows_fancurve


def b_solution_quoted(fx, base):
    """momentumPredictor `"$_mp"`, a string Switch stops on (Switch.C:74-77)"""
    v = fixtures.solution(fx, None)
    algo = 'PIMPLE { ' if fx['transient'] else 'SIMPLE { '
    # OpenFOAM's message names the token after its line (`found on line 17: string "$_mp"`), which brae does not count:
    # the token itself is what each must say
    text = rows_dictfix.one(v, algo, '_mp yes;\n' + algo + 'momentumPredictor "$_mp"; ')
    return [rows_dictfix.stop_arm('quoted', 'p', r'(?<=: )string "\$_mp"',
                                  'Switch stops on the string "$_mp" (Switch.C:74-77)', system={'fvSolution': text})]


def b_fan_quoted(fx, base):
    """the fan curve's file named through `$FOAM_CASE`, which the table expands (Table.C:59-64): the file's curve.
    Wrong: the inline curve alone. A name the environment does not hold: OpenFOAM stops (stringOps.C:418-441)"""
    curve = lambda name: rows_fancurve.fan(fx, 'fanCurve { type table; file "%s/fanCurveFile"; }' % name)
    wrong = rows_fancurve.fan(fx, 'fanCurve table (%s);' % rows_fancurve.long_points(fx))
    extra = {'constant': {'fanCurveFile': '(\n%s\n)\n' % rows_fancurve.short_points(fx)}}
    return [rows_fancurve.gate_arm(fx, base, 'caseVariable', curve('$FOAM_CASE/constant'), wrong),
            rows_fancurve.stop_arm(fx, base, 'unsetVariable', curve('$_fanDir'),
                                   (r"Unknown variable '_fanDir'", 'the environment holds no _fanDir'))], extra


def nu_stop(name, text, found, what):
    a = rows_dictfix.stop_arm(name, 'U', r'Illegal dictionary entry or environment variable name %s\b' % found, what)
    a['constant'] = {'transportProperties': rows_dictscope.transport(text)}
    return a


def b_transport_remove(fx, base):
    """#remove as the file is read (removeEntry.C:53-90): nu 1e-05. Wrong: 2e-05. A name it dropped: OpenFOAM stops"""
    return rows_dicteval.nu_arms([('removeOwn', 'nuS 1e-05;\n_b { nuS 2e-05; #remove nuS z $nuS; }\nnu $_b/z;\n'),
                                  ('removeAbsent', 'nuS 1e-05;\n_b { #remove nuS z $nuS; }\nnu $_b/z;\n'),
                                  ('removeThenSet', 'nu 2e-05;\n#remove nu\nnu 1e-05;\n')]) + [
        nu_stop('removedName', 'nuS 1e-05;\n#remove nuS\nnu $nuS;\n', 'nuS',
                'a #remove before the value dropped nuS (primitiveEntry.C:160-166)')]


def b_transport_alternative(fx, base):
    """`${name:-word}` and `${name:+word}` (primitiveEntry.C:136-210): nu 1e-05. Wrong: 2e-05. `:+` on a name nothing
    holds: OpenFOAM stops"""
    return rows_dicteval.nu_arms([('unsetDefault', 'nu ${_nuMissing:-1e-05};\n'),
                                  ('setDefault', 'nuS 1e-05;\nnu ${nuS:-2e-05};\n'),
                                  ('setAlternative', 'nuS 3e-05;\nnu ${nuS:+1e-05};\n')]) + [
        nu_stop('unsetAlternative', 'nu ${_nuMissing:+1e-05};\n', '_nuMissing',
                'neither an entry nor the environment holds _nuMissing (primitiveEntry.C:152-169)')]


def b_control_alternative(fx, base):
    """deltaT through `${_dt:-word}` and `${_dt:+word}` (primitiveEntry.C:136-210): deltaT 1. Wrong: deltaT 2"""
    return rows_dictfix.control_arms(fx, [('unsetDefault', 'deltaT ${_dt:-1};\n'),
                                          ('setDefault', '_dt 1;\ndeltaT ${_dt:-2};\n'),
                                          ('setAlternative', '_dt 2;\ndeltaT ${_dt:+1};\n')])


def b_u_eval_sign(fx, base):
    """the inlet `(-#eval{ -$Uin } 0 0)`: `-` and `-u`, read as u (Scalar.C:145-163). Wrong: the inlet at 2u"""
    u = fixtures.speed(fx['fluid'])
    wrong = [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % (2 * u))]
    a = rows.arm('signedEval', 'U', 'inlet', [('U', 'inlet', 'type fixedValue; value uniform (-#eval{ -$Uin } 0 0);')],
                 wrong)
    a['internal'] = rows_dicteval.top(base, 'U', 'Uin %r;' % u)
    return [a]


TYPES = {
    'fvSolution-quotedName': ('any', b_solution_quoted, 'simpleFoam pimpleFoam', False),
    'fanPressure-quotedFile': ('any', b_fan_quoted, 'simpleFoam pimpleFoam', False),
    'transportProperties-removeRead': ('any', b_transport_remove, 'simpleFoam pimpleFoam', False),
    'transportProperties-alternativeName': ('any', b_transport_alternative, 'simpleFoam pimpleFoam', False),
    'controlDict-alternativeName': ('any', b_control_alternative, 'simpleFoam', False),
    'U-evalSign': ('any', b_u_eval_sign, 'simpleFoam', False),
}
