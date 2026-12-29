"""A sign written apart from its number, a value the environment holds and no entry, and a file name's `$` names
(unit DICTSIGN).

  U-signApart               the inlet `value uniform ( - -u 0 0 );`, the form OpenFOAM's own writer gives an `-#eval`: a
                            lone `-` is punctuation (ISstream.C:769-772), which a scalar read takes with the number after
                            it as 0 - value (Scalar.C:145-163), each component so: the inlet at u. nameApart: `Um` -u at
                            the top and `value uniform (-$Um 0 0);`, the sign a token before Um's (primitiveEntry.C:
                            127-210): the inlet at u. Wrong: the inlet at 2u
  transportProperties-signApart  `nu - -1e-05;`, `nu [0 2 -1 0 0 0 0] - -1e-05;`, `nuS -1e-05; nu -$nuS;` and
                            `nu + 1e-05;` (a `+` always punctuation, ISstream.C:586-593): nu 1e-05. Wrong: nu 2e-05.
                            doubleSign: `nu --1e-05;`, one number the tokenizer cannot read: OpenFOAM stops, "ill defined
                            primitiveEntry" (primitiveEntryIO.C:235-243), and brae stops with that message
  controlDict-signApart     `deltaT - -1;`, `_dt -1; deltaT -$_dt;` and `deltaT + 1;`: deltaT 1. Wrong: deltaT 2
  fvSolution-signApart      the algorithm's `momentumPredictor - 1;` and `+ 1;`: Switch stops on the sign's punctuation,
                            "Wrong token - expected bool/switch, found ... punctuation '-'" (Switch.C:74-77), and brae
                            stops with that message
  transportProperties-environmentName  a value no entry is named for takes the environment's string, read as tokens
                            (primitiveEntry.C:136-175): `nu $_bNu;` and `nu ${_bNu};`, _bNu 1e-05, and `nu $_bNuDims;`,
                            _bNuDims `[0 2 -1 0 0 0 0] 1e-05`: nu 1e-05. Wrong: nu 2e-05. emptyName: `nu $_bEmpty;`,
                            _bEmpty set and empty: OpenFOAM stops, "Illegal dictionary entry or environment variable name
                            _bEmpty" (primitiveEntry.C:152-167), and brae stops with that message
  U-environmentName         the inlet `value uniform $_bU;`, _bU `(u 0 0)`: the environment's tokens, a vector: the inlet
                            at u. Wrong: the inlet at 2u
  fanPressure-fileNameExpand  the fan curve's file `"$FOAM_CASE/${_fanUnset:-constant}/fanCurveFile"`, the word after
                            `:-` where the name is unset, and `"$FOAM_CASE/${_fanSet:+constant}/fanCurveFile"`, after
                            `:+` where it is set (stringOps.C:377-445, Table.C:59-64): the file's curve. Wrong: the inline
                            curve alone. emptyName: `"$_fanEmpty/fanCurveFile"`, _fanEmpty set and empty: OpenFOAM stops,
                            "Unknown variable '_fanEmpty'" (stringOps.C:418-441), and brae stops with that message
  fanPressure-fileSignApart  the fan curve's file `(- s - t) (0 0) (+ x y)`, the cut curve with a point before it on
                            its line, each number read through Scalar.C:145-163 (List read of the file, Table.C:59-80):
                            the cut curve. Wrong: the inline curve alone
  timeVaryingUniformFixedValue-tableSignApart  the top wall's table (interpolationTable, openFoamTableReader) with its
                            values `+ v`, `- -v` and `- v`: the table's values. Wrong: the first value held
  dynamicMeshDict-tableSignApart  the channel's zone moved by tabulated6DoFMotion, its file with each translation
                            `- -x` and each rotation `+ r` (tabulated6DoFMotion.C:158-174): the table. Wrong: the table
                            negated

An arm's `env` is set for both codes' runs (row_gate.py). The controls: BRAE_CONTROL_DICT_SIGN_APART=1 reads a sign
apart from its number as a token of its own (the signApart rows go red); BRAE_CONTROL_DICT_ENVIRONMENT_UNREAD=1 leaves a
`$name` value the environment holds as written (environmentName); BRAE_CONTROL_DICT_SIGN_APART=1 also leaves the
data files' signs apart (the fan curve's, the interpolation table's and the 6DoF table's readers);
BRAE_CONTROL_FILE_NAME_VARIABLES_PLAIN=1 reads a file
name's `$` names as before (fileNameExpand).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dicteval
import rows_dictfix
import rows_dictget
import rows_dictscope
import rows_fancurve
import rows_point


def inlet_arm(fx, name, value, wrong_speed=2.0):
    u = fixtures.speed(fx['fluid'])
    wrong = [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % (wrong_speed * u))]
    return rows.arm(name, 'U', 'inlet', [('U', 'inlet', 'type fixedValue; value uniform %s;' % value)], wrong)


def b_u_sign_apart(fx, base):
    """the inlet `( - -u 0 0 )` and `(-$Um 0 0)`, Um -u: the inlet at u (Scalar.C:145-163). Wrong: the inlet at 2u"""
    u = fixtures.speed(fx['fluid'])
    a = inlet_arm(fx, 'written', '( - %r 0 0 )' % -u)
    b = inlet_arm(fx, 'nameApart', '(-$Um 0 0)')
    b['internal'] = rows_dicteval.top(base, 'U', 'Um %r;' % -u)
    return [a, b]


def nu_stop(name, text, found, what):
    a = rows_dictfix.stop_arm(name, 'U', found, what)
    a['constant'] = {'transportProperties': rows_dictscope.transport(text)}
    return a


def b_transport_sign_apart(fx, base):
    """nu `- -1e-05`, with its dimensions, `-$nuS` and `+ 1e-05`: nu 1e-05. Wrong: 2e-05. `--1e-05`: OpenFOAM stops"""
    return rows_dicteval.nu_arms([('minusMinus', 'nu - -1e-05;\n'),
                                  ('dimensioned', 'nu [0 2 -1 0 0 0 0] - -1e-05;\n'),
                                  ('nameApart', 'nuS -1e-05;\nnu -$nuS;\n'),
                                  ('plus', 'nu + 1e-05;\n')]) + [
        nu_stop('doubleSign', 'nu --1e-05;\n', r'ill defined primitiveEntry',
                'the tokenizer reads `--1e-05` as one number it cannot read (ISstream.C:712-790)')]


def b_control_sign_apart(fx, base):
    """deltaT `- -1`, `-$_dt` (_dt -1) and `+ 1`: deltaT 1. Wrong: deltaT 2"""
    return rows_dictfix.control_arms(fx, [('minusMinus', 'deltaT - -1;\n'),
                                          ('nameApart', '_dt -1;\ndeltaT -$_dt;\n'),
                                          ('plus', 'deltaT + 1;\n')])


def b_solution_sign_apart(fx, base):
    """momentumPredictor `- 1` and `+ 1`: Switch stops on the punctuation (Switch.C:74-77)"""
    v = fixtures.solution(fx, None)
    algo = 'PIMPLE { ' if fx['transient'] else 'SIMPLE { '
    out = []
    # OpenFOAM's message names the token after its line (`found on line 17: punctuation '-'`), which brae does not
    # count: brae must say the message's start, OpenFOAM must say the token
    for name, word, found in (('minus', '- 1', "punctuation '-'"), ('plus', '+ 1', "punctuation '\\+'")):
        out.append(rows_dictfix.stop_arm(name, 'p', r'Wrong token - expected bool/switch, found(?= on line \d+: %s)'
                                         % found, 'Switch stops on the sign, punctuation (Switch.C:74-77)',
                                         system={'fvSolution': rows_dictfix.one(v, algo, algo + 'momentumPredictor %s; '
                                                                                 % word)}))
    return out


def with_env(arm, env):
    arm['env'] = env
    return arm


def b_transport_environment(fx, base):
    """nu `$_bNu`, `${_bNu}` and `$_bNuDims`, from the environment (primitiveEntry.C:136-175): nu 1e-05. Wrong: 2e-05.
    A set and empty name: OpenFOAM stops"""
    env = {'_bNu': '1e-05', '_bNuDims': '[0 2 -1 0 0 0 0] 1e-05'}
    arms = rows_dicteval.nu_arms([('plain', 'nu $_bNu;\n'), ('braced', 'nu ${_bNu};\n'), ('tokens', 'nu $_bNuDims;\n')])
    stop = nu_stop('emptyName', 'nu $_bEmpty;\n', r'Illegal dictionary entry or environment variable name _bEmpty\b',
                   'the environment holds _bEmpty empty (primitiveEntry.C:152-167)')
    return [with_env(a, env) for a in arms] + [with_env(stop, {'_bEmpty': ''})]


def b_u_environment(fx, base):
    """the inlet `$_bU`, the environment's `(u 0 0)` read as tokens: the inlet at u. Wrong: the inlet at 2u"""
    u = fixtures.speed(fx['fluid'])
    return [with_env(inlet_arm(fx, 'vector', '$_bU'), {'_bU': '(%r 0 0)' % u})]


def b_fan_file_expand(fx, base):
    """the fan curve's file through `${name:-word}` and `${name:+word}` (stringOps.C:377-445): the file's curve. Wrong:
    the inline curve alone. A set and empty name: OpenFOAM stops (stringOps.C:418-441)"""
    curve = lambda name: rows_fancurve.fan(fx, 'fanCurve { type table; file "%s/fanCurveFile"; }' % name)
    wrong = rows_fancurve.fan(fx, 'fanCurve table (%s);' % rows_fancurve.long_points(fx))
    extra = {'constant': {'fanCurveFile': '(\n%s\n)\n' % rows_fancurve.short_points(fx)}}
    return [rows_fancurve.gate_arm(fx, base, 'defaultWord', curve('$FOAM_CASE/${_fanUnset:-constant}'), wrong),
            with_env(rows_fancurve.gate_arm(fx, base, 'alternativeWord', curve('$FOAM_CASE/${_fanSet:+constant}'), wrong),
                     {'_fanSet': 'x'}),
            with_env(rows_fancurve.stop_arm(fx, base, 'emptyName', curve('$_fanEmpty'),
                                            (r"Unknown variable '_fanEmpty'", 'the environment holds _fanEmpty empty')),
                     {'_fanEmpty': ''})], extra


def b_fan_file_sign(fx, base):
    """the fan curve's file with its signs apart, the cut curve and a point before it on its line: the cut curve (Scalar.C:
    145-163). Wrong: the inline curve alone"""
    pts = rows_fancurve.short_points(fx)
    x, y = [float(v) for v in pts.split(') (')[1].strip('()').split()]
    text = '(\n(- %r - %r) (0 0) (+ %r %r)\n)\n' % (x / 2, y / 2, x, y)
    right = rows_fancurve.fan(fx, 'fanCurve { type table; file "<constant>/fanCurveSign"; }')
    wrong = rows_fancurve.fan(fx, 'fanCurve table (%s);' % rows_fancurve.long_points(fx))
    return [rows_fancurve.gate_arm(fx, base, 'p_fan', right, wrong)], {'constant': {'fanCurveSign': text}}


def b_table_sign(fx, base):
    """timeVaryingUniformFixedValue's table (interpolationTable) with its values `+ v`, `- -v` and `- v`: the table.
    Wrong: the first value held (rows_point.b_time_varying_uniform_fixed_value's wrong form)"""
    t_end = rows_point.run_time(fx)
    speed = 0.25
    t = rows_point.table([(0.0, '+ %r' % (0.4 * speed)), (0.4 * t_end, '- %r' % -speed),
                          (0.75 * t_end, '- %r' % (0.5 * speed))])
    right = ('type timeVaryingUniformFixedValue; file "$FOAM_CASE/constant/pointTableSign"; outOfBounds clamp; '
             'value uniform 0;')
    wrong = 'type fixedValue; value uniform %r;' % (0.4 * speed)
    return [rows_point.wall_arm(fx, 'top_wall', right, wrong)], rows_point.channel(fx, {'pointTableSign': t})


def six_dof_file(sign, apart):
    """tabulated6DoFMotion's file over the run (0.08 s) and past it: x translation and z rotation (degrees) at each time,
    times `sign`; `apart` writes each translation `- -x` and each rotation `+ r`"""
    rows_ = ((0.0, 0.0, 0.0), (0.02, 0.002, 0.3), (0.04, 0.006, 0.8), (0.06, 0.008, 1.0), (0.08, 0.007, 0.9),
             (0.1, 0.004, 0.5))
    entry = '    (%r ((- %r 0 0) (0 0 + %r)))\n' if apart else '    (%r ((%r 0 0) (0 0 %r)))\n'
    return ('%d\n(\n' % len(rows_)
            + ''.join(entry % (t, (-1 if apart else 1) * sign * x, sign * r) for t, x, r in rows_) + ')\n')


def six_dof_motion(name):
    return fixtures.header('dictionary', 'dynamicMeshDict') + """
dynamicFvMesh dynamicMotionSolverFvMesh;
motionSolverLibs (fvMotionSolvers);
motionSolver solidBody;
cellZone channel;
solidBodyMotionFunction tabulated6DoFMotion;
tabulated6DoFMotionCoeffs
{
    CofG (%r %r 0);
    timeDataFileName "$FOAM_CASE/constant/%s";
}
""" % (fixtures.L / 2, fixtures.H / 2, name)


def b_six_dof_sign(fx, base):
    """the channel's zone moved by tabulated6DoFMotion, its file with its signs apart: the table. Wrong: the table
    negated"""
    a = rows.arm('tabulated6DoF', 'U', None, [], [])
    a['constant'] = {'dynamicMeshDict': six_dof_motion('sixDoFSign.dat'), 'sixDoFSign.dat': six_dof_file(1, True)}
    a['wrong_constant'] = {'dynamicMeshDict': six_dof_motion('sixDoFWrong.dat'),
                           'sixDoFWrong.dat': six_dof_file(-1, False)}
    _, extra = rows_dictget.b_omega(fx, base)
    return [a], extra


TYPES = {
    'U-signApart': ('any', b_u_sign_apart, 'simpleFoam', False),
    'transportProperties-signApart': ('any', b_transport_sign_apart, 'simpleFoam pimpleFoam', False),
    'controlDict-signApart': ('any', b_control_sign_apart, 'simpleFoam', False),
    'fvSolution-signApart': ('any', b_solution_sign_apart, 'simpleFoam pimpleFoam', False),
    'transportProperties-environmentName': ('any', b_transport_environment, 'simpleFoam pimpleFoam', False),
    'U-environmentName': ('any', b_u_environment, 'simpleFoam', False),
    'fanPressure-fileNameExpand': ('any', b_fan_file_expand, 'simpleFoam pimpleFoam', False),
    'fanPressure-fileSignApart': ('any', b_fan_file_sign, 'simpleFoam pimpleFoam', False),
    'timeVaryingUniformFixedValue-tableSignApart': ('lam', b_table_sign, 'pimpleFoam', False),
    'dynamicMeshDict-tableSignApart': ('lam', b_six_dof_sign, 'pimpleFoam', False),
}
