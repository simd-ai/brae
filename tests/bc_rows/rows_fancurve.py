"""fanPressure's fan curve as TableBase reads it (unit FANCURVE). fanPressureFvPatchScalarField.C:106 builds the curve with
Function1<scalar>::New, so a table's outOfBounds and interpolationScheme (TableBase.C:69-86) are read from the dictionary
the table is built on -- fanCurve's own block, fanCurveCoeffs, or for an inline table the patch dictionary itself when it
has no fanCurveCoeffs (Function1New.C:123-132, optionalSubDict) -- and act at every updateCoeffs, where the curve is read
at max(volFlowRate, 0) (fanPressureFvPatchScalarField.C:203). Each row puts rows.py's fanPressure arm's site on its curve
(simpleFoam, pimpleFoam, rhoSimpleFoam: the outlet blowing out, at the outlet's flow rate Q, the inlet's u H D in the
steady state; rhoCentralFoam: the opened top blowing out, its rate between 0.5 and 3.4 over the 200 steps under rows.py's
curve, MEASURED with local OpenFOAM v2412; interFoam: the outlet on p_rgh).

  fanPressure-outOfBoundsRepeat  the curve, inline, ends at 2Q/3 with `outOfBounds repeat` in the patch dictionary: the
                                 rate is taken back into the table by fmod (TableBase.C:180-186, :238-244), Q read at
                                 Q/3 (rhoCentralFoam: a table on [0, 1], its rate wrapped each time it passes a whole
                                 number). Wrong: the same curve without the key, clamped (TableBase.C:76)
  fanPressure-outOfBoundsWarn    the same curve in a fanCurve block with `outOfBounds warn`: the end value, with a
                                 warning, as clamp does (TableBase.C:162-171, :220-229). Wrong: `repeat`
  fanPressure-outOfBoundsError   the same curve, `fanCurve table;` and fanCurveCoeffs with `outOfBounds error`: OpenFOAM
                                 stops at the first update outside the table (TableBase.C:154-160, :212-218), brae with it
  fanPressure-spline             a parabola through four evenly spaced points (rate 0, 0.7Q, 1.4Q, 2.1Q; rhoCentralFoam
                                 0, 1.5, 3, 4.5), `interpolationScheme spline` in a fanCurve block: the four-point
                                 weights of splineInterpolationWeights.C at the operating point. Wrong: linear
  fanPressure-tableOrder         the inline curve's points in descending order: OpenFOAM stops on the table at
                                 construction (TableBase::initialise, TableBase.C:110-137, `out-of-order value`), brae
                                 with it; brae sorted the points and ran
  fanPressure-patchFile          a `file` in the patch dictionary beside an inline fanCurve: OpenFOAM's backward-compatible
                                 form, a tableFile built on the patch dictionary with fanCurve unread (fanPressureFv
                                 PatchScalarField.C:96-104; MEASURED with local OpenFOAM v2412 on simpleFoam's fixture,
                                 2026-12-22: the run completes with the inline list's points out of order, which stop it
                                 without the file). The file holds the cut curve, the inline list rows.py's longer one,
                                 and the patch `outOfBounds repeat`, the tableFile's. Wrong: the inline list alone, which
                                 brae read beside the file
  fanPressure-inlineBesideCoeffs an inline list after a fanCurveCoeffs dictionary: OpenFOAM builds the table on
                                 fanCurveCoeffs, its `values`, the inline list unread (Function1New.C:123-132, Table.C:
                                 44-80; MEASURED as above: fanCurveCoeffs without `values` stops it, "Entry 'values' not
                                 found"). fanCurveCoeffs holds the cut curve, the list rows.py's longer one. Wrong: the
                                 inline list alone, which brae read beside the dictionary
  fanPressure-curveNoType        a fanCurve dictionary without `type`: OpenFOAM stops on it, its `type` mandatory where no
                                 redirect type is given (Function1New.C:56-66), brae with it; brae took a table

interFoam refuses a curve's keys by name (inter_fan_pressure_cpp.cuh), there REFUSAL arms: an inline curve's keys in the
patch dictionary (which ran as clamp and linear) as well as a fanCurve block's, a curve in a file, an inline list beside
fanCurveCoeffs, a curve out of order. The repeat, spline, patchFile and inlineBesideCoeffs rows restart half way: the
curve and its keys must survive brae's write, which puts them in fanCurveCoeffs as OpenFOAM's does (MEASURED with local
OpenFOAM v2412: `fanCurve table;` with `outOfBounds repeat` in fanCurveCoeffs for the inline list, `fanCurve tableFile;`
with the file and `outOfBounds repeat` there for the patch `file`).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows

ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

STOP_ERROR = (r'greater than upper bound', 'the fan curve is asked for a rate above its last point, outOfBounds error')
STOP_ORDER = (r'out-of-order value', 'the fan curve\'s points are not in ascending order')
STOP_TYPE = (r"Entry 'type' not found", 'the fanCurve dictionary has no type')


def site(fx, base):
    """(field, patch, the edits that open the site but for the fan's entry, p0, patch types, Q, D): rows.b_fan_pressure's
    site on the fixture, the rate Q it runs at and the head D its curve reaches there"""
    if fx['fluid'] == 'supersonic':
        e = rows.open_patch(base, fx, 'top', 'type pressureInletOutletVelocity; value uniform (0 0 0);')
        e = [x for x in e if x[0] != 'p']
        return 'p', 'top', e, 100000, {'top': 'patch'}, None, None
    u = rows.u_speed(fx)
    q = u * fixtures.H * fixtures.D
    if fx['fluid'] == 'twoPhase':
        e = [('U', 'outlet', 'type pressureInletOutletVelocity; value uniform (0 0 0);')]
        return 'p_rgh', 'outlet', e, 0, {}, 0.01, 20.0
    head = 0.5 * u ** 2 * (1.16 if fx['fluid'] == 'compressible' else 1)
    p0 = 100000 if fx['fluid'] == 'compressible' else 0
    e = [('U', 'outlet', 'type pressureInletOutletVelocity; value uniform (0 0 0);')]
    return 'p', 'outlet', e, p0, {}, q, head


def fan(fx, curve, extra=''):
    """the fan's entry on the site, its curve entry `curve` (and `extra` beside it in the patch dictionary)"""
    p0 = site(fx, fixtures.base_fields(fx))[3]
    return 'type fanPressure; direction out; %s %sp0 uniform %r; value uniform %r;' % (curve, extra, p0, p0)


def short_points(fx):
    """the straight curve of rows.py's fanPressure row, cut at 2Q/3 (rhoCentralFoam: 2000 Pa at 0 down to 1800 at 1)"""
    if fx['fluid'] == 'supersonic':
        return '(0 2000) (1 1800)'
    _, _, _, _, _, q, head = site(fx, fixtures.base_fields(fx))
    x = 2.0 * q / 3.0
    return '(0 0) (%r %r)' % (x, x * head / (2.0 * q))


def spline_points(fx):
    """four evenly spaced points of a parabola: 0.5 D (x/Q)^2 (rhoCentralFoam: 2000 - 60 x^2)"""
    if fx['fluid'] == 'supersonic':
        xs = [0.0, 1.5, 3.0, 4.5]
        return ' '.join('(%r %r)' % (x, 2000.0 - 60.0 * x * x) for x in xs)
    _, _, _, _, _, q, head = site(fx, fixtures.base_fields(fx))
    xs = [0.0, 0.7 * q, 1.4 * q, 2.1 * q]
    return ' '.join('(%r %r)' % (x, 0.5 * head * (x / q) ** 2) for x in xs)


def gate_arm(fx, base, name, right, wrong):
    field, patch, e, _, types, _, _ = site(fx, base)
    a = rows.arm(name, field, patch, e + [(field, patch, right)], [(field, patch, wrong)], types)
    return a


def refused_arm(fx, base, name, entry, regex):
    field, patch, e, _, types, _, _ = site(fx, base)
    a = rows.arm(name, field, patch, e + [(field, patch, entry)], [], types)
    a['refused'] = regex
    return a


def stop_arm(fx, base, name, entry, stop):
    field, patch, e, _, types, _, _ = site(fx, base)
    a = rows.arm(name, field, patch, e + [(field, patch, entry)], [], types)
    a['stop'] = stop
    return a


INTER_KEYS = r'fanPressure with outOfBounds `%s`'


def b_repeat(fx, base):
    """the curve inline, cut at 2Q/3, `outOfBounds repeat` in the patch dictionary. Wrong: without it, clamped"""
    right = fan(fx, 'fanCurve table (%s);' % short_points(fx), 'outOfBounds repeat; ')
    if fx['fluid'] == 'twoPhase':
        return [refused_arm(fx, base, 'p_rgh_outlet', right, INTER_KEYS % 'repeat')]
    wrong = fan(fx, 'fanCurve table (%s);' % short_points(fx))
    return [gate_arm(fx, base, 'p_fan', right, wrong)]


def b_warn(fx, base):
    """the curve in a fanCurve block, cut at 2Q/3, `outOfBounds warn`: the end value. Wrong: `repeat`"""
    block = 'fanCurve { type table; values (%s); outOfBounds %s; }'
    right = fan(fx, block % (short_points(fx), 'warn'))
    if fx['fluid'] == 'twoPhase':
        return [refused_arm(fx, base, 'p_rgh_outlet', right, INTER_KEYS % 'warn')]
    wrong = fan(fx, block % (short_points(fx), 'repeat'))
    return [gate_arm(fx, base, 'p_fan', right, wrong)]


def b_error(fx, base):
    """`fanCurve table;` with fanCurveCoeffs, cut at 2Q/3, `outOfBounds error`: OpenFOAM stops, and brae"""
    right = fan(fx, 'fanCurve table; fanCurveCoeffs { values (%s); outOfBounds error; }' % short_points(fx))
    if fx['fluid'] == 'twoPhase':
        return [refused_arm(fx, base, 'p_rgh_outlet', right, INTER_KEYS % 'error')]
    return [stop_arm(fx, base, 'p_fan', right, STOP_ERROR)]


def b_spline(fx, base):
    """a parabola through four evenly spaced points, `interpolationScheme spline`. Wrong: linear"""
    block = 'fanCurve { type table; values (%s); interpolationScheme %s; }'
    right = fan(fx, block % (spline_points(fx), 'spline'))
    if fx['fluid'] == 'twoPhase':
        return [refused_arm(fx, base, 'p_rgh_outlet', right, r'interpolationScheme `spline`')]
    wrong = fan(fx, block % (spline_points(fx), 'linear'))
    return [gate_arm(fx, base, 'p_fan', right, wrong)]


def descending(points):
    import re
    pts = re.findall(r'\([^()]*\)', points)
    return ' '.join(reversed(pts))


def b_order(fx, base):
    """the inline curve's points in descending order: OpenFOAM stops on the table, and brae"""
    right = fan(fx, 'fanCurve table (%s);' % descending(short_points(fx)))
    if fx['fluid'] == 'twoPhase':
        return [refused_arm(fx, base, 'p_rgh_outlet', right, r'flow rates do not increase')]
    return [stop_arm(fx, base, 'p_fan', right, STOP_ORDER)]


def long_points(fx):
    """rows.py's fanPressure curve: the straight line to 2Q (rhoCentralFoam: 2000 Pa at 0 down to 0 at 10)"""
    if fx['fluid'] == 'supersonic':
        return '(0 2000) (10 0)'
    _, _, _, _, _, q, head = site(fx, fixtures.base_fields(fx))
    return '(0 0) (%r %r)' % (2.0 * q, head)


def b_patch_file(fx, base):
    """a patch `file` (the cut curve) and `outOfBounds repeat` beside an inline fanCurve (the long one): OpenFOAM reads
    the file. Wrong: the inline curve alone"""
    right = fan(fx, 'fanCurve table (%s);' % long_points(fx), 'file "<constant>/fanCurveFile"; outOfBounds repeat; ')
    extra = {'constant': {'fanCurveFile': '(\n%s\n)\n' % short_points(fx)}}
    if fx['fluid'] == 'twoPhase':
        return [refused_arm(fx, base, 'p_rgh_outlet', right, r'with its curve in a file')], extra
    wrong = fan(fx, 'fanCurve table (%s);' % long_points(fx))
    return [gate_arm(fx, base, 'p_fan', right, wrong)], extra


def b_inline_beside_coeffs(fx, base):
    """an inline fanCurve (the long curve) beside fanCurveCoeffs holding the cut one: OpenFOAM reads fanCurveCoeffs.
    Wrong: the inline curve alone"""
    right = fan(fx, 'fanCurveCoeffs { values (%s); } fanCurve table (%s);' % (short_points(fx), long_points(fx)))
    if fx['fluid'] == 'twoPhase':
        return [refused_arm(fx, base, 'p_rgh_outlet', right, r'inline table beside a `fanCurveCoeffs` dictionary')]
    wrong = fan(fx, 'fanCurve table (%s);' % long_points(fx))
    return [gate_arm(fx, base, 'p_fan', right, wrong)]


def b_no_type(fx, base):
    """a fanCurve dictionary without `type`: OpenFOAM stops on it (Function1New.C:56-66, `type` MUST_READ when no
    redirect type is given), brae with it; brae took a table"""
    entry = fan(fx, 'fanCurve { values (%s); }' % long_points(fx))
    if fx['fluid'] == 'twoPhase':
        return [refused_arm(fx, base, 'p_rgh_outlet', entry, r'with fanCurve `` of')]
    return [stop_arm(fx, base, 'p_fan', entry, STOP_TYPE)]


TYPES = {
    'fanPressure-outOfBoundsRepeat': ('any', b_repeat, ALL, True),
    'fanPressure-outOfBoundsWarn': ('any', b_warn, ALL, False),
    'fanPressure-outOfBoundsError': ('any', b_error, ALL, False),
    'fanPressure-spline': ('any', b_spline, ALL, True),
    'fanPressure-tableOrder': ('any', b_order, ALL, False),
    'fanPressure-patchFile': ('any', b_patch_file, ALL, True),
    'fanPressure-inlineBesideCoeffs': ('any', b_inline_beside_coeffs, ALL, True),
    'fanPressure-curveNoType': ('any', b_no_type, ALL, False),
}
