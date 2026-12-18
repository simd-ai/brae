"""The silent numerical differences of Phase 3 batch P3-2b: settings OpenFOAM reads and acts on that brae ran past without
a word. rows.py reads TYPES here (unit_types). Each row's GATE is the witness: brae against OpenFOAM with the setting, red
on the release that ignored it.

  <type>-simplec           rhoSimpleFoam's fan and porousBafflePressure under SIMPLEC (`consistent yes`): pcEqn.H:1's
                           `rho = thermo.rho()` hands the pair rho(p_b, T_b) before the pressure assembly the jump is
                           formed in (heRhoThermo.C:102-140), not the coupled evaluate of the relaxed cells.
  relaxationFactors-zero   an equation factor of 0: fvMatrix::relax(alpha) returns at once for alpha <= 0
                           (fvMatrix.C:1102-1107), so the equation is solved as assembled; relax(1) is not that, its
                           diagonal-dominance step moves the matrix where a boundary's coefficients differ by component
                           (fvMatrix.C:1124-1150, :1225-1240: a slip wall's).
  relaxationFactors-mixed  `fields {}` beside flat entries: either sub-dictionary switches the backward-compatible flat
                           form off (solution.C:62-104), so the flat equation factors are read by nothing.
  <type>-tableBounds       a Function1 table given inline with `outOfBounds` at the patch's level: Function1New.C:121-132
                           takes the coefficients from <key>Coeffs or, without one, the patch dictionary itself, and
                           TableBase.C:69-86 reads outOfBounds there; `repeat` wraps the time past the table's end
                           (TableBase.C:180-185, :238-243).
                           A second arm of fixedProfile's takes `interpolationScheme spline` the same way
                           (splineInterpolationWeights.C:89-218).

  <type>-thermoRho         rhoSimpleFoam's `rho thermo:rho`: the condition looks that object up (totalPressureFvPatchScalar
                           Field.C:172, fanPressureFvPatchScalarField.C:169, fanFvPatchFields.C:62,
                           swirlFlowRateInletVelocityFvPatchVectorField.C:181), heRhoThermo's rho(p_b, T_b), not the
                           solver's registered, relaxed rho.
  <type>-rhoU              rhoCentralFoam's `U rhoU` on the total-pressure family: the dynamic head reads the registered
                           rhoU's patch values, rho_b*U_b (totalPressureFvPatchScalarField.C:233; rhoCentralFoam.C:233).
  <type>-codeKeys          codedFixedValue and codedMixed with codeInclude (file scope, fixedValueFvPatchFieldTemplate.C:
                           37-39), codeOptions' -D (Make/options EXE_INC, codedFixedValueFvPatchField.C:111-123) and
                           codeContext (the dictionary codeContext() returns, fixedValueFvPatchFieldTemplate.H:139-143).

simpleFoam on a moving mesh (simpleFoam.C:87, :103) has no row here: brae refuses it by name until the motion is ported,
and tests/silent_path_refusals.sh holds the refusal.

The wrong form of each arm is what the release ran: the relaxed-cell rho, relax(1), the flat factors read, the table
clamped and linear, the registered rho, U, the snippet compiled without its keys.
"""
import fixtures
import rows
import rows_baffles
import rows_coded
import rows_jump
import rows_prs
import rows_vfuv
import rows_vin


# ---------------------------------------------------------------------------------------------------------------------
# rhoSimpleFoam's jump pairs under SIMPLEC

def simplec_solution(fx):
    """rhoSimpleFoam under SIMPLEC (consistent yes), p unrelaxed, rho named at 1, the equations at 0.9: rows_jump.py's
    swirl baffle settings, on which OpenFOAM's own run is stable (with p unrelaxed under `consistent no` it stops)"""
    sol = fixtures.solution(fx, None)
    relax = 'relaxationFactors { fields { p 0.3; rho 1; } equations { U 0.7; e 0.7; ".*" 0.7; } }'
    if 'consistent no;' not in sol or relax not in sol:
        raise SystemExit('row error: the rhoSimpleFoam fixture\'s SIMPLE or relaxationFactors entry changed')
    sol = sol.replace('consistent no;', 'consistent yes;')
    return sol.replace(relax, 'relaxationFactors { fields { rho 1; } equations { U 0.9; e 0.9; ".*" 0.9; } }')


def under_simplec(builder):
    def b(fx, base):
        arms, extra = builder(fx, base)
        extra = dict(extra)
        extra['system'] = {'fvSolution': simplec_solution(fx)}
        return arms, extra
    b.__doc__ = ('%s\n\n    Under SIMPLEC (simplec_solution): the jump divides the pair\'s mass flux by rho\'s patch value as '
                 'pcEqn.H:1 leaves it, thermo\'s rho(p_b, T_b)' % (builder.__doc__ or '').strip())
    return b


# ---------------------------------------------------------------------------------------------------------------------
# relaxation factors

RELAX = {
    'incompressible': {
        False: 'relaxationFactors { equations { U 0.9; ".*" 0.9; } }',
        True: 'relaxationFactors { equations { ".*" 1; } }',
    },
    'compressible': {
        False: 'relaxationFactors { fields { p 0.3; rho 1; } equations { U 0.7; e 0.7; ".*" 0.7; } }',
    },
}


def with_relaxation(fx, text):
    """the fixture's fvSolution with `text` for its relaxationFactors. simpleFoam's under SIMPLE (consistent no): with U's
    equation unrelaxed SIMPLEC's rAtU = 1/(1/rAU - H1) divides by A - H1, zero where the matrix is exactly diagonally
    equal, and OpenFOAM's own first p solve was NaN (local v2412, 2026-12-18)"""
    sol = fixtures.solution(fx, None)
    old = RELAX[fx['fluid']][fx['transient']]
    if old not in sol:
        raise SystemExit('row error: the fixture\'s relaxationFactors entry changed')
    if fx['fluid'] == 'incompressible' and not fx['transient']:
        if 'consistent yes;' not in sol:
            raise SystemExit('row error: the simpleFoam fixture\'s SIMPLE entry changed')
        sol = sol.replace('consistent yes;', 'consistent no;')
    return sol.replace(old, text)


def zero_factors(fx, factor):
    """the fixture's relaxation with U's equation (and UFinal's, the only one pimpleFoam's single outer corrector asks
    for) at `factor`"""
    if fx['fluid'] == 'compressible':
        return 'relaxationFactors { fields { p 0.3; rho 1; } equations { U %s; e 0.7; ".*" 0.7; } }' % factor
    if fx['transient']:
        return 'relaxationFactors { equations { U %s; UFinal %s; ".*" 1; } }' % (factor, factor)
    return 'relaxationFactors { fields { p 0.3; } equations { U %s; ".*" 0.7; } }' % factor


def b_relax_zero(fx, base):
    """U's equation factor 0: OpenFOAM solves it as assembled (fvMatrix.C:1102-1107). Wrong: the factor 1, the release's
    reading of a factor <= 0, whose diagonal-dominance step adds max - min of a slip wall's per-component coefficients
    to the diagonal (fvMatrix.C:1143-1149, :1225-1240) and the same times U to the source (:1243). The top is a slip
    wall, the fixture's walls (noSlip, every component alike) leave relax(1) at round-off"""
    p = 'top'
    e = rows.open_patch(base, fx, p, 'type slip;')
    a = rows.arm('U_' + p, 'U', p, e, [], {p: 'wall'})
    a['system'] = {'fvSolution': with_relaxation(fx, zero_factors(fx, 0))}
    a['wrong_system'] = {'fvSolution': with_relaxation(fx, zero_factors(fx, 1))}
    return [a]


def mixed_factors(fx, nested):
    """`fields {}` and the equation factors flat beside it (nested False), or in `equations {}` (nested True)"""
    if fx['fluid'] == 'compressible':
        eq = 'U 0.7; e 0.7; ".*" 0.7;'
        fields = 'fields { p 0.3; rho 1; }'
    elif fx['transient']:
        eq = '".*" 0.8;'
        fields = 'fields { p 1; }'
    else:
        eq = 'U 0.7; ".*" 0.7;'
        fields = 'fields { p 0.3; }'
    if nested:
        return 'relaxationFactors { %s equations { %s } }' % (fields, eq)
    return 'relaxationFactors { %s %s }' % (fields, eq)


def b_relax_mixed(fx, base):
    """`fields {}` with the equations' factors flat beside it: OpenFOAM reads no equation factor at all (solution.C:
    62-104, the flat form only when neither sub-dictionary is there), so U and the turbulence equations run unrelaxed.
    Wrong: the same factors in `equations {}`, what the release read from the flat entries"""
    a = rows.arm('U_relax', 'U', None, [], [])
    a['system'] = {'fvSolution': with_relaxation(fx, mixed_factors(fx, False))}
    a['wrong_system'] = {'fvSolution': with_relaxation(fx, mixed_factors(fx, True))}
    return [a]


# ---------------------------------------------------------------------------------------------------------------------
# Function1 tables with outOfBounds at the patch's level

# the table ends at this fraction of the run, so `repeat` wraps the time back twice before the end
TABLE_END = 1.0 / 3.0


def t_end(fx):
    return rows_prs.t_end(fx)


def bounds_arm(name, field, patch, right, wrong, types=None, extra_edits=()):
    """right: the entry with `outOfBounds repeat;` at the patch's level; wrong: the same table clamped (the default)"""
    e = list(extra_edits) + [(field, patch, right)]
    return rows.arm(name, field, patch, e, [(field, patch, wrong)], types)


def b_ufv_bounds(fx, base):
    """uniformFixedValue's uniformValue an inline table ending a third of the way through the run, `outOfBounds repeat`
    beside it at the patch's level (TableBase.C:69-86 from the patch dictionary, Function1New.C:121-132). Wrong: the
    table clamped at its last value, TableBase's default"""
    te = TABLE_END * t_end(fx)
    patch = 'inlet'
    if 'T' in base:
        table = 'uniformValue table ((0 300) (%r 340));' % te
        field = 'T'
    elif fx['fluid'] == 'incompressible':
        # simpleFoam and pimpleFoam carry a scalar table (p's) and refuse a vector one by name: the outlet's level
        # rising by a fifth of the inlet's dynamic head
        table = 'uniformValue table ((0 0) (%r %r));' % (te, 0.1 * rows.u_speed(fx) ** 2)
        field = 'p'
        patch = 'outlet'
    else:
        u = rows.u_speed(fx)
        table = 'uniformValue table ((0 (%r 0 0)) (%r (%r 0 0)));' % (u, te, 1.5 * u)
        field = 'U'
    right = 'type uniformFixedValue; %s outOfBounds repeat;' % table
    wrong = 'type uniformFixedValue; %s' % table
    return [bounds_arm(field + '_' + patch, field, patch, right, wrong)]


def b_utp_bounds(fx, base):
    """uniformTotalPressure's p0 an inline table ending a third of the way through the run, `outOfBounds repeat` at the
    patch's level. Wrong: the table clamped"""
    pf = rows.pressure(fx)
    patch, p0, _ = rows_prs.total_site(fx)
    rise = 0.3 * (p0 - rows_prs.level(fx)) if p0 != rows_prs.level(fx) else 10.0
    table = 'p0 table ((0 %r) (%r %r));' % (p0, TABLE_END * t_end(fx), p0 + rise)
    right = 'type uniformTotalPressure; %s outOfBounds repeat; value uniform %r;' % (table, rows_prs.level(fx))
    wrong = 'type uniformTotalPressure; %s value uniform %r;' % (table, rows_prs.level(fx))
    e, types = rows_prs.total_edits(fx, base, right)
    return [rows.arm(pf + '_' + patch, pf, patch, e, [(pf, patch, wrong)], types)]


def b_rtp_bounds(fx, base):
    """rotatingTotalPressure's omega an inline table ending a third of the way through the run, `outOfBounds repeat` at
    the patch's level (a Function1<vector>). Wrong: the table clamped"""
    pf = rows.pressure(fx)
    patch, p0, _ = rows_prs.total_site(fx)
    w0 = {'incompressible': 6.0, 'compressible': 12.0, 'supersonic': 30.0, 'twoPhase': 4.0}[fx['fluid']]
    table = 'omega table ((0 (0 0 %r)) (%r (0 0 %r)));' % (w0, TABLE_END * t_end(fx), 3 * w0)
    right = 'type rotatingTotalPressure; p0 uniform %r; %s outOfBounds repeat; value uniform %r;' % (
        p0, table, rows_prs.level(fx))
    wrong = 'type rotatingTotalPressure; p0 uniform %r; %s value uniform %r;' % (p0, table, rows_prs.level(fx))
    e, types = rows_prs.total_edits(fx, base, right)
    return [rows.arm(pf + '_' + patch, pf, patch, e, [(pf, patch, wrong)], types)]


def b_ujump_bounds(fx, base):
    """uniformJump's jumpTable an inline table ending a third of the way through the run, `outOfBounds repeat` at the
    patch's level. Wrong: the table clamped"""
    u = rows.u_speed(fx)
    rho = 1.0 if fx['fluid'] == 'incompressible' else (1000.0 if fx['fluid'] == 'twoPhase' else 1.16)
    dp = 0.2 * 0.5 * rho * u * u
    pf = rows.pressure(fx)
    level = base[pf]['internal']
    if fx['app'] == 'rhoCentralFoam':
        pf = 'T'
        dp = rows_jump.t_jump(base)
        level = base['T']['internal']
    table = 'jumpTable table ((0 0) (%r %r));' % (TABLE_END * t_end(fx), -2 * dp)
    right = '%s { type uniformJump; patchType cyclic; %s outOfBounds repeat; value %s; }' % (pf, table, level)
    wrong = '%s { type uniformJump; patchType cyclic; %s value %s; }' % (pf, table, level)
    a = rows.arm(pf + '_baffle', pf, 'baffle_master', [], [])
    a['system'] = {'createBafflesDict': rows_baffles.baffles_dict(right)}
    a['wrong_system'] = {'createBafflesDict': rows_baffles.baffles_dict(wrong)}
    return [a], {'mesh_utils': ['createBaffles -overwrite']}


# ---------------------------------------------------------------------------------------------------------------------
# the other tables of the variant inventory: a profile in space, the swirl inlet's radial functions, the normal ramp

def b_profile_bounds(fx, base):
    """fixedProfile's profile, a Function1 of the distance along `direction` (fixedProfileFvPatchField.C:72-88): one arm
    a table over the lower half of the inlet with `outOfBounds repeat` at the patch's level, the upper half wrapped
    onto it; one a four-point table with `interpolationScheme spline` (splineInterpolationWeights.C:89-218). Wrong: the
    same tables clamped and linear"""
    h = fixtures.H
    pts = [0.0, h / 3, 2 * h / 3, h]
    if fx['fluid'] in ('compressible', 'supersonic'):
        field = 'T'
        level = 'uniform 300'
        half = 'profile table ((0 300) (%r 340));' % (0.5 * h)
        four = 'profile table (%s);' % ' '.join('(%r %r)' % (x, t) for x, t in zip(pts, (300, 335, 310, 340)))
    else:
        u = rows.u_speed(fx)
        field = 'U'
        level = 'uniform (%r 0 0)' % u
        half = 'profile table ((0 (%r 0 0)) (%r (%r 0 0)));' % (0.8 * u, 0.5 * h, 1.2 * u)
        four = 'profile table (%s);' % ' '.join('(%r (%r 0 0))' % (x, f * u)
                                                 for x, f in zip(pts, (0.8, 1.3, 0.9, 1.1)))
    geo = 'direction (0 1 0); origin 0; value %s;' % level

    def entry(table, keys):
        return 'type fixedProfile; %s %s %s' % (table, keys, geo)
    return [bounds_arm(field + '_inlet_repeat', field, 'inlet', entry(half, 'outOfBounds repeat;'), entry(half, '')),
            bounds_arm(field + '_inlet_spline', field, 'inlet', entry(four, 'interpolationScheme spline;'),
                       entry(four, ''))]


def b_swirl_bounds(fx, base):
    """swirlInletVelocity's axialVelocity and radialVelocity, Function1s of the radius from the axis
    (swirlInletVelocityFvPatchVectorField.C:124-151), as rows_vin.py's arm: tables over the inner half radius with
    `outOfBounds repeat` at the patch's level, the outer half wrapped onto it. One key serves both tables, as in
    OpenFOAM, where each reads the patch dictionary (Function1New.C:121-132). Wrong: the tables clamped.
    The radial velocity is 0.05 u on the axis, as rows_vin.py's arm has it, not 0: with no radial speed there the
    supersonic fixture amplified round-off by about 1e11 -- OpenFOAM against itself, its start p raised by 1e-10 Pa and
    1e-5 Pa, moved the final p by 15 Pa and 3.0e3 Pa in the cells beside the axis, where brae's run differed by 3.0e3 Pa
    (measured 2026-12-18). With 0.05 u the 1e-5 Pa start moves it by 3.3e-3 Pa"""
    u = rows.u_speed(fx)
    tables = ('axialVelocity table ((0 %r) (0.125 %r)); radialVelocity table ((0 %r) (0.125 %r)); '
              'tangentialVelocity constant 0;' % (1.2 * u, 0.8 * u, 0.05 * u, 0.1 * u))
    geo = 'origin (0 0.25 0.025); axis (1 0 0); value uniform (%r 0 0);' % u
    right = 'type swirlInletVelocity; %s outOfBounds repeat; %s' % (tables, geo)
    wrong = 'type swirlInletVelocity; %s %s' % (tables, geo)
    return [bounds_arm('U_inlet', 'U', 'inlet', right, wrong)]


def b_ramp_bounds(fx, base):
    """surfaceNormalFixedValue's ramp (surfaceNormalFixedValueFvPatchVectorField.C:155-166), an inline table of time
    ending a third of the way through the run with `outOfBounds repeat` at the patch's level. Wrong: the ramp clamped
    at its last value"""
    u = rows.u_speed(fx)
    ramp = 'ramp table ((0 0.5) (%r 1));' % (TABLE_END * t_end(fx))
    base_entry = 'type surfaceNormalFixedValue; refValue uniform %r; %s' % (-1.2 * u, ramp)
    right = '%s outOfBounds repeat; value uniform (%r 0 0);' % (base_entry, u)
    wrong = '%s value uniform (%r 0 0);' % (base_entry, u)
    return [bounds_arm('U_inlet', 'U', 'inlet', right, wrong)]


# ---------------------------------------------------------------------------------------------------------------------
# rhoSimpleFoam's total-pressure family naming `rho thermo:rho`

def with_thermo_rho(builder):
    """the builder's arms with `rho thermo:rho` on the condition: totalPressure's dynamic head and fanPressure's flow rate
    read the field of that name (totalPressureFvPatchScalarField.C:172, fanPressureFvPatchScalarField.C:169),
    heRhoThermo's thermo:rho, with rho relaxed 0.1 (rows_vfuv.rho_relaxed_solution) so that the solver's registered rho
    lags it. Wrong: the same entry naming nothing, the registered rho the release read for both"""
    def b(fx, base):
        got = builder(fx, base)
        arms, extra = got if isinstance(got, tuple) else (got, None)
        out = []
        for a in arms:
            mine = [x for x in a['edits'] if x[0] == a['field'] and x[1] == a['patch']]
            if len(mine) != 1 or ' rho ' in mine[0][2]:
                raise SystemExit('row error: the arm %s has no single entry of its own to name rho on' % a['name'])
            f, patch, entry = mine[0]
            named = entry.replace(';', '; rho thermo:rho;', 1)
            a = dict(a)
            a['edits'] = [(f, patch, named) if x is mine[0] else x for x in a['edits']]
            a['wrong'] = [(f, patch, entry)]
            a['wrong_patch_types'] = dict(a['patch_types'])
            a['system'] = {'fvSolution': rows_vfuv.rho_relaxed_solution(fx)}
            out.append(a)
        return (out, extra) if extra is not None else out
    b.__doc__ = with_thermo_rho.__doc__
    return b


def b_fan_thermo_rho(fx, base):
    """rows_jump.py's fan with `rho thermo:rho`: under the mass flux the curve's face velocity is phi/(rho_p magSf), rho_p
    the field of that name (fanFvPatchFields.C:60-64), heRhoThermo's rho(p_b, T_b) from the last EEqn, not the registered
    rho, relaxed 0.1 here (rows_vfuv.rho_relaxed_solution). Wrong: the fan naming nothing, the registered rho"""
    pf = rows.pressure(fx)
    dp = 0.2 * rows_jump.head(fx)
    u = rows.u_speed(fx)
    entry = 'type fan; patchType cyclic; %sjumpTable polynomial 2((%r 0) (%r 1)); value %s;'
    right = entry % ('rho thermo:rho; ', 2 * dp, -dp / u, rows_jump.p_level(fx, base))
    wrong = entry % ('', 2 * dp, -dp / u, rows_jump.p_level(fx, base))
    a = rows_jump.baffle_arm(fx, pf, right, wrong)
    a['system']['fvSolution'] = rows_vfuv.rho_relaxed_solution(fx)
    return [a], dict(rows_jump.BAFFLES)


# ---------------------------------------------------------------------------------------------------------------------
# the coded conditions' keys beside `code`

SCALE_DEFAULT = ('#ifndef BRAE_ROW_SCALE\n'
                 '#define BRAE_ROW_SCALE 1.0\n'
                 '#endif\n')


def coded_keys_entry(fx, mixed, keys, scale_line):
    """a coded inlet on U whose snippet sets the shear profile times a scale: from the macro BRAE_ROW_SCALE (1 unless
    codeInclude or codeOptions defines it) or from codeContext's `scale`. `keys` is the entry's text beside code"""
    u = rows.u_speed(fx)
    shear = rows_coded.shear(fx)
    if mixed:
        head = ('type codedMixed; refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform 0.5;\n'
                '        value uniform (%r 0 0); name keysMixed;\n' % (u, u))
        tail = ('            this->refValue() = s*%r*this->patch().Cf() ^ axis;\n'
                '            this->refGrad() = Zero;\n'
                '            this->valueFraction() = 0.5;\n' % shear)
    else:
        head = 'type codedFixedValue; value uniform (%r 0 0); name keysFixed;\n' % u
        tail = '            operator==(s*%r*this->patch().Cf() ^ axis);\n' % shear
    return (head + keys +
            '        code\n'
            '        #{\n'
            + SCALE_DEFAULT +
            '            const vector axis(0, 0, 1);\n'
            + scale_line + tail +
            '        #};')


MACRO_SCALE = '            const scalar s = BRAE_ROW_SCALE;\n'
CONTEXT_SCALE = '            const scalar s = codeContext().get<scalar>("scale");\n'


def b_coded_keys(mixed):
    def b(fx, base):
        include = ('        codeInclude\n'
                   '        #{\n'
                   '            #include "fvCFD.H"\n'
                   '            #define BRAE_ROW_SCALE 1.5\n'
                   '        #};\n')
        options = ('        codeOptions\n'
                   '        #{\n'
                   '            -I$(LIB_SRC)/finiteVolume/lnInclude \\\n'
                   '            -DBRAE_ROW_SCALE=1.5\n'
                   '        #};\n'
                   '        codeLibs\n'
                   '        #{\n'
                   '            -lfiniteVolume\n'
                   '        #};\n')
        context = '        codeContext { scale 1.5; }\n'
        context_wrong = '        codeContext { scale 1.0; }\n'
        e = lambda keys, line: [('U', 'inlet', coded_keys_entry(fx, mixed, keys, line))]
        return [rows.arm('U_inlet_codeInclude', 'U', 'inlet', e(include, MACRO_SCALE), e('', MACRO_SCALE)),
                rows.arm('U_inlet_codeOptions', 'U', 'inlet', e(options, MACRO_SCALE), e('', MACRO_SCALE)),
                rows.arm('U_inlet_codeContext', 'U', 'inlet', e(context, CONTEXT_SCALE), e(context_wrong, CONTEXT_SCALE))]
    b.__doc__ = ('%s with codeInclude, codeOptions (and codeLibs) and codeContext, each setting the inlet shear\'s scale '
                 'to 1.5. Wrong: the snippet compiled without the key (scale 1), as the release compiled it; codeContext\'s '
                 'wrong form names scale 1, the release refusing the read' % ('codedMixed' if mixed else 'codedFixedValue'))
    return b


def b_fan_pressure_inflow(fx, base):
    """fanPressure as an inlet, `direction in` on p0 above the domain's pressure: the dynamic head p0 - 0.5*rho*|U|^2
    acts only where phi < 0 (totalPressureFvPatchScalarField.C:174-199, neg(phip)), and rows.b_fan_pressure's outlet
    (`direction out`) had none, so `U rhoU` changed nothing there (local OpenFOAM premise 0.0)"""
    got = rows.b_fan_pressure(fx, base)
    arms, extra = got if isinstance(got, tuple) else (got, None)
    out = []
    for a in arms:
        a = dict(a)
        a['edits'] = [(f, pa, e.replace('direction out', 'direction in').replace('p0 uniform 100000', 'p0 uniform 150000'))
                      if f == a['field'] and pa == a['patch'] else (f, pa, e) for (f, pa, e) in a['edits']]
        out.append(a)
    return (out, extra) if extra is not None else out


def with_u_rhou(builder):
    """the builder's arms with `U rhoU` on the condition: rhoCentralFoam's total-pressure family then reads the registered
    rhoU's patch values, rho_b*U_b (rhoCentralFoam.C:233, :243), in its dynamic head (totalPressureFvPatchScalarField.C:233,
    rotatingTotalPressureFvPatchScalarField.C:115-121). Wrong: the same entry naming nothing, U, which the release read"""
    def b(fx, base):
        got = builder(fx, base)
        arms, extra = got if isinstance(got, tuple) else (got, None)
        out = []
        for a in arms:
            mine = [x for x in a['edits'] if x[0] == a['field'] and x[1] == a['patch']]
            if len(mine) != 1 or ' U ' in mine[0][2]:
                raise SystemExit('row error: the arm %s has no single entry of its own to name U on' % a['name'])
            f, patch, entry = mine[0]
            a = dict(a)
            a['edits'] = [(f, patch, entry.replace(';', '; U rhoU;', 1)) if x is mine[0] else x for x in a['edits']]
            a['wrong'] = [(f, patch, entry)]
            a['wrong_patch_types'] = dict(a['patch_types'])
            out.append(a)
        return (out, extra) if extra is not None else out
    b.__doc__ = with_u_rhou.__doc__
    return b


TYPES = {
    'fan-simplec': ('any', under_simplec(rows_jump.b_fan), 'rhoSimpleFoam', False),
    'porousBafflePressure-simplec': ('any', under_simplec(rows_baffles.b_porous_baffle), 'rhoSimpleFoam', False),
    'relaxationFactors-zero': ('any', b_relax_zero, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'relaxationFactors-mixed': ('any', b_relax_mixed, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'uniformFixedValue-tableBounds': ('any', b_ufv_bounds, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                                      True),
    'uniformTotalPressure-tableBounds': ('any', b_utp_bounds,
                                         'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
    'rotatingTotalPressure-tableBounds': ('any', b_rtp_bounds,
                                          'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
    'uniformJump-tableBounds': ('any', b_ujump_bounds, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                                True),
    'fixedProfile-tableBounds': ('any', b_profile_bounds, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                                 False),
    'swirlInletVelocity-tableBounds': ('any', b_swirl_bounds,
                                       'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'surfaceNormalFixedValue-tableBounds': ('any', b_ramp_bounds, 'simpleFoam', False),
    'totalPressure-thermoRho': ('any', with_thermo_rho(rows.b_total_pressure), 'rhoSimpleFoam', False),
    'uniformTotalPressure-thermoRho': ('any', with_thermo_rho(rows_prs.b_uniform_total_forms), 'rhoSimpleFoam', False),
    'rotatingTotalPressure-thermoRho': ('any', with_thermo_rho(rows_prs.b_rotating_total), 'rhoSimpleFoam', False),
    'fanPressure-thermoRho': ('any', with_thermo_rho(rows.b_fan_pressure), 'rhoSimpleFoam', False),
    'swirlFlowRateInletVelocity-thermoRho': ('any', with_thermo_rho(rows_vin.b_swirl_flow_rate), 'rhoSimpleFoam', False),
    'fan-thermoRho': ('any', b_fan_thermo_rho, 'rhoSimpleFoam', False),
    'totalPressure-rhoU': ('any', with_u_rhou(rows_prs.b_total_rcf), 'rhoCentralFoam', False),
    'uniformTotalPressure-rhoU': ('any', with_u_rhou(rows_prs.b_uniform_total_forms), 'rhoCentralFoam', False),
    'rotatingTotalPressure-rhoU': ('any', with_u_rhou(rows_prs.b_rotating_total), 'rhoCentralFoam', False),
    'fanPressure-rhoU': ('any', with_u_rhou(b_fan_pressure_inflow), 'rhoCentralFoam', False),
    'codedFixedValue-codeKeys': ('any', b_coded_keys(False), rows_coded.SOLVERS, True),
    'codedMixed-codeKeys': ('any', b_coded_keys(True), rows_coded.SOLVERS, True),
}
