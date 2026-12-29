"""The rows of the boundary-condition row gates: one (solver, boundary-condition type) each, run by row_gate.py.

    rows.py --list          the row ids, one per line (tests/cmake/bc_rows.cmake registers one test each)
    rows.py --show <id>     a row's spec, as row_gate.py runs it

A row is built per fixture by its type's builder below, so a constraint type sets every field the fixture has on its
patch, and one builder serves every solver the type applies to: the condition is ported once, in the shared factory,
and gated once per solver that reaches it.

EACH ARM names the patch and field the condition acts on, the edits that put it there (`edits`), and the NEAREST
PLAUSIBLE WRONG FORM (`wrong`, applied over `edits`): the form a port that misread OpenFOAM's source would run -- an
inverted inflow switch, a Function1 evaluated once at the start, a symmetry without its reflection, the patch's `value`
entry left in place of what the condition computes, a wall value of zero where OpenFOAM's wall function writes its own.
A wrong form replaces exactly this condition and nothing else, so it is the condition-specific control of the user's
decision D5 (2026-12-14). The gate's premise asserts the fixture can tell the two apart.
"""
import json
import os
import sys

import fixtures

# the fixture a row runs on, by solver and by the closure its condition needs
FIXTURE = {
    'ras': {'simpleFoam': 'simple', 'pimpleFoam': 'pimple', 'rhoSimpleFoam': 'rho', 'interFoam': 'inter_ras',
            'rhoCentralFoam': 'rcf_ras'},
    'ke': {'simpleFoam': 'simple_ke', 'pimpleFoam': 'pimple_ke', 'rhoSimpleFoam': 'rho_ke', 'interFoam': 'inter_ke',
           'rhoCentralFoam': 'rcf_ke'},
    'any': {'simpleFoam': 'simple', 'pimpleFoam': 'pimple', 'rhoSimpleFoam': 'rho', 'interFoam': 'inter',
            'rhoCentralFoam': 'rcf'},
    'lam': {'simpleFoam': 'simple_lam', 'pimpleFoam': 'pimple_lam', 'rhoSimpleFoam': 'rho_lam', 'interFoam': 'inter',
            'rhoCentralFoam': 'rcf'},
}


def wall(fx):
    """the wall a row's wall condition goes on: the top, but the floor under the water in interFoam's fixture, whose
    top is the atmosphere"""
    return 'bottom' if fx['fluid'] == 'twoPhase' else 'top'


def pressure(fx):
    return 'p_rgh' if fx['fluid'] == 'twoPhase' else 'p'


def open_patch(base, fx, patch, u_entry):
    """a wall made a plain patch with u_entry on U: every other field the Neumann (or calculated) entry a plain patch
    takes"""
    e = []
    for f in base:
        if f == 'U':
            e.append(('U', patch, u_entry))
        elif f in ('nut', 'alphat'):
            e.append((f, patch, 'type calculated; value uniform 0;'))
        elif f == 'p_rgh':
            e.append((f, patch, 'type fixedFluxPressure; value uniform 0;'))
        else:
            e.append((f, patch, 'type zeroGradient;'))
    return e


def constraint(base, patch, typ):
    return [(f, patch, 'type %s;' % typ) for f in base]


def base_value(base, field, patch):
    import re
    m = re.search(r'value\s+(uniform\s+[^;]+);', base[field]['patches'][patch])
    if m:
        return m.group(1)
    return base[field]['internal']


def arm(name, field, patch, edits, wrong, patch_types=None, wrong_patch_types=None):
    return dict(name=name, field=field, patch=patch, edits=edits, wrong=wrong, patch_types=patch_types or {},
                wrong_patch_types=wrong_patch_types or {})


def u_speed(fx):
    return fixtures.speed(fx['fluid'])


# ---------------------------------------------------------------------------------------------------------------------
# constraint patches

def b_empty(fx, base):
    """the 2-D fixture's frontAndBack. Wrong: the same faces as walls, the third direction resolved by one cell"""
    w = []
    for f in base:
        w.append((f, 'frontAndBack', {
            'U': 'type noSlip;', 'p': 'type zeroGradient;', 'p_rgh': 'type fixedFluxPressure; value uniform 0;',
            'T': 'type zeroGradient;', 'k': 'type kqRWallFunction; value uniform 1e-10;',
            'omega': 'type omegaWallFunction; value uniform 1;', 'epsilon': 'type epsilonWallFunction; value uniform 1;',
            'nut': 'type nutkWallFunction; value uniform 0;',
            'alphat': 'type compressible::alphatWallFunction; value uniform 0;',
            'alpha.water': 'type zeroGradient;'}[f]))
    return [arm('frontAndBack', 'U', None, [], w, wrong_patch_types={'frontAndBack': 'wall'})]


def b_slip(fx, base):
    """slip on the wall. Wrong: zeroGradient, the slip without its projection onto the patch's plane"""
    p = wall(fx)
    e = open_patch(base, fx, p, 'type slip;')
    return [arm('U_' + p, 'U', p, e, [('U', p, 'type zeroGradient;')], {p: 'patch'})]


def b_symmetry_like(typ):
    def b(fx, base):
        """every field on the wall made a symmetry. Wrong: the reflection left out, zeroGradient on every field"""
        p = wall(fx)
        w = open_patch(base, fx, p, 'type zeroGradient;')
        return [arm('U_' + p, 'U', p, constraint(base, p, typ), w, {p: typ}, {p: 'patch'})]
    b.__doc__ = b.__doc__
    return b


# ---------------------------------------------------------------------------------------------------------------------
# generic conditions: a scalar arm and a vector arm each, a templated type is one condition per field type

def scalar_target(fx):
    """the scalar field and patch a generic condition is put on, and a value the fixture's flow does not have there"""
    return {
        'incompressible': ('p', 'inlet', 'uniform 30'),
        'compressible': ('T', 'top', 'uniform 330'),
        'twoPhase': ('alpha.water', 'inlet', 'uniform 0.7'),
        'supersonic': ('T', 'inlet', 'uniform 320'),
    }[fx['fluid']]


def b_fixed_value(fx, base):
    """Wrong: zeroGradient, the Dirichlet value left out"""
    f, p, v = scalar_target(fx)
    if f == 'p':
        f, p, v = 'k', 'inlet', 'uniform 1.5'
        if 'k' not in base:
            f, p, v = 'p', 'outlet', 'uniform 5'
    s = arm(f + '_' + p, f, p, [(f, p, 'type fixedValue; value %s;' % v)], [(f, p, 'type zeroGradient;')])
    u = u_speed(fx) * 1.2
    # interFoam's inlet is driven by U alone (p_rgh fixedFluxPressure there): zeroGradient leaves it undriven and
    # OpenFOAM's run diverges (NaN at step 1), so its wrong form is the value read as zero
    wu = 'type fixedValue; value uniform (0 0 0);' if fx['fluid'] == 'twoPhase' else 'type zeroGradient;'
    vv = arm('U_inlet', 'U', 'inlet', [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)],
             [('U', 'inlet', wu)])
    return [s, vv]


def b_zero_gradient(fx, base):
    """Wrong: fixedValue at a level the flow does not have there"""
    arms = []
    if fx['fluid'] == 'incompressible':
        arms.append(arm('p_inlet', 'p', 'inlet', [('p', 'inlet', 'type zeroGradient;')],
                        [('p', 'inlet', 'type fixedValue; value uniform 30;')]))
    elif fx['fluid'] == 'compressible':
        arms.append(arm('p_inlet', 'p', 'inlet', [('p', 'inlet', 'type zeroGradient;')],
                        [('p', 'inlet', 'type fixedValue; value uniform 100030;')]))
    elif fx['fluid'] == 'twoPhase':
        arms.append(arm('alpha_outlet', 'alpha.water', 'outlet', [('alpha.water', 'outlet', 'type zeroGradient;')],
                        [('alpha.water', 'outlet', 'type fixedValue; value uniform 0;')]))
    else:
        arms.append(arm('T_outlet', 'T', 'outlet', [('T', 'outlet', 'type zeroGradient;')],
                        [('T', 'outlet', 'type fixedValue; value uniform 400;')]))
    if fx['fluid'] == 'twoPhase':
        arms.append(arm('U_outlet', 'U', 'outlet', [('U', 'outlet', 'type zeroGradient;')],
                        [('U', 'outlet', 'type fixedValue; value uniform (0.2 0 0);')]))
    else:
        u = u_speed(fx)
        arms.append(arm('U_outlet', 'U', 'outlet', [('U', 'outlet', 'type zeroGradient;')],
                        [('U', 'outlet', 'type fixedValue; value uniform (%r 0 0);' % u)]))
    return arms


def b_fixed_gradient(fx, base):
    """Wrong: zeroGradient, the gradient left out"""
    s = {
        'incompressible': ('p', 'inlet', 'uniform 100'),
        'compressible': ('T', 'top', 'uniform 2000'),
        'twoPhase': ('p_rgh', 'outlet', 'uniform 100'),
        'supersonic': ('T', 'top', 'uniform 2000'),
    }[fx['fluid']]
    f, p, g = s
    a = [arm(f + '_' + p, f, p, [(f, p, 'type fixedGradient; gradient %s; value %s;' % (g, base_value(base, f, p)))],
             [(f, p, 'type zeroGradient;')])]
    gu = 0.2 * u_speed(fx)
    up = 'outlet'
    a.append(arm('U_' + up, 'U', up,
                 [('U', up, 'type fixedGradient; gradient uniform (%r 0 0); value uniform (0 0 0);' % gu)],
                 [('U', up, 'type zeroGradient;')]))
    return a


def b_calculated(fx, base):
    """nut on the inlet as the model computes it there. Wrong: zeroGradient, the cell's value copied to the face"""
    return [arm('nut_inlet', 'nut', 'inlet', [('nut', 'inlet', 'type calculated; value uniform 0;')],
                [('nut', 'inlet', 'type zeroGradient;')])]


def b_extrapolated_calculated(fx, base):
    """nut on the inlet extrapolated from the cell. Wrong: calculated, the value the model's algebra gives the face"""
    return [arm('nut_inlet', 'nut', 'inlet', [('nut', 'inlet', 'type extrapolatedCalculated; value uniform 0;')],
                [('nut', 'inlet', 'type calculated; value uniform 0;')])]


def b_outlet_inlet(fx, base):
    """fixed on outflow, zeroGradient on inflow. Wrong: zeroGradient, the switch inverted. interFoam's p_rgh outlet is
    fixedValue here, not the fixture's fixedFluxPressure: that pins phi_b to Sf&U_b (constrainPressure.C:66-75, pEqn.H:54),
    0 on an inflow face of U's inletOutlet (inletValue 0), so U's switch turns on the sign of round-off (neg,
    inletOutletFvPatchField.C:124) and alpha's on pos0(0) = 1 (outletInletFvPatchField.C:124): OpenFOAM's continuous run
    and its own restart from 17 digits at 0.17 s disagreed on face 0 at 0.18 s (alpha 6.9e-01 from brae, job 6706493)"""
    if fx['fluid'] == 'twoPhase':
        return [arm('alpha_outlet', 'alpha.water', 'outlet',
                    [('alpha.water', 'outlet', 'type outletInlet; outletValue uniform 0; value uniform 0;'),
                     ('p_rgh', 'outlet', 'type fixedValue; value uniform 0;')],
                    [('alpha.water', 'outlet', 'type zeroGradient;')])]
    lvl = '100000' if fx['fluid'] == 'compressible' else '0'
    return [arm('p_outlet', 'p', 'outlet',
                [('p', 'outlet', 'type outletInlet; outletValue uniform %s; value uniform %s;' % (lvl, lvl))],
                [('p', 'outlet', 'type zeroGradient;')])]


def b_uniform_fixed_value(fx, base):
    """a Function1 of time. Wrong: fixedValue at its value at the start, the table evaluated once"""
    if fx['fluid'] == 'twoPhase':
        return [arm('U_inlet', 'U', 'inlet',
                    [('U', 'inlet', 'type uniformFixedValue; uniformValue table ((0 (0.2 0 0)) (0.2 (0.4 0 0)));')],
                    [('U', 'inlet', 'type fixedValue; value uniform (0.2 0 0);')])]
    return [arm('T_inlet', 'T', 'inlet',
                [('T', 'inlet', 'type uniformFixedValue; uniformValue table ((0 300) (20 340));')],
                [('T', 'inlet', 'type fixedValue; value uniform 300;')])]


def b_mixed(fx, base):
    """a fixed fraction between a value and a gradient. Wrong: fixedValue at the reference value, the fraction left out"""
    if fx['fluid'] == 'twoPhase':
        return [arm('alpha_inlet', 'alpha.water', 'inlet',
                    [('alpha.water', 'inlet',
                      'type mixed; refValue uniform 1; refGradient uniform 0; valueFraction uniform 0.5; '
                      'value uniform 1;')],
                    [('alpha.water', 'inlet', 'type fixedValue; value uniform 1;')])]
    return [arm('T_top', 'T', 'top',
                [('T', 'top', 'type mixed; refValue uniform 350; refGradient uniform 0; valueFraction uniform 0.3; '
                              'value uniform 350;')],
                [('T', 'top', 'type fixedValue; value uniform 350;')])]


def b_inlet_outlet(fx, base):
    """the fixture's outlet (zeroGradient on outflow, the inlet value on backflow). Wrong: fixedValue at the inlet
    value, the switch held on"""
    return [arm('U_outlet', 'U', 'outlet',
                [('U', 'outlet', 'type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);')],
                [('U', 'outlet', 'type fixedValue; value uniform (0 0 0);')])]


# ---------------------------------------------------------------------------------------------------------------------
# velocity

def b_no_slip(fx, base):
    """Wrong: slip, the tangential velocity left free"""
    p = wall(fx)
    return [arm('U_' + p, 'U', p, [('U', p, 'type noSlip;')], [('U', p, 'type slip;')])]


def wall_speed(fx):
    return 0.5 * u_speed(fx)


def b_moving_wall(fx, base):
    """a wall sliding at half the inlet speed (a static mesh: the fixedValue it holds). Wrong: noSlip, the wall's
    velocity left out"""
    p = wall(fx)
    v = wall_speed(fx)
    return [arm('U_' + p, 'U', p, [('U', p, 'type movingWallVelocity; value uniform (%r 0 0);' % v)],
                [('U', p, 'type noSlip;')])]


def b_rotating_wall(fx, base):
    """the wall turning about the z axis, its velocity projected onto the wall. Wrong: the axis reversed"""
    p = wall(fx)
    if p == 'top':
        o = '(1 -1 0)'
        om = wall_speed(fx) / 1.5
    else:
        o = '(1 1 0)'
        om = wall_speed(fx)
    e = 'type rotatingWallVelocity; origin %s; axis (0 0 %%d); omega %r; value uniform (0 0 0);' % (o, om)
    return [arm('U_' + p, 'U', p, [('U', p, e % 1)], [('U', p, e % -1)])]


def b_flow_rate(fx, base):
    """a volumetric flow rate 1.2 times the inlet's. Wrong: the patch's value entry held, the rate never applied"""
    u = u_speed(fx)
    q = 1.2 * u * fixtures.H * fixtures.D
    return [arm('U_inlet', 'U', 'inlet',
                [('U', 'inlet', 'type flowRateInletVelocity; volumetricFlowRate %r; value uniform (%r 0 0);' % (q, u))],
                [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


def b_normal_fixed(typ):
    def b(fx, base):
        """the inlet's value along the patch normal, 1.2 times the inlet speed. Wrong: the value entry held"""
        u = u_speed(fx)
        key = 'uniformValue constant' if typ == 'uniformNormalFixedValue' else 'refValue uniform'
        return [arm('U_inlet', 'U', 'inlet',
                    [('U', 'inlet', 'type %s; %s %r; value uniform (%r 0 0);' % (typ, key, -1.2 * u, u))],
                    [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]
    return b


def freestream_top(fx, base, u_entry, p_entry):
    p = 'top'
    pf = pressure(fx)
    e = open_patch(base, fx, p, u_entry)
    e = [x for x in e if x[0] != pf] + [(pf, p, p_entry)]
    return e


def fs_value(fx):
    u = u_speed(fx)
    return '(%r %r 0)' % (u, 0.1 * u)


def fs_level(fx):
    return '100000' if fx['fluid'] in ('compressible', 'supersonic') else '0'


def b_freestream_velocity(fx, base):
    """the top made a free stream leaving through it (fixed on inflow, zeroGradient on outflow), freestreamPressure on
    p. Wrong: fixedValue at the free stream, the switch held on"""
    v = fs_value(fx)
    e = freestream_top(fx, base, 'type freestreamVelocity; freestreamValue uniform %s; value uniform %s;' % (v, v),
                       'type freestreamPressure; freestreamValue uniform %s; value uniform %s;' % (fs_level(fx),
                                                                                                    fs_level(fx)))
    return [arm('U_top', 'U', 'top', e, [('U', 'top', 'type fixedValue; value uniform %s;' % v)], {'top': 'patch'})]


def b_freestream_pressure(fx, base):
    """as freestreamVelocity's arm. Wrong: fixedValue at the free-stream pressure, the switch held on"""
    v = fs_value(fx)
    lv = fs_level(fx)
    e = freestream_top(fx, base, 'type freestreamVelocity; freestreamValue uniform %s; value uniform %s;' % (v, v),
                       'type freestreamPressure; freestreamValue uniform %s; value uniform %s;' % (lv, lv))
    pf = pressure(fx)
    return [arm(pf + '_top', pf, 'top', e, [(pf, 'top', 'type fixedValue; value uniform %s;' % lv)], {'top': 'patch'})]


def b_freestream(fx, base):
    """freestream on U (inletOutlet to the free stream), freestreamPressure on p. Wrong: fixedValue at the free
    stream"""
    v = fs_value(fx)
    lv = fs_level(fx)
    e = freestream_top(fx, base, 'type freestream; freestreamValue uniform %s; value uniform %s;' % (v, v),
                       'type freestreamPressure; freestreamValue uniform %s; value uniform %s;' % (lv, lv))
    return [arm('U_top', 'U', 'top', e, [('U', 'top', 'type fixedValue; value uniform %s;' % v)], {'top': 'patch'})]


# ---------------------------------------------------------------------------------------------------------------------
# pressure

def b_total_pressure(fx, base):
    """p0 on the inlet with pressureInletOutletVelocity (interFoam: p_rgh on the outlet the water leaves by). Wrong:
    fixedValue at p0, the dynamic pressure left out"""
    if fx['fluid'] == 'twoPhase':
        e = [('p_rgh', 'outlet', 'type totalPressure; p0 uniform 0; value uniform 0;'),
             ('U', 'outlet', 'type pressureInletOutletVelocity; value uniform (0 0 0);')]
        return [arm('p_rgh_outlet', 'p_rgh', 'outlet', e,
                    [('p_rgh', 'outlet', 'type fixedValue; value uniform 0;')])]
    # compressible: p is absolute, so p0 is the ambient 1e5 plus the dynamic head at the fixture's rho 1.16 (without
    # the 1e5, OpenFOAM's own rhoSimpleFoam ran away: p from -6.2e6 to 2.0e8 within the 20 iterations)
    comp = fx['fluid'] == 'compressible'
    p0 = (100000 if comp else 0) + 0.6 * u_speed(fx) ** 2 * (1.16 if comp else 1)
    e = [('p', 'inlet', 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, p0)),
         ('U', 'inlet', 'type pressureInletOutletVelocity; value uniform (%r 0 0);' % u_speed(fx))]
    return [arm('p_inlet', 'p', 'inlet', e, [('p', 'inlet', 'type fixedValue; value uniform %r;' % p0)])]


def b_uniform_total_pressure(fx, base):
    """p0 a Function1 of time. Wrong: totalPressure at p0's value at the start"""
    p0 = 0.6 * u_speed(fx) ** 2
    e = [('p', 'inlet', 'type uniformTotalPressure; p0 table ((0 %r) (20 %r)); value uniform %r;' % (p0, 1.3 * p0, p0)),
         ('U', 'inlet', 'type pressureInletOutletVelocity; value uniform (%r 0 0);' % u_speed(fx))]
    return [arm('p_inlet', 'p', 'inlet', e,
                [('p', 'inlet', 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, p0))])]


def wall_entries(base, patch):
    """every field's entry on a wall"""
    w = {'U': 'type noSlip;', 'p': 'type zeroGradient;', 'p_rgh': 'type fixedFluxPressure; value uniform 0;',
         'T': 'type zeroGradient;', 'k': 'type kqRWallFunction; value uniform 1e-10;',
         'omega': 'type omegaWallFunction; value uniform 1;', 'epsilon': 'type epsilonWallFunction; value uniform 1;',
         'nut': 'type nutkWallFunction; value uniform 0;',
         'alphat': 'type compressible::alphatWallFunction; value uniform 0;', 'alpha.water': 'type zeroGradient;'}
    return [(f, patch, w[f]) for f in base]


def b_fixed_flux_pressure(fx, base):
    """the flow leaves through the top (U zeroGradient there, the far end a wall), the level set on the inlet. Where U
    fixes its value the condition's gradient is exactly zero (constrainPressure.C:60-77 with constrainHbyA), and on a
    plug-flow outlet it is rAU grad(p), which the channel's straight outlet leaves at round-off (3.3e-11 measured):
    the turning flow under the top has a pressure gradient across it to carry. Wrong: zeroGradient"""
    lv = fs_level(fx)
    e = wall_entries(base, 'outlet') + open_patch(base, fx, 'top', 'type zeroGradient;')
    e = [x for x in e if not (x[0] == 'p' and x[1] == 'top')]
    e += [('p', 'top', 'type fixedFluxPressure; value uniform %s;' % lv),
          ('p', 'inlet', 'type fixedValue; value uniform %s;' % lv)]
    return [arm('p_top', 'p', 'top', e, [('p', 'top', 'type zeroGradient;')], {'outlet': 'wall', 'top': 'patch'})]


# ---------------------------------------------------------------------------------------------------------------------
# wall functions

def b_kqr(fx, base):
    """Wrong: k fixed at zero on the wall, the low-Reynolds wall value"""
    p = wall(fx)
    return [arm('k_' + p, 'k', p, [('k', p, 'type kqRWallFunction; value uniform 1e-10;')],
                [('k', p, 'type fixedValue; value uniform 0;')])]


def walls(fx):
    """every wall of the fixture: interFoam's floor, the channel's top and bottom"""
    return ['bottom'] if fx['fluid'] == 'twoPhase' else ['top', 'bottom']


def b_nut_wf(typ, wrong, extra=''):
    def b(fx, base):
        """on every wall, as a case that uses it does (the incompressible and rhoSimpleFoam drivers apply one nut wall
        function to every wall and refuse two different ones by name). Wrong: the neighbouring wall function, its law
        of the wall in place of this one's"""
        e = [('nut', p, 'type %s; %svalue uniform 0;' % (typ, extra)) for p in walls(fx)]
        w = [('nut', p, 'type %s; value uniform 0;' % wrong) for p in walls(fx)]
        return [arm('nut_walls', 'nut', walls(fx)[0], e, w)]
    return b



def b_atm_nutk(fx, base):
    """atmNutkWallFunction on every wall: nutw = nuw*(yPlus*kappa/log(max(Edash, 1 + 1e-4)) - 1), Edash = (y + z0)/z0,
    then max(nutw, 0) only under boundNut (atmNutkWallFunctionFvPatchScalarField.C:44-104), whose dictionary default is
    false (:160). Arm nut_walls: the law of the wall, wrong form nutkWallFunction's. Arm nut_walls_unbounded: the
    default left as it is, where the law gives a negative nut. The fixture's first cells sit at yPlus ~ 500, so
    yPlus*kappa ~ 210 (more in rhoCentralFoam's faster channel), and no z0 that a terrain has makes log(Edash) larger:
    z0 = 1e-150 left rhoCentralFoam's wall nut positive. The arm writes z0 1e-300, which OpenFOAM's tokenizer reads as
    0 (|x| <= VSMALL rounds to zero: ISstream.C:782, Scalar.C:104-109, doubleScalar.H:64), so Edash is infinite and
    OpenFOAM's wall nut is exactly -nu (its output writes z0 constant 0). The arm thereby also witnesses brae's reading
    of that underflow. Its wrong form is the same wall with boundNut true, which a reader whose default is
    true runs (brae's was, foam_field_reader.cuh, until 2026-12-14). rhoCentralFoam's unbounded arm runs a stream
    sheared across the channel, which the uniform one ties to an ulp at the walls (the comment below)"""
    walls_ = walls(fx)
    unb = [('nut', p, 'type atmNutkWallFunction; z0 uniform 1e-300; value uniform 0;') for p in walls_]
    bnd = [('nut', p, 'type atmNutkWallFunction; z0 uniform 1e-300; boundNut true; value uniform 0;') for p in walls_]
    a = arm('nut_walls_unbounded', 'nut', walls_[0], unb, bnd)
    if fx['app'] == 'rhoCentralFoam':
        # rhoCentralFoam: the stream sheared across the channel, U = U0 (0.9 + 0.2 y/H) at the inlet and in the starting
        # cells. With the wall's nu + nut exactly 0 the uniform stream has no wall layer, so the wall cell's Ux and the
        # cell above it differ by an ulp (600 and 600.00000000000011 at step 2) while Uy differs by 4e-6, and the wall
        # cell's Gauss gradient of Ux runs from the noSlip face's 0 to 600 m/s across the cell. reconstruct(U)'s vector
        # limiter, on rhoU (rhoCentralFoam.C:104-105), takes its ratio from gradfV & (d & grad) over |gradfV|^2
        # (NVDVTVDV.H), whose sign that ulp then sets, and the face's Uy moves by a real 4e-6: OpenFOAM against itself
        # drifted by 2.8e-11 at step 3 with p moved by one ulp, and by 1.892e-08 at step 200 with p moved by 1e-15
        # (relative) and 1.602e-08 with U moved by 1e-12 (brae 1.912e-08, Arrhenius 6808693). reconstruct(U) linear
        # removes it (5.7e-16 at step 3), and vanAlbadaV and vanLeer show it too (8.8e-12, 4.4e-11), so it is the
        # limiter at the tie, not the wall's sign; z0 1e-299, read as itself, leaves the wall nut positive (8.9e-05 to
        # 1.6e-04) and still drifts (1.835e-07 at step 100). Sheared, the rows differ by 7.5 m/s: OpenFOAM against
        # itself at step 200 is 4.344e-13 with p moved by 1e-15 and 1.278e-12 with U moved by 1e-12; the premise
        # (against boundNut true, the wall nut 0) is 1.010e-03 on k top; with a 10 % shear, 7.041e-13 (p by 1e-15) and a
        # premise of 1.007e-03. The wall nut stays exactly -nu (-1.81e-05) (local OpenFOAM v2412, 2026-12-16)
        rows_u = [u_speed(fx) * (1 - 0.2 / 2 + 0.2 * (j + 0.5) / fixtures.NY) for j in range(fixtures.NY)]
        cells = fixtures.NX * fixtures.NY
        inflow = 'nonuniform List<vector> %d(%s)' % (fixtures.NY, ' '.join('(%r 0 0)' % u for u in rows_u))
        a['edits'] = unb + [('U', 'inlet', 'type fixedValue; value %s;' % inflow)]
        a['internal'] = {'U': 'nonuniform List<vector> %d(%s)' % (cells, ' '.join('(%r 0 0)' % rows_u[c // fixtures.NX]
                                                                                   for c in range(cells)))}
    return b_nut_wf('atmNutkWallFunction', 'nutkWallFunction', 'z0 uniform 0.01; ')(fx, base) + [a]

def b_eps_omega_wf(field, typ):
    def b(fx, base):
        """Wrong: zeroGradient, the wall function's near-wall value never set"""
        p = wall(fx)
        return [arm(field + '_' + p, field, p, [(field, p, 'type %s; value uniform 1;' % typ)],
                    [(field, p, 'type zeroGradient;')])]
    return b


def b_alphat_wf(fx, base):
    """Wrong: zeroGradient, the wall's turbulent diffusivity copied from the cell"""
    p = wall(fx)
    return [arm('alphat_' + p, 'alphat', p, [('alphat', p, 'type compressible::alphatWallFunction; value uniform 0;')],
                [('alphat', p, 'type zeroGradient;')])]


# ---------------------------------------------------------------------------------------------------------------------
# turbulence inlets

ABL = 'flowDir (1 0 0); zDir (0 1 0); Uref %r; Zref 0.25; z0 uniform 0.01; d uniform 0;'


def b_abl(field):
    def b(fx, base):
        """the inlet's atmospheric profile (the height along y). Wrong: fixedValue at the fixture's uniform inlet value"""
        typ = {'U': 'atmBoundaryLayerInletVelocity', 'k': 'atmBoundaryLayerInletK',
               'omega': 'atmBoundaryLayerInletOmega', 'epsilon': 'atmBoundaryLayerInletEpsilon'}[field]
        abl = ABL % u_speed(fx)
        e = []
        for f, t in (('U', 'atmBoundaryLayerInletVelocity'), ('k', 'atmBoundaryLayerInletK'),
                     ('omega', 'atmBoundaryLayerInletOmega'), ('epsilon', 'atmBoundaryLayerInletEpsilon')):
            if f in base:
                e.append((f, 'inlet', 'type %s; %s value %s;' % (t, abl, base_value(base, f, 'inlet'))))
        return [arm(field + '_inlet', field, 'inlet', e,
                    [(field, 'inlet', 'type fixedValue; value %s;' % base_value(base, field, 'inlet'))])]
    return b


def v2_turbulent_inlet(fx, a, field, typ):
    """simpleFoam's BRAE_SIMPLEFOAM_V2 refuses the turbulent inlets by name: it would hold the file's value, where OpenFOAM
    rebuilds it at every updateCoeffs"""
    if fx['app'] == 'simpleFoam':
        a['refused_under'] = ('BRAE_SIMPLEFOAM_V2', r"simpleFoamV2 \(BRAE_SIMPLEFOAM_V2=1\): %s patch 'inlet' is %s, whose "
                                                    r"inflow value OpenFOAM rebuilds" % (field, typ))
    return a


def b_intensity(fx, base):
    """k from twice the fixture's 5 % intensity. Wrong: fixedValue at the fixture's inlet k"""
    return [v2_turbulent_inlet(fx, arm('k_inlet', 'k', 'inlet',
                [('k', 'inlet', 'type turbulentIntensityKineticEnergyInlet; intensity 0.1; value uniform 1;')],
                [('k', 'inlet', 'type fixedValue; value %s;' % base_value(base, 'k', 'inlet'))]),
                               'k', 'turbulentIntensityKineticEnergyInlet')]


def b_mixing_length(field, typ):
    def b(fx, base):
        """the inlet's value from a mixing length 0.05 (the fixture's is 0.035). Wrong: fixedValue at the fixture's"""
        return [v2_turbulent_inlet(fx, arm(field + '_inlet', field, 'inlet',
                    [(field, 'inlet', 'type %s; mixingLength 0.05; value uniform 1;' % typ)],
                    [(field, 'inlet', 'type fixedValue; value %s;' % base_value(base, field, 'inlet'))]), field, typ)]
    return b


# ---------------------------------------------------------------------------------------------------------------------
# coupled patches, the wedge

def sin_profile(u, phase=None):
    """the inlet velocity varying with height, periodic over it: the shear the periodic pair carries across; `phase`
    (radians) moves its crest and trough off the mesh's faces"""
    import math

    def entry(centres):
        if phase is None:
            return 'type fixedValue; value %s;' % fixtures.nonuniform(
                [(u * (1 + 0.4 * math.sin(2 * math.pi * c[1] / fixtures.H)), 0.0, 0.0) for c in centres])
        return 'type fixedValue; value %s;' % fixtures.nonuniform(
            [(u * (1 + 0.4 * math.sin(2 * math.pi * c[1] / fixtures.H + phase)), 0.0, 0.0) for c in centres])
    return entry


# rhoCentralFoam's cyclic pair profile: its crest and trough a quarter cell from the nearest face and the nearest cell
# centre. Unshifted, the crest (y = H/4) and trough (3H/4) fall on faces, so the two cells either side hold one value
# to round-off and vanLeer's r (NVDTVD.H, gradf about 0) takes its sign from round-off there: OpenFOAM against itself
# with the inlet U moved by 1e-12 grew from 3.3e-12 at step 15 to 1.1e-05 at step 29 in cells (0,3)-(0,4), and read
# 2.633e-04 (p internal) at step 200 (2.708e-04 with the internal T moved instead). Shifted, the same checks read
# 1.069e-12 and 6.152e-13 on cyclic, cyclicSlip and nonuniformTransformCyclic, the pair and its cut 1.066e-01 apart,
# under the fixture's own vanLeer reconstruction (fixtures.py), measured on local OpenFOAM v2412
SUPERSONIC_PAIR_PHASE = 2 * 3.141592653589793 * 0.25 / fixtures.NY


def b_cyclic_like(typ):
    def b(fx, base):
        """the walls made a periodic pair (`typ` on the mesh and on every field), an inlet profile periodic over the
        height whose shear crosses the pair (interFoam: the ends made the pair, a dam break whose wave crosses it).
        Wrong: the pair cut, each side a slip"""
        if fx['fluid'] == 'twoPhase':
            a, b2 = 'inlet', 'outlet'
            e = constraint(base, a, typ) + constraint(base, b2, typ)
            w = open_patch(base, fx, a, 'type slip;') + open_patch(base, fx, b2, 'type slip;')
            types = {a: '%s; neighbourPatch %s' % (typ, b2), b2: '%s; neighbourPatch %s' % (typ, a)}
            arms = [arm('U_ends', 'U', a, e, w, types, {a: 'patch', b2: 'patch'})]
            arms[0]['internal'] = {'U': 'uniform (0 0 0)'}
            extra = {'set_box': (-1, -1, 1.0, 0.6 * fixtures.H)}
            if typ == 'nonuniformTransformCyclic':
                extra['p_solver'] = 'PCG'
            return arms, extra
        a, b2 = 'top', 'bottom'
        phase = SUPERSONIC_PAIR_PHASE if fx['fluid'] == 'supersonic' else None
        e = constraint(base, a, typ) + constraint(base, b2, typ) + [('U', 'inlet', sin_profile(u_speed(fx), phase))]
        w = open_patch(base, fx, a, 'type slip;') + open_patch(base, fx, b2, 'type slip;')
        types = {a: '%s; neighbourPatch %s' % (typ, b2), b2: '%s; neighbourPatch %s' % (typ, a)}
        arms = [arm('U_pair', 'U', a, e, w, types, {a: 'patch', b2: 'patch'})]
        # OpenFOAM's GAMG has no interface for a nonuniformTransformCyclic (`Unknown GAMGInterface type`): its p is
        # solved by PCG, as such a case must be (brae's pressure solve is its AMG-PCG either way)
        return (arms, {'p_solver': 'PCG'}) if typ == 'nonuniformTransformCyclic' else arms
    return b


def b_wedge(fx, base):
    """the channel turned into an axisymmetric wedge (its height a radius from 0.25 to 0.75), the two sides wedge.
    Wrong: each side a symmetryPlane, the reflection in place of the wedge's rotation"""
    e = [(f, 'frontAndBack', None) for f in base]
    e += constraint(base, 'front', 'wedge') + constraint(base, 'back', 'wedge')
    w = constraint(base, 'front', 'symmetryPlane') + constraint(base, 'back', 'symmetryPlane')
    return [arm('U_sides', 'U', None, e, w, {}, {'front': 'symmetryPlane', 'back': 'symmetryPlane'})], \
        {'geometry': 'wedge'}


# ---------------------------------------------------------------------------------------------------------------------
# mapped data, heat and rarefied-gas walls

def b_time_varying_mapped(fx, base):
    """the inlet's U mapped from constant/boundaryData/inlet (two planes of points, so the map has a plane to
    triangulate), varying with height and in time. Wrong: fixedValue at the fixture's inlet value, the map never read"""
    u = u_speed(fx)
    t1 = 100 if not fx['transient'] else 1
    ys = [fixtures.H * j / 8.0 for j in range(9)]
    pts = [(0.0, y, z) for z in (0.0, fixtures.D) for y in ys]
    vec = lambda vs: '%d\n(\n%s\n)\n' % (len(vs), '\n'.join('(%r %r %r)' % v for v in vs))
    files = {'boundaryData/inlet/points': vec(pts),
             'boundaryData/inlet/0/U': vec([(u * (1 + 0.3 * p[1] / fixtures.H), 0.0, 0.0) for p in pts]),
             'boundaryData/inlet/%d/U' % t1: vec([(u * (1.3 + 0.3 * p[1] / fixtures.H), 0.0, 0.0) for p in pts])}
    return [arm('U_inlet', 'U', 'inlet',
                [('U', 'inlet', 'type timeVaryingMappedFixedValue; setAverage off; offset (0 0 0); '
                                'value uniform (%r 0 0);' % u)],
                [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])], {'constant': files}


def b_external_heat_flux(fx, base):
    """a heat flux into the gas through the wall, kappa from the thermo. Wrong: zeroGradient, the flux left out"""
    p = wall(fx)
    return [arm('T_' + p, 'T', p,
                [('T', p, 'type externalWallHeatFluxTemperature; mode flux; q uniform 200000; kappaMethod fluidThermo; '
                          'value uniform 350;')],
                [('T', p, 'type zeroGradient;')])]


# a rarefied gas, 10 Pa: a mean free path of about 7e-4 m, 2 % of the wall cell, where the slip and the jump act
RAREFIED = {'p': 'uniform 10'}


def rarefied(base, fx, arms):
    for a in arms:
        a['internal'] = dict(RAREFIED)
        a['edits'] = [('p', 'outlet', 'type fixedValue; value uniform 10;')] + a['edits']
    return arms


def b_maxwell_slip(fx, base):
    """Maxwell's slip on a wall in a rarefied gas. Wrong: noSlip, the slip left out"""
    p = wall(fx)
    return rarefied(base, fx, [arm('U_' + p, 'U', p,
                                   [('U', p, 'type maxwellSlipU; accommodationCoeff 1; Uwall uniform (0 0 0); '
                                             'thermalCreep off; curvature off; value uniform (0 0 0);')],
                                   [('U', p, 'type noSlip;')])])


def b_smoluchowski(fx, base):
    """Smoluchowski's temperature jump on the heated wall in a rarefied gas. Wrong: fixedValue at the wall's
    temperature, the jump left out"""
    p = wall(fx)
    return rarefied(base, fx, [arm('T_' + p, 'T', p,
                                   [('T', p, 'type smoluchowskiJumpT; accommodationCoeff 1; Twall uniform 350; '
                                             'gamma 1.4; value uniform 350;')],
                                   [('T', p, 'type fixedValue; value uniform 350;')])])


# ---------------------------------------------------------------------------------------------------------------------
# the volume of fluid's own conditions, and the permeable outlet in single-phase solvers

def b_interface_compression(fx, base):
    """alpha on the outlet: pos0(alpha_c - 0.5) at every update (interfaceCompressionFvPatchScalarField.C,
    updateCoeffs). The water starts as a dam reaching x = 1.8 m, 0.6 H deep, whose front arrives at the outlet within
    the run, so the outlet cells cross 0.5. Wrong: zeroGradient; and the condition frozen at its first value (0 on every
    face, the outlet dry at the start), which only the per-step update tells apart (on the fixture's own 0.2 H layer
    the outlet's cells never crossed 0.5 in 20 steps, and a frozen patch passed too: Arrhenius 6705314). p_rgh is
    fixedValue at the outlet, as in the outletInlet row: under the fixture's fixedFluxPressure the outlet flux of an
    inflow face is pinned to Sf&U_b = 0 and U's inletOutlet turns on round-off (U outlet 1.3e-02, job 6711137)"""
    e = [('alpha.water', 'outlet', 'type interfaceCompression;'),
         ('p_rgh', 'outlet', 'type fixedValue; value uniform 0;')]
    return ([arm('alpha_outlet', 'alpha.water', 'outlet', e, [('alpha.water', 'outlet', 'type zeroGradient;')]),
             arm('alpha_outlet_update', 'alpha.water', 'outlet', e,
                 [('alpha.water', 'outlet', 'type fixedValue; value uniform 0;')])],
            {'set_box': (-1, -1, 1.8, 0.6 * fixtures.H)})


def b_variable_height_flow_rate(fx, base):
    """alpha on the inlet the water comes in by: on an inflow face fixed at 0 where the cell is below 0.3, at 1 above
    0.7, at the cell's value between (variableHeightFlowRateFvPatchField.C, updateCoeffs); zeroGradient on outflow,
    so on the fixture's outlet it never acts (premise 1.05e-5 there, measured). Wrong: zeroGradient, the bounds left
    out"""
    return [arm('alpha_inlet', 'alpha.water', 'inlet',
                [('alpha.water', 'inlet',
                  'type variableHeightFlowRate; lowerBound 0.3; upperBound 0.7; value uniform 0;')],
                [('alpha.water', 'inlet', 'type zeroGradient;')])]


def half_water(centres):
    return 'type fixedValue; value %s;' % fixtures.nonuniform([1.0 if c[1] < 0.5 * fixtures.H else 0.0
                                                               for c in centres])


def b_variable_height_inlet(fx, base):
    """a flow rate through the water's part of the inlet (water in its lower half). Wrong: flowRateInletVelocity at the
    same rate, spread over the whole inlet"""
    q = 0.2 * 0.5 * fixtures.H * fixtures.D
    return [arm('U_inlet', 'U', 'inlet',
                [('alpha.water', 'inlet', half_water),
                 ('U', 'inlet', 'type variableHeightFlowRateInletVelocity; flowRate %r; alpha alpha.water; '
                                'value uniform (0 0 0);' % q)],
                [('U', 'inlet', 'type flowRateInletVelocity; volumetricFlowRate %r; value uniform (0 0 0);' % q)])]


def b_prgh_permeable_total(fx, base):
    """p_rgh on the outlet the water leaves by, its total pressure closed where alpha falls below 0.01. Wrong:
    prghTotalPressure, the permeability left out"""
    e = [('p_rgh', 'outlet', 'type prghPermeableAlphaTotalPressure; p uniform 0; alpha alpha.water; alphaMin 0.01; '
                             'value uniform 0;'),
         ('U', 'outlet', 'type permeableAlphaPressureInletOutletVelocity; alpha alpha.water; alphaMin 0.01; '
                         'value uniform (0 0 0);')]
    return [arm('p_rgh_outlet', 'p_rgh', 'outlet', e,
                [('p_rgh', 'outlet', 'type prghTotalPressure; p0 uniform 0; value uniform 0;')])]


def b_permeable_alpha_piov(fx, base):
    """with no alpha named (single phase: alpha `none`, OpenFOAM's default) a mixed condition: where the flux enters,
    U is the flux's normal velocity (phi/magSf)*n; where it leaves, zeroGradient
    (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C, updateCoeffs). The inlet driven by a total
    pressure (supersonic: the top opened and held at 1.2 bar over the 1 bar stream, so the push sets every face's sign
    from the second step on; on rhoCentralFoam's MASS flux the refValue is (phi/(rho_b*magSf))*n, .C:142-147). Not the
    top at the stream's own 1 bar: the stream then runs along the top, phi there is rounding noise (|phi| <= 3.3e-16 at
    steps 3-5 of OpenFOAM's own run) whose sign takes a face between the cell's 600 m/s and 0, and OpenFOAM against
    itself with the start velocity moved by 1.7e-13 (relative) was 0.30 apart in U at step 200 (Arrhenius 6788172);
    pushed in, the same OpenFOAM control moves U by 5.7e-12. Wrong: zeroGradient"""
    entry = 'type permeableAlphaPressureInletOutletVelocity; value uniform (0 0 0);'
    if fx['fluid'] == 'supersonic':
        e = open_patch(base, fx, 'top', entry)
        e = [x for x in e if x[0] != 'p'] + [('p', 'top', 'type fixedValue; value uniform 120000;')]
        return [arm('U_top', 'U', 'top', e, [('U', 'top', 'type zeroGradient;')], {'top': 'patch'})]
    lv = 100000 if fx['fluid'] == 'compressible' else 0
    p0 = lv + 0.6 * u_speed(fx) ** 2 * (1.16 if fx['fluid'] == 'compressible' else 1)
    e = [('p', 'inlet', 'type totalPressure; p0 uniform %r; value uniform %r;' % (p0, p0)),
         ('U', 'inlet', entry)]
    return [arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', 'type zeroGradient;')])]


def b_fan_pressure(fx, base):
    """a fan's curve of pressure rise against flow rate on the inlet (supersonic: on the top, opened, blowing out).
    Wrong: totalPressure at the same p0, the curve left out"""
    if fx['fluid'] == 'supersonic':
        e = open_patch(base, fx, 'top', 'type pressureInletOutletVelocity; value uniform (0 0 0);')
        e = [x for x in e if x[0] != 'p']
        e += [('p', 'top', 'type fanPressure; direction out; fanCurve table ((0 2000) (10 0)); p0 uniform 100000; '
                           'value uniform 100000;')]
        return [arm('p_top', 'p', 'top', e,
                    [('p', 'top', 'type totalPressure; p0 uniform 100000; value uniform 100000;')], {'top': 'patch'})]
    if fx['fluid'] == 'compressible':
        # rhoSimpleFoam: on the outlet, blowing out, the curve read at dir*gSum(phi/rho) on the mass flux
        # (fanPressureFvPatchScalarField.C:170-174), the outlet's volumetric outflow Q = u H D; the curve reaches the
        # dynamic head rho u^2/2 at 2Q, so the operating point lies inside the table and its slope acts
        # (premise 1.165e-03 against totalPressure; OpenFOAM against itself with the curve or p0 moved by 1e-12:
        # 3.3e-13 and 1.1e-12; brae 2.066e-13, job 6808106)
        q = u_speed(fx) * fixtures.H * fixtures.D
        e = [('p', 'outlet', 'type fanPressure; direction out; fanCurve table ((0 0) (%r %r)); p0 uniform 100000; '
                             'value uniform 100000;' % (2 * q, 0.5 * 1.16 * u_speed(fx) ** 2)),
             ('U', 'outlet', 'type pressureInletOutletVelocity; value uniform (0 0 0);')]
        return [arm('p_outlet', 'p', 'outlet', e,
                    [('p', 'outlet', 'type totalPressure; p0 uniform 100000; value uniform 100000;')])]
    if fx['fluid'] == 'incompressible':
        # on the outlet, blowing out: fanPressureFvPatchScalarField.C reads the curve at dir*gSum(phi), the outlet's
        # own outflow Q = u H D for `direction out`, and sets totalPressure's p0 - pdFan. The curve reaches the dynamic
        # head at 2Q, so the operating point lies inside the table and its slope acts
        q = u_speed(fx) * fixtures.H * fixtures.D
        e = [('p', 'outlet', 'type fanPressure; direction out; fanCurve table ((0 0) (%r %r)); p0 uniform 0; '
                             'value uniform 0;' % (2 * q, 0.5 * u_speed(fx) ** 2)),
             ('U', 'outlet', 'type pressureInletOutletVelocity; value uniform (0 0 0);')]
        return [arm('p_outlet', 'p', 'outlet', e, [('p', 'outlet', 'type totalPressure; p0 uniform 0; value uniform 0;')])]
    # interFoam: on the outlet the water leaves by, blowing it out (on the inlet both forms diverged, NaN at step 1,
    # the full-height water inflow against a 0.1 m layer)
    e = [('p_rgh', 'outlet', 'type fanPressure; direction out; fanCurve table ((0 0) (0.01 20)); p0 uniform 0; '
                             'value uniform 0;'),
         ('U', 'outlet', 'type pressureInletOutletVelocity; value uniform (0 0 0);')]
    return [arm('p_rgh_outlet', 'p_rgh', 'outlet', e,
                [('p_rgh', 'outlet', 'type totalPressure; p0 uniform 0; value uniform 0;')])]


# ---------------------------------------------------------------------------------------------------------------------
# the table: type -> (closure, builder, the solvers it is gated in, restart)
# restart: the condition carries state from one step to the next (a stored gradient, a Function1 of time): the row
# restarts both codes half way and compares the end

TYPES = {
    'empty': ('any', b_empty, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'slip': ('any', b_slip, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'symmetry': ('any', b_symmetry_like('symmetry'), 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                 False),
    'symmetryPlane': ('any', b_symmetry_like('symmetryPlane'), 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'fixedValue': ('any', b_fixed_value, 'simpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'zeroGradient': ('any', b_zero_gradient, 'simpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fixedGradient': ('any', b_fixed_gradient, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'calculated': ('ras', b_calculated, 'simpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'extrapolatedCalculated': ('ras', b_extrapolated_calculated,
                               'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'outletInlet': ('any', b_outlet_inlet, 'simpleFoam rhoSimpleFoam interFoam', False),
    'uniformFixedValue': ('any', b_uniform_fixed_value, 'rhoSimpleFoam interFoam rhoCentralFoam', True),
    'mixed': ('any', b_mixed, 'rhoSimpleFoam interFoam rhoCentralFoam', False),
    'inletOutlet': ('any', b_inlet_outlet, 'interFoam', False),
    'noSlip': ('any', b_no_slip, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'movingWallVelocity': ('any', b_moving_wall, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'rotatingWallVelocity': ('any', b_rotating_wall, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                             False),
    'flowRateInletVelocity': ('any', b_flow_rate, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                              False),
    'uniformNormalFixedValue': ('any', b_normal_fixed('uniformNormalFixedValue'),
                                'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'surfaceNormalFixedValue': ('any', b_normal_fixed('surfaceNormalFixedValue'),
                                'pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'freestreamVelocity': ('any', b_freestream_velocity, 'simpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'freestreamPressure': ('any', b_freestream_pressure, 'rhoSimpleFoam interFoam rhoCentralFoam', False),
    'freestream': ('any', b_freestream, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'totalPressure': ('any', b_total_pressure, 'pimpleFoam rhoSimpleFoam interFoam', False),
    'uniformTotalPressure': ('any', b_uniform_total_pressure, 'simpleFoam', True),
    'fixedFluxPressure': ('any', b_fixed_flux_pressure, 'pimpleFoam rhoSimpleFoam', True),
    'kqRWallFunction': ('ras', b_kqr, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'nutkWallFunction': ('ras', b_nut_wf('nutkWallFunction', 'nutUWallFunction'),
                         'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'nutUWallFunction': ('ras', b_nut_wf('nutUWallFunction', 'nutkWallFunction'),
                         'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'nutUBlendedWallFunction': ('ras', b_nut_wf('nutUBlendedWallFunction', 'nutUWallFunction'),
                                'simpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'nutLowReWallFunction': ('ras', b_nut_wf('nutLowReWallFunction', 'nutkWallFunction'),
                             'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'atmNutkWallFunction': ('ras', b_atm_nutk,
                            'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'omegaWallFunction': ('ras', b_eps_omega_wf('omega', 'omegaWallFunction'),
                          'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'epsilonWallFunction': ('ke', b_eps_omega_wf('epsilon', 'epsilonWallFunction'),
                            'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'compressible::alphatWallFunction': ('ras', b_alphat_wf, 'rhoCentralFoam', False),
    'atmBoundaryLayerInletVelocity': ('ras', b_abl('U'),
                                      'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'atmBoundaryLayerInletK': ('ras', b_abl('k'), 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'atmBoundaryLayerInletOmega': ('ras', b_abl('omega'),
                                   'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'atmBoundaryLayerInletEpsilon': ('ke', b_abl('epsilon'), 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'turbulentIntensityKineticEnergyInlet': ('ras', b_intensity, 'simpleFoam rhoSimpleFoam rhoCentralFoam', False),
    'turbulentMixingLengthDissipationRateInlet': ('ke', b_mixing_length('epsilon',
                                                                        'turbulentMixingLengthDissipationRateInlet'),
                                                  'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'turbulentMixingLengthFrequencyInlet': ('ras', b_mixing_length('omega', 'turbulentMixingLengthFrequencyInlet'),
                                            'simpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'cyclic': ('lam', b_cyclic_like('cyclic'), 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'cyclicSlip': ('lam', b_cyclic_like('cyclicSlip'), 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                   False),
    'nonuniformTransformCyclic': ('lam', b_cyclic_like('nonuniformTransformCyclic'),
                                  'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'wedge': ('any', b_wedge, 'simpleFoam rhoSimpleFoam', False),
    'timeVaryingMappedFixedValue': ('any', b_time_varying_mapped,
                                    'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', True),
    'externalWallHeatFluxTemperature': ('any', b_external_heat_flux, 'rhoCentralFoam', False),
    'maxwellSlipU': ('lam', b_maxwell_slip, 'rhoSimpleFoam rhoCentralFoam', False),
    'smoluchowskiJumpT': ('lam', b_smoluchowski, 'rhoSimpleFoam', False),
    'interfaceCompression': ('any', b_interface_compression, 'interFoam', False),
    'variableHeightFlowRate': ('any', b_variable_height_flow_rate, 'interFoam', False),
    'variableHeightFlowRateInletVelocity': ('any', b_variable_height_inlet, 'interFoam', False),
    'prghPermeableAlphaTotalPressure': ('any', b_prgh_permeable_total, 'interFoam', False),
    'permeableAlphaPressureInletOutletVelocity': ('any', b_permeable_alpha_piov,
                                                  'simpleFoam pimpleFoam rhoSimpleFoam rhoCentralFoam', False),
    'fanPressure': ('any', b_fan_pressure, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
}


def row_id(solver, typ):
    return '%s/%s' % (solver, typ.replace('::', '-'))


def unit_types():
    """TYPES and every unit's own table: a file rows_<unit>.py beside this one that defines TYPES in the same form
    (closure, builder, solvers, restart) adds its rows, so a unit's rows live with that unit and two units never edit
    one table. A type in two tables is an error, not an override."""
    import glob
    import importlib
    here = os.path.dirname(os.path.abspath(__file__))
    out = dict(TYPES)
    for path in sorted(glob.glob(os.path.join(here, 'rows_*.py'))):
        mod = importlib.import_module(os.path.splitext(os.path.basename(path))[0])
        for typ, entry in mod.TYPES.items():
            if typ in out:
                sys.exit('%s: %s is already a row type' % (os.path.basename(path), typ))
            out[typ] = entry
    return out


# The suite's case-solver variables (tests/default_path_run.sh): the only switches a row may run brae under, by the user's
# decision D4 (2026-12-14), which approved them for validation where they alter neither a boundary condition's semantics
# nor the update order. Each selects a LINEAR SOLVER or a sweep order, nothing a condition reads.
CASE_SOLVER_VARS = ('BRAE_PRESSURE_CASE_SOLVER', 'BRAE_TURBULENCE_CASE_SOLVER', 'BRAE_SIMPLE_CASE_SOLVER')

# row -> (variable, why): a row whose gate runs brae under one case-solver variable rather than the default path. The why
# carries both measurements, the default path's and the case solver's, so what the switch hides is on record.
CASE_SOLVER = {}


def case_solver():
    """CASE_SOLVER and every unit's own (rows_<unit>.py), checked: a known row, one of CASE_SOLVER_VARS, a reason"""
    import glob
    import importlib
    here = os.path.dirname(os.path.abspath(__file__))
    out = dict(CASE_SOLVER)
    for path in sorted(glob.glob(os.path.join(here, 'rows_*.py'))):
        mod = importlib.import_module(os.path.splitext(os.path.basename(path))[0])
        for rid, entry in getattr(mod, 'CASE_SOLVER', {}).items():
            if rid in out:
                sys.exit('%s: %s already runs under a case solver' % (os.path.basename(path), rid))
            out[rid] = entry
    known = set(rows())
    for rid, (var, why) in out.items():
        if rid not in known:
            sys.exit('CASE_SOLVER names %s, which rows.py does not have' % rid)
        if var not in CASE_SOLVER_VARS:
            sys.exit('%s: %s is not one of the case-solver variables %s' % (rid, var, ' '.join(CASE_SOLVER_VARS)))
        if not why.strip():
            sys.exit('%s: a case-solver row says why' % rid)
    return out


# An opt-in driver a green row's gate also runs under, registered beside the row (tests/cmake/bc_rows.cmake): the
# variable, set to 1 for brae, and the test name's suffix
UNDER_VARS = {'BRAE_SIMPLEFOAM_V2': 'v2'}


def under():
    """every unit's UNDER (rows_<unit>.py: row -> (variable, why)), checked: a known row, one of UNDER_VARS, a reason,
    and no row whose id the variant's test name would take"""
    import glob
    import importlib
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for path in sorted(glob.glob(os.path.join(here, 'rows_*.py'))):
        mod = importlib.import_module(os.path.splitext(os.path.basename(path))[0])
        for rid, entry in getattr(mod, 'UNDER', {}).items():
            if rid in out:
                sys.exit('%s: %s already runs under %s' % (os.path.basename(path), rid, out[rid][0]))
            out[rid] = entry
    known = set(rows())
    cs = case_solver()
    for rid, (var, why) in out.items():
        if rid not in known:
            sys.exit('UNDER names %s, which rows.py does not have' % rid)
        if rid in cs:
            sys.exit('%s runs under a case solver, which its %s variant would drop' % (rid, var))
        if var not in UNDER_VARS:
            sys.exit('%s: %s is not one of %s' % (rid, var, ' '.join(sorted(UNDER_VARS))))
        if not why.strip():
            sys.exit('%s: a row run under %s says why' % (rid, var))
        if '%s-%s' % (rid, UNDER_VARS[var]) in known:
            sys.exit('%s: its %s variant would take the test name of the row %s-%s' % (rid, var, rid, UNDER_VARS[var]))
    return out


def rows():
    out = {}
    for typ, (closure, builder, solvers, restart) in unit_types().items():
        for s in solvers.split():
            out[row_id(s, typ)] = (s, typ, closure, builder, restart)
    return out


def spec(rid):
    s, typ, closure, builder, restart = rows()[rid]
    fxn = FIXTURE[closure][s]
    fx = fixtures.FIXTURES[fxn]
    base = fixtures.base_fields(fx)
    built = builder(fx, base)
    arms, extra = built if isinstance(built, tuple) else (built, {})
    # supersonic: 200 steps of 1e-5 s, the flow 1.2 m down the channel, its wall layer in the first cell
    steps = 200 if fx['fluid'] == 'supersonic' else 20
    # the atmospheric conditions live in libatmosphericModels, which a case loads by name (turbineSiting's controlDict)
    libs = ['atmosphericModels'] if typ.startswith('atm') else None
    # the rarefied-gas conditions are built with rhoCentralFoam, librhoCentralFoam (its BCs/Make/files)
    if typ in ('maxwellSlipU', 'smoluchowskiJumpT') and s != 'rhoCentralFoam':
        libs = ['rhoCentralFoam']
    out = dict(solver=s, type=typ, fixture=fxn, steps=steps, restart=steps // 2 if restart else None,
               arms=arms, doc=(builder.__doc__ or '').strip(), libs=libs)
    out.update(extra)
    cs = case_solver().get(rid)
    if cs:
        out['case_solver'] = cs
    return out


def ledger(name):
    """green.txt or red.txt beside this file: row id -> the rest of its line (the job; for a red row, why)"""
    out = {}
    for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name)):
        if line.strip() and not line.startswith('#'):
            row, _, why = line.rstrip('\n').partition('\t')
            out[row] = why
    return out


def registered():
    """the rows a test is registered for: green.txt's, each proved by the job it names. A row in neither ledger has
    not run yet and is not registered either; one in both, or unknown to the table, is an error"""
    green = ledger('green.txt')
    red = ledger('red.txt')
    known = set(rows())
    bad = sorted((set(green) | set(red)) - known)
    if bad:
        sys.exit('a ledger names rows rows.py does not have: ' + ' '.join(bad))
    both = sorted(set(green) & set(red))
    if both:
        sys.exit('rows in both green.txt and red.txt: ' + ' '.join(both))
    return sorted(green)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--list']:
        print('\n'.join(sorted(rows())))
    elif sys.argv[1:2] == ['--list-registered']:
        cs = case_solver()
        print('\n'.join(r for r in registered() if r not in cs))
    elif sys.argv[1:2] == ['--list-registered-case-solver']:
        cs = case_solver()
        print('\n'.join(r for r in registered() if r in cs))
    elif sys.argv[1:2] == ['--list-registered-under']:
        # `<row> <variable> <suffix>` for each green row an opt-in driver also runs
        un = under()
        print('\n'.join('%s %s %s' % (r, un[r][0], UNDER_VARS[un[r][0]]) for r in registered() if r in un))
    elif sys.argv[1:2] == ['--show']:
        print(json.dumps(spec(sys.argv[2]), indent=1, default=lambda f: '<a profile along the patch>'))
    else:
        print(__doc__)
        sys.exit(2)
