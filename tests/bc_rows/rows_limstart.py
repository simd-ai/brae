"""U's start value under a limited grad(U) (unit LIMSTART). rows.py reads TYPES here (unit_types).

With grad(U) cellLimited Gauss linear 1, cellLimitedGrad's range takes each uncoupled patch face's value as the field
holds it (cellLimitedGrad.C:145-155), the value its Gauss gradient took. At the first momentum assembly that is U's
outlet as read: inletOutlet's and freestreamVelocity's updateCoeffs set the valueFraction and leave the value
(inletOutletFvPatchField.C:114-127, freestreamVelocityFvPatchVectorField.C:97-109). Here the outlet's value is above the
cells and leaving, so on inletOutlet and freestreamVelocity an evaluate would give the cells' values (zeroGradient) and
the range would lose it. The start varies along the channel, so the outlet cells' upstream faces do not set the limit
on both readings alike. The scheme sits in the fixture's one gradSchemes block: OpenFOAM merges a repeated block, brae
reads the first. Each row has two arms, the outlet's nut calculated (the fixture's) and zeroGradient:

  inletOutlet-UStartLimited          U's outlet inletOutlet, inletValue 0, `value` the flow leaving at 1.2 times the speed.
                                     Wrong: the value read as the inletValue
  freestreamVelocity-UStartLimited   U's outlet freestreamVelocity at 0.8 of the speed, `value` at 1.2 times it. Wrong:
                                     the value read as the freestreamValue (freestreamVelocityFvPatchVectorField.C:57-60)
  outletInlet-UStartLimited          U's outlet outletInlet at 0.8 of the speed, `value` at 1.2 times it: the
                                     constructor keeps the value read (outletInletFvPatchField.C:71-84). Wrong: the
                                     value at the outletValue
  ...RealizableKE                    the inletOutlet and freestreamVelocity rows under realizableKE
  freestreamVelocity-UStartLimitedKEpsilon  the freestreamVelocity row under kEpsilon
"""
import math

import fixtures
import rows
import rows_rkeheld

GRAD = 'gradSchemes { default Gauss linear; }'
LIMITED = 'gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }'


def limited_schemes(fx):
    s = fixtures.schemes(fx, None)
    assert s.count(GRAD) == 1
    return s.replace(GRAD, LIMITED)


def developing(fx):
    """Ux = U0 (1 + 0.15 sin(2 pi x/L + 1) sin(pi y/H) + 0.1 (y/H)^2) in every cell"""
    u = rows.u_speed(fx)
    dx = fixtures.L / fixtures.NX
    vals = []
    for c in range(fixtures.NX * fixtures.NY):
        x = (c % fixtures.NX + 0.5) * dx
        eta = (c // fixtures.NX + 0.5) / fixtures.NY
        vals.append(u * (1.0 + 0.15 * math.sin(2 * math.pi * x / fixtures.L + 1.0) * math.sin(math.pi * eta)
                         + 0.1 * eta * eta))
    return 'nonuniform List<vector> %d(%s)' % (len(vals), ' '.join('(%r 0 0)' % v for v in vals))


def limited(builder):
    def b(fx, base):
        start = developing(fx)
        out = []
        for a in builder(fx, base):
            a['internal'] = {'U': start}
            zg = dict(a, name=a['name'] + '_nutzg', edits=list(a['edits']) + [('nut', 'outlet', 'type zeroGradient;')])
            out += [a, zg]
        return out, {'system': {'fvSchemes': limited_schemes(fx)}}
    b.__doc__ = (builder.__doc__ or '') + '. grad(U) cellLimited from a start that varies along the channel; the ' \
        'outlet nut calculated, then zeroGradient'
    return b


def b_inlet_outlet(fx, base):
    """U's outlet inletOutlet, inletValue 0, its `value` the flow leaving at 1.2 times the speed. Wrong: the value read
    as the inletValue"""
    io = 'type inletOutlet; inletValue uniform (0 0 0); value uniform (%r 0 0);'
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', io % (1.2 * rows.u_speed(fx)))],
                     [('U', 'outlet', io % 0.0)])]


def b_freestream_velocity(fx, base):
    """U's outlet freestreamVelocity at 0.8 of the speed, its `value` at 1.2 times it. Wrong: the value read as the
    freestreamValue"""
    u = rows.u_speed(fx)
    fs = 'type freestreamVelocity; freestreamValue uniform (%r 0 0); value uniform (%r 0 0);'
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', fs % (0.8 * u, 1.2 * u))],
                     [('U', 'outlet', fs % (0.8 * u, 0.8 * u))])]


def b_outlet_inlet(fx, base):
    """U's outlet outletInlet at 0.8 of the speed, its `value` at 1.2 times it. Wrong: the value at the outletValue"""
    u = rows.u_speed(fx)
    oi = 'type outletInlet; outletValue uniform (%r 0 0); value uniform (%r 0 0);'
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', oi % (0.8 * u, 1.2 * u))],
                     [('U', 'outlet', oi % (0.8 * u, 0.8 * u))])]


S = 'simpleFoam pimpleFoam'
TYPES = {
    'inletOutlet-UStartLimited': ('ras', limited(b_inlet_outlet), S, False),
    'freestreamVelocity-UStartLimited': ('ras', limited(b_freestream_velocity), S, False),
    'outletInlet-UStartLimited': ('ras', limited(b_outlet_inlet), S, False),
    'inletOutlet-UStartLimitedRealizableKE': ('ke', rows_rkeheld.with_rke(limited(b_inlet_outlet)), S, False),
    'freestreamVelocity-UStartLimitedRealizableKE': ('ke', rows_rkeheld.with_rke(limited(b_freestream_velocity)), S,
                                                     False),
    'freestreamVelocity-UStartLimitedKEpsilon': ('ke', limited(b_freestream_velocity), S, False),
}
