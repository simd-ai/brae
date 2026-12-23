"""U's start value under a limited grad(U) (unit LIMSTART). rows.py reads TYPES here (unit_types).

With grad(U) cellLimited Gauss linear 1, cellLimitedGrad's range takes each uncoupled patch face's value as the field
holds it (cellLimitedGrad.C:145-155), the value its Gauss gradient took. At the first momentum assembly that is U's
outlet as read: inletOutlet's and freestreamVelocity's updateCoeffs set the valueFraction and leave the value
(inletOutletFvPatchField.C:114-127, freestreamVelocityFvPatchVectorField.C:97-109). The start is the stream sheared
across the channel, U = U0 (0.9 + 0.2 y/H), where a uniform one limits the outlet cells' gradient to zero whatever the
outlet holds. The scheme sits in the fixture's one gradSchemes block: OpenFOAM merges a repeated block, brae reads the
first. Each row has two arms, the outlet's nut calculated (the fixture's) and zeroGradient:

  inletOutlet-UStartLimited          U's outlet inletOutlet, inletValue 0, `value` the flow coming back at a fifth of the
                                     speed. Wrong: the value read as the inletValue
  freestreamVelocity-UStartLimited   U's outlet freestreamVelocity at 0.8 of the speed, `value` at half of it. Wrong: the
                                     value read as the freestreamValue (freestreamVelocityFvPatchVectorField.C:57-60)
  ...RealizableKE                    the two under realizableKE
"""
import fixtures
import rows
import rows_rkeheld

GRAD = 'gradSchemes { default Gauss linear; }'
LIMITED = 'gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }'


def limited_schemes(fx):
    s = fixtures.schemes(fx, None)
    assert s.count(GRAD) == 1
    return s.replace(GRAD, LIMITED)


def sheared(fx):
    """U = U0 (0.9 + 0.2 y/H) in every cell"""
    u = rows.u_speed(fx)
    rows_u = [u * (0.9 + 0.2 * (j + 0.5) / fixtures.NY) for j in range(fixtures.NY)]
    n = fixtures.NX * fixtures.NY
    return 'nonuniform List<vector> %d(%s)' % (n, ' '.join('(%r 0 0)' % rows_u[c // fixtures.NX] for c in range(n)))


def limited(builder):
    def b(fx, base):
        start = sheared(fx)
        out = []
        for a in builder(fx, base):
            a['internal'] = {'U': start}
            zg = dict(a, name=a['name'] + '_nutzg', edits=list(a['edits']) + [('nut', 'outlet', 'type zeroGradient;')])
            out += [a, zg]
        return out, {'system': {'fvSchemes': limited_schemes(fx)}}
    b.__doc__ = (builder.__doc__ or '') + '. grad(U) cellLimited from a sheared start; the outlet nut calculated, then ' \
        'zeroGradient'
    return b


def b_inlet_outlet(fx, base):
    """U's outlet inletOutlet, inletValue 0, its `value` the flow coming back at a fifth of the speed. Wrong: the value
    read as the inletValue"""
    io = 'type inletOutlet; inletValue uniform (0 0 0); value uniform (%r 0 0);'
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', io % (-0.2 * rows.u_speed(fx)))],
                     [('U', 'outlet', io % 0.0)])]


def b_freestream_velocity(fx, base):
    """U's outlet freestreamVelocity at 0.8 of the speed, its `value` at half of it. Wrong: the value read as the
    freestreamValue"""
    u = rows.u_speed(fx)
    fs = 'type freestreamVelocity; freestreamValue uniform (%r 0 0); value uniform (%r 0 0);'
    return [rows.arm('U_outlet', 'U', 'outlet', [('U', 'outlet', fs % (0.8 * u, 0.5 * u))],
                     [('U', 'outlet', fs % (0.8 * u, 0.8 * u))])]


S = 'simpleFoam pimpleFoam'
TYPES = {
    'inletOutlet-UStartLimited': ('ras', limited(b_inlet_outlet), S, False),
    'freestreamVelocity-UStartLimited': ('ras', limited(b_freestream_velocity), S, False),
    'inletOutlet-UStartLimitedRealizableKE': ('ke', rows_rkeheld.with_rke(limited(b_inlet_outlet)), S, False),
    'freestreamVelocity-UStartLimitedRealizableKE': ('ke', rows_rkeheld.with_rke(limited(b_freestream_velocity)), S,
                                                     False),
}
