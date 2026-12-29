"""vectorSemiImplicitSource's implicit part, tuple form: Sp/VDash (SemiImplicitSource.C:495) through fvm::SuSp, a positive
Sp in the diagonal and a negative one explicit on the current U (fvmSup.C:268-270). rows.py reads TYPES here.
"""
import fixtures
import rows

L = fixtures.L
H = fixtures.H
D = fixtures.D


def half_zone():
    """a cell set and zone, `half`, over the channel's upstream half"""
    return fixtures.header('dictionary', 'topoSetDict') + """
actions
(
    { name half; type cellSet; action new; source boxToCell; box (-1 -1 -1) (%r 1 1); }
    { name half; type cellZoneSet; action new; source setToCellZone; set half; }
);
""" % (L / 2)


def options(body):
    return {'fvOptions': fixtures.header('dictionary', 'fvOptions') + body + '\n'}


def b_semi_sp(fx, base):
    """Sp of either sign in volumeMode absolute on a zone and specific on every cell, and under injectionRateSuSp.
    Wrong: the same Su with Sp 0"""
    u = rows.u_speed(fx)
    rate = 0.5 * u * u / L
    pos = 0.05 * u / L
    neg = -0.1 * u / L
    vz = (L / 2) * H * D
    zone = 'selectionMode cellZone; cellZone half; volumeMode absolute;'
    every = 'selectionMode all; volumeMode specific;'
    semi = 'momentum { type vectorSemiImplicitSource; %s %s { U ((%r 0 0) %r); } }'
    arms = []
    for name, sel, key, su, sp in (('absolutePos', zone, 'sources', rate * vz, pos * vz),
                                   ('absoluteNeg', zone, 'sources', rate * vz, neg * vz),
                                   ('specificNeg', every, 'sources', rate, neg),
                                   ('specificPos', every, 'sources', rate, pos),
                                   ('injectionRateNeg', every, 'injectionRateSuSp', rate, neg)):
        a = rows.arm(name, 'U', None, [], [])
        a['system'] = options(semi % (sel, key, su, sp))
        a['wrong_system'] = options(semi % (sel, key, su, 0.0))
        arms.append(a)
    return arms, {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': half_zone()}}


TYPES = {
    'fvOptions-semiImplicitSp': ('any', b_semi_sp, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
}
