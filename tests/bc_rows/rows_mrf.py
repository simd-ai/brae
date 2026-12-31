"""MRF on simpleFoam: faces as setMRFFaces sorts them (MRFZone.C:48-193), the frame velocity (:499-526) and the read
(:543-596). Control: BRAE_CONTROL_MRF_LEGACY_FACES=1 turns every running arm red; BRAE_CONTROL_WORDLIST_PARENS_STRIPPED=1
names the quoted pattern without its parentheses (nr_quotedPattern). rows.py reads TYPES."""
import fixtures
import rows

MRF = """
rotor
{
    cellZone %s;
    active %s;
    nonRotatingPatches (%s);
%s    axis (0 0 1);
    omega %s
}
"""
ORIGIN = '    origin (%r %r 0);\n' % (fixtures.L / 2, fixtures.H / 2)
WHOLE = ((-1, -1), (fixtures.L + 1, 1))
# the frame velocity refused on a condition that does not hold it, on the default path and BRAE_SIMPLEFOAM_V2 alike
UNHELD = r'MRF: patch `%s` has \d+ face\(s\) in the zone and U `%s` there'


def mrf_properties(nonrot=(), zone='channel', active='yes', omega='1;', origin=True):
    return fixtures.header('dictionary', 'MRFProperties') + MRF % (zone, active, ' '.join(nonrot),
                                                                  ORIGIN if origin else '', omega)


def topo_set(box):
    (x0, y0), (x1, y1) = box
    return fixtures.header('dictionary', 'topoSetDict') + """
actions
(
    { name channel; type cellSet; action new; source boxToCell; box (%r %r -1) (%r %r 1); }
    { name channel; type cellZoneSet; action new; source setToCellZone; set channel; }
);
""" % (x0, y0, x1, y1)


def zone_arm(name, box, mrf, wrong=None, edits=(), patch_types=None):
    """the zone `channel` over `box` with constant/MRFProperties `mrf`; wrong: `wrong`, or the zone inactive"""
    a = rows.arm(name, 'U', None, list(edits), [], patch_types)
    a['system'] = {'topoSetDict': topo_set(box)}
    a['constant'] = {'MRFProperties': mrf}
    a['wrong_constant'] = {'MRFProperties': wrong or mrf.replace('active yes;', 'active no;')}
    return a


def refused_arm(name, box, mrf, said, v2=None, edits=(), patch_types=None):
    a = zone_arm(name, box, mrf, edits=edits, patch_types=patch_types)
    a['refused'] = said
    if v2:
        a['refused_under'] = ('BRAE_SIMPLEFOAM_V2', v2)
    return a


def faces_arms(start):
    """k4-k7: the zone's boundary faces nonRotating, outside it, part of a wall, none; wrong: the walls left stationary or
    the zone inactive"""
    arms = []
    if start:
        arms.append(zone_arm('k3_nrOutlet', WHOLE, mrf_properties(['outlet'])))
    arms += [zone_arm('k4_nrBoth', WHOLE, mrf_properties(['inlet', 'outlet'])),
             zone_arm('k5_outletOut', ((-1, -1), (1.5, 1)), mrf_properties(['inlet']),
                      mrf_properties(['inlet', 'top', 'bottom'])),
             zone_arm('k6_midWalls', ((0.5, -1), (1.5, 1)), mrf_properties(), mrf_properties(['top', 'bottom']))]
    if not start:
        arms.append(zone_arm('k7_interior', ((0.5, 0.1), (1.5, 0.4)), mrf_properties()))
    return arms


def b_faces(fx, base):
    """k4-k7, and k6 on movingWallVelocity walls, which keep the forced value on a static mesh (.C:140-144), against
    OpenFOAM; refused: an outlet zeroGradient in the zone (k1, k2), read before it evaluates, and cyclic pair faces"""
    pair = rows.constraint(base, 'top', 'cyclic') + rows.constraint(base, 'bottom', 'cyclic')
    pair_types = {'top': 'cyclic; neighbourPatch bottom', 'bottom': 'cyclic; neighbourPatch top'}
    moving = [('U', w, 'type movingWallVelocity; value uniform (0 0 0);') for w in ('top', 'bottom')]
    arms = faces_arms(False) + [
        zone_arm('k6_movingWall', ((0.5, -1), (1.5, 1)), mrf_properties(), mrf_properties(['top', 'bottom']), moving),
        refused_arm('k1_rv', WHOLE, mrf_properties(['inlet']), UNHELD % ('outlet', 'zeroGradient')),
        refused_arm('k2_nrNone', WHOLE, mrf_properties(), UNHELD % ('outlet', 'zeroGradient')),
        refused_arm('pair_inZone', WHOLE, mrf_properties(['inlet', 'outlet']),
                    r'MRF: the zone owns \d+ face\(s\) of the coupled patch `top` \(cyclic\)',
                    r'patch `top` is of coupled type `cyclic`', pair, pair_types)]
    return arms, {'mesh_utils': ['topoSet'], 'steps': 200}


def b_start(fx, base):
    """k3-k6 at the 20th iteration: the frame velocity first set at the first UEqn, after the model's validate (simpleFoam.C:92,
    UEqn.H:3), and phi the flux of the file's U (createFields.H:29)"""
    return faces_arms(True), {'mesh_utils': ['topoSet'], 'steps': 20}


def b_properties(fx, base):
    """k4's zone written as OpenFOAM reads it: `active y`, omega as a Function1 dictionary; refused: no origin, and
    nonRotatingPatches `("(in|out)let")`, a pattern OpenFOAM matches (MRFZone.C:561, :581-582, polyBoundaryMesh.C:751-815):
    its run on it is its run on `(inlet outlet)` to the last digit, 1.0 (U) off none. brae, which takes plain patch names,
    names it as written; stopped: a cellZone the mesh does not have
    (MRFZone.C:583-590)"""
    both = ['inlet', 'outlet']
    gone = zone_arm('cellZone_all', WHOLE, mrf_properties(both, zone='all'))
    gone['stop'] = (r'cannot find MRF cellZone all', 'the MRF cellZone is not in the mesh')
    gone['refused_under'] = ('BRAE_SIMPLEFOAM_V2', r'MRFProperties names cellZone `all`, which is not in')
    return [zone_arm('active_y', WHOLE, mrf_properties(both, active='y'), mrf_properties(both, active='no')),
            zone_arm('omega_dict', WHOLE, mrf_properties(both, omega='{ type constant; value 1; }'),
                     mrf_properties(both, omega='0;')),
            refused_arm('origin_missing', WHOLE, mrf_properties(both, origin=False),
                        r'zone `rotor` has no `origin` of three components'),
            refused_arm('nr_quotedPattern', WHOLE, mrf_properties(['"(in|out)let"']),
                        r'nonRotatingPatches names `\(in\|out\)let`, which is not a patch of this mesh'),
            gone], {'mesh_utils': ['topoSet'], 'steps': 200}


TYPES = {
    'MRFZone': ('ras', b_faces, 'simpleFoam', False),
    'MRFZone-start': ('ras', b_start, 'simpleFoam', False),
    'MRFProperties': ('ras', b_properties, 'simpleFoam', False),
}

# each row's gate again under the opt-in driver, which has its own MRF set-up and start order (rows.py UNDER_VARS)
UNDER = {
    'simpleFoam/MRFZone': ('BRAE_SIMPLEFOAM_V2', 'simpleFoamV2.cu builds its own zones and frame velocity'),
    'simpleFoam/MRFZone-start': ('BRAE_SIMPLEFOAM_V2', 'its frame velocity at each UEqn, after validate()'),
    'simpleFoam/MRFProperties': ('BRAE_SIMPLEFOAM_V2', 'its own MRFProperties read and zone refusal'),
}
