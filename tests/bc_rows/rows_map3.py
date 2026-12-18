"""Rows of unit MAP3 (Phase 3): the mapped family's update ORDER and its point-interpolate cache, as OpenFOAM v2412 runs them.
rows.py reads TYPES here (unit_types).

mapped-boundaryOrder. A field's patches update in boundary order: correctBoundaryConditions evaluates them in turn
(GeometricField.C:1041-1050), and the fvMatrix constructor runs updateCoeffs on them in turn (fvMatrix.C:377-398). The two
internal-value conditions write their cells inside that update (mappedFixedPushedInternalValueFvPatchField.C:98-111,
mappedFixedInternalValueFvPatchField.C:181-183), so a nearestCell mapped or mappedField patch LATER in the boundary samples
those cells as the pair wrote them (mappedPatchFieldBase.C:630-690), and one EARLIER samples them as they were. The arms put
the pair on the inlet (the boundary's first patch) and the sampling condition on the wall, which samples the inlet's column
of cells; the wrong form is the same case with the wall moved ahead of the inlet in the boundary list (an arm's own
blockMeshDict), which is the order a solver that updates every nearestCell mapped patch before the pairs runs.
rhoCentralFoam is not a solver of the row: its supersonic channel's core is uniform, so the pair writes what its cells
hold, and OpenFOAM's two orders agreed to 2.729e-15 (U_pushed) and 2.489e-15 (U_internal) at the inflow's mean (Arrhenius
6890504), 1.893e-15 with the push at half of it (local v2412, 2026-12-18).
"""
import re

import fixtures
import rows
import rows_map

# the column the pair writes: the inlet's cells, between x = 0 and 0.05; a sample point 0.002 past the column's centre
# line, off every face
COLUMN_X = 0.027


def first(text, patch):
    """the blockMeshDict `text` with `patch`'s entry moved to the head of the boundary list: the same mesh, the patch
    first in the boundary order"""
    m = re.search(r'\n    %s\n    \{\n[^}]*\}\n' % re.escape(patch), text)
    if not m:
        raise SystemExit('rows_map3: blockMeshDict has no patch %s' % patch)
    body = text[:m.start()] + '\n' + text[m.end():]
    return body.replace('boundary\n(\n', 'boundary\n(\n' + m.group(0)[1:], 1)


def column_offsets(wall_y):
    """offsetMode nonuniform's offsets (mappedPatchBase.C:1395-1398) from the wall at height wall_y into the inlet's
    column: wall face i samples the column's row i mod 16, 0.004 above that row's centre (inside it, off its centre)"""
    dy = fixtures.H / fixtures.NY

    def offsets(centres):
        out = []
        for i, c in enumerate(centres):
            y = (i % fixtures.NY + 0.5) * dy + 0.004
            out.append('(%r %r 0)' % (COLUMN_X - c[0], y - wall_y))
        return 'nonuniform List<vector> %d(%s)' % (len(out), ' '.join(out))
    return offsets


def order_arm(fx, name, edits, patch_types, wall):
    """an arm whose wrong form is its own case with `wall` first in the boundary"""
    a = rows.arm(name, 'U', wall, edits, [], patch_types)
    a['wrong_system'] = {'blockMeshDict': first(fixtures.block_mesh(patch_types), wall)}
    return a


def b_boundary_order(fx, base):
    """U_pushed: mappedFixedPushedInternalValue on the inlet (nearestCell, a quarter of the channel down, as rows_map's
    U_inlet arm), which writes its sampled values into the inlet's column; mappedField on the wall, each face sampling one
    cell of that column (nearestCell, offsetMode nonuniform). U_internal: mappedFixedInternalValue on the inlet
    (nearestPatchFace on the outlet), which writes the outlet's cells into the inlet's column, and the same mappedField on
    the wall. mapped on a mappedPatch takes the same update (updateMappedInlets, one list with mappedField's), so the
    mappedField arms carry it; a mesh patch's uniform offset reaches the column from one wall face only, which on simpleFoam
    left OpenFOAM's two orders 2.159e-06 apart (local v2412, 2026-12-18), under the premise. Wrong: the wall first in the
    boundary, its sample taken before the pair's write. On interFoam U_internal is not an arm: there the outlet's cells
    carried back to the inlet feed the free surface, and OpenFOAM against itself with the internal U moved by 1e-12
    relative ends 2.261e-02 apart in alpha.water (local v2412, 2026-12-18), so no bound of 1e-8 can hold on it (brae was
    5.974e-03 from OpenFOAM there, Arrhenius 6890504 and 6890734, under that noise). U_pushed carries the order on
    interFoam."""
    u = rows.u_speed(fx)
    wall = rows.wall(fx)
    wall_y = fixtures.H if wall == 'top' else 0.0
    tail = 'interpolationScheme cell; setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (u, u)
    offsets = column_offsets(wall_y)
    sampler = ('U', wall, lambda c: 'type mappedField; sampleMode nearestCell; offsetMode nonuniform; offsets %s; '
                                    'field U; interpolationScheme cell; value uniform (%r 0 0);' % (offsets(c), u))
    pushed = [('U', 'inlet', 'type mappedFixedPushedInternalValue; ' + tail), sampler]
    internal = [('U', 'inlet', 'type mappedFixedInternalValue; value uniform (%r 0 0);' % u), sampler]
    arms = [order_arm(fx, 'U_pushed', pushed, {'inlet': rows_map.cell_patch()}, wall)]
    if fx['fluid'] != 'twoPhase':
        arms.append(order_arm(fx, 'U_internal', internal, {'inlet': rows_map.face_patch()}, wall))
    return arms


# THE POINT-INTERPOLATE CACHE (mapped-pointSnapshot). A cellPoint, cellPointFace or pointMVC sampler's interpolation reads
# volPointInterpolation's point field through the mesh's cache, "volPointInterpolate(U)" (interpolationCellPoint.C:33-48,
# interpolationCellPointFace.C:38-53, interpolationPointMVC.C), rebuilt only when U's event number has moved past it
# (volPointInterpolate.C:418-484, regIOobject.C:407-444). Both passes that update U's patches move it once, at their start:
# correctBoundaryConditions (GeometricField.C:1041-1050) and the fvMatrix constructor's boundaryFieldRef()
# (GeometricField.C:879-891, fvMatrix.C:394-397, which then puts the old number back). The internal-value conditions write
# their cells through a const_cast (mappedFixedPushedInternalValueFvPatchField.C:98-111), which moves nothing. So in one
# pass the FIRST point-scheme patch builds the point field from the cells as they stand at its update, and every later one
# reads that snapshot's points, the cell's own value live (psi_[celli], interpolationCellPointI.H:31-46). The mesh: the
# channel with its inlet in three patches (three blocks stacked), in boundary order inletA, inletB, inletC.
#   inletA  mapped cellPoint on a mappedPatch, rows 0-4 sampling the column a quarter down (rows_map's OFFSET_INTERP): the
#           first point-scheme patch, whose update builds the points
#   inletB  mappedFixedPushedInternalValue (nearestCell, cell), rows 5-10: writes its values into the inlet's cells there
#   inletC  mapped cellPoint, rows 11-15, each face sampling the second column five rows down (rows 6-10), 0.002 past the
#           column's upstream face: the tet of that face, whose points' values come from the first column's rows 5-10,
#           the cells inletB has just written
# Wrong: inletB first in the boundary, so that the points are built after its write, which is what a sampler that rebuilds
# the points at every patch reads (inletA's stencil is a quarter down, away from every written cell, so its values do not
# move between the two orders).
SPLIT = (5, 11)


def split_block_mesh(order, types):
    """the channel in three blocks stacked at rows SPLIT, its inlet in three patches; `order` the inlet patches' order at the
    head of the boundary list, `types` their mesh types (with their keywords)"""
    L, H, D = fixtures.L, fixtures.H, fixtures.D
    ys = [0.0, H * SPLIT[0] / fixtures.NY, H * SPLIT[1] / fixtures.NY, H]
    rows_in = [SPLIT[0], SPLIT[1] - SPLIT[0], fixtures.NY - SPLIT[1]]
    verts = []
    for z in (0.0, D):
        for y in ys:
            for x in (0.0, L):
                verts.append((x, y, z))
    # vertex (i x, j y, k z) at index k*8 + j*2 + i
    v = lambda i, j, k: k * 8 + j * 2 + i
    blocks = ''
    for b in range(3):
        blocks += '    hex (%d %d %d %d %d %d %d %d) (%d %d 1) simpleGrading (1 1 1)\n' % (
            v(0, b, 0), v(1, b, 0), v(1, b + 1, 0), v(0, b + 1, 0), v(0, b, 1), v(1, b, 1), v(1, b + 1, 1), v(0, b + 1, 1),
            fixtures.NX, rows_in[b])
    inlet = {'inletA': 0, 'inletB': 1, 'inletC': 2}
    faces = {}
    for name, b in inlet.items():
        faces[name] = '(%d %d %d %d)' % (v(0, b, 0), v(0, b, 1), v(0, b + 1, 1), v(0, b + 1, 0))
    faces['outlet'] = ' '.join('(%d %d %d %d)' % (v(1, b, 0), v(1, b + 1, 0), v(1, b + 1, 1), v(1, b, 1)) for b in range(3))
    faces['top'] = '(%d %d %d %d)' % (v(0, 3, 0), v(0, 3, 1), v(1, 3, 1), v(1, 3, 0))
    faces['bottom'] = '(%d %d %d %d)' % (v(0, 0, 0), v(1, 0, 0), v(1, 0, 1), v(0, 0, 1))
    faces['frontAndBack'] = ' '.join('(%d %d %d %d) (%d %d %d %d)' % (v(0, b, 0), v(0, b + 1, 0), v(1, b + 1, 0),
                                                                       v(1, b, 0), v(0, b, 1), v(1, b, 1),
                                                                       v(1, b + 1, 1), v(0, b + 1, 1))
                                     for b in range(3))
    t = {'outlet': 'patch', 'top': 'wall', 'bottom': 'wall', 'frontAndBack': 'empty'}
    t.update(types)
    bnd = ''
    for name in list(order) + ['outlet', 'top', 'bottom', 'frontAndBack']:
        bnd += '    %s\n    {\n        type %s;\n        faces ( %s );\n    }\n' % (name, t[name], faces[name])
    pts = '\n'.join('    (%r %r %r)' % p for p in verts)
    return fixtures.header('dictionary', 'blockMeshDict') + """
scale 1;
vertices
(
%s
);
blocks
(
%s);
edges ();
boundary
(
%s);
""" % (pts, blocks, bnd)


def split_inlet(base, entries):
    """every field's `inlet` entry gone and the three inlet patches' in its place: the inlet's own entry, but U's from
    `entries`"""
    out = []
    for f in base:
        out.append((f, 'inlet', None))
        for name in ('inletA', 'inletB', 'inletC'):
            out.append((f, name, entries[name] if f == 'U' else base[f]['patches']['inlet']))
    return out


def b_point_snapshot(fx, base):
    """U_cellPoint: inletA and inletC mapped cellPoint, inletB mappedFixedPushedInternalValue between them (the module's
    notes above). U_pointMVC: the same with pointMVC on both, whose weights read all of the sample cell's points. Wrong:
    inletB first in the boundary"""
    u = rows.u_speed(fx)
    dy = fixtures.H / fixtures.NY
    dx = fixtures.L / fixtures.NX
    types = {
        'inletA': 'mappedPatch; sampleMode nearestCell; offset (%r %r 0)' % rows_map.OFFSET_INTERP,
        'inletB': 'mappedPatch; sampleMode nearestCell; offset (%r 0 0)' % rows_map.OFFSET_CELL,
        # five rows down, 0.002 past the second column's upstream face, 0.002 above the row's centre (off the face's
        # diagonal)
        'inletC': 'mappedPatch; sampleMode nearestCell; offset (%r %r 0)' % (dx + 0.002, -(SPLIT[1] - 6) * dy + 0.002),
    }
    # the supersonic channel's core is uniform, so a push at the sampled values writes what the inlet's cells hold and
    # OpenFOAM's two orders agree exactly (0, Arrhenius 6890504): there inletB pushes half the inflow's mean
    push = 'setAverage true; average (%r 0 0); ' % (0.5 * u) if fx['fluid'] == 'supersonic' else ''
    arms = []
    # (scheme on inletA, the type and scheme on inletC): mapped is a nearestCell sampler of its own in the simple driver
    # (DeviceSimpleSolver's mapped_), the pushed pair one of the rest of the family (mapped2U_)
    for name, scheme, c_type in (('U_cellPoint', 'cellPoint', 'mapped'), ('U_pointMVC', 'pointMVC', 'mapped'),
                                 ('U_pushed_cellPoint', 'cellPoint', 'mappedFixedPushedInternalValue')):
        e = split_inlet(base, {
            'inletA': 'type mapped; interpolationScheme %s; value uniform (%r 0 0);' % (scheme, u),
            'inletB': 'type mappedFixedPushedInternalValue; interpolationScheme cell; %svalue uniform (%r 0 0);'
                      % (push, u),
            'inletC': 'type %s; interpolationScheme %s; value uniform (%r 0 0);' % (c_type, scheme, u)})
        a = rows.arm(name, 'U', 'inletC', e, [])
        a['system'] = {'blockMeshDict': split_block_mesh(('inletA', 'inletB', 'inletC'), types)}
        a['wrong_system'] = {'blockMeshDict': split_block_mesh(('inletB', 'inletA', 'inletC'), types)}
        arms.append(a)
    if fx['fluid'] == 'supersonic':
        # rhoCentralFoam: OpenFOAM's two orders agree exactly where inletC is mapped (0, local v2412 2026-12-18, the push
        # at half the inflow's mean too), so only the pushed inletC, whose own write carries its values into the cells,
        # witnesses there (6.235e-05)
        arms = [a for a in arms if a['name'] == 'U_pushed_cellPoint']
    return arms


# timeVaryingMappedFixedValue's setAverage, the SHIFT branch (MappedFile.C:697-740): where the mapped values' area-weighted
# mean is below VSMALL in magnitude the field is offset by (wanted - mean) instead of scaled (rows_map's
# timeVaryingMappedFixedValue_variants has the scaling). The boundaryData values are all zero and their averages are not,
# so every face takes the averages interpolated in time.

def b_tvm_set_average_shift(fx, base):
    """U on the inlet from constant/boundaryData/inlet, every value zero, the averages (0.9u 0.2u 0) at 0 and (1.6u 0 0) at
    the second time. Wrong: setAverage off, the zeros as mapped"""
    u = rows.u_speed(fx)
    t1 = 100 if not fx['transient'] else 1
    ys = [fixtures.H * j / 8.0 for j in range(9)]
    pts = [(0.0, y, z) for z in (0.0, 1.2 * fixtures.D) for y in ys]
    vec = lambda vs: '%d\n(\n%s\n)\n' % (len(vs), '\n'.join('(%r %r %r)' % v for v in vs))
    avg = lambda a: '(%r %r %r)\n' % a
    zeros = [(0.0, 0.0, 0.0) for _ in pts]
    files = {'boundaryData/inlet/points': vec(pts),
             'boundaryData/inlet/0/U': vec(zeros) + avg((0.9 * u, 0.2 * u, 0.0)),
             'boundaryData/inlet/%d/U' % t1: vec(zeros) + avg((1.6 * u, 0.0, 0.0))}
    tail = 'value uniform (%r 0 0);' % u
    on = [('U', 'inlet', 'type timeVaryingMappedFixedValue; setAverage true; ' + tail)]
    off = [('U', 'inlet', 'type timeVaryingMappedFixedValue; setAverage off; ' + tail)]
    if fx['fluid'] in ('compressible', 'supersonic'):
        # the zeros as mapped stop the compressible solvers' thermo (rhoSimpleFoam aborts in it at the first iteration,
        # rhoCentralFoam too; Arrhenius 6890504): there the wrong form is the first time's average held, the shift taken
        # once and the time interpolation of the averages (MappedFile.C:648-690) left out
        off = [('U', 'inlet', 'type fixedValue; value uniform (%r %r 0);' % (0.9 * u, 0.2 * u))]
    return [rows.arm('U_inlet_setAverage_shift', 'U', 'inlet', on, off)], {'constant': files}


# THE MAPPED FAMILY ON A mappedWall (mapped-onMappedWall). A mappedWall is a mappedPatchBase (mappedWallPolyPatch.H:60-63)
# with a mappedPatch's sampling entries, and every mapped condition samples through it (refCast<const mappedPatchBase>,
# mappedPatchFieldBase.C); OpenFOAM runs each condition there as on a mappedPatch, the patch a wall besides. The arms are
# rows_map's on the inlet made a mappedWall: the laminar fixtures, where a wall and a patch differ only in what samples.
# rhoCentralFoam refuses a mappedWall by name (rhoCentralControls.cu) and is not a solver of the row.

def cell_wall():
    return 'mappedWall; sampleMode nearestCell; offset (%r 0 0)' % rows_map.OFFSET_CELL


def face_wall():
    return 'mappedWall; sampleMode nearestPatchFace; samplePatch outlet; offset (%r 0 0)' % fixtures.L


def b_on_mapped_wall(fx, base):
    """U on the inlet made a mappedWall: mapped (nearestCell, setAverage), mappedMixed, mappedFixedInternalValue and
    mappedFlowRate (nearestPatchFace on the outlet), mappedFixedPushedInternalValue (nearestCell). Wrong: each arm's own
    in rows_map, the sample never taken (fixedValue at the inflow) or the nearest sibling (mapped)"""
    u = rows.u_speed(fx)
    fixed = rows_map.fixed(u)
    avg = 'interpolationScheme cell; setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (u, u)
    plain = 'value uniform (%r 0 0);' % u
    arms = [
        rows.arm('U_mapped', 'U', 'inlet', [('U', 'inlet', 'type mapped; ' + avg)], [('U', 'inlet', fixed)],
                 {'inlet': cell_wall()}),
        rows.arm('U_mappedMixed', 'U', 'inlet', [('U', 'inlet', 'type mappedMixed; ' + plain)],
                 [('U', 'inlet', 'type mapped; ' + plain)], {'inlet': face_wall()}),
        rows.arm('U_internal', 'U', 'inlet', [('U', 'inlet', 'type mappedFixedInternalValue; ' + plain)],
                 [('U', 'inlet', 'type mapped; ' + plain)], {'inlet': face_wall()}),
        rows.arm('U_pushed', 'U', 'inlet', [('U', 'inlet', 'type mappedFixedPushedInternalValue; ' + avg)],
                 [('U', 'inlet', 'type mapped; ' + avg)], {'inlet': cell_wall()}),
        rows.arm('U_flowRate', 'U', 'inlet', [('U', 'inlet', 'type mappedFlowRate; nbrPhi phi; ' + plain)],
                 [('U', 'inlet', fixed)], {'inlet': face_wall()}),
    ]
    return arms


# A mappedWall IN A MOVING MESH (mappedWall-movingMesh). The point field's interpolation from the cell motion
# (volPointInterpolation) takes a mappedWall's points as patch points, as any non-coupled non-empty patch's
# (volPointInterpolation.C:103-121), and its point patch, mappedWallPointPatch, is a wallPointPatch with no constraint of
# its own (mappedWallPointPatch.H:52-72). rows_point's pimpleFoam channel (velocityComponentLaplacian on pointMotionUy, the
# top moving up) with its floor a mappedWall sampling the top (no condition samples through it), the floor's points
# zeroGradient: each takes the value interpolated to it, from its patch faces' values (the floor's cell motion) as a
# patch point. Wrong: the floor's points held (fixedValue 0).

def b_mapped_wall_moving(fx, base):
    """the floor a mappedWall whose points follow the cell motion interpolated to them (zeroGradient on pointMotionUy),
    the top moving up at 0.1 m/s. Wrong: the floor's points held"""
    import rows_point
    top = ('top', 'type fixedValue; value uniform 0.1;')
    a = rows.arm('bottom_mappedWall', 'pointMotionUy', 'bottom', rows_point.channel_edits(fx), [],
                 {'bottom': 'mappedWall; sampleMode nearestPatchFace; samplePatch top; offset (0 %r 0)' % fixtures.H})
    a['system'] = {'../0/pointMotionUy': rows_point.vcl_file([top, ('bottom', 'type zeroGradient;')])}
    a['wrong_system'] = {'../0/pointMotionUy': rows_point.vcl_file([top, ('bottom', 'type fixedValue; value uniform 0;')])}
    return [a], rows_point.channel(fx)


# A pressureInletOutletVelocity BEFORE A POINT-SCHEME mapped PATCH (mapped-piovBefore, interFoam). rows_map's pointMVC arms
# read the top's three faces around the sampled column, the top after the inlet in the boundary: at the assembly their
# stored values, at a corrector pEqn.H:58's assignment. With the top FIRST its own updateCoeffs has run when the inlet
# updates, in the same pass: valueFraction neg(phi)*(I - nn) on the flux as it stands, then an evaluate
# (pressureInletOutletVelocityFvPatchVectorField.C:170-184, directionMixedFvPatchField.C:157-175). At the first assembly
# that differs from the file's (0 0 0) above moving cells; afterwards wherever the top's flux changes sign within a step.

def b_piov_before(fx, base):
    """U on the inlet, mapped by pointMVC at rows_map's sample points, the top (pressureInletOutletVelocity) first in the
    boundary. Wrong: the same case in the fixture's order, the top after the inlet. mappedFixedPushedInternalValue is not
    an arm: the top shares the inlet's top cell, and a patch evaluated before the internal-value pair on one of its cells
    is refused by name for its own reason (inter_mapped_cpp.cuh, the pair's write order: Arrhenius 6890734; PREMISE
    4.684e-01 there, local v2412)"""
    u = rows.u_speed(fx)
    tail = 'interpolationScheme pointMVC; setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (u, u)
    types = {'inlet': rows_map.interp_patch()}
    arms = []
    for name, head in (('U_mapped', 'type mapped; '),):
        a = rows.arm(name, 'U', 'inlet', [('U', 'inlet', head + tail)], [], types)
        a['system'] = {'blockMeshDict': first(fixtures.block_mesh(types), 'top')}
        a['wrong_system'] = {'blockMeshDict': fixtures.block_mesh(types)}
        arms.append(a)
    return arms


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'mapped-boundaryOrder': ('lam', b_boundary_order, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'mapped-pointSnapshot': ('lam', b_point_snapshot, ALL, False),
    'mapped-onMappedWall': ('lam', b_on_mapped_wall, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'mappedWall-movingMesh': ('lam', b_mapped_wall_moving, 'pimpleFoam', False),
    'mapped-piovBefore': ('lam', b_piov_before, 'interFoam', False),
    'timeVaryingMappedFixedValue-setAverageShift': ('any', b_tvm_set_average_shift, ALL, True),
}
