"""The coupled interfaces of unit U02 (Phase 2): cyclicAMI, cyclicACMI and cyclicPeriodicAMI. rows.py reads
TYPES here (unit_types); the plain cyclic family's rows (cyclic, cyclicSlip, nonuniformTransformCyclic) are rows.py's own.

A non-conformal interface needs a mesh the channel fixture does not make. Each arm writes its own blockMeshDict through
its `system` dictionaries (fixtures.write_case writes them after the fixture's own, row_gate.stage meshes the case with
it), the right form's and the wrong form's each with its own patch types. Every field keeps the fixture's entries on the
fixture's patches; the arms add the interface's patches.

THE MESHES (every behaviour cited is OpenFOAM v2412's, src/meshTools/AMIInterpolation/patches/...):
  cyclicAMI          the fixture's channel with its x-edges graded on one side only (edgeGrading), so the two sides of
                     the pair are faceted differently and every face reads several partners through its weights. The
                     walls made a translational pair, as the cyclic rows make them a cyclic one.
                     separationVector is the neighbour's offset from the owner (cyclicAMIPolyPatch::transformPosition
                     subtracts it from the neighbour's points, cyclicAMIPolyPatch.C:1011-1037). interFoam's: the
                     channel cut as the cyclicACMI's below, the cut an untransformed pair.
  cyclicACMI         the channel cut at x = 1 into two blocks of 16 and 12 cells across (non-conformal), the cut a
                     cyclicACMI pair whose non-overlap patches are walls on the same faces (blockMesh lists each face
                     twice, as tutorials/incompressible/pimpleFoam/RAS/oscillatingInletACMI2D does). The owner's `scale`
                     multiplies the geometric mask (cyclicACMIPolyPatch.C:98-117), so the cut is a plate whose open
                     fraction is the scale.
  cyclicPeriodicAMI  the channel periodic across its height (the walls a cyclic pair) and cut at x = 1 into two blocks,
                     the first shifted a fifth of the height along the cut, so the two sides overlap only in part and
                     the cyclic's transform tiles the rest (cyclicPeriodicAMIPolyPatch::resetAMI, :300-450);
                     interFoam's cut is horizontal and its period the channel's length.
"""
import math

import fixtures
import rows

# the graded side's expansion ratio: cells twice as long at the far end, so the pair's faces cross each other's
GRADING = 2.0
# the ACMI plate's open fraction (the owner's scale)
ACMI_SCALE = 0.6
# the periodic AMI's offset along the cut, a fifth of the channel's height (interFoam: of its length)
PERIODIC_SHIFT = 0.2


def graded_channel(types, edges):
    """the fixture's channel (fixtures.block_mesh) with edgeGrading `edges` (12 ratios in blockMesh's edge order: x-edges
    0-1 3-2 7-6 4-5, y-edges 0-3 1-2 5-6 4-7, z-edges) in place of its uniform grading"""
    text = fixtures.block_mesh(types)
    old = 'simpleGrading (1 1 1)'
    if text.count(old) != 1:
        raise SystemExit('rows_coupled: the fixture channel no longer carries `%s`' % old)
    return text.replace(old, 'edgeGrading (%s)' % ' '.join('%r' % g for g in edges))


def with_types(types, wrong_types):
    out = dict(types)
    out.update(wrong_types)
    return out


def values(base, patch, typ):
    """every field on the patch the constraint type, with its internal value (a coupled field constructed without one
    evaluates at construction, cyclicACMIFvPatchField.C)"""
    return [(f, patch, 'type %s; value %s;' % (typ, base[f]['internal'])) for f in base]


# ---------------------------------------------------------------------------------------------------------------------
# cyclicAMI: a translational pair on differently faceted sides

def ami_cut_mesh(coupled):
    """the channel cut at x = 1 into blocks of 16 and 12 cells across, the cut an untransformed cyclicAMI pair (`transform
    noOrdering`, as the tutorials write one: without it the boundary file says `unknown`, which brae's interFoam refuses,
    cyclic_ami_cpp.cu:68-75), or two plain patches (the wrong form)"""
    ta = 'cyclicAMI; neighbourPatch ami_b; transform noOrdering' if coupled else 'patch'
    tb = 'cyclicAMI; neighbourPatch ami_a; transform noOrdering' if coupled else 'patch'
    return two_blocks(channel_patches({}, 'x') + [('ami_a', ta, ['a_xmax']), ('ami_b', tb, ['b_xmin'])], 'x')


def b_cyclic_ami(fx, base):
    """the walls made a translational cyclicAMI pair, the top's x-edges graded 2 and the bottom's uniform, so each face
    of the pair reads two or three of the other's through the AMI's weights; an inlet profile periodic over the height
    whose shear crosses the pair (interFoam: the channel cut at x = 1 into blocks of 16 and 12 cells across, the cut an
    untransformed pair -- its device loop refuses a transformed one by name, cyclic_ami_cpp.cu:72 -- and a dam break
    whose collapse crosses it). Wrong: the pair cut, each side a slip"""
    typ = 'cyclicAMI'
    if fx['fluid'] == 'twoPhase':
        e = values(base, 'ami_a', typ) + values(base, 'ami_b', typ)
        # outlet U zeroGradient: inletOutlet here amplifies 1e-12 to 2e-4 in OpenFOAM itself
        e += [('U', 'outlet', 'type zeroGradient;')]
        w = rows.open_patch(base, fx, 'ami_a', 'type slip;') + rows.open_patch(base, fx, 'ami_b', 'type slip;')
        arm = rows.arm('U_pair', 'U', 'ami_a', e, w)
        arm['system'] = {'blockMeshDict': ami_cut_mesh(True)}
        arm['wrong_system'] = {'blockMeshDict': ami_cut_mesh(False)}
        arm['internal'] = {'U': 'uniform (0 0 0)'}
        return [arm], {'set_box': (-1, -1, 1.0, 0.6 * fixtures.H)}
    a, b2 = 'top', 'bottom'
    sep = (0.0, -fixtures.H, 0.0)
    edges = (1, GRADING, GRADING, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    e = rows.constraint(base, a, typ) + rows.constraint(base, b2, typ)
    w = rows.open_patch(base, fx, a, 'type slip;') + rows.open_patch(base, fx, b2, 'type slip;')
    vec = lambda v: '(%r %r %r)' % v
    types = {a: '%s; neighbourPatch %s; transform translational; separationVector %s' % (typ, b2, vec(sep)),
             b2: '%s; neighbourPatch %s; transform translational; separationVector %s'
                 % (typ, a, vec(tuple(-x for x in sep)))}
    wrong_types = {a: 'patch', b2: 'patch'}
    e += [('U', 'inlet', rows.sin_profile(rows.u_speed(fx)))]
    arm = rows.arm('U_pair', 'U', a, e, w, types, wrong_types)
    arm['system'] = {'blockMeshDict': graded_channel(types, edges)}
    arm['wrong_system'] = {'blockMeshDict': graded_channel(with_types(types, wrong_types), edges)}
    return [arm]


# ---------------------------------------------------------------------------------------------------------------------
# the channel cut in two blocks

def two_blocks(patches, cut='x', n_a=16, n_b=12, shift=0.0):
    """the channel cut in two blocks, at x = 1 (cut 'x': block a upstream with n_a cells across the height, b downstream
    with n_b) or at y = H/2 (cut 'y': block a below with n_a cells along the length, b above with n_b), the cut's two
    sides separate faces (their own vertices); block a shifted by `shift` along the cut (y, or x). `patches`: [(name, type
    with its keywords, [face keys])] in the boundary's order, the keys the faces' names below"""
    L, H, D = fixtures.L, fixtures.H, fixtures.D
    if cut == 'x':
        xm = L / 2
        boxes = [(0.0, xm, shift, H + shift), (xm, L, 0.0, H)]
        cells = ['(%d %d 1)' % (fixtures.NX // 2, n_a), '(%d %d 1)' % (fixtures.NX // 2, n_b)]
    else:
        ym = H / 2
        boxes = [(shift, L + shift, 0.0, ym), (0.0, L, ym, H)]
        cells = ['(%d %d 1)' % (n_a, fixtures.NY // 2), '(%d %d 1)' % (n_b, fixtures.NY // 2)]
    # block k's vertices 8k..8k+7, numbered as the fixture's single block numbers its own: 0-3 at z = 0, 4-7 at z = D
    pts = []
    for x0, x1, y0, y1 in boxes:
        for z in (0.0, D):
            pts += [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
    v = lambda k, i: 8 * k + i
    face = lambda k, a, b, c, d: '(%d %d %d %d)' % (v(k, a), v(k, b), v(k, c), v(k, d))
    # each block's faces as the fixture's are written (fixtures.block_mesh), outward
    faces = {}
    for k, tag in ((0, 'a'), (1, 'b')):
        faces[tag + '_xmin'] = face(k, 0, 4, 7, 3)
        faces[tag + '_xmax'] = face(k, 1, 2, 6, 5)
        faces[tag + '_ymax'] = face(k, 3, 7, 6, 2)
        faces[tag + '_ymin'] = face(k, 0, 1, 5, 4)
        faces[tag + '_z'] = face(k, 0, 3, 2, 1) + ' ' + face(k, 4, 5, 6, 7)
    blocks = ''.join('    hex (%d %d %d %d %d %d %d %d) %s simpleGrading (1 1 1)\n'
                     % (tuple(v(k, i) for i in range(8)) + (cells[k],)) for k in (0, 1))
    bnd = ''
    for name, typ, keys in patches:
        bnd += '    %s\n    {\n        type %s;\n        faces ( %s );\n    }\n' % (
            name, typ, ' '.join(faces[k] for k in keys))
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
""" % ('\n'.join('    (%r %r %r)' % p for p in pts), blocks, bnd)


def channel_patches(types, cut):
    """the fixture's own patches on the two blocks, with the fixture's (or the arm's) types"""
    t = {'inlet': 'patch', 'outlet': 'patch', 'top': 'wall', 'bottom': 'wall', 'frontAndBack': 'empty'}
    t.update(types)
    if cut == 'x':
        keys = {'inlet': ['a_xmin'], 'outlet': ['b_xmax'], 'top': ['a_ymax', 'b_ymax'], 'bottom': ['a_ymin', 'b_ymin']}
    else:
        keys = {'inlet': ['a_xmin', 'b_xmin'], 'outlet': ['a_xmax', 'b_xmax'], 'top': ['b_ymax'], 'bottom': ['a_ymin']}
    keys['frontAndBack'] = ['a_z', 'b_z']
    return [(name, t[name], keys[name]) for name in ('inlet', 'outlet', 'top', 'bottom', 'frontAndBack')]


# ---------------------------------------------------------------------------------------------------------------------
# cyclicACMI: a perforated plate across the channel

def acmi_mesh(scale, cut='x', n_b=12):
    """the cut a cyclicACMI pair, each side's non-overlap patch a wall on the same faces, listed after its coupled patch
    (OpenFOAM refuses the other order: cyclicACMIPolyPatch::nonOverlapPatchID, cyclicACMIPolyPatch.C:860-870), as
    oscillatingInletACMI2D's blockMeshDict lists them; `scale` on the owner (the lower index: the slave's is ignored,
    cyclicACMIPolyPatch.C:836-845), or none; n_b the downstream block's cells across (16: the two sides coincide)"""
    sc = '; scale constant %r' % scale if scale is not None else ''
    a_side, b_side = ('a_xmax', 'b_xmin') if cut == 'x' else ('a_ymax', 'b_ymin')
    return two_blocks(channel_patches({}, cut) + [
        ('acmi_a', 'cyclicACMI; neighbourPatch acmi_b; nonOverlapPatch acmi_a_wall%s' % sc, [a_side]),
        ('acmi_a_wall', 'wall', [a_side]),
        ('acmi_b', 'cyclicACMI; neighbourPatch acmi_a; nonOverlapPatch acmi_b_wall', [b_side]),
        ('acmi_b_wall', 'wall', [b_side]),
    ], cut, n_b=n_b)


def b_cyclic_acmi(fx, base):
    """the channel cut at x = 1 into blocks of 16 and 12 cells across, the cut a cyclicACMI pair whose owner's scale 0.6
    leaves 60 % of every face coupled and 40 % a wall (the non-overlap patches): a perforated plate the flow crosses,
    on non-conformal sides (interFoam: on coincident sides, 16 cells each, and a dam break whose collapse crosses the
    plate -- its loops couple a coincident pair only and refuse any other by name, cyclic_acmi_cpp.cu:190-198). Wrong:
    the scale left out, every face wholly coupled and the non-overlap patches at no area"""
    e = []
    for side in ('acmi_a', 'acmi_b'):
        # with a value: the coupled patch comes before its non-overlap patch, so a field's coupled patch cannot
        # evaluate at construction (cyclicACMIFvPatchField.C, the check before its evaluate)
        e += values(base, side, 'cyclicACMI')
        e += rows.wall_entries(base, side + '_wall')
    a = rows.arm('U_plate', 'U', 'acmi_a', e, [])
    if fx['fluid'] == 'twoPhase':
        a['system'] = {'blockMeshDict': acmi_mesh(ACMI_SCALE, n_b=16)}
        a['wrong_system'] = {'blockMeshDict': acmi_mesh(None, n_b=16)}
        a['internal'] = {'U': 'uniform (0 0 0)'}
        return [a], {'set_box': (-1, -1, 1.0, 0.6 * fixtures.H)}
    a['system'] = {'blockMeshDict': acmi_mesh(ACMI_SCALE)}
    a['wrong_system'] = {'blockMeshDict': acmi_mesh(None)}
    return [a]


# ---------------------------------------------------------------------------------------------------------------------
# cyclicPeriodicAMI: two blocks of one periodic channel, offset along their cut

# the wrong form's AMI: a face whose overlap as the sides sit covers less than this takes its own side's value
# (AMIInterpolation's lowWeightCorrection, read from the patch's dictionary, AMIInterpolation.C:562-564)
LOW_WEIGHT = 0.2
# rhoSimpleFoam's: every face short of full overlap takes its own side's value. With 0.2 the faces covered in part read a
# neighbour value scaled by their coverage (requireMatch false leaves the weights unnormalised, AMIInterpolation.C:184-206),
# T among them, and OpenFOAM's run went to a negative temperature at its second iteration (shift 0.2 and 0.05 alike,
# measured 2026-12-15)
LOW_WEIGHT_COMPRESSIBLE = 0.999


def periodic_mesh(cut, periodic=True, low_weight=LOW_WEIGHT):
    """the channel periodic across its height (cut 'x': the walls a cyclic pair) or along its length (cut 'y': the ends),
    cut in two blocks, the first shifted along the cut; the cut a cyclicPeriodicAMI pair whose periodicPatch is that
    cyclic, or (periodic False, the wrong form) a plain cyclicAMI pair, the period's transform left out: each side
    couples only where the other overlaps it as they sit, requireMatch false so OpenFOAM accepts the uncovered faces
    (AMIInterpolation.C:562) and lowWeightCorrection giving those their own side's value. (maxIter 0 on the periodic pair
    leaves the uncovered faces' weights at zero, so the face value reads 0: p and T there are 0, and interFoam and
    rhoSimpleFoam diverged, measured 2026-12-14.)"""
    if cut == 'x':
        shift = PERIODIC_SHIFT * fixtures.H
        per = {'top': 'cyclic; neighbourPatch bottom', 'bottom': 'cyclic; neighbourPatch top'}
        sides, period = ('a_xmax', 'b_xmin'), 'top'
    else:
        shift = PERIODIC_SHIFT * fixtures.L
        per = {'inlet': 'cyclic; neighbourPatch outlet', 'outlet': 'cyclic; neighbourPatch inlet'}
        sides, period = ('a_ymax', 'b_ymin'), 'inlet'
    if periodic:
        pair = lambda nbr: 'cyclicPeriodicAMI; inGroups 1(cyclicAMI); neighbourPatch %s; periodicPatch %s' % (nbr, period)
    else:
        pair = lambda nbr: 'cyclicAMI; neighbourPatch %s; requireMatch false; lowWeightCorrection %r' % (nbr, low_weight)
    return two_blocks(channel_patches(per, cut) + [
        ('ami_a', pair('ami_b'), [sides[0]]),
        ('ami_b', pair('ami_a'), [sides[1]]),
    ], cut, shift=shift)


def b_cyclic_periodic_ami(fx, base):
    """the channel periodic across its height (the walls a cyclic pair) and cut at x = 1 into blocks of 16 and 12 cells
    across, the upstream block shifted a fifth of the height along the cut: the cut a cyclicPeriodicAMI pair, each side
    covered by the other only in part as they sit and wholly with the cyclic's period applied (resetAMI's tiling); an
    inlet profile periodic over the height whose shear crosses both (interFoam: the ends the cyclic pair, the cut
    horizontal at half the height and the lower block shifted a fifth of the length, a dam break whose collapse
    crosses it). Wrong: the transform left out, a plain cyclicAMI pair coupled only where the sides overlap as they sit"""
    cut = 'y' if fx['fluid'] == 'twoPhase' else 'x'
    period = ('inlet', 'outlet') if cut == 'y' else ('top', 'bottom')
    e = rows.constraint(base, period[0], 'cyclic') + rows.constraint(base, period[1], 'cyclic')
    # a cyclicPeriodicAMI patch's fields are cyclicAMI's (OpenFOAM has no fvPatchField of the polyPatch's own name;
    # oscillatingInletPeriodicAMI2D puts the patch in the cyclicAMI group, and setConstraintTypes' cyclicAMI entry)
    e += values(base, 'ami_a', 'cyclicAMI') + values(base, 'ami_b', 'cyclicAMI')
    if cut == 'x':
        e += [('U', 'inlet', rows.sin_profile(rows.u_speed(fx)))]
    a = rows.arm('U_cut', 'U', 'ami_a', e, [])
    a['system'] = {'blockMeshDict': periodic_mesh(cut)}
    low = LOW_WEIGHT_COMPRESSIBLE if fx['fluid'] == 'compressible' else LOW_WEIGHT
    a['wrong_system'] = {'blockMeshDict': periodic_mesh(cut, periodic=False, low_weight=low)}
    if cut == 'y':
        a['internal'] = {'U': 'uniform (0 0 0)'}
        # p_rgh by PBiCGStab and pcorr by GAMG, in both forms: the pair's coupling is not symmetric (each side's weights
        # are its own), and OpenFOAM's PCG on the fixture's entry diverged on it at the first step (5000 iterations,
        # residual 0.22 -> 4.6, Courant 9.1e5), where PBiCGStab, preconditioned DIC as OpenFOAM takes a symmetric matrix's,
        # ran the 20 steps (measured 2026-12-15, OpenFOAM v2412 serial). pcorr by GAMG, which brae's CorrectPhi takes
        # (it refuses PBiCGStab there by name). brae's pressure is its AMG-PCG whatever the entry names.
        sol = fixtures.solution(fx, None)
        swaps = (('"pcorr.*" { solver PCG; preconditioner DIC;', '"pcorr.*" { solver GAMG; smoother GaussSeidel;'),
                 ('p_rgh { solver PCG; preconditioner DIC;', 'p_rgh { solver PBiCGStab; preconditioner DIC;'))
        for old, new in swaps:
            if sol.count(old) != 1:
                raise SystemExit('rows_coupled: the twoPhase fixture no longer carries `%s`' % old)
            sol = sol.replace(old, new)
        a['system']['fvSolution'] = sol
        a['wrong_system']['fvSolution'] = sol
        return [a], {'set_box': (-1, -1, 1.0, 0.6 * fixtures.H)}
    return [a]


TYPES = {
    'cyclicAMI': ('lam', b_cyclic_ami, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'cyclicACMI': ('lam', b_cyclic_acmi, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'cyclicPeriodicAMI': ('lam', b_cyclic_periodic_ami, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                          False),
}
