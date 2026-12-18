"""The AMI's own keys on a cyclicAMI, cyclicACMI or cyclicPeriodicAMI pair (Phase 3, unit AMI): the keys a pair's
polyMesh/boundary entry carries for its AMIInterpolation, beyond the pair itself. rows.py reads TYPES here (unit_types).

THE KEYS, as OpenFOAM v2412 reads them (src/meshTools/AMIInterpolation/...):
  AMIMethod                  cyclicAMIPolyPatch.C:673 (default faceAreaWeightAMI; partialFaceAreaWeightAMI is its
                             alias, faceAreaWeightAMI.C:42-50)
  flipNormals, reverseTarget cyclicAMIPolyPatch.C:675 passes flipNormals as reverseTarget's default,
                             AMIInterpolation.C:563 reads reverseTarget over it
  requireMatch               AMIInterpolation.C:562 (default true; a cyclicACMI and a cyclicPeriodicAMI set it false
                             whatever the entry says, cyclicACMIPolyPatch.C:641, cyclicPeriodicAMIPolyPatch.C:587)
  lowWeightCorrection        AMIInterpolation.C:564 (default -1, off)
  maxDistance2, minCosAngle, triMode, areaNormalisationMode
                             advancingFrontAMI.C:496-523 (used at .C:138-165 and in the triangulation)
  restartUncoveredSourceFace faceAreaWeightAMI.C:599 (default true; written back only when true, .C:826-833)
  surface                    cyclicAMIPolyPatch.C:678, 338-365 (a projection surface; none by default)
  rotationAngle              cyclicAMIPolyPatch.C:704-714 (read on a rotational pair only)
  createAMIFaces             cyclicAMIPolyPatch.C:680, 749-754 (srcSize, tgtSize, moveFaceCentres with it)

brae's AMI is faceAreaWeightAMI with every one of these at its default. Its mesh reader skipped them, so a case that set
one ran on that default AMI and said nothing. MEASURED on the release build (Arrhenius job 6892223, the arms of this row
with the key in the mesher's dictionary and its wrong form without it): OpenFOAM with the key against OpenFOAM without,
and brae with the key against OpenFOAM without, in simpleFoam / pimpleFoam / rhoSimpleFoam / rhoCentralFoam:
  AMIMethod nearestFaceAMI   OpenFOAM moved 3.5e-01 / 1.2e-01 / 7.6e-04 / 6.5e-02; brae 2.7e-11 / 2.5e-11 / 3.1e-13 /
                             2.5e-13 from OpenFOAM without it
  requireMatch false         9.9e-01 / 9.9e-01 / OpenFOAM's run failed / 9.0e-02; brae as above
  lowWeightCorrection 0.7    3.3e-01 / 3.4e-01 / 3.4e-04 / 4.1e-02; brae as above
  reverseTarget true         OpenFOAM's run failed or went to a non-finite field on every solver; brae as above
  surface (a cylinder)       7.0e-03 / 1.8e-03 / 8.2e-06 / 1.2e-03; brae as above
  createAMIFaces true        0 on every solver (a static mesh, the patches' own sizes): the faces are made by a
                             topology change (cyclicAMIPolyPatchTopologyChange.C), which a static mesh never runs
The others do not move OpenFOAM on a flat interface (the normal distance between the sides' faces is zero, their normals
parallel, their quads planar; restartUncoveredSourceFace acts only where the advancing front leaves a face uncovered;
rotationAngle on a rotational pair, which no fixture here has), and on the release brae ran each to the end.

Now every one is refused at the mesh read by name (PrimitiveMesh::readBoundary, refuseUnhonouredAmiKeys) at any value but
its default, on every solver: this row's REFUSAL arms. Its control arm, `defaults`, writes every key at its default
into the boundary file (the alias partialFaceAreaWeightAMI, flipNormals true overruled by reverseTarget false, the
createAMIFaces sizes without it, a rotationAngle on an untransformed pair, an empty surface) and gates brae against
OpenFOAM on it, the wrong form AMIMethod nearestFaceAMI.

THE MESH. rows_coupled's cut (the channel cut at x = 1 into blocks of 16 and 12 cells across, the cut an untransformed
cyclicAMI pair, the flow crossing it from inlet to outlet), the upstream block raised by half its cell height (SHIFT),
so the pair's two end faces are covered in part: ami_a's top face half, ami_b's bottom face 0.625. Every face keeps an
overlap, so OpenFOAM's default (requireMatch true) runs it. The cyclicACMI and cyclicPeriodicAMI arms take rows_coupled's
own meshes.
"""
import re

import fixtures
import rows
import rows_coupled

# the upstream block's rise along the cut: half a cell of its 16 across the height
SHIFT = 0.5 * fixtures.H / 16
# a low-weight threshold above both partly covered faces' coverage (0.5 and 0.625)
LOW_WEIGHT = 0.7


def cut_mesh(extra):
    """the shifted cut, each half of the pair `cyclicAMI` with `extra` (keys, '' for none) after its neighbour"""
    tail = ('; ' + extra) if extra else ''
    ta = 'cyclicAMI; neighbourPatch ami_b; transform noOrdering%s' % tail
    tb = 'cyclicAMI; neighbourPatch ami_a; transform noOrdering%s' % tail
    return rows_coupled.two_blocks(rows_coupled.channel_patches({}, 'x')
                                   + [('ami_a', ta, ['a_xmax']), ('ami_b', tb, ['b_xmin'])], 'x', shift=SHIFT)


def set_keys(patches, keys):
    """a boundary-file edit: on each of `patches`, every (key, value) of `keys` set, the entry's own replaced where it
    has one and the key put first in the entry where it has none (before the type: the reader judges the keys once the
    entry is read)"""
    def edit(text):
        for patch in patches:
            m = re.search(r'\n(\s*)%s\s*\n\s*\{(.*?)\n\s*\}' % re.escape(patch), text, re.S)
            if not m:
                raise SystemExit('rows_ami: no entry for %s in the boundary file' % patch)
            body = m.group(2)
            for key, value in keys:
                # a dictionary value takes no `;` after its brace, as OpenFOAM writes one (dictionary::writeEntry)
                end = '' if value.startswith('{') else ';'
                line = re.compile(r'\n(\s*)%s\s[^;{]*;' % re.escape(key))
                if line.search(body):
                    body = line.sub(lambda x: '\n%s%s %s%s' % (x.group(1), key, value, end), body, count=1)
                else:
                    body = '\n        %s %s%s' % (key, value, end) + body
            text = text[:m.start(2)] + body + text[m.end(2):]
        return text
    return edit


def values(base):
    return rows_coupled.values(base, 'ami_a', 'cyclicAMI') + rows_coupled.values(base, 'ami_b', 'cyclicAMI')


def refusal(base, name, keys, patch='ami_a', typ='cyclicAMI', arm=None, edit=None):
    """a REFUSAL arm: `keys` set on both halves of the pair after meshing; brae must stop at the mesh read naming the
    first one it judges (the first key of `keys` that is not at its default)"""
    if arm is None:
        arm = rows.arm(name, 'U', patch, values(base), [])
        arm['system'] = {'blockMeshDict': cut_mesh('')}
    arm['name'] = name
    nbr = {'ami_a': 'ami_b', 'acmi_a': 'acmi_b'}[patch]
    arm['boundary_edit'] = edit or set_keys((patch, nbr), keys)
    key, value = keys[-1]
    arm['refused'] = r"AMI patch '%s' \(%s\) sets `%s %s`" % (patch, typ, re.escape(key), re.escape(value))
    return arm


# every key at its default, as a case may write it (the control arm): each passes the reader and changes nothing
DEFAULTS = (
    ('AMIMethod', 'partialFaceAreaWeightAMI'),
    ('requireMatch', 'true'),
    ('flipNormals', 'true'),
    ('reverseTarget', 'false'),
    ('lowWeightCorrection', '-1'),
    ('maxDistance2', '-1'),
    ('minCosAngle', '-1'),
    ('triMode', 'mesh'),
    ('areaNormalisationMode', 'project'),
    ('restartUncoveredSourceFace', 'true'),
    ('surface', '{ type none; }'),
    ('createAMIFaces', 'false'),
    ('srcSize', '99'),
    ('tgtSize', '99'),
    ('moveFaceCentres', 'false'),
    ('rotationAngle', '30'),
)


def b_ami_keys(fx, base):
    """the shifted cut, a cyclicAMI pair the flow crosses, its two end faces covered in part: a REFUSAL arm per AMI key
    at a value other than OpenFOAM's default (brae must stop at the mesh read and name it), a cyclicACMI's and a
    cyclicPeriodicAMI's pair refusing theirs too, and the control arm `defaults` (every key at its default, gated against
    OpenFOAM; wrong: AMIMethod nearestFaceAMI). interFoam: the refusal arms only (its own check of the entry,
    cyclic_ami_cpp.cu, names any key it does not read, a default one included)"""
    arms = [
        refusal(base, 'AMIMethod', (('AMIMethod', 'nearestFaceAMI'),)),
        refusal(base, 'requireMatch', (('requireMatch', 'false'),)),
        refusal(base, 'lowWeightCorrection', (('lowWeightCorrection', repr(LOW_WEIGHT)),)),
        refusal(base, 'reverseTarget', (('reverseTarget', 'true'),)),
        # flipNormals is reverseTarget's default: alone it reverses the target
        refusal(base, 'flipNormals', (('flipNormals', 'true'),)),
        refusal(base, 'maxDistance2', (('maxDistance2', '1e-06'),)),
        refusal(base, 'minCosAngle', (('minCosAngle', '0.5'),)),
        refusal(base, 'triMode', (('triMode', 'fan'),)),
        refusal(base, 'areaNormalisationMode', (('areaNormalisationMode', 'mag'),)),
        refusal(base, 'restartUncoveredSourceFace', (('restartUncoveredSourceFace', 'false'),)),
        refusal(base, 'surface', (('surface', '{ type searchableCylinder; point1 (0.5 0.25 -1); point2 (0.5 0.25 1); '
                                              'radius 0.5; }'),)),
        refusal(base, 'createAMIFaces', (('createAMIFaces', 'true'), ('srcSize', '16'), ('tgtSize', '12'))),
    ]
    # the surface refused by its type
    arms[10]['refused'] = r"AMI patch 'ami_a' \(cyclicAMI\) sets `surface searchableCylinder`"
    # createAMIFaces is the key refused, its sizes beside it
    arms[11]['refused'] = r"AMI patch 'ami_a' \(cyclicAMI\) sets `createAMIFaces true`"
    # a rotational pair's own angle: the pair made rotational about the z axis through the cut's centre
    rot = set_keys(('ami_a', 'ami_b'), (('transform', 'rotational'), ('rotationAxis', '(0 0 1)'),
                                        ('rotationCentre', '(1 0.25 0)'), ('rotationAngle', '30')))
    arms.append(refusal(base, 'rotationAngle', (('rotationAngle', '30'),), edit=rot))
    # the other AMI pairs: a cyclicACMI's method, a cyclicPeriodicAMI's low-weight correction
    built = rows_coupled.b_cyclic_acmi(fx, base)
    acmi = (built[0] if isinstance(built, tuple) else built)[0]
    arms.append(refusal(base, 'cyclicACMI_AMIMethod', (('AMIMethod', 'nearestFaceAMI'),), patch='acmi_a',
                        typ='cyclicACMI', arm=acmi))
    built = rows_coupled.b_cyclic_periodic_ami(fx, base)
    per = (built[0] if isinstance(built, tuple) else built)[0]
    arms.append(refusal(base, 'cyclicPeriodicAMI_lowWeightCorrection', (('lowWeightCorrection', '0.2'),),
                        typ='cyclicPeriodicAMI', arm=per))
    if fx['fluid'] == 'twoPhase':
        for a in arms:
            a['internal'] = {'U': 'uniform (0 0 0)'}
        return arms, {'set_box': (-1, -1, 1.0, 0.6 * fixtures.H)}
    control = rows.arm('defaults', 'U', 'ami_a', values(base), [])
    control['system'] = {'blockMeshDict': cut_mesh('')}
    control['boundary_edit'] = set_keys(('ami_a', 'ami_b'), DEFAULTS)
    control['wrong_system'] = {'blockMeshDict': cut_mesh('AMIMethod nearestFaceAMI')}
    return arms + [control]


TYPES = {
    'cyclicAMI-amiKeys': ('lam', b_ami_keys, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
}
