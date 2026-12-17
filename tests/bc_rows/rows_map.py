"""The mapped conditions of units U04 and MAP2 (Phase 2). rows.py reads TYPES here (unit_types); timeVaryingMappedFixedValue's
row is rows.py's own, its variants' row this file's.

THE MESHES. Every arm samples the channel itself (sampleRegion the mesh's own, region0): a recycled inlet. The inlet is
made a mappedPatch through the row's patch_types (fixtures.block_mesh writes the keywords after the type), or stays a
plain patch where the condition carries its own mappedPatchBase (mappedField, mappedMixedField). Two samplings, as
OpenFOAM's tutorials use them (cited from src/meshTools/mappedPatches/mappedPolyPatch/mappedPatchBase.C, v2412):
  nearestCell       each inlet face's centre plus `offset` (0.525 0 0), which lies inside the column of cells between
                    x = 0.5 and 0.55 (never on a face, where the cell tree's traversal order would choose), and the cell
                    holding it (:309-349) -- pisoFoam/LES/pitzDailyMapped's inlet;
  nearestPatchFace  each inlet face's centre plus `offset` (2 0 0), the channel's length, which is the centre of the
                    outlet face opposite (:380-449), so every inlet face reads one outlet face exactly.
The wrong form keeps the mesh and replaces the condition only: a fixedValue at the fixture's inlet value where the
condition samples, and the nearest sibling where one exists (mapped for the conditions that add to it).

The field is U on the inlet (T for the heat-addition form): every fixture has it, the solvers' momentum assembly is where
each condition's updateCoeffs first runs, and a wall layer develops at the sampled column within the run, so a sampled
profile differs from the uniform inflow.
"""
import fixtures
import rows

# the sampled column: the cells between x = 0.5 and 0.55
OFFSET_CELL = 0.525


def cell_patch():
    return 'mappedPatch; sampleMode nearestCell; offset (%r 0 0)' % OFFSET_CELL


def face_patch():
    return 'mappedPatch; sampleMode nearestPatchFace; samplePatch outlet; offset (%r 0 0)' % fixtures.L


def fixed(u):
    return 'type fixedValue; value uniform (%r 0 0);' % u


# THE interpolationScheme ARMS (unit MAPI). mappedPatchFieldBase.C:384-387 reads the scheme under nearestCell, :637-683
# evaluates interpolation<Type>::New(scheme, U).interpolate(samplePoint, cell) at each face's sample point; `cell` (:684-687)
# is the cell's value, every arm above. The sample point here is inside the column of cells between x = 0.5 and 0.55, off
# its cell centres (at the centre the cell-point schemes return the cell's value): 0.002 downstream of the column's centre
# and 0.01 below the row's, inside the pyramid of each cell's lower face (0.01/0.015625 of the half height against
# 0.002/0.025 of the half length), off the face's diagonal (0.002 at z = 0), so the tets read only that face's points and
# the bottom row's reach the bottom wall, noSlip in every fixture. Each face samples its own row's cell (16 faces, 16
# rows). Every scheme a nearestCell patch can name in these solvers (interpolationNew.C's table): cellPoint,
# cellPointFace and pointMVC each a formula; cellPointWallModified is cellPoint at facei -1 (cellPointWeightWallModified.C
# :56-76 modifies only a face's weights); cellPatchConstrained is the cell's value at facei -1
# (interpolationCellPatchConstrained.C:53-65), so its wrong form is cellPoint, not cell. Wrong for the rest: cell, the
# same sample cells. pointMVC reads all of a cell's points, the top row's on the top: interFoam's top is
# pressureInletOutletVelocity, after the inlet in the boundary, whose value the inlet's update reads is its stored one at
# the assembly and, at a corrector, the value pEqn.H:58's assignment has just left through its operator=
# (pressureInletOutletVelocityFvPatchVectorField.C:205-213) with the valueFraction of its last updateCoeffs (unit MAPV,
# inter_mapped_cpp.cuh resolveStencilFaces); the top's three faces around the column carry the top row's points' values.
# interFoam's pointMVC arms (unit MAPV, local serial v2412, 2026-12-17): PREMISE against cell 8.394e-02 (U inlet) on
# mapped and mappedField, 1.796e-01 on mappedFixedPushedInternalValue; against cellPoint, the nearby scheme, 1.979e-02 and
# 4.457e-02; NOISE (U's internal value moved by 1e-12) 8.803e-13 and 1.553e-12. GATE 2.008e-10, 2.008e-10 and 1.064e-09
# (U outlet; job 6845244). FAIL-PROOFS (jobs 6845246, 6845245): BRAE_CONTROL_MAPPED_INTERP_CELL=1 (every scheme the cell's
# value) 8.394e-02, 8.394e-02, 1.796e-01 (U inlet); BRAE_CONTROL_MAPPED_SAMPLED_STORED=1 (a corrector reads the top's
# stored value, not the assignment's) 4.229e-05, 4.229e-05 (U inlet), 2.204e-04 (U top), the cellPoint arms, whose tets
# stay off the top, green under it.
# PREMISE (OpenFOAM with the scheme against its wrong form) / NOISE (OpenFOAM against itself, U's internal value moved by
# 1e-12), local serial v2412 at this offset: simpleFoam cellPoint 1.474e+00/1.983e-13, cellPointFace 1.475e+00/1.874e-13,
# pointMVC 1.347e+00/1.357e-13, cellPointWallModified 1.474e+00 (OpenFOAM's run identical to cellPoint's, 0),
# cellPatchConstrained 2.975e+00 (identical to cell's, 0); interFoam cellPoint 6.549e-02/8.330e-13, cellPointFace
# 6.575e-02/8.428e-13, cellPointWallModified 6.549e-02, cellPatchConstrained 6.567e-02. The schemes against each other
# (what a gate at 1e-8 tells apart besides the control): cellPoint/cellPointFace 9.364e-04 simpleFoam, 2.066e-03
# interFoam; cellPoint/pointMVC 2.904e-01 simpleFoam. The other solvers' premises are the gate's own (row_gate PREMISE).
# A first offset, (0.51 0.005 0), in the upstream face's pyramid, put every top-row tet on a top point: refused on
# interFoam (job 6844717), green elsewhere
OFFSET_INTERP = (0.527, -0.01)
INTERP_SCHEMES = ('cellPoint', 'cellPointFace', 'pointMVC', 'cellPointWallModified', 'cellPatchConstrained')


def interp_patch():
    return 'mappedPatch; sampleMode nearestCell; offset (%r %r 0)' % OFFSET_INTERP


def interp_arms(fx, head, patch_type):
    """the interpolationScheme arms of one condition: `head` the entry up to the scheme, `patch_type` the inlet's mesh type
    (None where the condition carries its own sampling), the inflow's mean held by setAverage as U_inlet holds it"""
    u = rows.u_speed(fx)
    tail = 'setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (u, u)
    pt = {'inlet': patch_type} if patch_type else None
    arms = []
    for scheme in INTERP_SCHEMES:
        wrong = 'cellPoint' if scheme == 'cellPatchConstrained' else 'cell'
        arms.append(rows.arm('U_inlet_' + scheme, 'U', 'inlet',
                             [('U', 'inlet', head + 'interpolationScheme %s; ' % scheme + tail)],
                             [('U', 'inlet', head + 'interpolationScheme %s; ' % wrong + tail)], pt))
    return arms


def b_mapped(fx, base):
    """U on the inlet, a nearestCell mappedPatch: each face the velocity of the cell a quarter of the channel down
    (mappedFixedValueFvPatchField.C:114-135, mappedPatchFieldBase.C:630-694), scaled to the inflow's mean (setAverage,
    :788-802), as pitzDailyMapped's inlet. Wrong: fixedValue at the inflow, the sample never taken"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mapped; interpolationScheme cell; setAverage true; average (%r 0 0); value uniform (%r 0 0);'
                        % (u, u))]
    # ...and sampling by nearestPatchFace (mappedPatchFieldBase.C:696-724): each inlet face the outlet face opposite's
    # value. Wrong: fixedValue at the inflow. PREMISE/NOISE (as set_average_arms): 2.255e-01/1.6e-12 simpleFoam,
    # 3.354e-02/1.8e-12 pimpleFoam, 4.538e-02/1.8e-12 rhoSimpleFoam, 7.575e-01/1.4e-12 interFoam, 2.914e-01/1.0e-12
    # rhoCentralFoam
    ef = [('U', 'inlet', 'type mapped; value uniform (%r 0 0);' % u)]
    return [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', fixed(u))], {'inlet': cell_patch()}),
            rows.arm('U_inlet_face', 'U', 'inlet', ef, [('U', 'inlet', fixed(u))], {'inlet': face_patch()})] \
        + set_average_arms(fx, 'type mapped; interpolationScheme cell; ', cell_patch(), shift=True) \
        + interp_arms(fx, 'type mapped; ', interp_patch())


def set_average_arms(fx, head, patch_type, shift=False):
    """setAverage (mappedPatchFieldBase.C:357-358 reads it, .C:788-802 applies it to the sampled values): an average
    below the sampled one, which takes the scaling (|averagePsi| > 0.5 |average|, .C:793-796), and with `shift` one
    more than twice the sampled one, which takes the shift (.C:797-800). Wrong: the same entry without it, the
    sampled values as they are. Measured (local OpenFOAM v2412, 2026-12-16; PREMISE wrong vs right, NOISE the
    internal U moved by 1e-12 relative, at the row's last step): scaling on mapped 1.731e-01/4.8e-13 simpleFoam,
    1.564e-01/1.1e-12 pimpleFoam, 1.444e-01/1.7e-13 rhoSimpleFoam, 2.281e-01/5.8e-13 interFoam, 6.692e-02/8.0e-13
    rhoCentralFoam (mappedField the same figures); shift 7.338e-01/1.4e-13, 6.953e-01/1.7e-12, 5.990e-01/4.6e-14,
    5.712e-01/4.9e-13; mappedFixedPushedInternalValue's scaling 1.759e-01, 1.581e-01, 1.442e-01, 3.635e-01, 6.651e-02,
    noise at most 2.1e-12 (pimpleFoam 8.5e-13 and rhoSimpleFoam 6.6e-13 measured again 2026-12-17, when the arm came back
    on those two: b_mapped_fixed_pushed)"""
    u = rows.u_speed(fx)
    tail = 'value uniform (%r 0 0);' % u
    off = [('U', 'inlet', head + tail)]
    pt = {'inlet': patch_type} if patch_type else None
    arms = [rows.arm('U_inlet_setAverage', 'U', 'inlet',
                     [('U', 'inlet', head + 'setAverage true; average (%r 0 0); ' % (0.9 * u) + tail)], off, pt)]
    # The shift's inflow, 2.2 times the fixture's, is unstable to round-off in the supersonic channel: OpenFOAM against
    # itself with U moved by 1e-12 (relative) drifted by 1.206e-03 at step 200 there, against 8.0e-13 for the scaling
    # (local OpenFOAM v2412, 2026-12-16); the shift is the same function (mapped::setAverage) in every solver
    if shift and fx['fluid'] != 'supersonic':
        arms.append(rows.arm('U_inlet_setAverage_shift', 'U', 'inlet',
                             [('U', 'inlet', head + 'setAverage true; average (%r 0 0); ' % (2.2 * u) + tail)], off,
                             pt))
    return arms


def cell_offsets(dx):
    """offsetMode nonuniform's `offsets` (mappedPatchBase.C:1395-1398, a pointField of the patch's size): each inlet face
    moved `dx` along the channel and four rows up, the top four wrapping to the bottom rows, so that the sampled profile
    is the column's own shifted (a callable entry: rows.py writes it once the mesh gives the faces' centres)"""
    def offsets(centres):
        ys = sorted(c[1] for c in centres)
        rank = {y: k for k, y in enumerate(ys)}
        out = []
        for c in centres:
            target = ys[(rank[c[1]] + 4) % len(ys)]
            out.append('(%r %r 0)' % (dx, target - c[1]))
        return 'nonuniform List<vector> %d(%s)' % (len(out), ' '.join(out))
    return offsets


def b_mapped_field(fx, base):
    """U on the inlet, a plain patch whose condition carries the sampling itself (mappedFieldFvPatchField.C:47-58 reads
    mappedPatchBase's dictionary, mappedPatchBase.C:1322-1421): nearestCell a quarter of the channel down, scaled to the
    inflow's mean. Wrong: fixedValue at the inflow"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedField; sampleMode nearestCell; offset (%r 0 0); field U; interpolationScheme cell; '
                        'setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (OFFSET_CELL, u, u))]
    arms = [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', fixed(u))])]
    # ...and sampleMode nearestPatchFace (mappedPatchFieldBase.C:696-724): each inlet face the outlet face opposite's
    # value. Wrong: fixedValue at the inflow. PREMISE/NOISE (as set_average_arms): 2.255e-01/1.6e-12 simpleFoam,
    # 3.354e-02/1.8e-12 pimpleFoam, 4.538e-02/1.8e-12 rhoSimpleFoam, 7.575e-01/1.4e-12 interFoam, 2.914e-01/1.0e-12
    # rhoCentralFoam
    ef = [('U', 'inlet', 'type mappedField; sampleMode nearestPatchFace; samplePatch outlet; offset (%r 0 0); field U; '
                         'value uniform (%r 0 0);' % (fixtures.L, u))]
    arms.append(rows.arm('U_inlet_face', 'U', 'inlet', ef, [('U', 'inlet', fixed(u))]))
    head = 'type mappedField; sampleMode nearestCell; offset (%r 0 0); field U; interpolationScheme cell; ' % OFFSET_CELL
    arms += set_average_arms(fx, head, None)
    # ...and mappedPatchBase's offset forms (mappedPatchBase.C:1382-1420, applied by samplePoints, .C:1763-1795):
    # `normal`, each face centre moved `distance` along its outward normal (the inlet's is -x, so -0.525 samples the
    # column the uniform arm samples); wrong: a uniform offset into the first column, which a distance read as zero or
    # along the inward normal would not reach. `nonuniform`, one offset per face (cell_offsets); wrong: the uniform
    # offset into the same column. PREMISE/NOISE normal: 1.707e-01/1.7e-12 simpleFoam, 5.921e-01/1.2e-12 pimpleFoam,
    # 1.589e-02/1.3e-12 rhoSimpleFoam, 4.224e+00/1.1e-12 interFoam, 6.020e-02/9.7e-13 rhoCentralFoam; nonuniform:
    # 1.623e-01/1.5e-12, 4.530e-02/1.0e-12, 2.593e-02/1.3e-12, 2.480e-01/1.2e-12, 4.057e-01/2.3e-12
    tail = 'field U; interpolationScheme cell; value uniform (%r 0 0);' % u
    near = 'type mappedField; sampleMode nearestCell; offset (%r 0 0); ' % (0.5 * fixtures.L / fixtures.NX)
    arms.append(rows.arm('U_inlet_normal', 'U', 'inlet',
                         [('U', 'inlet', 'type mappedField; sampleMode nearestCell; offsetMode normal; distance %r; %s'
                                         % (-OFFSET_CELL, tail))],
                         [('U', 'inlet', near + tail)]))
    # (the wrong form a callable too: row_gate.stage writes the callable entries after the strings, the wrong last)
    offsets = cell_offsets(OFFSET_CELL)
    uniform = head + 'value uniform (%r 0 0);' % u
    arms.append(rows.arm('U_inlet_nonuniform', 'U', 'inlet',
                         [('U', 'inlet', lambda c: 'type mappedField; sampleMode nearestCell; offsetMode nonuniform; '
                                                   'offsets %s; %s' % (offsets(c), tail))],
                         [('U', 'inlet', lambda c: uniform)]))
    # ...and its interpolationScheme (interp_arms), the sampling in its own entry
    arms += interp_arms(fx, 'type mappedField; sampleMode nearestCell; offset (%r %r 0); field U; ' % OFFSET_INTERP, None)
    if fx['app'] in STENCIL_SOLVERS:
        arms += stencil_field_arms(fx)
    return arms


# the solvers whose drivers sample nearestPatchFaceAMI and nearestFace (mapped::Stencil): the simple driver
# (device_simple_foam.cu), interFoam's (inter_mapped_cpp.cuh) and rhoCentralFoam's (rhoCentralMappedBCs.cu)
STENCIL_SOLVERS = ('simpleFoam', 'pimpleFoam', 'rhoSimpleFoam', 'interFoam', 'rhoCentralFoam')

# nearestPatchFaceAMI's offset: OpenFOAM adds it to the SAMPLE patch's points (mappedPatchBase.C:1118, samplePoints
# .C:1772-1775), so (-L, dy/2, 0) lays the outlet on the inlet's plane half a face up: each inlet face overlaps two outlet
# faces by half (the bottom one only its upper half's, weight 0.5 in all)
AMI_OFFSET = '(%r %r 0)' % (-fixtures.L, 0.5 * fixtures.H / fixtures.NY)


def nearest_face_offsets(centres):
    """offsetMode nonuniform for nearestFace: every fourth inlet face (by height, from the second) moved to x = 1.0125, a
    quarter of a cell past the internal face at x = 1 (the nearest centre the cell's at 1.025, its nearest face that
    internal one, 0.0125 against 0.02 for the next), the others to x = 1.99, a fifth of a cell short of the outlet (the
    last cell's, its outlet face 0.01 away against 0.0217)"""
    ys = sorted(c[1] for c in centres)
    rank = {y: k for k, y in enumerate(ys)}
    out = []
    for c in centres:
        x = 1.0125 if rank[c[1]] % 4 == 1 else 1.99
        out.append('(%r 0 0)' % x)
    return 'nonuniform List<vector> %d(%s)' % (len(out), ' '.join(out))


def stencil_field_arms(fx):
    """mappedField's other two sampleModes (mappedPatchBase.C:1331):
    nearestPatchFaceAMI (calcAMI .C:1094-1150, interpolateToSource): each inlet face the area-weighted sum of the two
    outlet faces it overlaps (AMI_OFFSET). Wrong: nearestPatchFace on the outlet face opposite, taken whole.
    nearestFace (.C:522-559): the face nearest each sample among the nearest cell's faces, a boundary face's value and
    ZERO on an internal one (mappedPatchFieldBase.C:730-778); every fourth face samples an internal face, the
    others the outlet, the profile scaled to the inflow's mean (setAverage, the zeros at a quarter keep the scaling
    branch). Wrong: nearestCell at the same points, which reads the cells there"""
    # Measured (local OpenFOAM v2412, 2026-12-17; PREMISE wrong vs right, NOISE the internal U moved by 1e-12 relative,
    # at the row's last step): AMI 1.319e+00/1.2e-12 simpleFoam, 3.079e-02/2.4e-12 pimpleFoam, 3.809e-02/2.7e-12
    # rhoSimpleFoam, 7.204e-02/1.4e-12 interFoam, 9.054e-02/1.0e-12 rhoCentralFoam; nearestFace 1.338e+00/2.5e-13,
    # 1.177e+00/1.9e-13, 1.394e+00/3.6e-13, 3.064e-01/7.3e-13, 5.235e-01/9.8e-13. Nearby settings on simpleFoam: the AMI
    # offset's 0.015625 at 0.01, 2.879e-01; nearestFace's 1.0125 at 1.01 (the same internal faces), 1.338e+00. OpenFOAM's
    # log for the AMI: source sum(weights) min 0.5 (the bottom face), max 1
    u = rows.u_speed(fx)
    tail = 'field U; value uniform (%r 0 0);' % u
    face = 'type mappedField; sampleMode nearestPatchFace; samplePatch outlet; offset (%r 0 0); %s' % (fixtures.L, tail)
    ami = 'type mappedField; sampleMode nearestPatchFaceAMI; samplePatch outlet; offset %s; %s' % (AMI_OFFSET, tail)
    avg = 'setAverage true; average (%r 0 0); ' % u
    arms = [rows.arm('U_inlet_ami', 'U', 'inlet', [('U', 'inlet', ami)], [('U', 'inlet', face)])]
    arms.append(rows.arm('U_inlet_nearestFace', 'U', 'inlet',
                         [('U', 'inlet', lambda c: 'type mappedField; sampleMode nearestFace; offsetMode nonuniform; '
                                                   'offsets %s; %s%s' % (nearest_face_offsets(c), avg, tail))],
                         [('U', 'inlet', lambda c: 'type mappedField; sampleMode nearestCell; offsetMode nonuniform; '
                                                   'offsets %s; interpolationScheme cell; %s%s'
                                                   % (nearest_face_offsets(c), avg, tail))]))
    return arms


def b_mapped_mixed(fx, base):
    """U on the inlet, a nearestPatchFace mappedPatch on the outlet: refValue the outlet's cells, valueFraction
    deltaCoeffs_nbr/(deltaCoeffs_nbr + deltaCoeffs) (mappedMixedFvPatchField.C:178-214), started as a fixedValue at
    `value` (:79-89). Wrong: mapped, the outlet's values taken whole (valueFraction 1)"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedMixed; value uniform (%r 0 0);' % u)]
    w = [('U', 'inlet', 'type mapped; value uniform (%r 0 0);' % u)]
    arms = [rows.arm('U_inlet', 'U', 'inlet', e, w, {'inlet': face_patch()})]
    if fx['closure'] != 'laminar' or fx['fluid'] in ('supersonic', 'twoPhase'):
        arms.append(weighted_arm(fx, 'type mappedMixed; value uniform (%r 0 0);' % u, face_patch()))
    # ...and its start: the file's `value` stands until the first evaluate (readValueEntry, no evaluate,
    # mappedMixedFvPatchField.C:75-87), and the first assembly's fvc::grad(U) reads it after the update has rebuilt
    # the coefficients. Wrong: a value equal to the cells', which the blend of the new coefficients gives
    es = [('U', 'inlet', 'type mappedMixed; value uniform (%r 0 0);' % (0.5 * u))]
    arms.append(rows.arm('U_inlet_start', 'U', 'inlet', es, e, {'inlet': face_patch()}))
    return arms


def weighted_arm(fx, entry, patch_type):
    """the variants of the mixed pair: weightField k (each side's deltaCoeffs times k's cells there,
    mappedPatchFieldBase.C:889-940) and setAverage with its average, which the pair reads (.C:357-358) and never applies
    (mappedInternalField, .C:819-850, does not). Wrong: the same entry without them, the weights deltaCoeffs alone.
    rhoCentralFoam's laminar channel has no k: there the weight is T, which the heated walls make differ between the
    inlet's cells and the outlet's (PREMISE 1.061e-03, NOISE 1.0e-12, on mappedMixed and mappedMixedField alike).
    interFoam's laminar channel has neither: there the weight is rho, the mixture density, 1000 in the water and 1 in
    the air, which the interface's run along the channel makes differ between the two sides (PREMISE 7.683e-01, NOISE
    1.3e-10, U top, on mappedMixed and mappedMixedField alike; local OpenFOAM v2412, 2026-12-17)"""
    u = rows.u_speed(fx)
    weight = 'rho' if fx['fluid'] == 'twoPhase' else ('T' if fx['closure'] == 'laminar' else 'k')
    extra = 'setAverage true; average (%r 0 0); weightField %s; ' % (u, weight)
    typ, _, rest = entry.partition('; ')
    return rows.arm('U_inlet_weight', 'U', 'inlet', [('U', 'inlet', typ + '; ' + extra + rest)], [('U', 'inlet', entry)],
                    {'inlet': patch_type} if patch_type else None)


def b_mapped_mixed_field(fx, base):
    """mappedMixed's coupling with its own mappedPatchBase on a plain inlet (mappedMixedFieldFvPatchField.C:54-64,
    136-170): the outlet's cells through nearestPatchFace. Its dictionary constructor is mixed's, which requires the
    three mixed entries (mixedFvPatchField.C:58). Wrong: mappedField with the same sampling, valueFraction 1"""
    u = rows.u_speed(fx)
    s = 'sampleMode nearestPatchFace; samplePatch outlet; offset (%r 0 0);' % fixtures.L
    mix = 'refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform 1;' % u
    e = [('U', 'inlet', 'type mappedMixedField; %s %s value uniform (%r 0 0);' % (s, mix, u))]
    w = [('U', 'inlet', 'type mappedField; %s value uniform (%r 0 0);' % (s, u))]
    arms = [rows.arm('U_inlet', 'U', 'inlet', e, w)]
    # ...and its start: mixed's dictionary constructor evaluates the file's coefficients over the cells
    # (mixedFvPatchField.C:129-136), and the first assembly's fvc::grad(U) reads that blend after the update has rebuilt
    # them. Wrong: a refValue equal to the cells'
    ms = 'refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform 1;' % (0.5 * u)
    es = [('U', 'inlet', 'type mappedMixedField; %s %s value uniform (%r 0 0);' % (s, ms, u))]
    arms.append(rows.arm('U_inlet_start', 'U', 'inlet', es, e))
    if fx['closure'] != 'laminar' or fx['fluid'] in ('supersonic', 'twoPhase'):
        # ...and mappedPatchBase's keys in the forms ported: sampleRegion the mesh's own, offsetMode uniform
        s2 = 'sampleMode nearestPatchFace; sampleRegion region0; samplePatch outlet; offsetMode uniform; offset (%r 0 0);' \
             % fixtures.L
        arms.append(weighted_arm(fx, 'type mappedMixedField; %s %s value uniform (%r 0 0);' % (s2, mix, u), None))
    # ...and offsetMode nonuniform (mappedPatchBase.C:1395-1398): each inlet face the outlet face four rows up, the top
    # four wrapping to the bottom rows. Wrong: the uniform offset, each face the outlet face opposite. PREMISE/NOISE:
    # 3.278e-01/1.4e-12 simpleFoam, 7.200e-02/1.3e-12 pimpleFoam, 3.538e-02/1.9e-12 rhoSimpleFoam, 6.638e-01/3.1e-11
    # interFoam, 3.441e-01/1.0e-12 rhoCentralFoam
    # (the wrong form a callable too: row_gate.stage writes the callable entries after the strings, the wrong last)
    offsets = cell_offsets(fixtures.L)
    arms.append(rows.arm('U_inlet_nonuniform', 'U', 'inlet',
                         [('U', 'inlet', lambda c: 'type mappedMixedField; sampleMode nearestPatchFace; samplePatch '
                                                   'outlet; offsetMode nonuniform; offsets %s; %s value uniform (%r 0 0);'
                                                   % (offsets(c), mix, u))],
                         [('U', 'inlet', lambda c: e[0][2])]))
    arms.append(normal_bottom_arm(fx, mix))
    # ...and sampleMode nearestPatchFaceAMI (calcAMI, mappedPatchBase.C:1094-1150): refValue and the sampled deltaCoeffs
    # the area-weighted sums over the two outlet faces each inlet face overlaps (AMI_OFFSET). Wrong: nearestPatchFace on the
    # outlet face opposite, each taken whole. PREMISE/NOISE (as stencil_field_arms): 5.116e-01/1.2e-12 simpleFoam,
    # 3.203e-02/5.5e-13 pimpleFoam, 2.055e-02/4.8e-13 rhoSimpleFoam, 1.082e+00/7.5e-11 interFoam, 7.491e-02/1.0e-12
    # rhoCentralFoam
    if fx['app'] in STENCIL_SOLVERS:
        ami = 'type mappedMixedField; sampleMode nearestPatchFaceAMI; samplePatch outlet; offset %s; %s value uniform ' \
              '(%r 0 0);' % (AMI_OFFSET, mix, u)
        arms.append(rows.arm('U_inlet_ami', 'U', 'inlet', [('U', 'inlet', ami)], e))
    return arms


# offsetMode normal's distance on the inlet, whose outward normal is -x: each face centre moved 0.525 into the channel,
# over the centre (x = 0.525) of the bottom wall's face between x = 0.5 and 0.55
NORMAL_DISTANCE = -OFFSET_CELL


def normal_bottom_arm(fx, mix):
    """offsetMode normal (mappedPatchBase.C:1399-1403 reads `distance`, samplePoints .C:1784-1791 moves each face centre
    along its outward unit normal) with nearestPatchFace on the bottom wall (.C:380-449): every inlet face's sample point
    lies over the bottom face between x = 0.5 and 0.55, which is then the nearest face (at the height of the inlet face
    above it; its neighbours 0.025 further along), so each inlet face takes that wall face's cell and deltaCoeffs
    (mappedPatchFieldBase.C:819-940). The channel's outlet cannot witness `normal` (it is parallel to the inlet: any
    distance along the normal keeps the face opposite nearest); the bottom wall runs along the normal, and the cells
    over it change along it as the wall layer grows. Wrong: the same entry without the offset, collocated (.C:1414
    allows it for nearestPatchFace), each inlet face the bottom face at x = 0 to 0.05; a distance read as zero or along
    the inward normal (+0.525 samples x = -0.525, whose nearest bottom face is the same first one) lands there too"""
    # Measured (local OpenFOAM v2412, 2026-12-17; PREMISE/NOISE as stencil_field_arms): 1.736e+00/1.9e-12 simpleFoam,
    # 9.033e-01/5.3e-13 pimpleFoam, 2.216e+00/1.7e-11 rhoSimpleFoam, 3.294e-01/9.9e-13 interFoam, 2.510e-01/7.5e-13
    # rhoCentralFoam; a nearby distance, -0.51 (the same wall face), 1.736e+00 on simpleFoam
    u = rows.u_speed(fx)
    s = 'sampleMode nearestPatchFace; samplePatch bottom;'
    tail = '%s value uniform (%r 0 0);' % (mix, u)
    e = [('U', 'inlet', 'type mappedMixedField; %s offsetMode normal; distance %r; %s' % (s, NORMAL_DISTANCE, tail))]
    w = [('U', 'inlet', 'type mappedMixedField; %s %s' % (s, tail))]
    return rows.arm('U_inlet_normal', 'U', 'inlet', e, w)


def b_mapped_fixed_internal(fx, base):
    """U on the inlet, a nearestPatchFace mappedPatch on the outlet (nearestCell is a fatal error for it,
    mappedFixedInternalValueFvPatchField.C:123-134): the outlet's values on the inlet faces AND the outlet's cells written
    into the inlet's cells (:181-183). Wrong: mapped, the inlet's cells left alone"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedFixedInternalValue; value uniform (%r 0 0);' % u)]
    w = [('U', 'inlet', 'type mapped; value uniform (%r 0 0);' % u)]
    # ...and its setAverage, on the sampled values the patch takes (mappedPatchFieldBase.C:788-802), not on the cells it
    # writes (nbrIntFld, mappedFixedInternalValueFvPatchField.C:136-145). Wrong: the same without it
    ea = [('U', 'inlet', 'type mappedFixedInternalValue; setAverage true; average (%r 0 0); value uniform (%r 0 0);'
                         % (0.9 * u, u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, w, {'inlet': face_patch()}),
            rows.arm('U_inlet_setAverage', 'U', 'inlet', ea, e, {'inlet': face_patch()})]


def b_mapped_fixed_pushed(fx, base):
    """U on the inlet, a nearestCell mappedPatch: the sampled values on the inlet faces AND pushed into the inlet's cells
    (mappedFixedPushedInternalValueFvPatchField.C:98-111). Wrong: mapped, the inlet's cells left alone"""
    u = rows.u_speed(fx)
    tail = 'interpolationScheme cell; setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (u, u)
    e = [('U', 'inlet', 'type mappedFixedPushedInternalValue; ' + tail)]
    w = [('U', 'inlet', 'type mapped; ' + tail)]
    # ...and sampling the outlet's values through nearestPatchFace (mappedPatchFieldBase.C:696-724), which a corrector
    # takes from the outlet as `U = HbyA - rAtU*grad(p)` assigned it
    ef = [('U', 'inlet', 'type mappedFixedPushedInternalValue; value uniform (%r 0 0);' % u)]
    wf = [('U', 'inlet', 'type mapped; value uniform (%r 0 0);' % u)]
    arms = [rows.arm('U_inlet', 'U', 'inlet', e, w, {'inlet': cell_patch()}),
            rows.arm('U_inlet_face', 'U', 'inlet', ef, wf, {'inlet': face_patch()})]
    # ...and setAverage below the sampled mean (set_average_arms), whose first push changes the uniform start's cells
    # (U_inlet's average is the inflow's, so its first push leaves them as they were). Both things that first push moves
    # are ported: pimpleFoam's U_0, made after the push (DeviceSimpleSolver::updateMapped2U), and rhoSimpleFoam's
    # validate() nut, made before it (cellsAsRead_). Before them: 4.572e-05 (p) and 6.560e-05 (alphat) from OpenFOAM
    arms += set_average_arms(fx, 'type mappedFixedPushedInternalValue; interpolationScheme cell; ', cell_patch())
    # ...and its interpolationScheme (interp_arms), on pimpleFoam and rhoSimpleFoam too now that the first push's U_0
    # and validate() nut are ported (above); before them every arm there was red, 8.5e-03 and 1.7e-04 (job 6844797)
    arms += interp_arms(fx, 'type mappedFixedPushedInternalValue; ', interp_patch())
    return arms


def b_mapped_flow_rate(fx, base):
    """U on the inlet, a nearestPatchFace mappedPatch on the outlet: -nf times the outlet's flux over the face area,
    divided by the inlet's rho under a mass flux (mappedFlowRateFvPatchVectorField.C:107-182). Wrong: fixedValue at the
    inflow. Supersonic: the top slips, so the outlet's flux profile carries one wall layer (the floor's)"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedFlowRate; nbrPhi phi; value uniform (%r 0 0);' % u)]
    if fx['fluid'] == 'supersonic':
        # Between two no-slip walls the mapped inflow, the outlet's mass flux over the inlet's rho, peaks on the
        # centreline (676 m/s there at step 100, 217 m/s beside the walls), and OpenFOAM's own run of it is unstable to
        # round-off: with p moved by 1e-15 (relative) it drifts from itself by 3e-14 at step 50, 5.6e-10 at 75, 5.0e-07
        # at 100 and 2.3e-04 at 200, the difference rising first along the centreline cells and largest beside the
        # inlet, and the p field it leaves no longer symmetric; U moved by 1e-12 gives 1.2e-07 at 200, while the inlet's
        # own values stay within 3e-13. It is the profile, not the feedback: the inlet frozen at the mapped profile of
        # step 50, 100 or 200 (a nonuniform fixedValue, nothing sampled) drifts by 8e-10 to 4e-07 at step 50 and 2e-09
        # to 1.5e-07 at 200 under the same two perturbations, and at mu 0.05, 0.2, 1 or 2 the mapped row still drifts by
        # 5e-07 to 2.3e-05 at 200; the other mapped rows, whose inflows have flat cores, hold (mapped 6.8e-14,
        # mappedVelocityFlux 3.5e-14 at step 200 under the same p perturbation). With the top slipping the outlet
        # carries one wall layer, the floor's, and the profile's peak leaves the centreline: OpenFOAM against itself at
        # step 200 is 1.1e-14 (p moved by 1e-15), 1.03e-12 (U by 1e-12), 8.5e-15 (U by 1e-15) and 1.09e-12 (T by 1e-12),
        # each the size of its own input, and 8.3e-15 / 1.03e-12 with the floor slipping instead, 2.4e-14 / 1.02e-12 at
        # mu 0.2; the premise (the condition against fixedValue) is 2.25e-01 on the inlet's U (local OpenFOAM v2412,
        # 2026-12-16)
        e.append(('U', 'top', 'type slip;'))
    return [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', fixed(u))], {'inlet': face_patch()})]


def b_mapped_velocity_flux(fx, base):
    """U on the inlet, a nearestPatchFace mappedPatch on the outlet: the outlet's velocity, and the outlet's flux written
    into the inlet's flux (mappedVelocityFluxFixedValueFvPatchField.C:141-229). Wrong: mapped, the velocity alone; on
    rhoCentralFoam fixedValue at the inflow, since that solver rebuilds phi from its reconstructed states at every step
    and the written flux never reaches a result (the two OpenFOAM runs agree to the last digit, measured). interFoam:
    air comes in at the inlet"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedVelocityFlux; phi phi; value uniform (%r 0 0);' % u)]
    w = [('U', 'inlet', 'type mapped; value uniform (%r 0 0);' % u)]
    if fx['fluid'] == 'supersonic':
        w = [('U', 'inlet', fixed(u))]
    if fx['fluid'] == 'twoPhase':
        # Air comes in at the inlet (alpha.water fixedValue 0 there, the water layer below it kept). The written flux is
        # the outlet's, outflow-signed (phi > 0), on a face the pressure solve feeds (phi = U_b . Sf < 0), so the next
        # step's alpha and rhoPhi take flow out through the inlet. With the fixture's water coming in at the inlet that
        # is a sink of water there: the Courant number is 5 by step 3 and 167 by step 13, and at step 20 |U| reaches 733
        # m/s and alpha -0.038; OpenFOAM against itself at step 20 drifted by 2.543e-08 with U moved by 1e-12 (relative)
        # and 7.797e-10 by 1e-15, as brae's default pressure solver drifted by 5.497e-05 (Arrhenius 6807351). With air
        # coming in, the water flux there is zero in both forms and the written flux reaches the flow through the air's
        # momentum flux on the inlet face (rhoPhi = alphaPhi10 (rho1f - rho2f) + phi rho2f, VoF/alphaEqn.H:248, :260):
        # the Courant number is at most 0.14, and at step 20 |U| is at most 0.46 m/s and alpha -1.1e-09..1. OpenFOAM
        # against itself at step 20 is 1.9e-12 (U by 1e-12) and 2.1e-13 (U by 1e-15), and GAMG in place of PCG-DIC on
        # p_rgh and pcorr (both to 1e-12) moves it by 1.6e-09; the premise (against mapped, the velocity alone) is
        # 1.075e-01 on the top's U. With the water below 0.15 m instead of 0.1 m: 1.7e-12, 2.2e-09 and 1.058e-01 (local
        # OpenFOAM v2412, 2026-12-16)
        e = e + [('alpha.water', 'inlet', 'type fixedValue; value uniform 0;')]
    return [rows.arm('U_inlet', 'U', 'inlet', e, w, {'inlet': face_patch()})]


def b_outlet_mapped_uniform_inlet(fx, base):
    """U on the inlet: the outlet's flux-weighted mean velocity times `fraction`, uniform over the inlet, once a time step
    (outletMappedUniformInletFvPatchField.C:291-419). Wrong: fixedValue at the inflow, the outlet never read"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type outletMappedUniformInlet; outlets { outlet { fraction 0.98; } } value uniform (%r 0 0);'
                        % u)]
    # ...and the outlet's value delayed by 1.5 steps (timeDelay, .C:326-334, 378-401): each step appends (t + 1.5 dt, the
    # outlet's mean) to the outlet's history and takes the history interpolated at t, halfway between the two steps
    # before's means. A stored history seeds it (mapField, mapTime, read at .C:152-164), so the inlet starts from
    # 0.9 and 1.1 of the inflow rather than from zero; the history carries across a restart (written at .C:447-454).
    # A delay of at most one step is refused (mapped::outletMappedDelayed). Wrong: the outlet's mean undelayed, as
    # U_inlet. PREMISE/NOISE (local OpenFOAM v2412, 2026-12-17; NOISE the internal U moved by 1e-12 relative):
    # 1.235e+00/8.9e-13 simpleFoam, 9.922e-01/5.0e-13 pimpleFoam, 2.301e-01/4.7e-13 rhoSimpleFoam, 6.977e-02/1.4e-12
    # interFoam, 1.964e-03/1.0e-12 rhoCentralFoam
    dt = fixtures.time_step(fx) if fx['transient'] else 1
    hist = ('mapField List<vector> 2((%r 0 0) (%r 0 0)); mapTime List<scalar> 2(%r %r); '
            % (0.9 * u, 1.1 * u, 0.5 * dt, 1.5 * dt))
    d = [('U', 'inlet', 'type outletMappedUniformInlet; outlets { outlet { fraction 0.98; timeDelay %r; %s} } '
                        'value uniform (%r 0 0);' % (1.5 * dt, hist, u))]
    # ...and the history in OpenFOAM's uniform list form `List<vector> 2{(v 0 0)}`, which UList::writeEntry writes for two
    # or more equal entries (UListIO.C:119-123; the history is written so, .C:447-454) and List::readList reads as two
    # copies (ListIO.C:268-283). fraction 0 and offset (u 0 0) make every appended entry exactly (u 0 0), so from step 2
    # on both codes' writes hold `mapField List<vector> 2{(u 0 0)}` and each restart reads that form back. Wrong: the
    # seed read as its value once and a zero after it, `2((1.1u 0 0) (0 0 0))`, the way a reader that takes the value
    # once and pads the list reads it (primitive_mesh.cu's cellLevel reader did, and the dictionary reader ended the
    # entry at the `{`). PREMISE/NOISE (local OpenFOAM v2412, 2026-12-17; NOISE the internal U moved by 1e-12 relative):
    # 1.363e-01/3.0e-13 simpleFoam, 2.942e-02/1.5e-13 pimpleFoam, 4.992e-02/3.0e-13 rhoSimpleFoam, 9.460e-02/6.1e-13
    # interFoam, 1.097e-02/7.9e-13 rhoCentralFoam; every one's writes hold `mapField List<vector> 2{(u 0 0)}`
    def uniform_hist(field):
        return ('fraction 0; offset constant (%r 0 0); timeDelay %r; mapField %s; mapTime List<scalar> 2(%r %r); '
                % (u, 1.5 * dt, field, 0.5 * dt, 1.5 * dt))
    h = [('U', 'inlet', 'type outletMappedUniformInlet; outlets { outlet { %s} } value uniform (%r 0 0);'
                        % (uniform_hist('List<vector> 2{(%r 0 0)}' % (1.1 * u)), u))]
    hw = [('U', 'inlet', 'type outletMappedUniformInlet; outlets { outlet { %s} } value uniform (%r 0 0);'
                         % (uniform_hist('List<vector> 2((%r 0 0) (0 0 0))' % (1.1 * u)), u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', fixed(u))]),
            rows.arm('U_inlet_timeDelay', 'U', 'inlet', d, e),
            rows.arm('U_inlet_timeDelay_uniformList', 'U', 'inlet', h, hw)]


def b_outlet_mapped_heat(fx, base):
    """T on the inlet: the outlet's flux-weighted mean temperature plus Q/(sum(phi) average(Cp)), clamped to [TMin, TMax]
    (outletMappedUniformInletHeatAdditionFvPatchField.C:123-188). Q gives about 15 K over the fixture's mass flow. Wrong:
    fixedValue at the inflow's 300 K, the outlet never read"""
    q = 1e4 if fx['fluid'] == 'compressible' else 3e5
    e = [('T', 'inlet', 'type outletMappedUniformInletHeatAddition; outletPatch outlet; Q %r; TMin 250; TMax 500; '
                        'value uniform 300;' % q)]
    return [rows.arm('T_inlet', 'T', 'inlet', e, [('T', 'inlet', 'type fixedValue; value uniform 300;')])]


def b_time_varying_mapped_variants(fx, base):
    """timeVaryingMappedFixedValue's MappedFile entries a restart has to read back (MappedFile.C:774-819): a constant
    `offset` added to the mapped values (MappedFile.C:743-747), and `mapMethod nearest` (MappedFile.C:117-130), each face
    the nearest boundaryData point's value. The inlet's U from constant/boundaryData/inlet as rows.py's row has it, the
    second plane of points at 1.2 D so that no face centre is as near to two points. Wrong: the same without the offset,
    and planarInterpolation where the entry says nearest.
    ...and `setAverage true` (MappedFile.C:47): each values file then carries its average after the list (rawIOField read
    MUST_READ, MappedFile.C:370-374), which the other arms' entries never read (NO_READ: the trailing value is left in the
    stream by both codes); the mapped values, interpolated in time with the averages, are scaled to mag(wanted)/
    mag(averagePsi) of their area-weighted mean before the offset (MappedFile.C:697-747). The averages carry a y component,
    so a component-wise scaling would not land on mag's. Wrong: setAverage off, the values as mapped. PREMISE/NOISE
    (local OpenFOAM v2412, 2026-12-17; NOISE the internal U moved by 1e-12 relative): 2.547e-01/1.0e-13 simpleFoam,
    4.972e-01/5.0e-14 pimpleFoam, 1.993e-01/1.2e-13 rhoSimpleFoam, 1.794e-01/6.9e-13 interFoam, 2.463e-01/8.0e-13
    rhoCentralFoam. The mean is far from zero, so the shift branch (|averagePsi| < VSMALL, MappedFile.C:719-729) is
    not witnessed"""
    u = rows.u_speed(fx)
    t1 = 100 if not fx['transient'] else 1
    ys = [fixtures.H * j / 8.0 for j in range(9)]
    pts = [(0.0, y, z) for z in (0.0, 1.2 * fixtures.D) for y in ys]
    vec = lambda vs: '%d\n(\n%s\n)\n' % (len(vs), '\n'.join('(%r %r %r)' % v for v in vs))
    avg = lambda a: '(%r %r %r)\n' % a
    files = {'boundaryData/inlet/points': vec(pts),
             'boundaryData/inlet/0/U': vec([(u * (1 + 0.3 * p[1] / fixtures.H), 0.0, 0.0) for p in pts])
                                       + avg((0.9 * u, 0.2 * u, 0.0)),
             'boundaryData/inlet/%d/U' % t1: vec([(u * (1.3 + 0.3 * p[1] / fixtures.H), 0.0, 0.0) for p in pts])
                                             + avg((1.6 * u, 0.0, 0.0))}
    head = 'type timeVaryingMappedFixedValue; setAverage off; '
    tail = 'value uniform (%r 0 0);' % u
    off = [('U', 'inlet', head + 'offset (%r 0 0); ' % (0.1 * u) + tail)]
    no_off = [('U', 'inlet', head + 'offset (0 0 0); ' + tail)]
    near = [('U', 'inlet', head + 'mapMethod nearest; ' + tail)]
    planar = [('U', 'inlet', head + 'mapMethod planarInterpolation; ' + tail)]
    avg_on = [('U', 'inlet', 'type timeVaryingMappedFixedValue; setAverage true; ' + tail)]
    avg_off = [('U', 'inlet', head + tail)]
    return [rows.arm('U_inlet_offset', 'U', 'inlet', off, no_off),
            rows.arm('U_inlet_nearest', 'U', 'inlet', near, planar),
            rows.arm('U_inlet_setAverage', 'U', 'inlet', avg_on, avg_off)], {'constant': files}


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

# type -> (closure, builder, the solvers it is gated in, restart): rows.py's TYPES form. Restart where the solver's
# write has to carry the condition's own entries back (every ported one), so a re-read that lost them is caught.
TYPES = {
    'mapped': ('any', b_mapped, ALL, True),
    'mappedField': ('any', b_mapped_field, ALL, True),
    'mappedMixed': ('any', b_mapped_mixed, ALL, True),
    'mappedMixedField': ('any', b_mapped_mixed_field, ALL, True),
    'mappedFixedInternalValue': ('any', b_mapped_fixed_internal, ALL, True),
    'mappedFixedPushedInternalValue': ('any', b_mapped_fixed_pushed, ALL, True),
    'mappedFlowRate': ('any', b_mapped_flow_rate, ALL, True),
    'mappedVelocityFlux': ('any', b_mapped_velocity_flux, ALL, True),
    'outletMappedUniformInlet': ('any', b_outlet_mapped_uniform_inlet, ALL, True),
    'outletMappedUniformInletHeatAddition': ('any', b_outlet_mapped_heat, 'rhoSimpleFoam rhoCentralFoam', True),
    # the shared writer's MappedFile entries (unit MAP2), with a restart that reads them back
    'timeVaryingMappedFixedValue_variants': ('any', b_time_varying_mapped_variants, ALL, True),
}
