"""Rows of unit MAP4 (Phase 3): the mapped family's open variants, as OpenFOAM v2412 runs them. rows.py reads TYPES here
(unit_types).

THE MESH PATCH'S OFFSET FORMS (<type>-meshOffsetModes). mappedPatchBase reads offsetMode nonuniform's `offsets` (a
pointField of the patch's size) and offsetMode normal's `distance` from the mesh patch's dictionary as from a condition's
own (mappedPatchBase.C:1382-1411), and samplePoints applies them (.C:1763-1795); the boundary file keeps them as blockMesh
writes them (mappedPatchBase::write). brae read both from a condition's own dictionary (mappedField, mappedMixedField,
gated in rows_map.py) and refused them on a mappedPatch (the boundary reader named them unread); it now reads them there
too (PrimitiveMesh::readBoundary), and the shared sampling (mapped::samplePoints) applies them for every condition that
samples through the mesh patch. Each type's arms:
  nearestCell (mapped, mappedFixedPushedInternalValue): nonuniform, each inlet face the column's cell four rows up, the top
    four wrapping to the bottom rows; wrong: the uniform offset into the same column. normal, distance -0.525 (the
    inlet's outward normal is -x) into the same column; wrong: a uniform offset into the first column, which a distance
    read as zero or along the inward normal would not reach.
  nearestPatchFace on the outlet (mappedMixed, mappedFixedInternalValue, mappedVelocityFlux): nonuniform, each inlet face
    the outlet face four rows up, wrapping; wrong: the uniform offset, each face the outlet face opposite. normal cannot
    be told from no offset there (the outlet is parallel to the inlet: any distance along the normal keeps the face
    opposite nearest), so mappedMixed and mappedFixedInternalValue take it on the bottom wall as rows_map's
    normal_bottom_arm does (each face the bottom face over x = 0.525; wrong: collocated, the first bottom face), and
    mappedVelocityFlux, whose sampled velocity and flux on a wall are zero whichever face it samples, has no normal arm.

The inlet's faces are in height order (blockMesh's patch faces of the channel's x = 0 face, one cell deep; read back
from the mesh, 2026-12-18). blockMesh cannot take `offsets` in a patch's dictionary (it builds the patch at size 1:
"Size 16 is not equal to the expected length 1", Field.C:253, local v2412), so every arm's patch is meshed in its uniform
form and changeDictionary writes the arm's offset form into polyMesh/boundary (a mesh utility of the row, run on both
forms), as a case's own changeDictionaryDict would; the boundary file is then the one both codes read.

THE HEAT ADDITION'S OUTLET T (outletMappedUniformInletHeatAddition-inletOutletOutlet, -mixedOutlet,
-outletInletOutletInflow, -outletFirst, -rampOutlet, -valueOutlet, -outletFirstRefused, -totalTemperatureFirst,
-inletOutletTotalTemperatureFirst, -wallHeatFluxFirst, -heatAdditionFirst, -outletFirstFixedValue, -outletFirstZeroGradient,
-outletFirstFixedGradient): what it reads of the outlet's T, by patch order and at the start (heat_outlet, heat_first).
"""
import fixtures
import rows
import rows_map

DY = fixtures.H / fixtures.NY


def shifted_offsets(dx, rows_up=4):
    """offsetMode nonuniform's `offsets` for the inlet's faces in height order: each moved dx along the channel and
    `rows_up` rows up, the top rows wrapping to the bottom ones"""
    out = []
    for i in range(fixtures.NY):
        target = (i + rows_up) % fixtures.NY
        out.append('(%r %r 0)' % (dx, (target - i) * DY))
    return 'nonuniform List<vector> %d(%s)' % (len(out), ' '.join(out))


def change_boundary(entries):
    """changeDictionary's dictionary: `entries` merged into the inlet's mesh patch (polyMesh/boundary)"""
    return fixtures.header('dictionary', 'changeDictionaryDict') + """
boundary
{
    inlet
    {
        %s
    }
}
""" % entries


def mesh_arm(name, entry, patch_type, right, wrong):
    """an arm whose inlet is meshed as `patch_type` and given `right` (its wrong form `wrong`) by changeDictionary"""
    a = rows.arm(name, 'U', 'inlet', [('U', 'inlet', entry)], [], {'inlet': patch_type})
    a['system'] = {'changeDictionaryDict': change_boundary(right)}
    a['wrong_system'] = {'changeDictionaryDict': change_boundary(wrong)}
    return a


NONUNIFORM = 'offsetMode nonuniform; offsets %s;'


def nearest_face_static():
    """rows_map.nearest_face_offsets for the inlet's faces in height order"""
    return rows_map.nearest_face_offsets([(0.0, (i + 0.5) * DY, 0.0) for i in range(fixtures.NY)])
UNIFORM = 'offsetMode uniform;'


def offset_arms(entry, cell, normal=True):
    """the arms of one condition `entry` on the inlet: nearestCell (`cell`) or nearestPatchFace on the outlet; normal on
    nearestPatchFace samples the bottom (collocated in the wrong form: offsetMode uniform with no offset is refused by
    both, so the wrong form's patch is meshed with no offset at all and changeDictionary sets an inert key)"""
    if cell:
        first = 'offsetMode uniform; offset (%r 0 0);' % (0.5 * fixtures.L / fixtures.NX)
        return [mesh_arm('U_inlet_meshNonuniform', entry, rows_map.cell_patch(),
                         NONUNIFORM % shifted_offsets(rows_map.OFFSET_CELL), UNIFORM),
                mesh_arm('U_inlet_meshNormal', entry, rows_map.cell_patch(),
                         'offsetMode normal; distance %r;' % (-rows_map.OFFSET_CELL), first)]
    arms = [mesh_arm('U_inlet_meshNonuniform', entry, rows_map.face_patch(), NONUNIFORM % shifted_offsets(fixtures.L),
                     UNIFORM)]
    if normal:
        arms.append(bottom_normal_arm('U_inlet_meshNormal', entry))
    return arms


def bottom_normal_arm(name, entry):
    """nearestPatchFace on the bottom, offsetMode normal set by changeDictionary; wrong: collocated (no offset key)"""
    collocated = 'mappedPatch; sampleMode nearestPatchFace; samplePatch bottom'
    return mesh_arm(name, entry, collocated, 'offsetMode normal; distance %r;' % rows_map.NORMAL_DISTANCE,
                    'sampleRegion region0;')


def b_mapped(fx, base):
    """mapped (nearestCell, interpolationScheme cell, setAverage at the inflow's mean) through the mesh patch's offsets"""
    u = rows.u_speed(fx)
    return offset_arms('type mapped; interpolationScheme cell; setAverage true; average (%r 0 0); value uniform (%r 0 0);'
                       % (u, u), True)


def b_pushed(fx, base):
    """mappedFixedPushedInternalValue (nearestCell, as rows_map's U_inlet) through the mesh patch's offsets"""
    u = rows.u_speed(fx)
    return offset_arms('type mappedFixedPushedInternalValue; interpolationScheme cell; setAverage true; average (%r 0 0); '
                       'value uniform (%r 0 0);' % (u, u), True)


def b_mixed(fx, base):
    """mappedMixed (nearestPatchFace) through the mesh patch's offsets"""
    u = rows.u_speed(fx)
    return offset_arms('type mappedMixed; value uniform (%r 0 0);' % u, False)


def b_internal(fx, base):
    """mappedFixedInternalValue (nearestPatchFace) through the mesh patch's offsets. On the bottom wall its sampled values
    are zero: setAverage (applied to the sampled values, not to the cells written: mappedFixedInternalValueFvPatchField.C:
    136-145) shifts them to the inflow (mappedPatchFieldBase.C:797-800), so the arm differs in the cells written alone.
    That arm is rhoCentralFoam's only: the other four drivers read a sampled patch's VALUES from a zeroGradient (interFoam:
    or inletOutlet) patch only and refuse the bottom wall by name (Arrhenius 6890944), a limit of their own the offset
    form does not reach"""
    u = rows.u_speed(fx)
    arms = offset_arms('type mappedFixedInternalValue; value uniform (%r 0 0);' % u, False, normal=False)
    if fx['fluid'] == 'supersonic':
        arms.append(bottom_normal_arm('U_inlet_meshNormal', 'type mappedFixedInternalValue; setAverage true; average '
                                      '(%r 0 0); value uniform (%r 0 0);' % (u, u)))
    return arms


def b_velocity_flux(fx, base):
    """mappedVelocityFlux (nearestPatchFace) through the mesh patch's nonuniform offsets; interFoam's air comes in at the
    inlet as in rows_map's row"""
    u = rows.u_speed(fx)
    entry = 'type mappedVelocityFlux; phi phi; value uniform (%r 0 0);' % u
    arms = offset_arms(entry, False, normal=False)
    if fx['fluid'] == 'twoPhase':
        for a in arms:
            a['edits'] = a['edits'] + [('alpha.water', 'inlet', 'type fixedValue; value uniform 0;')]
    return arms


# outletMappedUniformInletHeatAddition's clip (TMin, TMax: outletMappedUniformInletHeatAdditionFvPatchField.C:82-83 read
# them, defaults 0 and 5000; :178-182 clip the mean plus the heat): rows_map's T_inlet, its Q about 15 K over the
# fixture's mass flow, with TMin above the result (every update clipped up) or TMax below it (clipped down). Wrong: the
# defaults, the clip never reached

def b_heat_clip(fx, base):
    q = 1e4 if fx['fluid'] == 'compressible' else 3e5
    head = 'type outletMappedUniformInletHeatAddition; outletPatch outlet; Q %r; ' % q
    tail = 'value uniform 300;'
    wrong = [('T', 'inlet', head + tail)]
    return [rows.arm('T_inlet_TMin', 'T', 'inlet', [('T', 'inlet', head + 'TMin 320; ' + tail)], wrong),
            rows.arm('T_inlet_TMax', 'T', 'inlet', [('T', 'inlet', head + 'TMax 302; ' + tail)], wrong)]


# a mixed-family outlet T: the heat addition reads what the last thermo.correct() kept (heRhoThermo.C:112), the last
# EEqn's Tw.evaluate(), and before the first EEqn the stored `value`. Wrong: the inlet fixed at 300, the same outlet; for
# a start arm, the outlet's `value` at the cells'
def heat_outlet(fx, name, outlet, reverse=False, wrong_outlet=None):
    q = 1e4 if fx['fluid'] == 'compressible' else 3e5
    heat = ('type outletMappedUniformInletHeatAddition; outletPatch outlet; Q %r; TMin 250; TMax 500; '
            'value uniform 300;' % q)
    wrong = ([('T', 'inlet', heat), ('T', 'outlet', wrong_outlet)] if wrong_outlet else
             [('T', 'inlet', 'type fixedValue; value uniform 300;'), ('T', 'outlet', outlet)])
    a = rows.arm(name, 'T', 'inlet', [('T', 'inlet', heat), ('T', 'outlet', outlet)], wrong)
    if reverse:
        rev = 'uniform (%r 0 0)' % -rows.u_speed(fx)
        a['edits'] = [('U', 'inlet', 'type fixedValue; value %s;' % rev)] + a['edits']
        a['internal'] = {'U': rev}
    return a


IO = 'type inletOutlet; inletValue uniform 300;'
OI = 'type outletInlet; outletValue uniform 350;'


def b_heat_io_outlet(fx, base):
    return [heat_outlet(fx, 'T_inlet', IO + ' value uniform 300;'),
            heat_outlet(fx, 'T_inlet_start', IO + ' value uniform 320;', wrong_outlet=IO + ' value uniform 300;')]


def b_heat_mixed_outlet(fx, base):
    mx = 'type mixed; refValue uniform 350; refGradient uniform 0; valueFraction uniform 0.3; value uniform 300;'
    return [heat_outlet(fx, 'T_inlet', mx)]


def b_heat_oi_outlet_inflow(fx, base):
    return [heat_outlet(fx, 'T_inlet', OI, reverse=True),
            heat_outlet(fx, 'T_inlet_start', OI + ' value uniform 200;', reverse=True,
                        wrong_outlet=OI + ' value uniform 300;')]


# ...and the heat addition on `outlet` reading `inlet`, which comes first in the boundary: he's patches update in that
# order (fvMatrix.C:396), so the heat addition reads this EEqn's Tw.evaluate() of the inlet (mixedEnergyFvPatchScalar
# Field.C:118, gradientEnergyFvPatchScalarField.C:109), a uniformFixedGradient's stored `value` evaluated too. The flow
# reversed, so `inlet` is the outflow, but for outletInlet, which runs on inflow. Wrong: the outlet fixed at 300
def heat_first(fx, name, inlet, reverse=True):
    q = 1e4 if fx['fluid'] == 'compressible' else 3e5
    heat = ('type outletMappedUniformInletHeatAddition; outletPatch inlet; Q %r; TMin 250; TMax 500; '
            'value uniform 300;' % q)
    a = rows.arm(name, 'T', 'outlet', [('T', 'outlet', heat), ('T', 'inlet', inlet)],
                 [('T', 'outlet', 'type fixedValue; value uniform 300;'), ('T', 'inlet', inlet)])
    if reverse:
        rev = 'uniform (%r 0 0)' % -rows.u_speed(fx)
        a['edits'] = [('U', 'inlet', 'type fixedValue; value %s;' % rev)] + a['edits']
        a['internal'] = {'U': rev}
    return a


def b_heat_first(fx, base):
    mx = 'type mixed; refValue uniform 350; refGradient uniform 0; valueFraction uniform 0.3; value uniform 300;'
    return [heat_first(fx, 'T_outlet_io', IO + ' value uniform 300;'),
            heat_first(fx, 'T_outlet_mixed', mx),
            heat_first(fx, 'T_outlet_oi', OI, reverse=False),
            heat_first(fx, 'T_outlet_ufg', 'type uniformFixedGradient; uniformGradient constant 0; value uniform 320;')]


# a time-varying fixed outlet T after the heat addition: it reads the value the outlet's last update set
# (uniformFixedValueFvPatchField.C:171-182, heRhoThermo.C:112), before the first EEqn the stored `value`, not this EEqn's
RAMP = 'type uniformFixedValue; uniformValue table ((0 300) (100 400));'
RAMP_EXPR = 'type uniformFixedValue; uniformValue { type expression; expression #{ 300 + time() #}; }'


def b_heat_ramp_outlet(fx, base):
    """the outlet's T a table ramp, at the table's start or a `value` off it, and an `expression` ramp; and the table
    ramp on `inlet` read by a heat addition on `outlet`, this EEqn's value. Wrong: the heat-addition patch fixed at 300,
    the same outlet; for the start arm, the outlet's `value` at the table's start"""
    return [heat_outlet(fx, 'T_inlet', RAMP + ' value uniform 300;'),
            heat_outlet(fx, 'T_inlet_start', RAMP + ' value uniform 250;', wrong_outlet=RAMP + ' value uniform 300;'),
            heat_outlet(fx, 'T_inlet_expression', RAMP_EXPR + ' value uniform 300;'),
            heat_first(fx, 'T_outlet_first', RAMP + ' value uniform 300;', reverse=False)]


# rhoCentralFoam: a uniformFixedGradient or uniformMixed outlet T keeps its `value` until its first update
# (uniformFixedGradientFvPatchField.C:73-80, uniformMixedFvPatchField.C:111-118), so the heat addition's first read at
# rhoCentralFoam.C:265 is that value

def b_heat_value_outlet(fx, base):
    """the outlet's T a uniformFixedGradient 200 or a uniformMixed at fraction 0.3 of 350, each with `value` 320.
    Wrong: the inlet fixed at 300, the same outlet"""
    ufg = 'type uniformFixedGradient; uniformGradient constant 200; value uniform 320;'
    umx = ('type uniformMixed; uniformValue constant 350; uniformGradient constant 0; uniformValueFraction constant 0.3; '
           'value uniform 320;')
    return [heat_outlet(fx, 'T_inlet_ufg', ufg), heat_outlet(fx, 'T_inlet_umx', umx)]


# ...a thermal condition or heat addition first, as its own update in that pass leaves it (fixedEnergyFvPatchScalarField.C:
# 108, outletMappedUniformInletHeatAdditionFvPatchField.C:176). Wrong: the heat-addition patch fixed
TT = 'type totalTemperature; T0 uniform 310; gamma 1.4; value uniform %r;'
IOTT = 'type inletOutletTotalTemperature; T0 uniform 310; gamma 1.4; value uniform %r;'
EWHF = 'type externalWallHeatFluxTemperature; kappaMethod fluidThermo; mode flux; q uniform 2000; value uniform 350;'


def heat_reading(outlet, q=1e4):
    return ('type outletMappedUniformInletHeatAddition; outletPatch %s; Q %r; TMin 250; TMax 500; value uniform 300;'
            % (outlet, q))


def b_heat_tt_first(fx, base):
    """the heat addition on `outlet` reading a totalTemperature `inlet` (T0 310) whose `value` 250 its first update moves"""
    return [heat_first(fx, 'T_outlet_tt', TT % 250.0, reverse=False)]


def b_heat_iott_first(fx, base):
    """the heat addition on `outlet` reading an inletOutletTotalTemperature `inlet` (T0 310)"""
    return [heat_first(fx, 'T_outlet_iott', IOTT % 310.0, reverse=False)]


def b_heat_ewhf_first(fx, base):
    """the heat addition on `bottom` reading an externalWallHeatFluxTemperature `top` (2000 W/m2). Wrong: bottom at 350"""
    return [rows.arm('T_bottom', 'T', 'bottom', [('T', 'bottom', heat_reading('top')), ('T', 'top', EWHF)],
                     [('T', 'bottom', 'type fixedValue; value uniform 350;'), ('T', 'top', EWHF)])]


def b_heat_heat_first(fx, base):
    """the heat addition on `bottom` reading `inlet`, itself a heat addition reading `outlet`. Wrong: bottom at 350"""
    a = ('T', 'inlet', heat_reading('outlet'))
    return [rows.arm('T_bottom', 'T', 'bottom', [a, ('T', 'bottom', heat_reading('inlet'))],
                     [a, ('T', 'bottom', 'type fixedValue; value uniform 350;')])]


# rhoCentralFoam's heat addition reading a patch that comes first: OpenFOAM reads that patch's T as its own Tw.evaluate()
# has just set it, which brae forms for a fixedValue, zeroGradient or fixedGradient patch only and refuses otherwise
def heat_bottom_reading_top(top):
    """the heat addition on `bottom` reading `top`, a wall before it, whose T is `top`"""
    heat = ('type outletMappedUniformInletHeatAddition; outletPatch top; Q 3e5; TMin 250; TMax 500; '
            'value uniform 300;')
    return [('T', 'bottom', heat), ('T', 'top', top)]


def b_heat_first_refused(fx, base):
    """the heat addition on `bottom` reading a mixed `top` (fraction 0.3 of 400): brae refuses it by name. OpenFOAM
    runs it; brae run past the refusal misses OpenFOAM's T on `bottom` by 4e-04"""
    mx = 'type mixed; refValue uniform 400; refGradient uniform 0; valueFraction uniform 0.3; value uniform 350;'
    a = rows.arm('T_bottom', 'T', 'bottom', heat_bottom_reading_top(mx), [])
    a['refused'] = r"its outlet 'top' does not come after it in the boundary"
    return [a]


# ...on the viscous step the e matrix updates the patch again (rhoCentralFoam.C:273-281) and the step keeps that update,
# not :265's; with transport mu 0 there is no e matrix (createFieldRefs.H:5-8), so :265's read is the one kept
def inviscid_constant(fx):
    """the fixture's thermophysicalProperties at transport mu 0"""
    props = fixtures.constant_files(fx)['thermophysicalProperties']
    assert 'transport { mu 0.5; Pr 0.7; }' in props
    return {'thermophysicalProperties': props.replace('transport { mu 0.5; Pr 0.7; }', 'transport { mu 0; Pr 0.7; }')}


def b_heat_first_plain(top):
    def b(fx, base):
        """the heat addition on `bottom` reading `top`, a wall before it, viscous and inviscid. Wrong: bottom fixed at
        350"""
        edits = heat_bottom_reading_top(top)
        wrong = [('T', 'bottom', 'type fixedValue; value uniform 350;'), ('T', 'top', top)]
        inv = rows.arm('T_bottom_inviscid', 'T', 'bottom', edits, wrong)
        inv['constant'] = inviscid_constant(fx)
        return [rows.arm('T_bottom', 'T', 'bottom', edits, wrong), inv]
    return b


# requireMatch false on nearestPatchFaceAMI (mappedPatchBase.C:1069-1076 reads it, calcAMI passes it to the AMI, .C:1132):
# the outlet laid on the inlet's plane half the height up, so the inlet's upper half overlaps it and the lower half
# overlaps nothing. A face with no overlap has no weights (faceAreaWeightAMI with requireMatch false keeps it unmatched),
# and interpolateToSource gives it zero: the inlet's lower half reads zero velocity. Wrong: the outlet laid over the
# inlet (rows_map's AMI_OFFSET, every face matched)

AMI_HALF_OFFSET = '(%r %r 0)' % (-fixtures.L, 0.5 * fixtures.H + 0.5 * DY)

# ...but not on rhoCentralFoam: there the inlet's lower half at zero velocity stops OpenFOAM's own run of the arm
# ("Negative initial temperature T0: -16.634482137852803" at t = 9e-05, Arrhenius 6890944). There the arm is the other
# half of requireMatch: the AMI's weights divided by their sum when it is true and by the face's area when it is false
# (normaliseWeights(requireMatch_, true), faceAreaWeightAMI.C:812; AMIInterpolation.C:178-196), so rows_map's AMI_OFFSET,
# whose bottom face is half covered, reads its one partner whole with requireMatch true and half of it with false. Wrong:
# the same offset, requireMatch at its default true


def no_match_offsets(fx):
    """the (right, wrong) offsets and requireMatch entries of a requireMatch false arm"""
    if fx['fluid'] == 'supersonic':
        return (rows_map.AMI_OFFSET, 'requireMatch false; '), (rows_map.AMI_OFFSET, '')
    return (AMI_HALF_OFFSET, 'requireMatch false; '), (rows_map.AMI_OFFSET, 'requireMatch false; ')


def b_mapped_field_no_match(fx, base):
    u = rows.u_speed(fx)
    tail = 'field U; value uniform (%r 0 0);' % u
    head = 'type mappedField; sampleMode nearestPatchFaceAMI; samplePatch outlet; '
    (ro, rm), (wo, wm) = no_match_offsets(fx)
    return [rows.arm('U_inlet_requireMatchFalse', 'U', 'inlet', [('U', 'inlet', head + rm + 'offset %s; %s' % (ro, tail))],
                     [('U', 'inlet', head + wm + 'offset %s; %s' % (wo, tail))])]


def b_mapped_mixed_field_no_match(fx, base):
    u = rows.u_speed(fx)
    mix = 'refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform 1;' % u
    head = 'type mappedMixedField; sampleMode nearestPatchFaceAMI; samplePatch outlet; '
    tail = '%s value uniform (%r 0 0);' % (mix, u)
    (ro, rm), (wo, wm) = no_match_offsets(fx)
    return [rows.arm('U_inlet_requireMatchFalse', 'U', 'inlet', [('U', 'inlet', head + rm + 'offset %s; %s' % (ro, tail))],
                     [('U', 'inlet', head + wm + 'offset %s; %s' % (wo, tail))])]


# nearestPatchFaceAMI AND nearestFace THROUGH THE MESH PATCH (mapped-meshAMI, mappedMixed-meshAMI). mappedPatchBase samples
# the same way whichever dictionary it is read from (mappedPatchBase.C:1322-1421), and mapped (mappedFixedValueFvPatchField)
# and mappedMixed take the mesh patch's (refCast<const mappedPatchBase>(p.patch())). brae ran both modes through the
# condition's own sampling (mappedField, mappedMixedField: rows_map's stencil arms) and refused them through the mesh
# patch; the same stencils (mapped::amiStencil, mapped::nearestFaceStencil) now take the mesh patch's sampling, and the
# AMI's keys from its dictionary (requireMatch; the others at their defaults, as blockMesh writes them back:
# AMIMethod faceAreaWeightAMI, restartUncoveredSourceFace true). Arms, as rows_map's stencil_field_arms: AMI on the outlet
# laid half a face up (AMI_OFFSET), wrong nearestPatchFace on the outlet face opposite; nearestFace at rows_map's
# nearest_face_offsets (written by changeDictionary, as above), wrong nearestCell at the same points; requireMatch false
# with the outlet laid half the height up (the inlet's lower half unmatched, zero), wrong the matched AMI.

def ami_patch(offset, extra=''):
    return 'mappedPatch; sampleMode nearestPatchFaceAMI; samplePatch outlet; %soffset %s' % (extra, offset)


INERT = 'sampleRegion region0;'
NONUNIFORM_FACE = 'offsetMode nonuniform; offsets %s;' % nearest_face_static()


def b_mapped_mesh_ami(fx, base):
    u = rows.u_speed(fx)
    entry = 'type mapped; interpolationScheme cell; setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (u, u)
    plain = 'type mapped; value uniform (%r 0 0);' % u
    face = [('U', 'inlet', plain)]
    ami = rows.arm('U_inlet_meshAMI', 'U', 'inlet', face, [], {'inlet': ami_patch(rows_map.AMI_OFFSET)},
                   {'inlet': rows_map.face_patch()})
    ami['system'] = {'changeDictionaryDict': change_boundary(INERT)}
    nf = mesh_arm('U_inlet_meshNearestFace', entry, 'mappedPatch; sampleMode nearestFace; offset (1.99 0 0)',
                  NONUNIFORM_FACE, 'sampleMode nearestCell; ' + NONUNIFORM_FACE)
    nf['patch_types'] = {'inlet': 'mappedPatch; sampleMode nearestFace; offset (1.99 0 0)'}
    (ro, rmk), (wo, wmk) = no_match_offsets(fx)
    rm = rows.arm('U_inlet_meshRequireMatchFalse', 'U', 'inlet', face, [], {'inlet': ami_patch(ro, rmk)},
                  {'inlet': ami_patch(wo, wmk)})
    rm['system'] = {'changeDictionaryDict': change_boundary(INERT)}
    return [ami, nf, rm]


def b_mixed_mesh_ami(fx, base):
    u = rows.u_speed(fx)
    face = [('U', 'inlet', 'type mappedMixed; value uniform (%r 0 0);' % u)]
    ami = rows.arm('U_inlet_meshAMI', 'U', 'inlet', face, [], {'inlet': ami_patch(rows_map.AMI_OFFSET)},
                   {'inlet': rows_map.face_patch()})
    (ro, rmk), (wo, wmk) = no_match_offsets(fx)
    rm = rows.arm('U_inlet_meshRequireMatchFalse', 'U', 'inlet', face, [], {'inlet': ami_patch(ro, rmk)},
                  {'inlet': ami_patch(wo, wmk)})
    return [ami, rm]


# ...and the internal-value pair the same way (mappedFixedInternalValue-meshAMI, mappedFixedPushedInternalValue-meshAMI):
# its face values mappedFixedValue's, and mappedFixedInternalValue's cells the sampled patch's patchInternalField sent
# through the same map (mappedFixedInternalValueFvPatchField.C:137-170: the AMI's interpolateToSource, mappedPatchBase
# Templates.C:36-46; nearestFace every boundary face's cells, zero on an internal face's sample), the pushed type's cells
# its face values (mappedFixedPushedInternalValueFvPatchField.C:98-111). Arms as mapped's, but nearestFace's wrong form:
# nearestCell is no mode of mappedFixedInternalValue (it stops, .C:123-134), so the wrong form is the mesh patch's own
# uniform offset (1.99 0 0), every face sampling the outlet. mappedVelocityFlux the same way (its U and phi on the sampled
# patch, or on every boundary face by nearestFace, sent through the map: mappedVelocityFluxFixedValueFvPatchField.C:
# 166-213), interFoam's air coming in at the inlet as in rows_map's row

def iv_mesh_ami(kind):
    def b(fx, base):
        u = rows.u_speed(fx)
        plain = 'type %s; value uniform (%r 0 0);' % (kind, u)
        entry = 'type %s; setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (kind, u, u)
        if kind == 'mappedVelocityFlux':
            # no setAverage there (mappedVelocityFluxFixedValueFvPatchField.C:166-213)
            entry = plain
        face = [('U', 'inlet', plain)]
        ami = rows.arm('U_inlet_meshAMI', 'U', 'inlet', face, [], {'inlet': ami_patch(rows_map.AMI_OFFSET)},
                       {'inlet': rows_map.face_patch()})
        ami['system'] = {'changeDictionaryDict': change_boundary(INERT)}
        nf = mesh_arm('U_inlet_meshNearestFace', entry, 'mappedPatch; sampleMode nearestFace; offset (1.99 0 0)',
                      NONUNIFORM_FACE, INERT)
        (ro, rmk), (wo, wmk) = no_match_offsets(fx)
        rm = rows.arm('U_inlet_meshRequireMatchFalse', 'U', 'inlet', face, [], {'inlet': ami_patch(ro, rmk)},
                      {'inlet': ami_patch(wo, wmk)})
        rm['system'] = {'changeDictionaryDict': change_boundary(INERT)}
        arms = [ami, nf, rm]
        if kind == 'mappedVelocityFlux' and fx['fluid'] == 'twoPhase':
            for a in arms:
                a['edits'] = a['edits'] + [('alpha.water', 'inlet', 'type fixedValue; value uniform 0;')]
        return arms
    return b


# timeVaryingMappedFixedValue's `perturb` (MappedFile.C:48 reads it, default 1e-5): pointToPointPlanarInterpolation moves
# every boundaryData point by perturb times a random position in their bounding box about its centre (Random(123456),
# pointToPointPlanarInterpolation.C:206-221) before the Delaunay triangulation and the weights, so a perturb of 0.05 moves
# the points, and the weights, by up to a twentieth of the box. rows_map's MappedFile variants' boundaryData (a profile
# in height, two planes of points). Wrong: the default perturb

def b_tvm_perturb(fx, base):
    u = rows.u_speed(fx)
    arms, extra = rows_map.b_time_varying_mapped_variants(fx, base)
    head = 'type timeVaryingMappedFixedValue; setAverage off; '
    tail = 'value uniform (%r 0 0);' % u
    a = rows.arm('U_inlet_perturb', 'U', 'inlet', [('U', 'inlet', head + 'perturb 0.05; ' + tail)],
                 [('U', 'inlet', head + tail)])
    return [a], extra


# timeVaryingMappedFixedValue's `points` (MappedFile.C:50, getOrDefault "points"): the name of the sample points file in
# constant/boundaryData/<patch> (read at MappedFile.C:497-503). The arm's file `pointsFlipped` holds rows_map's MappedFile
# variants' points upside down (each y as H - y), so the profile in height that the values carry lands reversed on the
# inlet. Wrong: the entry left out, the default file `points`

def b_tvm_points_name(fx, base):
    u = rows.u_speed(fx)
    arms, files = rows_map.b_time_varying_mapped_variants(fx, base)
    files = dict(files['constant'])
    ys = [fixtures.H * j / 8.0 for j in range(9)]
    pts = [(0.0, fixtures.H - y, z) for z in (0.0, 1.2 * fixtures.D) for y in ys]
    files['boundaryData/inlet/pointsFlipped'] = '%d\n(\n%s\n)\n' % (len(pts), '\n'.join('(%r %r %r)' % q for q in pts))
    head = 'type timeVaryingMappedFixedValue; setAverage off; '
    tail = 'value uniform (%r 0 0);' % u
    a = rows.arm('U_inlet_points', 'U', 'inlet', [('U', 'inlet', head + 'points pointsFlipped; ' + tail)],
                 [('U', 'inlet', head + tail)])
    return [a], {'constant': files}


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'
CHANGE = {'mesh_utils': ['changeDictionary']}


def with_change(builder):
    def b(fx, base):
        return builder(fx, base), dict(CHANGE)
    return b


TYPES = {
    'mapped-meshOffsetModes': ('any', with_change(b_mapped), ALL, False),
    'mappedFixedPushedInternalValue-meshOffsetModes': ('any', with_change(b_pushed), ALL, False),
    'mappedMixed-meshOffsetModes': ('any', with_change(b_mixed), ALL, False),
    'mappedFixedInternalValue-meshOffsetModes': ('any', with_change(b_internal), ALL, False),
    'mappedVelocityFlux-meshOffsetModes': ('any', with_change(b_velocity_flux), ALL, False),
    'mapped-meshAMI': ('any', with_change(b_mapped_mesh_ami), ALL, False),
    'mappedMixed-meshAMI': ('any', b_mixed_mesh_ami, ALL, False),
    'mappedFixedInternalValue-meshAMI': ('any', with_change(iv_mesh_ami('mappedFixedInternalValue')), ALL, False),
    'mappedFixedPushedInternalValue-meshAMI': ('any', with_change(iv_mesh_ami('mappedFixedPushedInternalValue')), ALL,
                                               False),
    'mappedVelocityFlux-meshAMI': ('any', with_change(iv_mesh_ami('mappedVelocityFlux')), ALL, False),
    'timeVaryingMappedFixedValue-perturb': ('any', b_tvm_perturb, ALL, True),
    'timeVaryingMappedFixedValue-pointsName': ('any', b_tvm_points_name, ALL, True),
    'outletMappedUniformInletHeatAddition-clip': ('any', b_heat_clip, 'rhoSimpleFoam rhoCentralFoam', True),
    'outletMappedUniformInletHeatAddition-inletOutletOutlet': ('ras', b_heat_io_outlet, 'rhoSimpleFoam', True),
    'outletMappedUniformInletHeatAddition-mixedOutlet': ('ras', b_heat_mixed_outlet, 'rhoSimpleFoam', True),
    'outletMappedUniformInletHeatAddition-outletInletOutletInflow': ('ras', b_heat_oi_outlet_inflow, 'rhoSimpleFoam',
                                                                     True),
    'outletMappedUniformInletHeatAddition-outletFirst': ('ras', b_heat_first, 'rhoSimpleFoam', True),
    'outletMappedUniformInletHeatAddition-rampOutlet': ('ras', b_heat_ramp_outlet, 'rhoSimpleFoam', True),
    'outletMappedUniformInletHeatAddition-valueOutlet': ('any', b_heat_value_outlet, 'rhoCentralFoam', True),
    'outletMappedUniformInletHeatAddition-outletFirstRefused': ('any', b_heat_first_refused, 'rhoCentralFoam', False),
    'outletMappedUniformInletHeatAddition-totalTemperatureFirst': ('ras', b_heat_tt_first, 'rhoSimpleFoam', True),
    'outletMappedUniformInletHeatAddition-inletOutletTotalTemperatureFirst': ('ras', b_heat_iott_first, 'rhoSimpleFoam',
                                                                              True),
    'outletMappedUniformInletHeatAddition-wallHeatFluxFirst': ('ras', b_heat_ewhf_first, 'rhoSimpleFoam', True),
    'outletMappedUniformInletHeatAddition-heatAdditionFirst': ('ras', b_heat_heat_first, 'rhoSimpleFoam', True),
    'outletMappedUniformInletHeatAddition-outletFirstFixedValue': ('any', b_heat_first_plain('type fixedValue; value '
                                                                                             'uniform 400;'),
                                                                   'rhoCentralFoam', False),
    'outletMappedUniformInletHeatAddition-outletFirstZeroGradient': ('any', b_heat_first_plain('type zeroGradient;'),
                                                                     'rhoCentralFoam', False),
    'outletMappedUniformInletHeatAddition-outletFirstFixedGradient': ('any', b_heat_first_plain('type fixedGradient; '
                                                                                                'gradient uniform 2000;'),
                                                                      'rhoCentralFoam', False),
    'mappedField-requireMatchFalse': ('any', b_mapped_field_no_match, ALL, True),
    'mappedMixedField-requireMatchFalse': ('any', b_mapped_mixed_field_no_match, ALL, True),
}
