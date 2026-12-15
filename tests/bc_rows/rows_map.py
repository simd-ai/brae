"""The mapped conditions of unit U04 (Phase 2). rows.py reads TYPES here (unit_types); timeVaryingMappedFixedValue's row is
rows.py's own.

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


def b_mapped(fx, base):
    """U on the inlet, a nearestCell mappedPatch: each face the velocity of the cell a quarter of the channel down
    (mappedFixedValueFvPatchField.C:114-135, mappedPatchFieldBase.C:630-694), scaled to the inflow's mean (setAverage,
    :788-802), as pitzDailyMapped's inlet. Wrong: fixedValue at the inflow, the sample never taken"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mapped; interpolationScheme cell; setAverage true; average (%r 0 0); value uniform (%r 0 0);'
                        % (u, u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', fixed(u))], {'inlet': cell_patch()})]


def b_mapped_field(fx, base):
    """U on the inlet, a plain patch whose condition carries the sampling itself (mappedFieldFvPatchField.C:47-58 reads
    mappedPatchBase's dictionary, mappedPatchBase.C:1322-1421): nearestCell a quarter of the channel down, scaled to the
    inflow's mean. Wrong: fixedValue at the inflow"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedField; sampleMode nearestCell; offset (%r 0 0); field U; interpolationScheme cell; '
                        'setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (OFFSET_CELL, u, u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', fixed(u))])]


def b_mapped_mixed(fx, base):
    """U on the inlet, a nearestPatchFace mappedPatch on the outlet: refValue the outlet's cells, valueFraction
    deltaCoeffs_nbr/(deltaCoeffs_nbr + deltaCoeffs) (mappedMixedFvPatchField.C:178-214), started as a fixedValue at
    `value` (:79-89). Wrong: mapped, the outlet's values taken whole (valueFraction 1)"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedMixed; value uniform (%r 0 0);' % u)]
    w = [('U', 'inlet', 'type mapped; value uniform (%r 0 0);' % u)]
    return [rows.arm('U_inlet', 'U', 'inlet', e, w, {'inlet': face_patch()})]


def b_mapped_mixed_field(fx, base):
    """mappedMixed's coupling with its own mappedPatchBase on a plain inlet (mappedMixedFieldFvPatchField.C:54-64,
    136-170): the outlet's cells through nearestPatchFace. Its dictionary constructor is mixed's, which requires the
    three mixed entries (mixedFvPatchField.C:58). Wrong: mappedField with the same sampling, valueFraction 1"""
    u = rows.u_speed(fx)
    s = 'sampleMode nearestPatchFace; samplePatch outlet; offset (%r 0 0);' % fixtures.L
    mix = 'refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform 1;' % u
    e = [('U', 'inlet', 'type mappedMixedField; %s %s value uniform (%r 0 0);' % (s, mix, u))]
    w = [('U', 'inlet', 'type mappedField; %s value uniform (%r 0 0);' % (s, u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, w)]


def b_mapped_fixed_internal(fx, base):
    """U on the inlet, a nearestPatchFace mappedPatch on the outlet (nearestCell is a fatal error for it,
    mappedFixedInternalValueFvPatchField.C:123-134): the outlet's values on the inlet faces AND the outlet's cells written
    into the inlet's cells (:181-183). Wrong: mapped, the inlet's cells left alone"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedFixedInternalValue; value uniform (%r 0 0);' % u)]
    w = [('U', 'inlet', 'type mapped; value uniform (%r 0 0);' % u)]
    return [rows.arm('U_inlet', 'U', 'inlet', e, w, {'inlet': face_patch()})]


def b_mapped_fixed_pushed(fx, base):
    """U on the inlet, a nearestCell mappedPatch: the sampled values on the inlet faces AND pushed into the inlet's cells
    (mappedFixedPushedInternalValueFvPatchField.C:98-111). Wrong: mapped, the inlet's cells left alone"""
    u = rows.u_speed(fx)
    tail = 'interpolationScheme cell; setAverage true; average (%r 0 0); value uniform (%r 0 0);' % (u, u)
    e = [('U', 'inlet', 'type mappedFixedPushedInternalValue; ' + tail)]
    w = [('U', 'inlet', 'type mapped; ' + tail)]
    return [rows.arm('U_inlet', 'U', 'inlet', e, w, {'inlet': cell_patch()})]


def b_mapped_flow_rate(fx, base):
    """U on the inlet, a nearestPatchFace mappedPatch on the outlet: -nf times the outlet's flux over the face area,
    divided by the inlet's rho under a mass flux (mappedFlowRateFvPatchVectorField.C:107-182). Wrong: fixedValue at the
    inflow"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedFlowRate; nbrPhi phi; value uniform (%r 0 0);' % u)]
    return [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', fixed(u))], {'inlet': face_patch()})]


def b_mapped_velocity_flux(fx, base):
    """U on the inlet, a nearestPatchFace mappedPatch on the outlet: the outlet's velocity, and the outlet's flux written
    into the inlet's flux (mappedVelocityFluxFixedValueFvPatchField.C:141-229). Wrong: mapped, the velocity alone; on
    rhoCentralFoam fixedValue at the inflow, since that solver rebuilds phi from its reconstructed states at every step
    and the written flux never reaches a result (the two OpenFOAM runs agree to the last digit, measured)"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type mappedVelocityFlux; phi phi; value uniform (%r 0 0);' % u)]
    w = [('U', 'inlet', 'type mapped; value uniform (%r 0 0);' % u)]
    if fx['fluid'] == 'supersonic':
        w = [('U', 'inlet', fixed(u))]
    return [rows.arm('U_inlet', 'U', 'inlet', e, w, {'inlet': face_patch()})]


def b_outlet_mapped_uniform_inlet(fx, base):
    """U on the inlet: the outlet's flux-weighted mean velocity times `fraction`, uniform over the inlet, once a time step
    (outletMappedUniformInletFvPatchField.C:291-419). Wrong: fixedValue at the inflow, the outlet never read"""
    u = rows.u_speed(fx)
    e = [('U', 'inlet', 'type outletMappedUniformInlet; outlets { outlet { fraction 0.98; } } value uniform (%r 0 0);'
                        % u)]
    return [rows.arm('U_inlet', 'U', 'inlet', e, [('U', 'inlet', fixed(u))])]


def b_outlet_mapped_heat(fx, base):
    """T on the inlet: the outlet's flux-weighted mean temperature plus Q/(sum(phi) average(Cp)), clamped to [TMin, TMax]
    (outletMappedUniformInletHeatAdditionFvPatchField.C:123-188). Q gives about 15 K over the fixture's mass flow. Wrong:
    fixedValue at the inflow's 300 K, the outlet never read"""
    q = 1e4 if fx['fluid'] == 'compressible' else 3e5
    e = [('T', 'inlet', 'type outletMappedUniformInletHeatAddition; outletPatch outlet; Q %r; TMin 250; TMax 500; '
                        'value uniform 300;' % q)]
    return [rows.arm('T_inlet', 'T', 'inlet', e, [('T', 'inlet', 'type fixedValue; value uniform 300;')])]


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

# type -> (closure, builder, the solvers it is gated in, restart): rows.py's TYPES form. Restart where the solver's
# write has to carry the condition's own entries back (every ported one), so a re-read that lost them is caught.
TYPES = {
    'mapped': ('any', b_mapped, ALL, True),
    'mappedField': ('any', b_mapped_field, ALL, True),
    'mappedMixed': ('any', b_mapped_mixed, ALL, False),
    'mappedMixedField': ('any', b_mapped_mixed_field, ALL, False),
    'mappedFixedInternalValue': ('any', b_mapped_fixed_internal, ALL, False),
    'mappedFixedPushedInternalValue': ('any', b_mapped_fixed_pushed, ALL, False),
    'mappedFlowRate': ('any', b_mapped_flow_rate, ALL, True),
    'mappedVelocityFlux': ('any', b_mapped_velocity_flux, ALL, False),
    'outletMappedUniformInlet': ('any', b_outlet_mapped_uniform_inlet, ALL, True),
    'outletMappedUniformInletHeatAddition': ('any', b_outlet_mapped_heat, 'rhoSimpleFoam rhoCentralFoam', True),
}
