// inter_device_bc_u_inlet_setup.H -- U's synthetic-turbulence inlets and the mapped family, built once
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// U's synthetic-turbulence inlets (turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet) and the mapped
// family's U updates (InterMappedU), built once before the time loop, with their refusals (a moving or refining mesh;
// a mapped internal-value write under a ddt scheme with an old-old level). Their updates run in the U hook
// (inter_device_bc_u_updates.H).
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // the synthetic-turbulence inlets on U (turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet), drawn once a
    // time index at U's first updateCoeffs of the step, the momentum assembly (turbulent_inlet_draws_cpp.cuh). On a
    // moving or adapting mesh the patch the box or the eddies were built on moves: not ported, refused by name
    TurbulentInletDraws turbulentInlets(m, g, fvp, f.U);
    if (!turbulentInlets.empty() && (dyn || (f.amr && f.amr->active)))
    {
        throw std::runtime_error("brae interFoam: U patch(es) " + turbulentInlets.names(fvp) + " draw a synthetic-"
                                 "turbulence inlet, built once on the patch as it is; on a moving or adapting mesh that "
                                 "is not ported. Refusing rather than drawing on the start's geometry.");
    }
    // the mapped family on U (inter_mapped_cpp.cuh), its sampling resolved once on the mesh as read; a moving or refining
    // mesh is refused where U is read (inter_case_cpp.cu). The internal-value pair writes U's cells from the U hook, which
    // is handed them as const: mappedUCells holds the step's own buffers, set where they are made, and the hook checks
    // it was handed those
    InterMappedU mappedU(m, g, fvp, f.U);
    DeviceBuffer<scalar>* mappedUCells[3] = {nullptr, nullptr, nullptr};
    // ...and its write at the FIRST assembly of a run reaches U's old-time level too: U.oldTime() does not exist yet
    // there (Euler writes no U_0), the fvMatrix constructor's updateCoeffs writes the cells (fvMatrix.C:396 through
    // boundaryFieldRef, whose storeOldTimes stores nothing without an old level, GeometricField.C:904-918), and fvm::ddt
    // then creates the old level as a copy of U as it stands (EulerDdtScheme.C:437-470, GeometricField.C:945-976). With a
    // U_0 in the start directory (readOldTimeIfPresent, GeometricField.C:130) storeOldTimes takes the old level before the
    // write. MEASURED on tests/bc_rows' interFoam fixture, mappedFixedPushedInternalValue sampling the outlet's values
    // (value (0 0 0) at the start, the cells (0.2 0 0)): U 2.9e-03 from OpenFOAM at step 20 with the old level taken
    // before the write (Arrhenius 6805685). The schemes with an old-old level (CrankNicolson, backward) create and rotate
    // it on other terms, which is not ported: refused. CONTROL BRAE_CONTROL_MAPPED_OLD_BEFORE_WRITE=1: the old level taken
    // before the write, as before
    DeviceBuffer<scalar>* mappedUOld[3] = {nullptr, nullptr, nullptr};
    bool mappedFirstAssemblyDone = false;
    const bool mappedUOldRead = std::filesystem::exists(startDir + "/U_0")
                             || std::filesystem::exists(startDir + "/U_0.gz");
    if (mappedU.writesCells() && f.ddtU != DdtScheme::Euler && f.ddtU != DdtScheme::localEuler)
    {
        throw std::runtime_error("brae interFoam: U patch(es) " + mappedU.names(fvp) + ": a mapped internal-value U "
                                 "patch writes U's cells at the first assembly, before OpenFOAM creates U's old-time "
                                 "levels; under a ddt scheme with an old-old level (CrankNicolson, backward) how those "
                                 "levels take the write is not ported. Refused.");
    }
