// inter_device_bc_u_device_boundary.H -- U's device boundary: refreshed or rebuilt, and the values out
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The rest of the U hook: U's device boundary after the updates (the key, the state refreshed or the boundary
// built whole), and the patch values out, an empty patch's mirrored on the GPU, with their bitwise checks.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
        // The boundary the last FULL build left in this same object keeps its geometry and masks, and only the
        // patches' state is built and uploaded (refreshDeviceVectorBoundaryState) -- where everything the other
        // arrays are built from is unchanged (deviceVectorBoundaryShape: a mesh that moves, or a cyclicACMI whose
        // open fraction moves, changes it and is rebuilt). MEASURED on RAS/DTCHull: the full build 16 ms a call,
        // three calls a step; the hook 76 ms a step before, 32 after. BRAE_CONTROL_U_BOUNDARY_FULL=1 builds it
        // whole every call -- the identity check's other arm; BRAE_CONTROL_U_BOUNDARY_STALE=1 skips the refresh --
        // its control.
        static const bool uBoundaryFull = std::getenv("BRAE_CONTROL_U_BOUNDARY_FULL") != nullptr;
        static const bool uBoundaryStale = std::getenv("BRAE_CONTROL_U_BOUNDARY_STALE") != nullptr;
        part.emplace("U hook: the device boundary's key");
        const std::vector<DeviceBoundaryRange>& ranges = plan.ranges;
        const std::size_t nBndAll = plan.nBndAll;
        const std::size_t nHostFaces = plan.nHostFaces;
        const bool emptyOnDevice = plan.emptyOnDevice;
        if (emptyOnDevice)
        {
            static bool said = false;
            if (!said)
            {
                said = true;
                std::printf("  U boundary: an empty patch's entries stay on the GPU, mirrored from its cells "
                            "(%zu of %zu boundary faces are the host's); BRAE_CONTROL_U_EMPTY_FROM_HOST=1 builds "
                            "and uploads them all\n", nHostFaces, nBndAll);
            }
        }
        const bool evaluated = call != DeviceUBoundaryCall::assembly;
        auto mirrorEmpty = [&](
            DeviceBuffer<scalar>& ox,
            DeviceBuffer<scalar>& oy,
            DeviceBuffer<scalar>& oz)
        {
            if (uEmptyNoMirror) return;
            const int nB = dm.nBndFaces;
            mirrorEmptyFacesKernel<<<(nB + 255)/256, 256, 0, cudaStreamPerThread>>>(
                nB,
                dm.bndIsEmpty.data(),
                dm.bndCell.data(),
                ux.data(),
                uy.data(),
                uz.data(),
                ox.data(),
                oy.data(),
                oz.data());
            cudaCheck(cudaGetLastError(), "mirrorEmptyFacesKernel");
        };
        {
            // the key first, which is cheap: equal keys give equal non-state arrays (deviceVectorBoundaryShape),
            // so only the state is built; otherwise everything is, and checked against the last full build
            DeviceVectorBoundaryShape shape = deviceVectorBoundaryShape(f.U, fvp, g, emptyOnDevice);
            const bool sameShape = !uBoundaryFull && uBoundaryBuiltIn == &db && shape == uBoundaryBuiltShape
                                && uBoundaryBuiltEpoch == meshGeometryEpoch
                                && uBoundaryBuiltAddressing == dm.addressingId;
            if (sameShape)
            {
                part.emplace("U hook: the device boundary's state refreshed");
                if (!uBoundaryStale && emptyOnDevice)
                {
                    refreshDeviceVectorBoundaryState(
                        db,
                        deviceVectorBoundaryArrays(f.U, fvp, g, false, true, true),
                        &ranges);
                    if (evaluated)
                    {
                        mirrorEmpty(db.comp[0].refValue, db.comp[1].refValue, db.comp[2].refValue);
                    }
                    if (uEmptyCheck)
                    {
                        const DeviceVectorBoundaryHost all = deviceVectorBoundaryArrays(f.U, fvp, g, false, true);
                        for (int k = 0; k < 3; ++k)
                        {
                            sameOnDevice("refValue", k, db.comp[k].refValue, all.ref[k]);
                            sameOnDevice("valueFraction", k, db.comp[k].valueFraction, all.vf[k]);
                            sameOnDevice("refGrad", k, db.comp[k].refGrad, all.rg[k]);
                            sameOnDevice("the stored inletOutlet value", k, db.comp[k].ioStored, all.iost[k]);
                        }
                    }
                }
                else if (!uBoundaryStale)
                {
                    refreshDeviceVectorBoundaryState(db, deviceVectorBoundaryArrays(f.U, fvp, g, false, true));
                }
            }
            else
            {
                part.emplace("U hook: the device boundary built whole");
                uEmptyCurrent();
                db = uploadDeviceVectorBoundary(deviceVectorBoundaryArrays(f.U, fvp, g, false));
                uBoundaryBuiltIn = &db;
                uBoundaryBuiltShape = std::move(shape);
                uBoundaryBuiltEpoch = meshGeometryEpoch;
                uBoundaryBuiltAddressing = dm.addressingId;
            }
        }
        part.reset();
        if (!ubOut) return;
        part.emplace("U hook: the patch values out");
        // AN `empty` PATCH'S ENTRIES ARE READ ON THE DEVICE, here and in the state arrays above: MEASURED with NaN
        // written over them, RAS/weirOverflow stops in its second step. brae's empty patch mirrors its cells
        // and the kernels' terms there vanish or cancel, so they have to stay current -- on the device, from the
        // device's own U (mirrorEmptyFacesKernel), where the buffers are already this step's.
        // AT THE ASSEMBLY THE VALUES ARE THE STORED ONES, and an empty patch's stored values are its cells' at the
        // last evaluate -- which are its cells' now where nothing has moved U since: the step's `ub` is new at
        // every step, so the assembly call uploaded every boundary face's value, 324,160 of them on
        // streamFunction for 4,160 that are not the mirror. So it mirrors too, on the faces the last evaluated
        // call mirrored on; the first call of a run and the first after the faces change go up whole, as before.
        // MEASURED 2026-10-06: the values out 1.2 -> 0.2 ms a step on streamFunction, the step 26.2 -> 24.8; the
        // bitwise check below passes at every call of all 42 tutorials (runs/bench/readers/census_u_hook).
        // BRAE_CONTROL_U_EMPTY_ASSEMBLY_WHOLE=1 uploads them whole at every assembly -- the identity gate's
        // other arm; the check below is the oracle at this call as at the others, and
        // BRAE_CONTROL_U_EMPTY_ASSEMBLY_STALE=1 its control here: the assembly's mirror is skipped, so the new
        // buffer's empty entries are whatever the pool handed over.
        static const bool assemblyWhole = std::getenv("BRAE_CONTROL_U_EMPTY_ASSEMBLY_WHOLE") != nullptr;
        static const bool assemblyStale = std::getenv("BRAE_CONTROL_U_EMPTY_ASSEMBLY_STALE") != nullptr;
        const bool mirrorsAtAssembly = !evaluated && !assemblyWhole && uMirroredOnce
                                    && uMirroredOnAddressing == dm.addressingId;
        if (emptyOnDevice && !evaluated && mirrorsAtAssembly)
        {
            for (int k = 0; k < 3; ++k)
            {
                ubOut[k].resize(nBndAll);
            }
        }
        if (emptyOnDevice && (evaluated || mirrorsAtAssembly) && ubOut[0].size() == nBndAll
         && ubOut[1].size() == nBndAll && ubOut[2].size() == nBndAll)
        {
            if (evaluated)
            {
                uMirroredOnAddressing = dm.addressingId;
                uMirroredOnce = true;
            }
            std::vector<scalar> pack(3*nHostFaces);
            std::size_t at = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type) || fvp[pi].type == "empty") continue;
                for (const vector& u : f.U.boundary[pi]->value())
                {
                    pack[at] = u.x;
                    pack[nHostFaces + at] = u.y;
                    pack[2*nHostFaces + at] = u.z;
                    ++at;
                }
            }
            if (at != nHostFaces)
            {
                throw std::runtime_error("brae interFoam: U's patches do not hold a value a face.");
            }
            if (nHostFaces > 0)
            {
                uValuesStage.copyFrom(pack);
            }
            deviceScatterRuns(uValuesStage, nHostFaces, ranges, {&ubOut[0], &ubOut[1], &ubOut[2]}, {0, 1, 2});
            if (evaluated || !assemblyStale)
            {
                mirrorEmpty(ubOut[0], ubOut[1], ubOut[2]);
            }
            if (!evaluated)
            {
                static bool saidAssembly = false;
                if (!saidAssembly)
                {
                    saidAssembly = true;
                    std::printf("  U boundary: at the momentum assembly an empty patch's stored values are mirrored "
                                "on the GPU too, and only the other patches' go up; "
                                "BRAE_CONTROL_U_EMPTY_ASSEMBLY_WHOLE=1 uploads every face's\n");
                    if (assemblyStale)
                    {
                        std::printf("  *** CONTROL MODE: the assembly's mirror is skipped. This run is "
                                    "deliberately wrong. ***\n");
                    }
                }
            }
            if (uEmptyCheck)
            {
                std::vector<scalar> all[3];
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type)) continue;
                    for (const vector& u : f.U.boundary[pi]->value())
                    {
                        all[0].push_back(u.x);
                        all[1].push_back(u.y);
                        all[2].push_back(u.z);
                    }
                }
                for (int k = 0; k < 3; ++k)
                {
                    sameOnDevice(evaluated ? "the patch values" : "the stored patch values at the assembly", k,
                                 ubOut[k], all[k]);
                }
            }
            part.reset();
            return;
        }
        uEmptyCurrent();
        std::vector<scalar> bx, by, bz;
        std::size_t nOut = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (!isCoupledInterfaceType(fvp[pi].type)) nOut += static_cast<std::size_t>(fvp[pi].size);
        }
        bx.reserve(nOut);
        by.reserve(nOut);
        bz.reserve(nOut);
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            for (const vector& u : f.U.boundary[pi]->value())
            {
                bx.push_back(u.x);
                by.push_back(u.y);
                bz.push_back(u.z);
            }
        }
        ubOut[0].copyFrom(bx);
        ubOut[1].copyFrom(by);
        ubOut[2].copyFrom(bz);
        part.reset();
