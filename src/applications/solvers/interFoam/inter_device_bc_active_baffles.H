// inter_device_bc_active_baffles.H -- the opening baffles: refusals, side cells and their update
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// activeBaffleVelocity and activePressureForceBaffleVelocity on U: their refusals, the side cells and the wall's
// place on the device's boundary, and baffleUpdate, which the forces hook calls at U's first fvMatrix of each time
// step (the open fraction and the areas, refreshed in place on the device).
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // THE OPENING BAFFLES (activeBaffleVelocity, activePressureForceBaffleVelocity on U: active_baffle_velocity_cpp.cuh),
    // updated once a time index at the forces hook (baffleUpdate, its call says why there), with the clock the PID
    // controller's update takes (the run's start index plus the step) and p as OpenFOAM's registered p stands at UEqn:
    // the last corrector's `p == p_rgh + rho*gh` (pEqn.H), which the device's p holds once a pressure step has formed
    // it, and createFields' at the first step (f.p). The areas go to the host geometry (the mesh's own, as the cyclicACMI
    // rescale writes it) and from it, in place, to the device copies that hold them:
    //   the device mesh's Sf and magSf on the walls' faces (the internal faces and the other patches do not move);
    //   |Sf| for phig (dMagSf, rebuilt whole at its own address);
    //   the cyclic pairs' Sf and magSf (refreshDeviceCyclicAreas);
    //   U's device boundary, built whole at the momentum hook's next call once the geometry count moves.
    // Kept as the cyclicACMI rescale keeps them: the volumes, centres, weights and delta coefficients, which a static
    // mesh never recomputes. ddtCorr's flux of U.oldTime() is formed in the pressure step from the areas as they stand.
    // CONTROL BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN=1: the fraction kept where it starts; CONTROL
    // BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED=1: the fraction moves and the areas stay the mesh's own.
    std::vector<activeBaffle::Baffle> baffles = activeBaffle::collect(fvp, g, f.U, cyclics);
    std::vector<std::size_t> baffleSideStart;
    std::vector<label> baffleSideCells;
    std::vector<label> baffleWallBnd;
    DeviceBuffer<label> dBaffleSideCells;
    DeviceBuffer<scalar> dBaffleSideP;
    if (!baffles.empty())
    {
        const std::string who = "brae interFoam -device: U patch `" + baffles.front().name + "` (" +
                                baffles.front().type + "): ";
        // a closure's device boundary arrays are built once (the cyclicACMI refusal above): they would keep the areas
        // the wall had before the baffle moved
        if (f.turbulence.on)
        {
            throw std::runtime_error(who + "under a turbulence model, whose boundary arrays are built once and would keep "
                                     "the wall's starting areas. Carried laminar only.");
        }
        if (dyn || (f.amr && f.amr->active))
        {
            throw std::runtime_error(who + "on a moving or refining mesh; the baffle's starting areas are the static "
                                     "mesh's. Carried on a static mesh only.");
        }
        if (acmi && acmi->scaled())
        {
            throw std::runtime_error(who + "beside a cyclicACMI whose scale moves the mesh's areas too; the two are not "
                                     "composed. Refused.");
        }
        if (f.pimple.frozenFlow)
        {
            throw std::runtime_error(who + "under frozenFlow, which constructs no UEqn and so never updates the baffle "
                                     "(interFoam.C); the forces hook that carries the update runs before the frozen "
                                     "flow's return. Refused.");
        }
        if (f.ddtU == DdtScheme::CrankNicolson)
        {
            throw std::runtime_error(who + "under CrankNicolson, whose ddtCorr keeps the pair's old corrections across "
                                     "steps on the areas they were formed on; not carried. Refused.");
        }
        // the areas are written into the mesh's own geometry, which this loop reads as `g`
        if (!mutableMesh || mutableMesh->g != &g)
        {
            throw std::runtime_error(who + "the loop was not handed the mesh's geometry to rescale. Refused.");
        }
        for (const activeBaffle::Baffle& b : baffles)
        {
            baffleSideStart.push_back(baffleSideCells.size());
            const std::vector<label> side = activeBaffle::sideCells(b, fvp);
            baffleSideCells.insert(baffleSideCells.end(), side.begin(), side.end());
            // the wall's first face on the uncoupled boundary layout the device mesh's boundary half has
            // (deviceMeshGeometryHost)
            label off = 0;
            for (label pj = 0; pj < b.wall; ++pj)
            {
                if (!isCoupledInterfaceType(fvp[static_cast<std::size_t>(pj)].type))
                {
                    off += fvp[static_cast<std::size_t>(pj)].size;
                }
            }
            baffleWallBnd.push_back(off);
            std::printf("  %s on %s: the open fraction moved at U's first fvMatrix of each time step, and the areas of "
                        "the wall and of the pair %s/%s split by it (the device geometry refreshed in place)\n",
                        b.type.c_str(),
                        b.name.c_str(),
                        fvp[static_cast<std::size_t>(b.cyclic)].name.c_str(),
                        fvp[static_cast<std::size_t>(b.nbr)].name.c_str());
        }
        dBaffleSideCells.copyFrom(baffleSideCells);
        baffleUpdate = [&]()
        {
            static const bool frozen = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN") != nullptr;
            static const bool unscaled = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED") != nullptr;
            const long timeIndex = static_cast<long>(f.startTimeIndex) + static_cast<long>(stepIndex);
            std::vector<scalar> ps;
            if (pForHooks && pForHooks->size() == static_cast<std::size_t>(m.nCells()))
            {
                deviceGatherIndexed(*pForHooks, dBaffleSideCells, dBaffleSideP);
                ps = dBaffleSideP.host();
            }
            else
            {
                ps.reserve(baffleSideCells.size());
                for (const label c : baffleSideCells)
                {
                    ps.push_back(f.p[static_cast<std::size_t>(c)]);
                }
            }
            bool moved = false;
            for (std::size_t k = 0; k < baffles.size(); ++k)
            {
                const bool now = activeBaffle::update(baffles[k],
                                                      timeIndex,
                                                      stepDeltaT,
                                                      ps.data() + baffleSideStart[k],
                                                      fvp,
                                                      frozen);
                moved = moved || now;
                // the writer's open fraction (ActiveBaffleVelocityPatchField::State)
                auto* ab = dynamic_cast<ActiveBaffleVelocityPatchField*>(
                    f.U.boundary[static_cast<std::size_t>(baffles[k].wall)].get());
                ab->state().set = true;
                ab->state().openFraction = baffles[k].openFraction;
            }
            if (!moved || unscaled)
            {
                return;
            }
            for (const activeBaffle::Baffle& b : baffles)
            {
                activeBaffle::setAreas(b, fvp, *mutableMesh->g);
            }
            const auto put = [](
                DeviceBuffer<scalar>& d,
                std::size_t offset,
                const std::vector<scalar>& v)
            {
                if (v.empty()) return;
                if (offset + v.size() > d.size())
                {
                    throw std::runtime_error("brae interFoam -device: an opening baffle's areas fall outside the device "
                                             "mesh's arrays");
                }
                cudaCheck(cudaMemcpy(d.data() + offset, v.data(), v.size()*sizeof(scalar), cudaMemcpyHostToDevice),
                          "active baffle areas");
            };
            for (std::size_t k = 0; k < baffles.size(); ++k)
            {
                const FvPatch& W = fvp[static_cast<std::size_t>(baffles[k].wall)];
                const std::size_t n = static_cast<std::size_t>(W.size);
                std::vector<scalar> sx(n), sy(n), sz(n), ms(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t fi = static_cast<std::size_t>(W.start) + i;
                    sx[i] = g.Sf()[fi].x;
                    sy[i] = g.Sf()[fi].y;
                    sz[i] = g.Sf()[fi].z;
                    ms[i] = g.magSf()[fi];
                }
                const std::size_t all = static_cast<std::size_t>(dm.nInternalFaces) +
                                        static_cast<std::size_t>(baffleWallBnd[k]);
                put(dm.Sfx, all, sx);
                put(dm.Sfy, all, sy);
                put(dm.Sfz, all, sz);
                put(dm.magSf, all, ms);
            }
            dMagSf.copyFrom(magSfAll());
            refreshDeviceCyclicAreas(dCyc, cyclics, g, fvp);
            ++meshGeometryEpoch;
        };
    }
