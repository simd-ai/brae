// activeBaffleVelocity and activePressureForceBaffleVelocity
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::setActiveBaffles(
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U,
        const std::vector<CyclicInterface>& cyclics)
    {
        activeBaffles_ = activeBaffle::collect(fvp, g, U, cyclics);
        if (activeBaffles_.empty())
        {
            return;
        }
        const activeBaffle::Baffle& b0 = activeBaffles_.front();
        const std::string who = "brae: U patch '" + b0.name + "' (" + b0.type + "): ";
        // a cyclicACMI's rescale moves face areas too, from the same raw areas: the two are not composed here
        if (!g.rawArea().empty())
        {
            throw std::runtime_error(who + "this mesh also has cyclicACMI areas scaled by their overlap; brae does not carry "
                                     "both moving the mesh's areas. Refused.");
        }
        std::vector<label> cells;
        for (const activeBaffle::Baffle& b : activeBaffles_)
        {
            abSideStart_.push_back(cells.size());
            const std::vector<label> side = activeBaffle::sideCells(b, fvp);
            cells.insert(cells.end(), side.begin(), side.end());
            // the wall's first face on the uncoupled boundary layout, which DeviceMesh's boundary half and every
            // DeviceBoundary share (deviceMeshGeometryHost, deviceBoundaryGeometry)
            label off = 0;
            for (label pj = 0; pj < b.wall; ++pj)
            {
                if (!isCoupledInterfaceType(fvp[static_cast<std::size_t>(pj)].type))
                {
                    off += fvp[static_cast<std::size_t>(pj)].size;
                }
            }
            abWallBnd_.push_back(off);
            std::printf("  %s on %s: the open fraction moved at U's first assembly of each time step, and the areas of the "
                        "wall and of the pair %s/%s split by it (the device geometry refreshed in place)\n",
                        b.type.c_str(),
                        b.name.c_str(),
                        fvp[static_cast<std::size_t>(b.cyclic)].name.c_str(),
                        fvp[static_cast<std::size_t>(b.nbr)].name.c_str());
        }
        abSideCells_.copyFrom(cells);
        abG_ = g;
        abCyclics_ = cyclics;
    }

    // The opening baffles' updateCoeffs (active_baffle_velocity_cpp.cuh), at U's first assembly of a time index: OpenFOAM's
    // UEqn constructs an fvMatrix of U before anything in the equation reads the mesh's areas, and that constructor runs
    // U's updateCoeffs (fvMatrix.C), which moves the open fraction once per time index and writes the areas into the mesh.
    // Everything after it in the step -- this assembly's laplacian and gradients, the pressure equation, the turbulence
    // correction -- reads the new areas; everything before it the last step's (at the start, the mesh's own: the startup's
    // flux, grad(U) and wall distance, and on a restart those of the raw mesh again, whatever open fraction was read).
    // The areas go to this solver's copy of the geometry (abG_) and from it, in place, to every device copy of them:
    //   the device mesh's Sf and magSf on the walls' faces (its internal faces and the other patches do not move);
    //   each field's boundary copy of magSf, and U's normals (Sf/|Sf| of the rescaled area, fvPatch::nf);
    //   the cyclic pairs' Sf and magSf (refreshDeviceCyclicAreas);
    //   the pairs' flux(U.oldTime()), which advanceTime formed on the last step's areas and fvc::ddtCorr forms on these
    //   (dotInterpolate(mesh().Sf(), U.oldTime()) in pEqn.H).
    // What stays: the cell volumes and centres, the weights, delta coefficients and non-orthogonal vectors (a static mesh
    // never recomputes them, and a uniform rescale keeps each face's direction), the wall distance (computed once, at the
    // turbulence model's construction), and the pressure solve's AMG hierarchy, whose aggregation was built on the
    // starting areas and whose coarse matrices are formed from the fine matrix at every solve: a preconditioner, which a
    // solve taken to its tolerance does not let into the answer. The grad(U) memo's fingerprint holds U's boundary magSf,
    // so a memo from before the update is not handed back after it.
    // CONTROL BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN=1: the open fraction kept where it starts, the areas split by it
    // (the rows' wrong form, maxOpenFractionDelta 0). CONTROL BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED=1: the fraction
    // moves and the areas stay the mesh's own.
    void DeviceSimpleSolver::updateActiveBaffles()
    {
        if (activeBaffles_.empty())
        {
            return;
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_FRACTION_FROZEN") != nullptr;
        static const bool unscaled = std::getenv("BRAE_CONTROL_ACTIVE_BAFFLE_AREAS_UNSCALED") != nullptr;
        if (ddtScheme_ == DdtScheme::CrankNicolson)
        {
            throw std::runtime_error("brae: U patch '" + activeBaffles_.front().name + "' (" + activeBaffles_.front().type +
                                     "): CrankNicolson's ddtCorr keeps the pair's old fluxes across steps on the areas they "
                                     "were formed on; brae has not carried an opening baffle under it. Refused.");
        }
        deviceGatherIndexed(dp_, abSideCells_, abSideP_);
        const std::vector<scalar> ps = abSideP_.host();
        bool moved = false;
        for (std::size_t k = 0; k < activeBaffles_.size(); ++k)
        {
            const bool now = activeBaffle::update(activeBaffles_[k],
                                                  pfTimeIndex_,
                                                  pfDeltaT_,
                                                  ps.data() + abSideStart_[k],
                                                  fvp_,
                                                  frozen);
            moved = moved || now;
        }
        if (!moved || unscaled)
        {
            return;
        }
        for (const activeBaffle::Baffle& b : activeBaffles_)
        {
            activeBaffle::setAreas(b, fvp_, abG_);
        }
        const auto put = [](
            DeviceBuffer<scalar>& d,
            std::size_t offset,
            const std::vector<scalar>& v)
        {
            if (v.empty()) return;
            if (offset + v.size() > d.size())
            {
                throw std::runtime_error("brae: an opening baffle's areas fall outside a device array they refresh");
            }
            cudaCheck(cudaMemcpy(d.data() + offset, v.data(), v.size()*sizeof(scalar), cudaMemcpyHostToDevice),
                      "active baffle areas");
        };
        DeviceBoundary* scalarBoundaries[] =
        {
            &dbP_,
            &dbK_,
            &dbEps_,
            &dbExtrap_,
            &dbReThetat_,
            &dbGammaInt_,
            &dbPcorr_,
            &dbHe_,
            &dbSig_[0],
            &dbSig_[1],
            &dbSig_[2],
            &dbSig_[3],
            &dbSig_[4],
            &dbSig_[5],
        };
        const int nB = dm_.nBndFaces;
        for (std::size_t k = 0; k < activeBaffles_.size(); ++k)
        {
            const FvPatch& W = fvp_[static_cast<std::size_t>(activeBaffles_[k].wall)];
            const std::size_t n = static_cast<std::size_t>(W.size);
            std::vector<scalar> sx(n), sy(n), sz(n), ms(n), nx(n), ny(n), nz(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const std::size_t f = static_cast<std::size_t>(W.start) + i;
                const vector sf = abG_.Sf()[f];
                const scalar mg = abG_.magSf()[f];
                sx[i] = sf.x;
                sy[i] = sf.y;
                sz[i] = sf.z;
                ms[i] = mg;
                // deviceBoundaryGeometry's normal
                nx[i] = mg > 0 ? sf.x/mg : 0.0;
                ny[i] = mg > 0 ? sf.y/mg : 0.0;
                nz[i] = mg > 0 ? sf.z/mg : 0.0;
            }
            const std::size_t bnd = static_cast<std::size_t>(abWallBnd_[k]);
            const std::size_t all = static_cast<std::size_t>(nIf_) + bnd;
            put(dm_.Sfx, all, sx);
            put(dm_.Sfy, all, sy);
            put(dm_.Sfz, all, sz);
            put(dm_.magSf, all, ms);
            if (dbU_.comp[0].n == nB)
            {
                for (int c = 0; c < 3; ++c)
                {
                    put(dbU_.comp[c].magSf, bnd, ms);
                }
                put(dbU_.nx, bnd, nx);
                put(dbU_.ny, bnd, ny);
                put(dbU_.nz, bnd, nz);
            }
            for (DeviceBoundary* d : scalarBoundaries)
            {
                // a boundary this case never built (n 0) has nothing to refresh
                if (d->n != nB)
                {
                    continue;
                }
                put(d->magSf, bnd, ms);
            }
        }
        if (hasCyclic_)
        {
            refreshDeviceCyclicAreas(cyc_, abCyclics_, abG_, fvp_);
            if (cyc_.phi.size() && cycFluxUold_.size() == cyc_.phi.size())
            {
                formPairOldFluxes();
            }
        }
    }
