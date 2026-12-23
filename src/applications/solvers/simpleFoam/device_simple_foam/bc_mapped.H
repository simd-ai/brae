// the mapped family on U
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // mappedPatchBase's NEARESTCELL sampling (mappedPatchBase.C:309-349): every face centre plus the patch's offset, and the
    // cell the cell tree finds it inside (indexedOctree<treeDataCell>::findInside over polyMesh::CELL_TETS). Ported as the
    // face-plane test (primitiveMesh::pointInCell, FACE_PLANES), which is the tet test's answer on a convex cell with planar
    // faces; a sampled cell with a face off its plane, a sample in no cell and a sample in two (on a shared face, where the
    // tree's traversal order would decide) are refused by name. The rest of the mappedPatch dictionary brae reads is
    // refused unless it is that mode: another sampleMode, another region or patch, an offsetMode other than uniform.
    DeviceSimpleSolver::MappedInlet DeviceSimpleSolver::mappedInletOf(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& patches,
        const FvPatch& p,
        const PatchInfo& info,
        const MappedFixedValuePatchField& field,
        label offset)
    {
        // the sampling and its refusals are mapped_patch_sampling.cuh's, shared with rhoCentralFoam's CUDA arm
        const std::vector<label> cells = mapped::nearestCells(m, g, p, info);
        MappedInlet in;
        in.offset = offset;
        in.count = p.size;
        in.setAverage = field.setAverage();
        in.average = field.average();
        for (label i = 0; i < p.size; ++i)
        {
            in.magSf.push_back(g.magSf()[p.start + i]);
        }
        in.cells.copyFrom(cells);
        // interpolationScheme, read under nearestCell (mappedPatchFieldBase.C:384-387): a scheme other than cell
        // interpolates at the sample points (mapped_interpolation.cuh); its boundary faces at dbU_'s uncoupled layout
        const std::string who = "brae: mapped patch '" + p.name + "': ";
        const mapped::Scheme scheme = mapped::interpolationSchemeOf(field.interpolationScheme(),
                                                                    field.hasInterpolationScheme(), who);
        auto interp = std::make_shared<mapped::SampleInterpolation>();
        interp->build(m, g, patches, p, info, cells, scheme, who);
        if (interp->active())
        {
            std::vector<label> start(patches.size(), -1);
            label at = 0;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                if (isCoupledInterfaceType(patches[pi].type))
                {
                    continue;
                }
                start[pi] = at;
                at += patches[pi].size;
            }
            std::vector<label> faces;
            for (std::size_t j = 0; j < interp->stencilPatches().size(); ++j)
            {
                const label pi = interp->stencilPatches()[j];
                if (start[static_cast<std::size_t>(pi)] < 0)
                {
                    throw std::runtime_error(who + "its interpolation reads coupled patch '"
                                             + patches[static_cast<std::size_t>(pi)].name + "'. Refused.");
                }
                faces.push_back(start[static_cast<std::size_t>(pi)] + interp->stencilPatchFaces()[j]);
            }
            in.interp.cells.copyFrom(interp->stencilCells());
            in.interp.faces.copyFrom(faces);
            in.interp.interp = std::move(interp);
            in.interp.name = p.name;
        }
        return in;
    }

    // mappedPatchFieldBase::mappedField's NEARESTCELL branch with an interpolationScheme other than cell
    // (mappedPatchFieldBase.C:637-683): U on the stencil's cells and on its boundary faces as they stand (deviceBCValue:
    // a fixedValue face its stored value, any other the value its last evaluate made from the cells as they are now), and
    // the scheme's value at each face's sample point (mapped::SampleInterpolation)
    std::vector<vector> DeviceSimpleSolver::interpolatedMappedU(MappedInterp& mi)
    {
        const std::size_t nc = mi.cells.size();
        const std::size_t nf = mi.faces.size();
        // the stencil's boundary faces hold a fixed value, whose stored value is what OpenFOAM's interpolation reads at
        // any instant; another face's value there depends on which patches the boundary's evaluation has reached and on
        // the corrector's assignment, which is not ported for an interpolationScheme other than cell
        if (!mi.checked && nf > 0)
        {
            const std::vector<label> at = mi.faces.host();
            for (int k = 0; k < 3; ++k)
            {
                const std::vector<label> ty = dbU_.comp[k].bcType.host();
                for (const label f : at)
                {
                    if (ty[static_cast<std::size_t>(f)] != 1)
                    {
                        throw std::runtime_error("brae: mapped patch '" + mi.name + "': its interpolation reads a boundary "
                                                 "face that does not hold a fixed value on U; ported for fixed-value faces "
                                                 "only. Refused.");
                    }
                }
            }
        }
        mi.checked = true;
        // OpenFOAM's point field, made once a pass at the first point-scheme patch's update (SampleInterpolation::values):
        // the stencils of every point-scheme sampler gathered then, one list, and each later sampler's points read from
        // it, its cell and face values live. CONTROL BRAE_CONTROL_MAPPED_POINTS_PER_PATCH=1: every sampler's points from
        // the cells as they stand at its own update, as before (the fail-proof of tests/bc_rows/rows_map3.py's
        // mapped-pointSnapshot rows)
        static const bool perPatch = std::getenv("BRAE_CONTROL_MAPPED_POINTS_PER_PATCH") != nullptr;
        if (pointSamplers_ < 0)
        {
            std::vector<MappedInterp*> all;
            for (MappedInlet& in : mapped_)
            {
                if (in.interp.active())
                {
                    all.push_back(&in.interp);
                }
            }
            for (Mapped2U& e : mapped2U_)
            {
                if (e.cellSampling && e.interp.active())
                {
                    all.push_back(&e.interp);
                }
            }
            std::vector<label> cells;
            std::vector<label> faces;
            for (MappedInterp* s : all)
            {
                s->snapCellAt = static_cast<label>(cells.size());
                s->snapFaceAt = static_cast<label>(faces.size());
                const std::vector<label> c = s->cells.host();
                const std::vector<label> f = s->faces.host();
                cells.insert(cells.end(), c.begin(), c.end());
                faces.insert(faces.end(), f.begin(), f.end());
            }
            pointSnapCells_.copyFrom(cells);
            pointSnapFaces_.copyFrom(faces);
            pointSamplers_ = static_cast<int>(all.size());
        }
        std::vector<vector> cv;
        std::vector<vector> fv;
        if (pointSamplers_ < 2 || perPatch)
        {
            stencilUValues(mi.cells, mi.faces, cv, fv);
            return mi.interp->values(cv, fv);
        }
        const std::size_t c0 = static_cast<std::size_t>(mi.snapCellAt);
        const std::size_t f0 = static_cast<std::size_t>(mi.snapFaceAt);
        if (!pointSnapValid_)
        {
            // the pass's first point-scheme update: the snapshot is what it reads
            stencilUValues(pointSnapCells_, pointSnapFaces_, pointSnapCv_, pointSnapFv_);
            pointSnapValid_ = true;
            cv.assign(pointSnapCv_.begin() + c0, pointSnapCv_.begin() + c0 + nc);
            fv.assign(pointSnapFv_.begin() + f0, pointSnapFv_.begin() + f0 + nf);
            return mi.interp->values(cv, fv);
        }
        stencilUValues(mi.cells, mi.faces, cv, fv);
        const std::vector<vector> pc(pointSnapCv_.begin() + c0, pointSnapCv_.begin() + c0 + nc);
        const std::vector<vector> pf(pointSnapFv_.begin() + f0, pointSnapFv_.begin() + f0 + nf);
        return mi.interp->values(cv, fv, &pc, &pf);
    }

    // U on `cells` and on the uncoupled boundary faces `faces` as they stand (deviceBCValue: a fixedValue face its stored
    // value)
    void DeviceSimpleSolver::stencilUValues(
        const DeviceBuffer<label>& cells,
        const DeviceBuffer<label>& faces,
        std::vector<vector>& cv,
        std::vector<vector>& fv)
    {
        const std::size_t nc = cells.size();
        const std::size_t nf = faces.size();
        cv.assign(nc, vector{0, 0, 0});
        fv.assign(nf, vector{0, 0, 0});
        for (int k = 0; k < 3; ++k)
        {
            DeviceBuffer<scalar> s;
            deviceGatherCells(Uk_[k], cells, s);
            const std::vector<scalar> hc = s.host();
            for (std::size_t i = 0; i < nc; ++i)
            {
                (k == 0 ? cv[i].x : (k == 1 ? cv[i].y : cv[i].z)) = hc[i];
            }
            if (nf == 0)
            {
                continue;
            }
            DeviceBuffer<scalar> ub;
            deviceBCValue(dbU_.comp[k], Uk_[k], ub);
            deviceGatherCells(ub, faces, s);
            const std::vector<scalar> hf = s.host();
            for (std::size_t i = 0; i < nf; ++i)
            {
                (k == 0 ? fv[i].x : (k == 1 ? fv[i].y : fv[i].z)) = hf[i];
            }
        }
    }

    // THE ORDER. OpenFOAM updates a field's patches in boundary order: the fvMatrix constructor's updateCoeffs
    // (fvMatrix.C:377-398) and correctBoundaryConditions' evaluate (GeometricField.C:1041-1050) walk the boundary list, and
    // the internal-value kinds write their cells inside their update (mappedFixedPushedInternalValueFvPatchField.C:98-111,
    // mappedFixedInternalValueFvPatchField.C:181-183). A nearestCell mapped or mappedField patch after such a pair samples
    // the cells as the pair wrote them (mappedPatchFieldBase.C:630-690), one before it as they were. So the two lists,
    // mapped_ (nearestCell mapped and mappedField) and mapped2U_ (the rest of the family), update merged by patch index.
    // Before, every mapped_ patch updated first: tests/bc_rows/rows_map3.py's mapped-boundaryOrder rows measured it.
    // CONTROL BRAE_CONTROL_MAPPED_INLETS_FIRST=1: mapped_ before mapped2U_ whatever the boundary order, as before (the
    // fail-proof of those rows)
    void DeviceSimpleSolver::updateMappedFamilyU(bool atAssembly)
    {
        static const bool inletsFirst = std::getenv("BRAE_CONTROL_MAPPED_INLETS_FIRST") != nullptr;
        // a pass: the point field is made again at its first point-scheme update (interpolatedMappedU)
        pointSnapValid_ = false;
        std::size_t next = 0;
        auto inletsBefore = [&](label patch)
        {
            while (next < mapped_.size() && (inletsFirst || mapped_[next].patch < patch))
            {
                updateMappedInlet(mapped_[next]);
                ++next;
            }
        };
        updateMapped2U(atAssembly, inletsBefore);
        inletsBefore(std::numeric_limits<label>::max());
    }

    void DeviceSimpleSolver::updateMappedInlet(MappedInlet& in)
    {
        // CONTROL BRAE_CONTROL_MAPPED_FROZEN=1: never sampled, the patch held at its file `value` (the fail-proof of the
        // mapped and mappedField rows, tests/bc_rows/rows_map.py)
        static const bool frozen = std::getenv("BRAE_CONTROL_MAPPED_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        // mappedPatchFieldBase::mappedField (.C:630-690, NEARESTCELL with interpolationScheme cell): each face takes
        // the sampled cell's value; another scheme its value at the sample point (.C:637-683)
        DeviceBuffer<scalar> s[3];
        std::vector<vector> v(static_cast<std::size_t>(in.count));
        for (int k = 0; k < 3 && !in.interp.active(); ++k)
        {
            deviceGatherCells(Uk_[k], in.cells, s[k]);
            const std::vector<scalar> h = s[k].host();
            for (label i = 0; i < in.count; ++i)
            {
                (k == 0 ? v[static_cast<std::size_t>(i)].x : (k == 1 ? v[static_cast<std::size_t>(i)].y : v[static_cast<std::size_t>(i)].z))
                    = h[static_cast<std::size_t>(i)];
            }
        }
        if (in.interp.active())
        {
            v = interpolatedMappedU(in.interp);
        }
        // ...and setAverage (.C:788-802, mapped::setAverage). CONTROL BRAE_CONTROL_MAPPED_SHIFT_ONLY=1: always the
        // shift, never the scaling (for tests/pimple_mapped_inlet_vs_openfoam.sh)
        if (in.setAverage)
        {
            static const bool shiftOnly = std::getenv("BRAE_CONTROL_MAPPED_SHIFT_ONLY") != nullptr;
            mapped::setAverage(v, in.magSf, in.average, shiftOnly);
        }
        std::vector<scalar> c(static_cast<std::size_t>(in.count));
        for (int k = 0; k < 3; ++k)
        {
            for (label i = 0; i < in.count; ++i)
            {
                const vector& u = v[static_cast<std::size_t>(i)];
                c[static_cast<std::size_t>(i)] = k == 0 ? u.x : (k == 1 ? u.y : u.z);
            }
            cudaCheck(cudaMemcpy(dbU_.comp[k].refValue.data() + in.offset, c.data(),
                                 static_cast<std::size_t>(in.count)*sizeof(scalar), cudaMemcpyHostToDevice),
                      "mapped inlet values");
        }
    }

    namespace
    {
    // a patch's values into U's three refValue arrays at its faces of the uncoupled boundary layout
    void putURefValues(
        DeviceVectorBoundary& dbU,
        label offset,
        const std::vector<vector>& v,
        const char* what)
    {
        std::vector<scalar> c(v.size());
        for (int k = 0; k < 3; ++k)
        {
            for (std::size_t i = 0; i < v.size(); ++i)
            {
                c[i] = k == 0 ? v[i].x : (k == 1 ? v[i].y : v[i].z);
            }
            cudaCheck(cudaMemcpy(dbU.comp[k].refValue.data() + offset, c.data(), c.size()*sizeof(scalar),
                                 cudaMemcpyHostToDevice),
                      what);
        }
    }
    } // namespace

    // timeVaryingMappedFixedValueFvPatchField::updateCoeffs (.C:171-190): operator==(MappedFile::value(t)) at the run's time,
    // in U's fvMatrix constructor; the corrector's evaluate repeats it at the same time, so once here is the whole of it.
    // CONTROL BRAE_CONTROL_TVMAPPED_FROZEN=1: the value of the first update held for the run
    void DeviceSimpleSolver::updateTimeVaryingMappedU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_TVMAPPED_FROZEN") != nullptr;
        if (tvMappedU_.empty() || frozen)
        {
            return;
        }
        for (const TimeVaryingMappedU& e : tvMappedU_)
        {
            const std::vector<vector> v = e.field->valueAt(time_);
            if (static_cast<label>(v.size()) != e.count)
            {
                throw std::runtime_error("brae: a timeVaryingMappedFixedValue U patch's table does not cover its faces.");
            }
            putURefValues(dbU_, e.offset, v, "timeVaryingMappedFixedValue values");
        }
    }

    // outletMappedUniformInletFvPatchField::updateCoeffs (.C:291-419), once a time index (:298, curTimeIndex_): for each
    // outlet, with the solver's phi on it, gSum(phi*U_b)/gSum(phi)*fraction + offset when gSum(phi) > SMALL, else
    // gSum(magSf*U_b)/gSum(magSf) (:340-374); with no timeDelay the stored history is that one value at t, which
    // interpolateXY returns as it is (interpolateXY.C:106-109); the inlet takes the sum over the outlets (:379-401). U_b is
    // the outlet's patch value as the last evaluate left it, rebuilt here from the cells that evaluate read, the sums run
    // in face order as gSum's. CONTROL BRAE_CONTROL_OUTLET_MAPPED_FROZEN=1: never updated, the file's `value` held
    void DeviceSimpleSolver::updateOutletMappedU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_OUTLET_MAPPED_FROZEN") != nullptr;
        // CONTROL BRAE_CONTROL_OUTLET_MAPPED_DELAY_IGNORED=1: the timeDelay and the stored history read and never applied,
        // the outlet's value at t taken as it is
        static const bool delayIgnored = std::getenv("BRAE_CONTROL_OUTLET_MAPPED_DELAY_IGNORED") != nullptr;
        if (outletMappedU_.empty() || frozen)
        {
            return;
        }
        if (outletMappedDone_ && outletMappedTime_ == time_)
        {
            return;
        }
        outletMappedDone_ = true;
        outletMappedTime_ = time_;
        DeviceBuffer<scalar> ub[3];
        std::vector<scalar> uh[3];
        for (int k = 0; k < 3; ++k)
        {
            deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
            uh[k] = ub[k].host();
        }
        const std::vector<scalar> phi = phiBnd_.host();
        const std::vector<scalar>* const u[3] = {&uh[0], &uh[1], &uh[2]};
        for (const OutletMappedU& e : outletMappedU_)
        {
            // every outlet's history is appended first, then each contributes its part (.C:313-376, 378-401)
            std::vector<vector> v(e.outletStart.size());
            for (std::size_t o = 0; o < e.outletStart.size(); ++o)
            {
                v[o] = mapped::outletMappedValue(phi, u, e.outletStart[o], e.outletCount[o], e.outletMagSf[o],
                                                 e.outlet[o], time_);
            }
            vector inletFld{0, 0, 0};
            for (std::size_t o = 0; o < e.outletStart.size(); ++o)
            {
                if (delayIgnored)
                {
                    inletFld = inletFld + v[o];
                    continue;
                }
                inletFld = inletFld + mapped::outletMappedDelayed(outletMapHistories()[e.historyKey[o]], time_,
                                                                  e.outlet[o].timeDelayAt(time_), v[o],
                                                                  "brae: outletMappedUniformInlet patch '" + e.name + "'");
            }
            // ...plus the uniformValue at t (.C:404-411)
            if (e.uniformValue)
            {
                inletFld = inletFld + e.uniformValue->value(time_);
            }
            putURefValues(dbU_, e.offset, std::vector<vector>(static_cast<std::size_t>(e.count), inletFld),
                          "outletMappedUniformInlet values");
        }
    }

    // mappedFlowRateFvPatchVectorField::updateCoeffs (.C:107-182): the sampled faces' flux, U = -phi/magSf on this patch's
    // faces, then n*U for a volumetric flux or n*U/rho_b for a mass flux, rho the registered field's patch values
    // (lookupPatchField(rhoName_), :151) -- this solver's phi is a mass flux exactly where it is compressible. At every
    // updateCoeffs OpenFOAM runs, as mapped's: the momentum assembly and each corrector's U.correctBoundaryConditions().
    // CONTROL BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN=1: never updated, the file's `value` held
    void DeviceSimpleSolver::updateMappedFlowRateU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_MAPPED_FLOW_RATE_FROZEN") != nullptr;
        if (mappedFlowRateU_.empty() || frozen)
        {
            return;
        }
        const std::vector<scalar> phi = phiBnd_.host();
        std::vector<scalar> rho;
        if (compressible_)
        {
            if (rhoBndP_.size() != static_cast<std::size_t>(dbU_.comp[0].n))
            {
                throw std::runtime_error("brae: a mappedFlowRate U patch under a mass flux reached its update before the "
                                         "registered rho's patch values were set");
            }
            rho = rhoBndP_.host();
        }
        for (const MappedFlowRateU& e : mappedFlowRateU_)
        {
            std::vector<vector> v(static_cast<std::size_t>(e.count));
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const scalar U = -phi[static_cast<std::size_t>(e.sampled[j])]/e.magSf[j];
                const vector nU{e.nf[j].x*U, e.nf[j].y*U, e.nf[j].z*U};
                if (compressible_)
                {
                    const scalar r = rho[static_cast<std::size_t>(e.offset + i)];
                    v[j] = vector{nU.x/r, nU.y/r, nU.z/r};
                }
                else
                {
                    v[j] = nU;
                }
            }
            putURefValues(dbU_, e.offset, v, "mappedFlowRate values");
        }
    }

    // THE REST OF THE MAPPED FAMILY ON U (unit MAP2), at every updateCoeffs OpenFOAM runs: the momentum assembly's fvMatrix
    // constructor (atAssembly) and each corrector's U.correctBoundaryConditions(), where the patch is not still updated().
    // Mixed (mappedMixedFvPatchField.C:178-214, mappedMixedFieldFvPatchField.C:136-170): refValue the sampled patch's cells
    // (mappedInternalField, mappedPatchFieldBase.C:819-850), refGrad 0, valueFraction nbrKDelta/(nbrKDelta + myKDelta) with
    // KDelta the patch deltaCoeffs times the weightField's cells (mappedWeightField, .C:889-940). InternalValue
    // (mappedFixedInternalValueFvPatchField.C:98-183): mappedFixedValue's update, the sampled patch's values and setAverage
    // (mappedFixedValueFvPatchField.C:114-135, mappedPatchFieldBase.C:696-724, 788-802), then the sampled patch's cells written
    // into this patch's. Pushed (mappedFixedPushedInternalValueFvPatchField.C:98-111): mappedFixedValue's update, then this
    // patch's values written into its cells. VelocityFlux (mappedVelocityFluxFixedValueFvPatchField.C:141-229): the sampled
    // patch's U values, and its phi values into this patch's phi. CONTROLS, the fail-proofs of the rows
    // (tests/bc_rows/rows_map.py): BRAE_CONTROL_MAPPED_MIXED_FROZEN=1 the mixed pair's coefficients never updated;
    // BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN=1 the internal-value kinds' cells never written;
    // BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET=1 mappedVelocityFlux's phi never written;
    // BRAE_CONTROL_MAPPED_STORED_AS_CELLS=1 at a corrector, the sampled patch's corrected cells where the assignment's
    // boundary value stands
    void DeviceSimpleSolver::updateMapped2U(
        bool atAssembly,
        const std::function<void(label)>& before)
    {
        static const bool mixedFrozen = std::getenv("BRAE_CONTROL_MAPPED_MIXED_FROZEN") != nullptr;
        static const bool unwritten = std::getenv("BRAE_CONTROL_MAPPED_INTERNAL_UNWRITTEN") != nullptr;
        static const bool phiUnset = std::getenv("BRAE_CONTROL_MAPPED_VELOCITY_FLUX_PHI_UNSET") != nullptr;
        static const bool storedAsCells = std::getenv("BRAE_CONTROL_MAPPED_STORED_AS_CELLS") != nullptr;
        // CONTROL BRAE_CONTROL_MAPPED_PUSH_OLD_BEFORE=1: at the first step the old level as advanceTime took it, before the
        // internal-value kinds' write, as before (the pimpleFoam fail-proof of tests/bc_rows/rows_map.py's
        // mappedFixedPushedInternalValue U_inlet_setAverage arm)
        static const bool oldBeforeWrite = std::getenv("BRAE_CONTROL_MAPPED_PUSH_OLD_BEFORE") != nullptr;
        // CONTROL BRAE_CONTROL_MAPPED_PUSH_VALIDATE_LIVE=1: rhoSimpleStep's validate() boundary nut from the cells as the
        // first assembly's write left them, as before (the rhoSimpleFoam fail-proof of the same arm)
        static const bool validateCellsLive = std::getenv("BRAE_CONTROL_MAPPED_PUSH_VALIDATE_LIVE") != nullptr;
        // BRAE_CONTROL_MAPPED_FROZEN=1 (updateMappedInlets' control): kind Field never sampled either
        static const bool mappedFrozen = std::getenv("BRAE_CONTROL_MAPPED_FROZEN") != nullptr;
        if (mapped2U_.empty())
        {
            return;
        }
        std::vector<scalar> phiHost;
        bool phiChanged = false;
        for (Mapped2U& e : mapped2U_)
        {
            // the nearestCell mapped patches ahead of this one in the boundary (updateMappedFamilyU)
            before(e.patch);
            if (e.kind == Mapped2U::Field && mappedFrozen)
            {
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(e.count);
            const DeviceBuffer<label>& from = e.cellSampling ? e.sampleCells : e.nbrCells;
            // the sampled cells' U (nearestCell's interpolationScheme cell, or the sampled patch's patchInternalField)
            std::vector<scalar> hc[3];
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> s;
                deviceGatherCells(Uk_[k], from, s);
                hc[k] = s.host();
            }
            if (e.kind == Mapped2U::Mixed)
            {
                if (mixedFrozen)
                {
                    continue;
                }
                std::vector<scalar> vf(n);
                std::vector<scalar> kMy;
                std::vector<scalar> kNbr;
                if (e.weight == 2)
                {
                    DeviceBuffer<scalar> s;
                    deviceGatherCells(dk_, e.myCells, s);
                    kMy = s.host();
                    deviceGatherCells(dk_, e.nbrCells, s);
                    kNbr = s.host();
                }
                for (std::size_t i = 0; i < n && !e.stencil; ++i)
                {
                    scalar my = e.myDelta[i];
                    scalar nbr = e.nbrDelta[i];
                    if (e.weight == 2)
                    {
                        my *= kMy[i];
                        nbr *= kNbr[i];
                    }
                    vf[i] = nbr/(nbr + my);
                }
                if (e.stencil)
                {
                    // mappedInternalField and mappedWeightField through the AMI (mappedPatchFieldBase.C:819-940): the
                    // sampled cells' values, and each sampled face's deltaCoeffs (times k's cell there) formed before the
                    // interpolate, summed over the face's entries; this side's weight its own
                    std::vector<scalar> rv[3];
                    for (int k = 0; k < 3; ++k)
                    {
                        rv[k].assign(n, scalar(0));
                    }
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        scalar my = e.myDelta[i];
                        if (e.weight == 2)
                        {
                            my *= kMy[i];
                        }
                        scalar nbr = 0;
                        for (label q = e.rowStart[i]; q < e.rowStart[i + 1]; ++q)
                        {
                            const std::size_t a = static_cast<std::size_t>(q);
                            const scalar w = e.rowW[a];
                            scalar nw = e.nbrDelta[a];
                            if (e.weight == 2)
                            {
                                nw *= kNbr[a];
                            }
                            nbr += w*nw;
                            for (int k = 0; k < 3; ++k)
                            {
                                rv[k][i] += w*hc[k][a];
                            }
                        }
                        vf[i] = nbr/(nbr + my);
                    }
                    for (int k = 0; k < 3; ++k)
                    {
                        hc[k] = std::move(rv[k]);
                    }
                }
                const std::vector<scalar> zero(n, scalar(0));
                for (int k = 0; k < 3; ++k)
                {
                    DeviceBoundary& b = dbU_.comp[k];
                    cudaCheck(cudaMemcpy(b.refValue.data() + e.offset, hc[k].data(), n*sizeof(scalar),
                                         cudaMemcpyHostToDevice),
                              "mappedMixed refValue");
                    cudaCheck(cudaMemcpy(b.refGrad.data() + e.offset, zero.data(), n*sizeof(scalar),
                                         cudaMemcpyHostToDevice),
                              "mappedMixed refGrad");
                    cudaCheck(cudaMemcpy(b.valueFraction.data() + e.offset, vf.data(), n*sizeof(scalar),
                                         cudaMemcpyHostToDevice),
                              "mappedMixed valueFraction");
                }
                continue;
            }
            // the patch's new values: the sampled cells (nearestCell), or the sampled patch's values -- its cells as the last
            // evaluate left them, or, at a corrector that updates this patch before it evaluates the sampled one, the
            // assignment's boundary value (captureMapped2Assigned)
            std::vector<vector> v(n);
            const bool assigned = !atAssembly && !e.cellSampling && e.nbrLater && !storedAsCells;
            // one value an entry: a face's, or a stencil entry's
            const std::size_t ne = e.stencil ? e.rowW.size() : n;
            if (assigned && (!mapped2Assigned_ || e.assigned.size() != ne))
            {
                throw std::runtime_error("brae: the mapped U patch '" + e.name + "' reached its corrector update before the "
                                         "corrector's assignment was taken");
            }
            for (std::size_t i = 0; i < n && !e.stencil; ++i)
            {
                v[i] = assigned ? e.assigned[i] : vector{hc[0][i], hc[1][i], hc[2][i]};
            }
            if (e.stencil)
            {
                // the sampled patch's values summed over each face's entries from zero (interpolateToSource,
                // AMIInterpolationTemplates.C:34-80); a face with none reads zero (nearestFace's internal and empty faces,
                // mappedPatchFieldBase.C:730-778)
                for (std::size_t i = 0; i < n; ++i)
                {
                    vector acc{0, 0, 0};
                    for (label q = e.rowStart[i]; q < e.rowStart[i + 1]; ++q)
                    {
                        const std::size_t a = static_cast<std::size_t>(q);
                        const vector x = assigned ? e.assigned[a] : vector{hc[0][a], hc[1][a], hc[2][a]};
                        const scalar w = e.rowW[a];
                        acc = vector{acc.x + w*x.x, acc.y + w*x.y, acc.z + w*x.z};
                    }
                    v[i] = acc;
                }
            }
            // nearestCell with an interpolationScheme other than cell: the scheme's value at each sample point
            // (mappedPatchFieldBase.C:637-683)
            if (e.cellSampling && e.interp.active())
            {
                v = interpolatedMappedU(e.interp);
            }
            if (e.setAverage)
            {
                // mappedPatchFieldBase.C:788-802 (mapped::setAverage)
                mapped::setAverage(v, e.magSf, e.average, false);
            }
            putURefValues(dbU_, e.offset, v, "mapped U values");
            if ((e.kind == Mapped2U::InternalValue || e.kind == Mapped2U::Pushed) && !unwritten)
            {
                // rhoSimpleStep's first assembly still has validate()'s boundary nut to make, from the cells as read
                // (cellsAsRead_): keep them before the write
                if (atAssembly && !validateCellsLive && holdRhoNutBnd() && !rhoNutBndHeldValid_)
                {
                    CellsAsRead r;
                    r.cells.copyFrom(e.writeCells.host());
                    for (int k = 0; k < 3; ++k)
                    {
                        deviceGatherCells(Uk_[k], e.writeCells, r.values[k]);
                    }
                    cellsAsRead_.push_back(std::move(r));
                }
                // UIndirectList<Type>(intFld, faceCells) = nbrIntFld (InternalValue) or *this (Pushed); nbrIntFld through
                // a stencil the sampled cells summed over each face's entries from zero, as the face values are
                if (e.kind == Mapped2U::InternalValue && e.stencil)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        std::vector<scalar> r(n, scalar(0));
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            for (label q = e.rowStart[i]; q < e.rowStart[i + 1]; ++q)
                            {
                                const std::size_t a = static_cast<std::size_t>(q);
                                r[i] += e.rowW[a]*hc[k][a];
                            }
                        }
                        hc[k] = std::move(r);
                    }
                }
                const std::vector<label> wf = e.writeFaces.host();
                for (int k = 0; k < 3; ++k)
                {
                    std::vector<scalar> w(wf.size());
                    for (std::size_t j = 0; j < wf.size(); ++j)
                    {
                        const std::size_t i = static_cast<std::size_t>(wf[j]);
                        w[j] = e.kind == Mapped2U::InternalValue ? hc[k][i]
                                                                  : (k == 0 ? v[i].x : (k == 1 ? v[i].y : v[i].z));
                    }
                    DeviceBuffer<scalar> wd;
                    wd.copyFrom(w);
                    deviceScatterCells(wd, e.writeCells, Uk_[k]);
                    // ...and U.oldTime(), where this step creates it after the write: the copy of U as it now stands,
                    // its cells and this patch's values (EulerDdtScheme.C:388 reads vf.oldTime() after the fvMatrix
                    // constructor's updateCoeffs, fvMatrix.C:396; oldTime() with no old level copies the field,
                    // GeometricField.C:904-919). From the second step on the constructor's boundaryFieldRef() stores
                    // the old level before the write (GeometricField.C:945-980), as advanceTime takes it.
                    if (atAssembly && UOldCreationPending_ && !oldBeforeWrite
                        && Uold_[k].size() == Uk_[k].size())
                    {
                        deviceScatterCells(wd, e.writeCells, Uold_[k]);
                        if (UbOld_[k].size() == static_cast<std::size_t>(dbU_.comp[k].n))
                        {
                            std::vector<scalar> pv(n);
                            for (std::size_t i = 0; i < n; ++i)
                            {
                                pv[i] = k == 0 ? v[i].x : (k == 1 ? v[i].y : v[i].z);
                            }
                            cudaCheck(cudaMemcpy(UbOld_[k].data() + e.offset, pv.data(), n*sizeof(scalar),
                                                 cudaMemcpyHostToDevice),
                                      "mapped internal-value old-time patch values");
                        }
                    }
                }
            }
            if (e.kind == Mapped2U::VelocityFlux && !phiUnset)
            {
                // phi.boundaryFieldRef()[patch().index()] == newPhiValues: the solver's own flux, a mass flux where it is
                // compressible, as phi names it there
                if (phiHost.empty())
                {
                    phiHost = phiBnd_.host();
                }
                // read whole before it is written; through a stencil the entries' fluxes summed from zero
                // (interpolateToSource)
                std::vector<scalar> nbrPhi(n, scalar(0));
                for (std::size_t i = 0; i < n && !e.stencil; ++i)
                {
                    nbrPhi[i] = phiHost[static_cast<std::size_t>(e.nbrFaces[i])];
                }
                for (std::size_t i = 0; i < n && e.stencil; ++i)
                {
                    for (label q = e.rowStart[i]; q < e.rowStart[i + 1]; ++q)
                    {
                        const std::size_t a = static_cast<std::size_t>(q);
                        nbrPhi[i] += e.rowW[a]*phiHost[static_cast<std::size_t>(e.nbrFaces[a])];
                    }
                }
                for (std::size_t i = 0; i < n; ++i)
                {
                    phiHost[static_cast<std::size_t>(e.offset) + i] = nbrPhi[i];
                }
                phiChanged = true;
            }
        }
        if (phiChanged)
        {
            phiBnd_.copyFrom(phiHost);
        }
        if (!atAssembly)
        {
            mapped2Assigned_ = false;
            mapped2OldSet_ = false;
        }
    }

    // a corrector reads the assignment's boundary value on a sampled patch when a kind that reads the sampled VALUES updates
    // before it
    bool DeviceSimpleSolver::mapped2ReadsAssigned() const
    {
        for (const Mapped2U& e : mapped2U_)
        {
            if (e.kind != Mapped2U::Mixed && !e.cellSampling && e.nbrLater)
            {
                return true;
            }
        }
        return false;
    }

    // simpleFoam's and pimpleFoam's SIMPLEC line `HbyA -= (rAU - rAtU())*fvc::grad(p)` on the sampled faces: HbyA's boundary
    // there is the cells' (constrainHbyA leaves an assignable patch alone, and rAU*UEqn.H() extrapolates), but grad(p)'s
    // is gaussGrad::correctBoundaryConditions's, g_c + n*(snGrad(p) - n & g_c) (gaussGrad.C:157-167), snGrad(p) =
    // deltaCoeffs*(p_b - p_c) for every non-coupled basic type. Taken where the solver applies the line: the part off the
    // cells' value, (rAtU - rAU)_c*(snGrad(p) - n & g_c), along n
    void DeviceSimpleSolver::captureMapped2OldTerm(
        const DeviceBuffer<scalar>& drAtU,
        DeviceBuffer<scalar>* const g[3])
    {
        if (!mapped2ReadsAssigned())
        {
            return;
        }
        DeviceBuffer<scalar> pb;
        deviceBCValue(dbP_, dp_, pb);
        heldPressureFaces(pb);
        const std::vector<scalar> pbh = pb.host();
        for (Mapped2U& e : mapped2U_)
        {
            if (e.kind == Mapped2U::Mixed || e.cellSampling || !e.nbrLater)
            {
                continue;
            }
            // one term an entry: a face's, or a stencil entry's (Mapped2U::stencil)
            const std::size_t n = e.nbrDelta.size();
            DeviceBuffer<scalar> s;
            deviceGatherCells(drAtU, e.nbrCells, s);
            const std::vector<scalar> d = s.host();
            deviceGatherCells(dp_, e.nbrCells, s);
            const std::vector<scalar> pc = s.host();
            std::vector<scalar> gc[3];
            for (int k = 0; k < 3; ++k)
            {
                deviceGatherCells(*g[k], e.nbrCells, s);
                gc[k] = s.host();
            }
            e.oldTerm.assign(n, scalar(0));
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector& nf = e.nbrNf[i];
                const scalar sn = e.nbrDelta[i]*(pbh[static_cast<std::size_t>(e.nbrFaces[i])] - pc[i]);
                const scalar ng = nf.x*gc[0][i] + nf.y*gc[1][i] + nf.z*gc[2][i];
                e.oldTerm[i] = d[i]*(sn - ng);
            }
        }
        mapped2OldSet_ = true;
    }

    // `U = HbyA - rAtU*fvc::grad(p)` (simpleFoam pEqn.H, pimpleFoam pEqn.H, rhoSimpleFoam pEqn.H/pcEqn.H) assigns the boundary
    // too (GeometricField::operator=), and on a zeroGradient patch fvPatchField::operator= takes the value: HbyA_b -
    // rAtU_c*grad(p)_b, which is the corrected cell's value plus n*((rAtU - rAU)_c*(snGrad(p_old) - n & g_old) -
    // rAtU_c*(snGrad(p) - n & g)). Taken right after the solver's assignment, from the p it relaxed and its boundary
    void DeviceSimpleSolver::captureMapped2Assigned(
        const DeviceBuffer<scalar>& rAtU,
        DeviceBuffer<scalar>* const g[3],
        const DeviceBuffer<scalar>& pb)
    {
        if (!mapped2ReadsAssigned())
        {
            return;
        }
        const std::vector<scalar> pbh = pb.host();
        for (Mapped2U& e : mapped2U_)
        {
            if (e.kind == Mapped2U::Mixed || e.cellSampling || !e.nbrLater)
            {
                continue;
            }
            // one value an entry: a face's, or a stencil entry's (Mapped2U::stencil)
            const std::size_t n = e.nbrDelta.size();
            DeviceBuffer<scalar> s;
            deviceGatherCells(rAtU, e.nbrCells, s);
            const std::vector<scalar> r = s.host();
            deviceGatherCells(dp_, e.nbrCells, s);
            const std::vector<scalar> pc = s.host();
            std::vector<scalar> gc[3];
            std::vector<scalar> uc[3];
            for (int k = 0; k < 3; ++k)
            {
                deviceGatherCells(*g[k], e.nbrCells, s);
                gc[k] = s.host();
                deviceGatherCells(Uk_[k], e.nbrCells, s);
                uc[k] = s.host();
            }
            const bool old = ctl_.consistent && mapped2OldSet_ && e.oldTerm.size() == n;
            if (ctl_.consistent && !old)
            {
                throw std::runtime_error("brae: the mapped U patch '" + e.name + "': the SIMPLEC part of the corrector's "
                                         "assignment was not taken");
            }
            e.assigned.assign(n, vector{0, 0, 0});
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector& nf = e.nbrNf[i];
                const scalar sn = e.nbrDelta[i]*(pbh[static_cast<std::size_t>(e.nbrFaces[i])] - pc[i]);
                const scalar ng = nf.x*gc[0][i] + nf.y*gc[1][i] + nf.z*gc[2][i];
                const scalar t = (old ? e.oldTerm[i] : scalar(0)) - r[i]*(sn - ng);
                e.assigned[i] = vector{uc[0][i] + nf.x*t, uc[1][i] + nf.y*t, uc[2][i] + nf.z*t};
            }
        }
        mapped2Assigned_ = true;
    }

    // mappedPatchBase's NEARESTPATCHFACE: mapped_patch_sampling.cuh's, shared with rhoCentralFoam's CUDA arm
    std::vector<label> DeviceSimpleSolver::nearestPatchFaces(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const FvPatch& p,
        const PatchInfo& info,
        const std::vector<FvPatch>& patches)
    {
        return mapped::nearestPatchFaces(m, g, p, info, patches);
    }
