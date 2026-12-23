// set-up: the mapped family on U
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // THE REST OF THE MAPPED FAMILY ON U (unit U04): timeVaryingMappedFixedValue's time table, outletMappedUniformInlet
        // and mappedFlowRate, each on the uncoupled boundary layout of dbU_ (the coupled patches skipped, as above)
        {
            std::vector<label> start(fvp.size(), -1);
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                start[pi] = offset;
                offset += fvp[pi].size;
            }
            auto patchIndex = [&](const std::string& name) -> label
            {
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].name == name)
                    {
                        return static_cast<label>(pi);
                    }
                }
                return -1;
            };
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (start[pi] < 0)
                {
                    continue;
                }
                const auto* tv = dynamic_cast<const TimeVaryingMappedPatchField<vector>*>(U.boundary[pi].get());
                // ...and a freestream whose freestreamBC is one: OpenFOAM evaluates it into the refValue at every update
                // of U (freestreamFvPatchField.C:178-182), which is the refValue slot this writes
                const auto* fs = dynamic_cast<const FreestreamBCPatchField<vector>*>(U.boundary[pi].get());
                if (fs && fs->subEvaluated())
                {
                    tv = dynamic_cast<const TimeVaryingMappedPatchField<vector>*>(&fs->freestreamBC());
                }
                if (tv && tv->hasTimeTable())
                {
                    TimeVaryingMappedU e;
                    e.offset = start[pi];
                    e.count = fvp[pi].size;
                    e.field = std::make_shared<const TimeVaryingMappedPatchField<vector>>(*tv);
                    tvMappedU_.push_back(e);
                }
                const auto* om = dynamic_cast<const OutletMappedUniformInletPatchField*>(U.boundary[pi].get());
                if (om)
                {
                    OutletMappedU e;
                    e.offset = start[pi];
                    e.count = fvp[pi].size;
                    for (const OutletMappedUniformInletPatchField::Outlet& o : om->outlets())
                    {
                        const label oi = patchIndex(o.name);
                        // .C:315-323: an outlet that is no patch of the mesh is a fatal error
                        if (oi < 0)
                        {
                            throw std::runtime_error("brae: outletMappedUniformInlet patch '" + fvp[pi].name
                                                     + "': unable to find outlet patch " + o.name + ".");
                        }
                        if (start[static_cast<std::size_t>(oi)] < 0)
                        {
                            throw std::runtime_error("brae: outletMappedUniformInlet patch '" + fvp[pi].name
                                                     + "': its outlet '" + o.name + "' is a coupled patch, whose values "
                                                     "this solver does not keep on the uncoupled layout; refused.");
                        }
                        const FvPatch& op = fvp[static_cast<std::size_t>(oi)];
                        e.outletStart.push_back(start[static_cast<std::size_t>(oi)]);
                        e.outletCount.push_back(op.size);
                        std::vector<scalar> a;
                        for (label i = 0; i < op.size; ++i)
                        {
                            a.push_back(g.magSf()[op.start + i]);
                        }
                        e.outletMagSf.push_back(std::move(a));
                        e.outlet.push_back(o);
                        e.historyKey.push_back(outletMapKey(fvp[pi].name, o.name));
                    }
                    e.uniformValue = om->uniformValue();
                    e.name = fvp[pi].name;
                    outletMappedU_.push_back(std::move(e));
                }
                if (dynamic_cast<const MappedFlowRatePatchField*>(U.boundary[pi].get()))
                {
                    const PatchInfo info = mapped::samplingOf(m.patches()[pi]);
                    const std::vector<label> sampled = nearestPatchFaces(m, g, fvp[pi], info, fvp);
                    const label si = patchIndex(info.mappedSamplePatch);
                    if (si < 0 || start[static_cast<std::size_t>(si)] < 0)
                    {
                        throw std::runtime_error("brae: mappedFlowRate patch '" + fvp[pi].name + "': its samplePatch '"
                                                 + info.mappedSamplePatch + "' is not an uncoupled patch of this mesh.");
                    }
                    MappedFlowRateU e;
                    e.offset = start[pi];
                    e.count = fvp[pi].size;
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        e.sampled.push_back(start[static_cast<std::size_t>(si)] + sampled[static_cast<std::size_t>(i)]);
                        e.nf.push_back(fvp[pi].nf[i]);
                        e.magSf.push_back(g.magSf()[fvp[pi].start + i]);
                    }
                    mappedFlowRateU_.push_back(std::move(e));
                }
            }
        }
        // THE REST OF THE MAPPED FAMILY ON U (unit MAP2): mappedMixed, mappedMixedField, mappedFixedInternalValue,
        // mappedFixedPushedInternalValue and mappedVelocityFlux, on the uncoupled boundary layout of dbU_ as above. Each
        // samples by nearestPatchFace (nearestPatchFaces: a collocated face of samplePatch), the pushed type by nearestCell
        // too (mappedInletOf); every other mode, region and offset form is refused by name there
        {
            std::vector<label> start(fvp.size(), -1);
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                start[pi] = offset;
                offset += fvp[pi].size;
            }
            auto patchIndex = [&](const std::string& name) -> label
            {
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].name == name)
                    {
                        return static_cast<label>(pi);
                    }
                }
                return -1;
            };
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const fvPatchField<vector>* b = U.boundary[pi].get();
                const auto* mm = dynamic_cast<const MappedMixedPatchField*>(b);
                const auto* iv = dynamic_cast<const MappedInternalValuePatchField*>(b);
                const auto* fx = dynamic_cast<const MappedVelocityFluxPatchField*>(b);
                // mapped and mappedField sampling by nearestPatchFace: mappedFixedValueFvPatchField::updateCoeffs
                // (.C:114-135), the sampled patch's values (mappedPatchFieldBase.C:696-724) and setAverage, which is the
                // pushed type's update without its write (kind Field)
                const auto* fv = iv ? nullptr : dynamic_cast<const MappedFixedValuePatchField*>(b);
                const auto* fvField = fv ? dynamic_cast<const MappedFieldPatchField*>(fv) : nullptr;
                bool fvFace = false;
                if (fv)
                {
                    PatchInfo fi = mapped::samplingOf(m.patches()[pi]);
                    if (fvField)
                    {
                        fi = mapped::ownSampling(fi, fvField->sampling());
                    }
                    fvFace = (fi.type == "mappedPatch" && fi.mappedSampleMode == "nearestPatchFace")
                          || fi.mappedSampleMode == "nearestPatchFaceAMI"
                          || fi.mappedSampleMode == "nearestFace";
                }
                if (!mm && !iv && !fx && !fvFace)
                {
                    continue;
                }
                const std::string who = "brae: " + std::string(mm ? (mm->ownSampling() ? "mappedMixedField" : "mappedMixed")
                                                               : (fx ? "mappedVelocityFlux"
                                                                     : (fvFace ? (fvField ? "mappedField" : "mapped")
                                                                               : (iv->pushed()
                                                                                  ? "mappedFixedPushedInternalValue"
                                                                                  : "mappedFixedInternalValue"))))
                                        + " patch '" + fvp[pi].name + "': ";
                if (start[pi] < 0)
                {
                    throw std::runtime_error(who + "a coupled patch cannot carry it.");
                }
                Mapped2U e;
                e.name = fvp[pi].name;
                e.patch = static_cast<label>(pi);
                e.offset = start[pi];
                e.count = fvp[pi].size;
                e.kind = mm ? Mapped2U::Mixed
                            : (fx ? Mapped2U::VelocityFlux
                                  : (fvFace ? Mapped2U::Field
                                            : (iv->pushed() ? Mapped2U::Pushed : Mapped2U::InternalValue)));
                // mappedMixedField and mappedField: the sampling their own dictionary gives, in place of the mesh patch's
                // (mappedMixedFieldFvPatchField.C:54-64, mappedFieldFvPatchField.C:47-58)
                PatchInfo info = mapped::samplingOf(m.patches()[pi]);
                if (mm && mm->ownSampling())
                {
                    info = mapped::ownSampling(info, mm->sampling());
                }
                if (fvField)
                {
                    info = mapped::ownSampling(info, fvField->sampling());
                }
                if (iv)
                {
                    e.setAverage = iv->setAverage();
                    e.average = iv->average();
                }
                if (fvFace)
                {
                    e.setAverage = fv->setAverage();
                    e.average = fv->average();
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    e.magSf.push_back(g.magSf()[fvp[pi].start + i]);
                }
                const bool nearestCell = info.type == "mappedPatch" && info.mappedSampleMode == "nearestCell";
                if (nearestCell && e.kind == Mapped2U::Pushed)
                {
                    // mapped's sampling, the pushed type's own (mappedFixedPushedInternalValueFvPatchField.C:104-105)
                    MappedInlet in = mappedInletOf(m, g, fvp, fvp[pi], info, *iv, start[pi]);
                    e.sampleCells = std::move(in.cells);
                    e.cellSampling = true;
                    e.interp = std::move(in.interp);
                }
                else
                {
                    if (nearestCell && e.kind == Mapped2U::InternalValue)
                    {
                        throw std::runtime_error(who + "Cannot apply nearestCell mapping mode (OpenFOAM stops on it, "
                                                 "mappedFixedInternalValueFvPatchField.C:123-134).");
                    }
                    if (nearestCell && e.kind == Mapped2U::VelocityFlux)
                    {
                        throw std::runtime_error(who + "it can not be used in 'nearestCell' mode (OpenFOAM stops on it, "
                                                 "mappedVelocityFluxFixedValueFvPatchField.C:110-120).");
                    }
                    if (nearestCell && e.kind == Mapped2U::Mixed)
                    {
                        throw std::runtime_error(who + "sampleMode nearestCell: its update takes the sampled patch's cells "
                                                 "through samplePolyPatch() and a map built over cells "
                                                 "(mappedPatchFieldBase.C:819-850), which OpenFOAM does not define for "
                                                 "that mode; only nearestPatchFace is ported. Refused.");
                    }
                    // mappedField and mapped by nearestPatchFaceAMI or nearestFace, mappedMixedField and mappedMixed by
                    // nearestPatchFaceAMI: a weighted stencil over one sampled patch (mapped::Stencil), its entries in the
                    // nbr* lists, the sampling the condition's own dictionary's or the mesh patch's (mapped::meshAmiKeys).
                    // The internal-value pair by either too, through its mesh patch: its face values mappedFixedValue's
                    // (the same stencil), and mappedFixedInternalValue's cells the sampled patch's patchInternalField
                    // distributed by the same map (mappedFixedInternalValueFvPatchField.C:137-170: AMI's
                    // interpolateToSource, mappedPatchBaseTemplates.C:36-46; nearestFace's every boundary face's cells).
                    // mappedVelocityFlux too: U and phi on the sampled patch (or every boundary face, nearestFace)
                    // distributed by the map (mappedVelocityFluxFixedValueFvPatchField.C:166-213).
                    // The mixed pair by nearestFace is not: its update takes samplePolyPatch() (mappedPatchFieldBase.C:
                    // 819-850), which stops without a samplePatch (mappedPatchBaseI.H:70-78), and nearestFace stops with one
                    // (mappedPatchBase.C:524-529); nearestPatchFaces refuses it by name
                    const bool amiMode = info.mappedSampleMode == "nearestPatchFaceAMI";
                    const bool viaStencil = ((fvFace || iv || fx) && (amiMode || info.mappedSampleMode == "nearestFace"))
                                         || (mm && amiMode);
                    std::vector<label> sampled;
                    label si = -1;
                    if (viaStencil)
                    {
                        const bool own = fvField || (mm && mm->ownSampling());
                        const MappedSampling ms = own ? (fvField ? fvField->sampling() : mm->sampling())
                                                      : mapped::meshAmiKeys(info);
                        const mapped::Stencil st = amiMode
                                                 ? mapped::amiStencil(m, fvp[pi], info, fvp, ms.requireMatch, ms.amiOther)
                                                 : mapped::nearestFaceStencil(m, g, fvp[pi], info, fvp);
                        if (st.patch < 0)
                        {
                            throw std::runtime_error(who + "no face's sample reads a boundary patch (every value zero); "
                                                     "the sampling is ported where one does. Refused.");
                        }
                        si = st.patch;
                        sampled = st.face;
                        e.stencil = true;
                        e.rowStart = st.start;
                        e.rowW = st.weight;
                    }
                    else
                    {
                        sampled = nearestPatchFaces(m, g, fvp[pi], info, fvp);
                        si = patchIndex(info.mappedSamplePatch);
                    }
                    if (si < 0 || start[static_cast<std::size_t>(si)] < 0)
                    {
                        throw std::runtime_error(who + "its samplePatch '" + (si < 0 ? info.mappedSamplePatch
                                                                                     : fvp[static_cast<std::size_t>(si)].name)
                                                 + "' is not an uncoupled patch of this mesh.");
                    }
                    const FvPatch& sp = fvp[static_cast<std::size_t>(si)];
                    e.nbrLater = si > static_cast<label>(pi);
                    std::vector<label> nc;
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        e.myDelta.push_back(fvp[pi].deltaCoeffs[static_cast<std::size_t>(i)]);
                    }
                    // one entry a face (nearestPatchFace), or the stencil's entries
                    for (const label j : sampled)
                    {
                        e.nbrFaces.push_back(start[static_cast<std::size_t>(si)] + j);
                        nc.push_back(sp.faceCells[static_cast<std::size_t>(j)]);
                        e.nbrDelta.push_back(sp.deltaCoeffs[static_cast<std::size_t>(j)]);
                        e.nbrNf.push_back(sp.nf[static_cast<std::size_t>(j)]);
                    }
                    e.nbrCells.copyFrom(nc);
                    // the kinds that read the sampled patch's VALUES (mappedField's NEARESTPATCHFACE, mappedPatchFieldBase.C:
                    // 696-724; mappedVelocityFlux's newUValues, .C:197-206) read what the patch's last evaluate or assignment
                    // left. A zeroGradient patch holds its cells after an evaluate and `HbyA - rAtU*grad(p)`'s boundary
                    // value after the corrector's assignment, which this solver forms (captureMapped2Assigned); another type
                    // is refused by name
                    if (e.kind != Mapped2U::Mixed
                        && typeid(*U.boundary[static_cast<std::size_t>(si)]) != typeid(ZeroGradientPatchField<vector>))
                    {
                        throw std::runtime_error(who + "its samplePatch '" + sp.name + "' is not zeroGradient on U: the value "
                                                 "its update reads there is what that patch's last evaluate or the "
                                                 "corrector's assignment through its operator= left, which this solver "
                                                 "forms for a zeroGradient patch only. Refused.");
                    }
                }
                std::vector<label> mc(fvp[pi].faceCells.begin(), fvp[pi].faceCells.end());
                e.myCells.copyFrom(mc);
                // mappedPatchFieldBase::mappedWeightField (.C:889-940): the weight field's cells on each side, looked up by
                // name at the update. k, which a k-closure solves once an iteration after the pressure corrector, is the
                // same at both update points; any other field is refused by name
                if (mm && !mm->weightField().empty())
                {
                    const std::string& w = mm->weightField();
                    if (w != "k" || !ctl_.turbulent || ctl_.les || ctl_.sa)
                    {
                        throw std::runtime_error(who + "`weightField " + w + "` is not ported: only k under a RAS "
                                                 "k-closure.");
                    }
                    e.weight = 2;
                }
                // the internal-value kinds write their cells inside U's updateCoeffs (mappedFixedInternalValue
                // FvPatchField.C:181-183, mappedFixedPushedInternalValueFvPatchField.C:108-110): a patch evaluated before
                // this one in a correctBoundaryConditions reads its cells before that write, a later one after it, and
                // this solver evaluates every patch after its updates. Carried where no earlier patch has one of these
                // cells; refused otherwise
                if (e.kind == Mapped2U::InternalValue || e.kind == Mapped2U::Pushed)
                {
                    std::vector<char> mine(static_cast<std::size_t>(m.nCells()), 0);
                    std::vector<label> wc;
                    std::vector<label> wf;
                    // two faces on one cell: UIndirectList's assignment, in face order, leaves the last face's value
                    for (label i = fvp[pi].size - 1; i >= 0; --i)
                    {
                        const label c = mc[static_cast<std::size_t>(i)];
                        if (!mine[static_cast<std::size_t>(c)])
                        {
                            wc.push_back(c);
                            wf.push_back(i);
                        }
                        mine[static_cast<std::size_t>(c)] = 1;
                    }
                    e.writeCells.copyFrom(wc);
                    e.writeFaces.copyFrom(wf);
                    for (std::size_t pj = 0; pj < pi; ++pj)
                    {
                        if (fvp[pj].type == "empty")
                        {
                            continue;
                        }
                        for (const label c : fvp[pj].faceCells)
                        {
                            if (mine[static_cast<std::size_t>(c)])
                            {
                                throw std::runtime_error(who + "patch '" + fvp[pj].name + "', evaluated before it, has one "
                                                         "of its cells, which OpenFOAM's evaluate reads before this "
                                                         "patch's write and this solver after it. Refused.");
                            }
                        }
                    }
                }
                mapped2U_.push_back(std::move(e));
            }
            // The mixed pair's stored values (mappedMixed keeps the file's value, readValueEntry and no evaluate,
            // mappedMixedFvPatchField.C:75-87; mappedMixedField the evaluate of its file coefficients,
            // mixedFvPatchField.C:129-136), which the assembly's fvc::grad(U) and constrainHbyA read after updateMapped2U
            // has rebuilt the coefficients, are those of every mixed U face: UbStored_, seeded from the field as read
            // and refreshed where U is evaluated. CONTROL BRAE_CONTROL_FREESTREAM_REEVALUATE=1 re-derives them
        }
