// set-up: the digital-filter, DFSEM and turbulentInlet inlets
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // DIGITAL-FILTER INLETS: each patch's faces on the mesh points (the AMI's source), the points they use (the box's
        // bounding box), and its normals and areas, on the layout of dbU_
        {
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* dfm = dynamic_cast<const TurbulentDigitalFilterInletPatchField*>(U.boundary[pi].get());
                if (dfm)
                {
                    DfmInlet in;
                    in.gen = dfm->generator();
                    in.offset = offset;
                    in.count = fvp[pi].size;
                    in.data.faces.points = &m.points();
                    std::vector<char> used(m.points().size(), 0);
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        const label f = fvp[pi].start + i;
                        std::vector<label> face(static_cast<std::size_t>(m.faceSize(f)));
                        for (label k = 0; k < m.faceSize(f); ++k)
                        {
                            face[static_cast<std::size_t>(k)] = m.faceVert(f, k);
                            if (!used[static_cast<std::size_t>(face[static_cast<std::size_t>(k)])])
                            {
                                used[static_cast<std::size_t>(face[static_cast<std::size_t>(k)])] = 1;
                                in.data.points.push_back(m.points()[static_cast<std::size_t>(face[static_cast<std::size_t>(k)])]);
                            }
                        }
                        in.data.faces.faces.push_back(std::move(face));
                        in.data.nf.push_back(fvp[pi].nf[i]);
                        in.data.Sf.push_back(g.Sf()[f]);
                        in.data.magSf.push_back(g.magSf()[f]);
                    }
                    dfm_.push_back(std::move(in));
                }
                const auto* dfsem = dynamic_cast<const TurbulentDFSEMInletPatchField*>(U.boundary[pi].get());
                if (dfsem)
                {
                    DfsemInlet in;
                    in.gen = dfsem->generator();
                    in.offset = offset;
                    in.count = fvp[pi].size;
                    in.data.faces.points = &m.points();
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        const label f = fvp[pi].start + i;
                        std::vector<label> face(static_cast<std::size_t>(m.faceSize(f)));
                        for (label k = 0; k < m.faceSize(f); ++k)
                        {
                            face[static_cast<std::size_t>(k)] = m.faceVert(f, k);
                        }
                        in.data.faces.faces.push_back(std::move(face));
                        in.data.nf.push_back(fvp[pi].nf[i]);
                        in.data.Sf.push_back(g.Sf()[f]);
                        in.data.magSf.push_back(g.magSf()[f]);
                        in.data.Cf.push_back(fvp[pi].Cf[i]);
                        in.data.deltaCoeffs.push_back(fvp[pi].deltaCoeffs[i]);
                    }
                    dfsem_.push_back(std::move(in));
                }
                const auto* ti = dynamic_cast<const TurbulentFluctuationInletPatchField*>(U.boundary[pi].get());
                if (ti)
                {
                    TurbInlet in;
                    in.state = ti->state();
                    in.offset = offset;
                    in.count = fvp[pi].size;
                    in.value = U.boundary[pi]->value();
                    turbInlet_.push_back(std::move(in));
                }
                const auto* mp = dynamic_cast<const MappedFixedValuePatchField*>(U.boundary[pi].get());
                // ...but not the two internal-value types, which derive from it and are sampled with their writes below
                // (unit MAP2)
                if (mp && !dynamic_cast<const MappedInternalValuePatchField*>(mp))
                {
                    // mappedField: the sampling its own dictionary gives, in place of the mesh patch's
                    // (mappedFieldFvPatchField.C:47-58). A nearestPatchFace sampler is a Mapped2U (kind Field) below
                    PatchInfo info = mapped::samplingOf(m.patches()[pi]);
                    const auto* mf = dynamic_cast<const MappedFieldPatchField*>(mp);
                    if (mf)
                    {
                        info = mapped::ownSampling(info, mf->sampling());
                    }
                    // ...and nearestPatchFaceAMI and nearestFace, mappedField's or mapped's through its mesh patch, are a
                    // Mapped2U (kind Field) too, through a weighted stencil (mapped::amiStencil, mapped::nearestFaceStencil)
                    const bool viaStencil = info.mappedSampleMode == "nearestPatchFaceAMI"
                                         || info.mappedSampleMode == "nearestFace";
                    if (!(info.type == "mappedPatch" && info.mappedSampleMode == "nearestPatchFace") && !viaStencil)
                    {
                        mapped_.push_back(mappedInletOf(m, g, fvp, fvp[pi], info, *mp, offset));
                        mapped_.back().patch = static_cast<label>(pi);
                    }
                }
                offset += fvp[pi].size;
            }
            if ((!dfm_.empty() || !dfsem_.empty() || !turbInlet_.empty() || !mapped_.empty()) && offset != dbU_.comp[0].n)
            {
                throw std::runtime_error("brae: the digital-filter inlets' faces do not span the device boundary");
            }
        }
