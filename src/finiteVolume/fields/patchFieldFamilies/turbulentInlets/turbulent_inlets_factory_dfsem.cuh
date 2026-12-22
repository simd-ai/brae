// makePatchFieldImpl (fv_patch_field.cuh), family turbulentInlets:
//     turbulentDFSEMInlet
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // turbulentDFSEMInlet: the dictionary constructor (turbulentDFSEMInletFvPatchVectorField.C:655-698) reads the U, R and L
    // PatchFunction1s and the eddy box's scalars, each checked against its bound; the Random takes its default seed
    if (d.type == "turbulentDFSEMInlet")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `turbulentDFSEMInlet` on a field that is not a "
                                     "velocity, which OpenFOAM does not define either.");
        }
        else
        {
            const std::string who = "brae: turbulentDFSEMInlet patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? bf->subDict(p.name) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            cpu::dfsem::Spec spec;
            if (!e->found("delta"))
            {
                throw std::runtime_error(who + "Required entry 'delta' missing (getCheck, .C:665).");
            }
            auto checked = [&](const char* key, scalar def, scalar lo) -> scalar
            {
                const scalar v = e->scalarOr(key, def);
                if (!(v >= lo))
                {
                    throw std::runtime_error(who + "`" + key + "` " + std::to_string(v) + " is below its bound "
                                             + std::to_string(lo) + " (getCheckOrDefault, .C:665-672).");
                }
                return v;
            };
            spec.delta = checked("delta", 0, 0);
            spec.d = checked("d", 1, 1.0e-15);
            spec.kappa = checked("kappa", 0.41, 0);
            spec.Uref = checked("Uref", 1, 1.0e-15);
            spec.Lref = checked("Lref", 1, 1.0e-15);
            spec.scale = checked("scale", 1, 0);
            spec.m = checked("m", 0.5, 0);
            spec.nCellPerEddy = static_cast<label>(e->scalarOr("nCellPerEddy", 5));
            if (e->switchOr("writeEddies", false))
            {
                std::printf("  NOTICE turbulentDFSEMInlet patch '%s': writeEddies is output only (the eddies' OBJ files); "
                            "brae does not write them.\n", p.name.c_str());
            }
            const std::string timeDir = d.sourcePath.substr(0, d.sourcePath.rfind('/'));
            const std::string caseDir = timeDir.substr(0, timeDir.rfind('/'));
            scalar startTime = 0;
            try
            {
                startTime = std::stod(timeDir.substr(timeDir.rfind('/') + 1));
            }
            catch (...)
            {
                throw std::runtime_error(who + "the field is not read from a time directory (" + timeDir + ")");
            }
            const std::vector<vector> Cf(p.Cf.begin(), p.Cf.begin() + p.size);
            std::vector<vector> U = cpu::mappedFile::faceValues<vector>(
                caseDir, p.name, "U", cpu::mappedFile::mappedFileCoeffs(*e, "U", who), Cf, startTime);
            std::vector<symmTensor> R = cpu::mappedFile::faceValues<symmTensor>(
                caseDir, p.name, "R", cpu::mappedFile::mappedFileCoeffs(*e, "R", who), Cf, startTime);
            std::vector<scalar> L = cpu::mappedFile::faceValues<scalar>(
                caseDir, p.name, "L", cpu::mappedFile::mappedFileCoeffs(*e, "L", who), Cf, startTime);
            auto gen = std::make_shared<cpu::dfsem::Generator>(spec, std::move(U), std::move(R), std::move(L));
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<TurbulentDFSEMInletPatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                   std::move(gen));
        }
    }
