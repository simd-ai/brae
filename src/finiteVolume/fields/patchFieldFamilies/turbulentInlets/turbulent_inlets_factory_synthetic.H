// makePatchFieldImpl (fv_patch_field.cuh), family turbulentInlets:
//     turbulentDigitalFilterInlet, turbulentInlet
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // turbulentDigitalFilterInlet: the dictionary constructor (turbulentDigitalFilterInletFvPatchField.C:241-290 and
    // IntegralScaleBox.C:541-588) reads n, L, fsm, kernelType, an AMIMethod and the `mean` and `R` PatchFunction1s, and
    // seeds the box's Random with time(0). Its sub-dictionaries are not in PatchFieldData, so the entry is read again
    if (d.type == "turbulentDigitalFilterInlet")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' is `turbulentDigitalFilterInlet` on a field that is not a velocity. brae "
                "ports the vector form only; refusing rather than freezing a scalar inlet.");
        }
        else
        {
            const std::string who = "brae: turbulentDigitalFilterInlet patch '" + p.name + "': ";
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
            cpu::dfm::Spec spec;
            // coordinateSystem (IntegralScaleBox.C:53-56): OpenFOAM writes the one it computed, so every restart carries
            // one. The cartesian type with an `axes` rotation is read as coordinateSystem::assign and axes::read do
            // (coordinateSystem.C:72-130, axesRotation.C:156-200); any other form is refused by name
            if (e->found("coordinateSystem") && !e->subDict("coordinateSystem"))
            {
                throw std::runtime_error(who + "a `coordinateSystem` given by name (a reference to a constant/"
                                         "coordinateSystems entry) is not ported.");
            }
            if (const FoamDict* cs = e->subDict("coordinateSystem"))
            {
                const std::string type = cs->wordOr("type", "cartesian");
                const FoamDict* rot = cs->subDict("rotation");
                if (type != "cartesian" || !rot || rot->wordOr("type", "") != "axes")
                {
                    throw std::runtime_error(who + "a `coordinateSystem` other than a cartesian one with an `axes` rotation "
                                             "sub-dictionary is not ported.");
                }
                auto vec = [&](const FoamDict* d, const char* key) -> std::optional<vector>
                {
                    if (!d->found(key))
                    {
                        return std::nullopt;
                    }
                    const std::vector<scalar> v = d->scalarListOr(key, {});
                    if (v.size() != 3)
                    {
                        throw std::runtime_error(who + "coordinateSystem entry `" + key + "` is not a vector");
                    }
                    return vector{v[0], v[1], v[2]};
                };
                const std::optional<vector> origin = vec(cs, "origin");
                spec.origin = origin ? *origin : vector{0, 0, 0};
                const std::optional<vector> e1 = vec(rot, "e1");
                const std::optional<vector> e2 = vec(rot, "e2");
                const std::optional<vector> e3 = vec(rot, "e3");
                const std::optional<vector> ax = vec(rot, "axis");
                const std::optional<vector> dir = vec(rot, "direction");
                if (e1 && e2)
                {
                    spec.axis1 = *e1;
                    spec.axis2 = *e2;
                    spec.order = 0;
                }
                else if (e2 && e3)
                {
                    spec.axis1 = *e2;
                    spec.axis2 = *e3;
                    spec.order = 1;
                }
                else if (e3 && e1)
                {
                    spec.axis1 = *e3;
                    spec.axis2 = *e1;
                    spec.order = 2;
                }
                else if (ax && dir)
                {
                    spec.axis1 = *ax;
                    spec.axis2 = *dir;
                    spec.order = 2;
                }
                else
                {
                    throw std::runtime_error(who + "coordinateSystem rotation: No entries of the type (e1, e2) or (e2, e3) "
                                             "or (e3, e1) found (axesRotation.C:195-199)");
                }
                spec.hasCsys = true;
            }
            if (e->wordOr("AMIMethod", "faceAreaWeightAMI") != "faceAreaWeightAMI")
            {
                throw std::runtime_error(who + "AMIMethod `" + e->wordOr("AMIMethod", "") + "`: brae ports "
                                         "faceAreaWeightAMI only.");
            }
            // AMIInterpolation's own entries, which the patch dictionary may carry (AMIInterpolation.C:556-570): the
            // defaults are the ported ones
            if (!e->switchOr("requireMatch", true) || !e->switchOr("reverseTarget", true)
             || e->scalarOr("lowWeightCorrection", -1) > 0 || !e->switchOr("restartUncoveredSourceFace", true))
            {
                throw std::runtime_error(who + "an AMI entry other than its default (requireMatch true, reverseTarget "
                                         "true, lowWeightCorrection off, restartUncoveredSourceFace true) is not ported.");
            }
            const std::vector<scalar> n = e->scalarListOr("n", {});
            if (n.size() != 2)
            {
                throw std::runtime_error(who + "`n` must be two labels (Vector2D<label>)");
            }
            spec.nx = static_cast<label>(n[0]);
            spec.ny = static_cast<label>(n[1]);
            const std::vector<scalar> L = e->scalarListOr("L", {});
            if (L.size() != 9)
            {
                throw std::runtime_error(who + "`L` must be a tensor (nine values) for a velocity");
            }
            for (int k = 0; k < 9; ++k)
            {
                spec.L[static_cast<std::size_t>(k)] = L[static_cast<std::size_t>(k)];
            }
            spec.fsm = e->switchOr("fsm", false);
            const std::string kernel = e->wordOr("kernelType", "Gaussian");
            if (kernel != "Gaussian" && kernel != "exponential")
            {
                throw std::runtime_error(who + "kernelType `" + kernel + "` is not one of Gaussian, exponential "
                                         "(IntegralScaleBox.C:38-42)");
            }
            spec.gaussian = kernel == "Gaussian";
            // <case>/<time>/<field>: the boundaryData is under <case>/constant, the start time is the directory's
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
            // `mean` and `R` in any of PatchFunction1::New's forms: the input's sub-dictionaries, or OpenFOAM's write
            // (`mean mappedFile;` + `meanCoeffs`), which a restart reads
            const FoamDict& meanDict = cpu::mappedFile::mappedFileCoeffs(*e, "mean", who);
            const FoamDict& RDict = cpu::mappedFile::mappedFileCoeffs(*e, "R", who);
            const std::vector<vector> Cf(p.Cf.begin(), p.Cf.begin() + p.size);
            std::vector<vector> mean = cpu::mappedFile::faceValues<vector>(caseDir, p.name, "mean", meanDict, Cf,
                                                                           startTime);
            std::vector<symmTensor> R = cpu::mappedFile::faceValues<symmTensor>(caseDir, p.name, "R", RDict, Cf,
                                                                                startTime);
            // IntegralScaleBox.C:556, rndGen_(time(0)): the seed is the clock's second, a label.
            // CONTROL BRAE_CONTROL_DFM_SEED_OFFSET=1: the next second's
            static const bool seedOffset = std::getenv("BRAE_CONTROL_DFM_SEED_OFFSET") != nullptr;
            const label seed = static_cast<label>(std::time(nullptr)) + (seedOffset ? 1 : 0);
            auto gen = std::make_shared<cpu::dfm::Generator>(spec, seed, std::move(mean), std::move(R));
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<TurbulentDigitalFilterInletPatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                           std::move(gen));
        }
    }
    // turbulentInlet: the dictionary constructor (turbulentInletFvPatchField.C:49-67) reads fluctuationScale (required, of the
    // field's type), referenceField (a Field entry, required) and alpha (default 0.1), seeds its Random at 0, and keeps the
    // file's value, or referenceField when there is none
    if (d.type == "turbulentInlet")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `turbulentInlet` on a field that is not a velocity: "
                                     "OpenFOAM defines it for every field type, brae ports it on U only.");
        }
        else
        {
            const std::string who = "brae: turbulentInlet patch '" + p.name + "': ";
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
            if (!e->found("fluctuationScale"))
            {
                throw std::runtime_error(who + "Required entry 'fluctuationScale' missing (dict.get, .C:59).");
            }
            const std::vector<scalar> fs = e->scalarListOr("fluctuationScale", {});
            if (fs.size() != 3)
            {
                throw std::runtime_error(who + "`fluctuationScale` is not a vector of three components.");
            }
            if (!d.hasInletValue || d.inletKey != "referenceField")
            {
                throw std::runtime_error(who + "Required entry 'referenceField' missing (Field constructor, .C:60).");
            }
            std::vector<vector> ref = d.inletUniform ? std::vector<vector>(static_cast<std::size_t>(p.size), d.inletUniformValue)
                                                     : d.inletValues;
            if (static_cast<label>(ref.size()) != p.size)
            {
                throw std::runtime_error(who + "`referenceField` has " + std::to_string(ref.size()) + " values for "
                                         + std::to_string(p.size) + " faces.");
            }
            const scalar alpha = e->scalarOr("alpha", 0.1);
            auto state = std::make_shared<cpu::turbulentInlet::State>(vector{fs[0], fs[1], fs[2]}, ref, alpha);
            if (!d.hasValue)
            {
                return std::make_unique<TurbulentFluctuationInletPatchField>(p, false, vector{0, 0, 0}, std::move(ref), std::move(state));
            }
            return std::make_unique<TurbulentFluctuationInletPatchField>(p, d.valueUniform, d.uniformValue, d.values, std::move(state));
        }
    }
