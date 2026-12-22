// makePatchFieldImpl (fv_patch_field.cuh), family mapped:
//     the mapped family
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // mapped: mappedFixedValueFvPatchField's dictionary constructor reads the value (fixedValue's, required), and
    // mappedPatchFieldBase's (.C:340-390) `field` (default the field's own name), setAverage (default false), `average`
    // (required with setAverage) and, on a nearestCell patch, `interpolationScheme`
    // mappedField reads the same entries (mappedFieldFvPatchField.C:47-58, the same mappedPatchFieldBase constructor) and
    // mappedPatchBase's sampling keys beside them (mappedPatchBase.C:1322-1421), read below
    // ...and so do mappedFixedInternalValue and mappedFixedPushedInternalValue, whose dictionary constructors are mapped's
    // (mappedFixedInternalValueFvPatchField.C:67-75, mappedFixedPushedInternalValueFvPatchField.C:67-75)
    if (d.type == "mapped" || d.type == "mappedField" || d.type == "mappedFixedInternalValue"
        || d.type == "mappedFixedPushedInternalValue")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `" + d.type + "` on a field that is not a velocity: "
                                     "OpenFOAM defines it for every field type, brae ports it on U only.");
        }
        else
        {
            const std::string who = "brae: " + d.type + " patch '" + p.name + "': ";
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
            // the patch's own keys, literally: FoamDict::find falls back to a regex key, and a written file's leaves (the
            // nonuniform lists) can match one -- a restart from OpenFOAM's write found a `field` that is not there
            auto literal = [&](const char* key) -> const std::vector<std::string>*
            {
                const std::vector<std::string>* hit = nullptr;
                for (const auto& l : e->leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
                return hit;
            };
            // the field's name, an old-time level's as its field's: OpenFOAM writes U_0's mapped patch with `field U`
            // (mappedPatchFieldBase.C:998-1003, writeEntryIfDifferent against the level's own name), which a backward
            // restart reads beside U
            std::string fieldName = d.sourcePath.substr(d.sourcePath.rfind('/') + 1);
            while (fieldName.size() > 2 && fieldName.compare(fieldName.size() - 2, 2, "_0") == 0)
            {
                fieldName.resize(fieldName.size() - 2);
            }
            const std::vector<std::string>* fieldKey = literal("field");
            if (fieldKey && !fieldKey->empty() && fieldKey->front() != fieldName)
            {
                throw std::runtime_error(who + "it samples another field (`field " + fieldKey->front() + "`), which is "
                                         "not ported: only the patch's own field.");
            }
            // interpolationScheme: kept as given, checked by the solver's sampler where the sampleMode is known (OpenFOAM
            // reads it under nearestCell only, mappedPatchFieldBase.C:384-387; on a nearestPatchFace patch it is never read)
            const std::vector<std::string>* schemeKey = literal("interpolationScheme");
            if (schemeKey && schemeKey->empty())
            {
                throw std::runtime_error(who + "`interpolationScheme` has no value.");
            }
            const std::string scheme = schemeKey ? schemeKey->front() : std::string();
            const bool setAverage = literal("setAverage") ? e->switchOr("setAverage", false) : false;
            vector average{0, 0, 0};
            if (setAverage)
            {
                if (!literal("average"))
                {
                    throw std::runtime_error(who + "Required entry 'average' missing (getAverage, mappedPatchFieldBase.C:42-45).");
                }
                const std::vector<scalar> a = e->scalarListOr("average", {});
                if (a.size() != 3)
                {
                    throw std::runtime_error(who + "`average` is not a vector of three components.");
                }
                average = vector{a[0], a[1], a[2]};
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            if (d.type == "mappedField")
            {
                // mappedPatchBase's dictionary constructor (mappedPatchBase.C:1322-1421): sampleMode required (:1331),
                // sampleRegion and samplePatch optional, the offset by offsetMode or by which of offset/offsets is given
                // (:1382-1420). Keys the samplers do not interpret are kept to be refused by name there
                MappedSampling sm;
                const std::vector<std::string>* mode = literal("sampleMode");
                if (!mode || mode->empty())
                {
                    throw std::runtime_error(who + "Required entry 'sampleMode' missing (mappedPatchBase.C:1331).");
                }
                sm.mode = mode->front();
                if (const std::vector<std::string>* r = literal("sampleRegion"))
                {
                    sm.region = r->empty() ? std::string() : r->front();
                }
                if (const std::vector<std::string>* sp = literal("samplePatch"))
                {
                    sm.patch = sp->empty() ? std::string() : sp->front();
                }
                if (const std::vector<std::string>* om = literal("offsetMode"))
                {
                    sm.offsetMode = om->empty() ? std::string() : om->front();
                }
                if (literal("offset"))
                {
                    const std::vector<scalar> o = e->scalarListOr("offset", {});
                    if (o.size() != 3)
                    {
                        throw std::runtime_error(who + "`offset` is not a vector of three components.");
                    }
                    sm.offset = vector{o[0], o[1], o[2]};
                    sm.hasOffset = true;
                }
                // offsetMode nonuniform's pointField and normal's distance (mappedPatchBase.C:1392-1405), read here
                // and applied by mapped::samplePoints
                if (const std::vector<std::string>* os = literal("offsets"))
                {
                    sm.offsets = readPointFieldEntry(*os, static_cast<std::size_t>(p.size), who, "offsets");
                    sm.hasOffsets = true;
                }
                if (const std::vector<std::string>* ds = literal("distance"))
                {
                    if (ds->size() != 1)
                    {
                        throw std::runtime_error(who + "`distance` is not a scalar.");
                    }
                    sm.distance = static_cast<scalar>(foamReadScalar(ds->front()));
                    sm.hasDistance = true;
                }
                for (const char* k : {"sampleWorld", "coupleGroup", "sampleDatabase", "sampleDatabasePath",
                                      "AMIMethod", "reverseTarget", "flipNormals"})
                {
                    if (sm.other.empty() && literal(k))
                    {
                        sm.other = k;
                    }
                }
                if (sm.other.empty() && e->subDict("surface"))
                {
                    sm.other = "surface";
                }
                // the AMI's keys (MappedSampling)
                if (const std::vector<std::string>* rm = literal("requireMatch"))
                {
                    if (rm->size() != 1)
                    {
                        throw std::runtime_error(who + "`requireMatch` is not a switch.");
                    }
                    sm.requireMatch = ofSwitchToken(rm->front(), "requireMatch");
                }
                for (const char* k : {"lowWeightCorrection", "maxDistance2", "minCosAngle", "triMode",
                                      "areaNormalisationMode", "restartUncoveredSourceFace"})
                {
                    if (sm.amiOther.empty() && literal(k))
                    {
                        sm.amiOther = k;
                    }
                }
                auto out = std::make_unique<MappedFieldPatchField>(p, d.valueUniform, d.uniformValue, d.values, setAverage,
                                                                   average, std::move(sm));
                out->setInterpolationScheme(scheme, schemeKey != nullptr);
                return out;
            }
            if (d.type == "mappedFixedInternalValue" || d.type == "mappedFixedPushedInternalValue")
            {
                auto out = std::make_unique<MappedInternalValuePatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                           setAverage, average,
                                                                           d.type == "mappedFixedPushedInternalValue");
                out->setInterpolationScheme(scheme, schemeKey != nullptr);
                return out;
            }
            auto out = std::make_unique<MappedFixedValuePatchField>(p, d.valueUniform, d.uniformValue, d.values, setAverage,
                                                                    average);
            out->setInterpolationScheme(scheme, schemeKey != nullptr);
            return out;
        }
    }
    // mappedMixed and mappedMixedField (unit MAP2), on U. Both read mappedPatchFieldBase's entries (mappedPatchFieldBase.C:
    // 340-390: `field`, setAverage with `average`, `interpolationScheme` under nearestCell) and `weightField`
    // (mappedMixedFvPatchField.C:73, mappedMixedFieldFvPatchField.C:63). mappedMixed reads `value` (required) and, when the
    // file has them, mixed's three entries; otherwise refValue = value, refGrad 0, valueFraction 1 (.C:79-89).
    // mappedMixedField is mixed's dictionary constructor, the three entries required and `value` not read
    // (mixedFvPatchField.C:113-137), and mappedPatchBase's sampling keys (mappedPatchBase.C:1322-1421) as mappedField's.
    // setAverage is read and has no effect: mappedInternalField, which both updates call, does not apply it
    // (mappedPatchFieldBase.C:819-850; it is mappedField's, .C:784-802)
    if (d.type == "mappedMixed" || d.type == "mappedMixedField")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `" + d.type + "` on a field that is not a velocity: "
                                     "OpenFOAM defines it for every field type, brae ports it on U only.");
        }
        else
        {
            const std::string who = "brae: " + d.type + " patch '" + p.name + "': ";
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
            // the patch's own keys, literally, as mapped's branch reads them
            auto literal = [&](const char* key) -> const std::vector<std::string>*
            {
                const std::vector<std::string>* hit = nullptr;
                for (const auto& l : e->leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
                return hit;
            };
            std::string fieldName = d.sourcePath.substr(d.sourcePath.rfind('/') + 1);
            while (fieldName.size() > 2 && fieldName.compare(fieldName.size() - 2, 2, "_0") == 0)
            {
                fieldName.resize(fieldName.size() - 2);
            }
            const std::vector<std::string>* fieldKey = literal("field");
            if (fieldKey && !fieldKey->empty() && fieldKey->front() != fieldName)
            {
                throw std::runtime_error(who + "it samples another field (`field " + fieldKey->front() + "`), which is "
                                         "not ported: only the patch's own field.");
            }
            if (literal("setAverage") && e->switchOr("setAverage", false) && !literal("average"))
            {
                throw std::runtime_error(who + "Required entry 'average' missing (getAverage, mappedPatchFieldBase.C:42-45).");
            }
            const std::vector<std::string>* wf = literal("weightField");
            const std::string weightField = (wf && !wf->empty()) ? wf->front() : std::string();
            MappedSampling sm;
            if (d.type == "mappedMixedField")
            {
                // mappedPatchBase's dictionary constructor, as mappedField's branch reads it
                const std::vector<std::string>* mode = literal("sampleMode");
                if (!mode || mode->empty())
                {
                    throw std::runtime_error(who + "Required entry 'sampleMode' missing (mappedPatchBase.C:1331).");
                }
                sm.mode = mode->front();
                if (const std::vector<std::string>* r = literal("sampleRegion"))
                {
                    sm.region = r->empty() ? std::string() : r->front();
                }
                if (const std::vector<std::string>* sp = literal("samplePatch"))
                {
                    sm.patch = sp->empty() ? std::string() : sp->front();
                }
                if (const std::vector<std::string>* om = literal("offsetMode"))
                {
                    sm.offsetMode = om->empty() ? std::string() : om->front();
                }
                if (literal("offset"))
                {
                    const std::vector<scalar> o = e->scalarListOr("offset", {});
                    if (o.size() != 3)
                    {
                        throw std::runtime_error(who + "`offset` is not a vector of three components.");
                    }
                    sm.offset = vector{o[0], o[1], o[2]};
                    sm.hasOffset = true;
                }
                // offsetMode nonuniform's pointField and normal's distance (mappedPatchBase.C:1392-1405), read here
                // and applied by mapped::samplePoints
                if (const std::vector<std::string>* os = literal("offsets"))
                {
                    sm.offsets = readPointFieldEntry(*os, static_cast<std::size_t>(p.size), who, "offsets");
                    sm.hasOffsets = true;
                }
                if (const std::vector<std::string>* ds = literal("distance"))
                {
                    if (ds->size() != 1)
                    {
                        throw std::runtime_error(who + "`distance` is not a scalar.");
                    }
                    sm.distance = static_cast<scalar>(foamReadScalar(ds->front()));
                    sm.hasDistance = true;
                }
                for (const char* k : {"sampleWorld", "coupleGroup", "sampleDatabase", "sampleDatabasePath",
                                      "AMIMethod", "reverseTarget", "flipNormals"})
                {
                    if (sm.other.empty() && literal(k))
                    {
                        sm.other = k;
                    }
                }
                if (sm.other.empty() && e->subDict("surface"))
                {
                    sm.other = "surface";
                }
                // the AMI's keys (MappedSampling)
                if (const std::vector<std::string>* rm = literal("requireMatch"))
                {
                    if (rm->size() != 1)
                    {
                        throw std::runtime_error(who + "`requireMatch` is not a switch.");
                    }
                    sm.requireMatch = ofSwitchToken(rm->front(), "requireMatch");
                }
                for (const char* k : {"lowWeightCorrection", "maxDistance2", "minCosAngle", "triMode",
                                      "areaNormalisationMode", "restartUncoveredSourceFace"})
                {
                    if (sm.amiOther.empty() && literal(k))
                    {
                        sm.amiOther = k;
                    }
                }
            }
            // interpolationScheme: required under nearestCell (mappedPatchFieldBase.C:384-387), which neither update can
            // sample from (mappedInternalField takes samplePolyPatch(), and a nearestCell map distributes cells, not the
            // sampled patch's faces); the solver refuses that mode by name, so only the entry's form is checked here
            if (const std::vector<std::string>* sk = literal("interpolationScheme"))
            {
                if (sk->empty())
                {
                    throw std::runtime_error(who + "`interpolationScheme` has no value.");
                }
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            auto perFace = [&](bool uni, const vector& uval, const std::vector<vector>& vals)
            {
                std::vector<vector> out(n, uni ? uval : vector{0, 0, 0});
                if (!uni)
                {
                    if (vals.size() != n)
                    {
                        throw std::runtime_error(who + "a list entry holds " + std::to_string(vals.size()) + " values for "
                                                 + std::to_string(n) + " faces.");
                    }
                    out = vals;
                }
                return out;
            };
            std::vector<scalar> vf(n, scalar(1));
            if (d.hasValueFraction && !d.vfUniform && d.vfValues.size() != n)
            {
                throw std::runtime_error(who + "`valueFraction` holds " + std::to_string(d.vfValues.size()) + " values for "
                                         + std::to_string(n) + " faces.");
            }
            const bool mixedEntries = d.hasRefValue && d.hasGradient && d.hasValueFraction;
            // mixedFvPatchField::readMixedEntries (mixedFvPatchField.C:33-79): a refValue asks for the other two; under
            // mappedMixedField all three are required
            if ((d.hasRefValue || d.type == "mappedMixedField") && !mixedEntries)
            {
                throw std::runtime_error(who + "Required entries:" + (d.hasRefValue ? "" : " 'refValue'")
                                         + (d.hasGradient ? "" : " 'refGradient'")
                                         + (d.hasValueFraction ? "" : " 'valueFraction'")
                                         + " : missing (mixedFvPatchField.C:58-75).");
            }
            if (mixedEntries)
            {
                vf.assign(n, d.vfUniform ? d.vfUniformValue : scalar(0));
                if (!d.vfUniform)
                {
                    vf = d.vfValues;
                }
            }
            std::vector<vector> readValue;
            std::vector<vector> refValue;
            if (d.type == "mappedMixed")
            {
                if (!d.hasValue)
                {
                    throw std::runtime_error(who + "Required entry 'value' : missing (mappedMixedFvPatchField.C:75).");
                }
                readValue = perFace(d.valueUniform, d.uniformValue, d.values);
                refValue = mixedEntries ? perFace(d.refValueUniform, d.refValueUniformValue, d.refValues) : readValue;
            }
            else
            {
                refValue = perFace(d.refValueUniform, d.refValueUniformValue, d.refValues);
            }
            auto mp = std::make_unique<MappedMixedPatchField>(p, std::move(refValue), std::move(readValue), std::move(vf),
                                                              d.type == "mappedMixedField", std::move(sm), weightField);
            if (mixedEntries)
            {
                mp->setRefGrad(perFace(d.gradientUniform, d.gradientUniformValue, d.gradientValues));
            }
            return mp;
        }
    }
    // mappedVelocityFlux (mappedVelocityFluxFixedValueFvPatchField.C:81-121): fixedValue's dictionary constructor (`value`
    // required) and `phi` (default phi). The flux it overwrites is the one `phi` names, the solver's own flux: another name
    // is refused by name
    if (d.type == "mappedVelocityFlux")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `mappedVelocityFlux` on a field that is not a velocity, "
                                     "which OpenFOAM does not define either.");
        }
        else
        {
            const std::string who = "brae: mappedVelocityFlux patch '" + p.name + "': ";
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
            for (const auto& l : e->leaves)
            {
                if (l.first == "phi" && (l.second.empty() || l.second.front() != "phi"))
                {
                    throw std::runtime_error(who + "`phi " + (l.second.empty() ? "" : l.second.front()) + "` names a flux "
                                             "brae does not keep; only the solver's `phi`.");
                }
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<MappedVelocityFluxPatchField>(p, d.valueUniform, d.uniformValue, d.values);
        }
    }
    // outletMappedUniformInletHeatAddition (outletMappedUniformInletHeatAdditionFvPatchField.C:83-97, src/thermoTools): on
    // T, fixedValue's dictionary constructor (`value` required), the Function1 Q (a constant ported: `Q <v>;` or `Q constant
    // <v>;`), outletPatch (required), phi (default phi; another name refused) and TMin, TMax (defaults 0 and 5000)
    if (d.type == "outletMappedUniformInletHeatAddition")
    {
        if constexpr (!std::is_same_v<T, scalar>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `outletMappedUniformInletHeatAddition` on a field that "
                                     "is not a scalar, which OpenFOAM does not define either.");
        }
        else
        {
            const std::string who = "brae: outletMappedUniformInletHeatAddition patch '" + p.name + "': ";
            if (d.sourcePath.empty())
            {
                throw std::runtime_error(who + "its field file is not known");
            }
            if (d.sourcePath.substr(d.sourcePath.rfind('/') + 1) != "T")
            {
                throw std::runtime_error(who + "it is ported on the temperature T only.");
            }
            const FoamDict file = readDict(d.sourcePath);
            const FoamDict* bf = file.subDict("boundaryField");
            const FoamDict* e = bf ? bf->subDict(p.name) : nullptr;
            if (!e)
            {
                throw std::runtime_error(who + "no boundaryField entry in " + d.sourcePath);
            }
            auto literal = [&](const char* key) -> const std::vector<std::string>*
            {
                const std::vector<std::string>* hit = nullptr;
                for (const auto& l : e->leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
                return hit;
            };
            auto number = [&](const std::string& key, const std::string& x) -> scalar
            {
                char* end = nullptr;
                const double v = std::strtod(x.c_str(), &end);
                if (end == x.c_str() || *end != '\0')
                {
                    throw std::runtime_error(who + "`" + key + "` is `" + x + "`, not a number; only a constant is "
                                             "ported.");
                }
                return static_cast<scalar>(v);
            };
            const std::vector<std::string>* op = literal("outletPatch");
            if (!op || op->empty())
            {
                throw std::runtime_error(who + "Required entry 'outletPatch' missing (.C:94).");
            }
            if (const std::vector<std::string>* ph = literal("phi"))
            {
                if (ph->empty() || ph->front() != "phi")
                {
                    throw std::runtime_error(who + "`phi` names a flux brae does not keep; only the solver's `phi`.");
                }
            }
            if (e->subDict("Q") || e->subDict("QCoeffs"))
            {
                throw std::runtime_error(who + "`Q` is a Function1 dictionary; only a constant is ported.");
            }
            const std::vector<std::string>* q = literal("Q");
            if (!q || q->empty())
            {
                throw std::runtime_error(who + "Required entry 'Q' missing (Function1<scalar>::New, .C:93).");
            }
            std::vector<std::string> qt = *q;
            if (qt.front() == "constant")
            {
                qt.erase(qt.begin());
            }
            if (qt.size() != 1)
            {
                throw std::runtime_error(who + "`Q` is not a constant Function1; only a constant is ported.");
            }
            const scalar Q = number("Q", qt.front());
            scalar TMin = 0;
            scalar TMax = 5000;
            if (const std::vector<std::string>* t = literal("TMin"))
            {
                TMin = number("TMin", t->empty() ? std::string() : t->front());
            }
            if (const std::vector<std::string>* t = literal("TMax"))
            {
                TMax = number("TMax", t->empty() ? std::string() : t->front());
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<OutletHeatAdditionPatchField>(p, d.valueUniform, d.uniformValue, d.values, op->front(),
                                                                  Q, TMin, TMax);
        }
    }
    // mappedFlowRate (mappedFlowRateFvPatchVectorField.C:65-77): fixedValue's dictionary constructor (`value` required) and
    // the names nbrPhi, phi and rho, defaults phi, phi and rho. The solver's flux is the one `phi` names (a volumetric or a
    // mass flux by the solver, .C:144-177) and its density field rho, so another name would read a field brae does not
    // keep: refused by name
    if (d.type == "mappedFlowRate")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `mappedFlowRate` on a field that is not a velocity, "
                                     "which OpenFOAM does not define either.");
        }
        else
        {
            const std::string who = "brae: mappedFlowRate patch '" + p.name + "': ";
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
            const std::pair<const char*, const char*> names[] = {
                {"nbrPhi", "phi"},
                {"phi", "phi"},
                {"rho", "rho"},
            };
            for (const auto& key : names)
            {
                for (const auto& l : e->leaves)
                {
                    if (l.first == key.first && (l.second.empty() || l.second.front() != key.second))
                    {
                        throw std::runtime_error(who + "`" + key.first + " " + (l.second.empty() ? "" : l.second.front())
                                                 + "` names a field brae does not keep; only `" + key.second + "` is "
                                                 "ported.");
                    }
                }
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<MappedFlowRatePatchField>(p, d.valueUniform, d.uniformValue, d.values);
        }
    }
    // outletMappedUniformInlet (outletMappedUniformInletFvPatchField.C:57-169): fixedValue's dictionary constructor, an
    // optional uniformValue PatchFunction1, `phi` (default phi) and the `outlets` dictionary, one sub-dictionary per outlet
    // patch with optional Function1s offset, fraction and timeDelay and the stored mapField/mapTime lists. The Function1s
    // in every form the shared parser reads (function1New); uniformValue as a Function1 of time or a value
    // (UniformValueField.C:33-53; ConstantField for `uniform v`), a `nonuniform` one or a PatchFunction1-only type refused
    // by name; a `phi` other than phi refused
    if (d.type == "outletMappedUniformInlet")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is `outletMappedUniformInlet` on a field that is not a "
                                     "velocity: OpenFOAM defines it for every field type, brae ports it on U only.");
        }
        else
        {
            const std::string who = "brae: outletMappedUniformInlet patch '" + p.name + "': ";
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
            auto literalIn = [](const FoamDict& dict, const char* key) -> const std::vector<std::string>*
            {
                const std::vector<std::string>* hit = nullptr;
                for (const auto& l : dict.leaves)
                {
                    if (l.first == key)
                    {
                        hit = &l.second;
                    }
                }
                return hit;
            };
            Function1Context f1ctx;
            f1ctx.who = who;
            f1ctx.caseDir = std::filesystem::path(d.sourcePath).parent_path().parent_path().string();
            std::shared_ptr<const Function1Of<vector>> uniformValue;
            if (literalIn(*e, "uniformValue") || e->subDict("uniformValue"))
            {
                // PatchFunction1New.C:44-160: a value or `uniform v` is a ConstantField, a Function1 type a
                // UniformValueField; both are one value over the faces at a time, which the shared parser reads
                const std::string w = function1TypeWord(*e, "uniformValue");
                if (!w.empty() && !sharedFunction1Type(w))
                {
                    throw std::runtime_error(who + "`uniformValue " + w + "` is not ported: brae reads a uniformValue "
                                             "that is a Function1 of time or one value (" + std::string(w == "nonuniform"
                                             ? "a nonuniform ConstantField varies over the faces" : "a PatchFunction1 "
                                             "type of its own") + ").");
                }
                uniformValue = function1New<vector>("uniformValue", *e, f1ctx, true);
            }
            if (const std::vector<std::string>* ph = literalIn(*e, "phi"))
            {
                if (ph->empty() || ph->front() != "phi")
                {
                    throw std::runtime_error(who + "`phi` names a flux brae does not keep; only the solver's `phi`.");
                }
            }
            const FoamDict* outletsDict = e->subDict("outlets");
            if (!outletsDict || outletsDict->subs.empty())
            {
                // .C:85-92: a missing or empty outlets dictionary is a fatal error; a non-dictionary entry too (:106-111)
                throw std::runtime_error(who + "its `outlets` dictionary is missing or empty (outletMappedUniformInlet"
                                         "FvPatchField.C:85-92).");
            }
            if (!outletsDict->leaves.empty())
            {
                throw std::runtime_error(who + "the outlets entry `" + outletsDict->leaves.front().first + "` is not a "
                                         "dictionary (outletMappedUniformInletFvPatchField.C:106-111).");
            }
            std::vector<OutletMappedUniformInletPatchField::Outlet> outlets;
            for (const auto& sub : outletsDict->subs)
            {
                const FoamDict& od = sub.second;
                OutletMappedUniformInletPatchField::Outlet o;
                o.name = sub.first;
                f1ctx.who = who + "outlet '" + o.name + "': ";
                o.offset = function1New<vector>("offset", od, f1ctx, false);
                o.fraction = function1New<scalar>("fraction", od, f1ctx, false);
                o.timeDelay = function1New<scalar>("timeDelay", od, f1ctx, false);
                // the stored history (.C:152-164, DynamicList's getOrDefault), which OpenFOAM writes for every outlet,
                // empty or not (.C:447-454): `List<T> N(...)`, `N(...)` or `(...)`, the values scalars or (x y z)
                auto historyTokens = [&](const char* k, std::size_t width) -> std::vector<scalar>
                {
                    const std::vector<std::string>* h = literalIn(od, k);
                    std::vector<scalar> out;
                    if (!h)
                    {
                        return out;
                    }
                    std::vector<std::string> toks = *h;
                    if (!toks.empty() && toks.front().rfind("List<", 0) == 0)
                    {
                        toks.erase(toks.begin());
                    }
                    long count = -1;
                    if (!toks.empty() && toks.front() != "(")
                    {
                        char* end = nullptr;
                        count = std::strtol(toks.front().c_str(), &end, 10);
                        if (end == toks.front().c_str() || *end != '\0' || count < 0)
                        {
                            throw std::runtime_error(who + "outlet '" + o.name + "' `" + k + "` is not a list brae "
                                                     "reads.");
                        }
                        toks.erase(toks.begin());
                    }
                    // the uniform form N{v}, which OpenFOAM writes for two or more equal entries (UListIO.C:119-123),
                    // arrives written out as N ( v ... v ) (TokenStream::uniformListAt) and reads as any other list
                    if (toks.empty() || toks.front() != "(" || toks.back() != ")")
                    {
                        if (toks.empty() && count == 0)
                        {
                            return out;
                        }
                        throw std::runtime_error(who + "outlet '" + o.name + "' `" + k + "` is not a list brae "
                                                 "reads.");
                    }
                    for (std::size_t j = 1; j + 1 < toks.size(); ++j)
                    {
                        if (toks[j] == "(" || toks[j] == ")")
                        {
                            continue;
                        }
                        char* end = nullptr;
                        const double v = std::strtod(toks[j].c_str(), &end);
                        if (end == toks[j].c_str() || *end != '\0')
                        {
                            throw std::runtime_error(who + "outlet '" + o.name + "' `" + k + "` holds `" + toks[j]
                                                     + "`, not a number.");
                        }
                        out.push_back(static_cast<scalar>(v));
                    }
                    if (out.size() % width != 0 || (count >= 0 && out.size() != static_cast<std::size_t>(count)*width))
                    {
                        throw std::runtime_error(who + "outlet '" + o.name + "' `" + k + "` does not hold "
                                                 + (count >= 0 ? std::to_string(count) : std::string("whole"))
                                                 + " value(s) of " + std::to_string(width) + " component(s).");
                    }
                    return out;
                };
                const std::vector<scalar> mapTime = historyTokens("mapTime", 1);
                const std::vector<scalar> mapField = historyTokens("mapField", 3);
                if (mapTime.size()*3 != mapField.size())
                {
                    throw std::runtime_error(who + "outlet '" + o.name + "' stores " + std::to_string(mapTime.size())
                                             + " mapTime and " + std::to_string(mapField.size()/3) + " mapField "
                                             "entries, which interpolateXY reads past the end of.");
                }
                OutletMapHistory seed;
                seed.time = mapTime;
                for (std::size_t j = 0; j < mapTime.size(); ++j)
                {
                    seed.field.push_back(vector{mapField[3*j], mapField[3*j + 1], mapField[3*j + 2]});
                }
                // the first construction of the run's field from its file: a later one (a driver re-reading U) does not
                // rewind the history the solver has advanced
                outletMapHistories().emplace(outletMapKey(p.name, o.name), std::move(seed));
                outlets.push_back(std::move(o));
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (fixedValueFvPatchField reads it).");
            }
            return std::make_unique<OutletMappedUniformInletPatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                        std::move(outlets), std::move(uniformValue));
        }
    }
