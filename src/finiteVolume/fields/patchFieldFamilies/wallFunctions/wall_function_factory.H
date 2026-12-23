// makePatchFieldImpl (fv_patch_field.cuh), family wallFunctions:
//     the wall functions
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "kqRWallFunction")      return std::make_unique<ZeroGradientPatchField<T>>(p); // zeroGradient wrapper
    // kLowReWallFunction: a fixedValue (its dictionary constructor reads `value`, fixedValueFvPatchField(p, iF, dict),
    // kLowReWallFunctionFvPatchScalarField.C:90) with Ceps2 >= SMALL (getCheckOrDefault, :91-99), Ck, Bk and C (:100-102).
    // The closure that carries it sets the value at kEqn; one that does not refuses the type by name.
    if (d.type == "kLowReWallFunction")
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            const std::string who = "brae: kLowReWallFunction on patch " + p.name + ": ";
            if (!(wallFunctionCarried() & carriesKLowRe))
            {
                throw std::runtime_error(who + "this solver's turbulence closure does not set it (OpenFOAM sets the wall k "
                                         "from the low-Re fit at every kEqn, kLowReWallFunctionFvPatchScalarField.C:138-197); "
                                         "refusing rather than hold the file's value.");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "Required entry 'value' : missing (a fixedValue's dictionary constructor "
                                         "reads it).");
            }
            if (!(d.kLowReCeps2 >= scalar(1e-15)))
            {
                throw std::runtime_error(who + "Ceps2 " + std::to_string(d.kLowReCeps2) + " is below SMALL, which "
                                         "OpenFOAM's getCheckOrDefault refuses (kLowReWallFunctionFvPatchScalarField.C:91-99).");
            }
            KLowReSpec spec;
            spec.Ceps2 = d.kLowReCeps2;
            spec.Ck = d.kLowReCk;
            spec.Bk = d.kLowReBk;
            spec.C = d.kLowReC;
            return std::make_unique<KLowReWallFunctionPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values, spec);
        }
        else
        {
            throw std::runtime_error("brae: kLowReWallFunction on patch " + p.name + " of a non-scalar field.");
        }
    }
    // atmEpsilonWallFunction / atmOmegaWallFunction: the base wall function's shape with a roughness length z0, a
    // PatchFunction1 OpenFOAM requires (atmEpsilonWallFunctionFvPatchScalarField.C:172, atmOmegaWallFunction
    // FvPatchScalarField.C:155); a form brae does not read is named in unsupportedFunction1 and refused here
    if (d.type == "atmEpsilonWallFunction" || d.type == "atmOmegaWallFunction")
    {
        const std::string who = "brae: " + d.type + " on patch " + p.name + ": ";
        if (!(wallFunctionCarried() & carriesAtmEpsilonOmega))
        {
            throw std::runtime_error(who + "this solver's turbulence closure does not carry the roughness length's wall "
                                     "epsilon/omega and G (atmEpsilonWallFunctionFvPatchScalarField.C:37-116, "
                                     "atmOmegaWallFunctionFvPatchScalarField.C:37-101); refusing rather than run the smooth "
                                     "wall function under its name.");
        }
        if (!d.hasAblZ0)
        {
            throw std::runtime_error(who + "Required entry 'z0' : missing (a PatchFunction1 OpenFOAM requires).");
        }
        return std::make_unique<AtmTurbulenceWallFunctionPatchField<T>>(p, atmZ0Faces(p, d, who));
    }
    // boundary face = cell value; the near-wall constraint is applied by the turbulence model
    if (d.type == "epsilonWallFunction")  return std::make_unique<EpsilonWallFunctionPatchField<T>>(p);
    // omegaWallFunction: the same shape as epsilonWallFunction -- a zeroGradient boundary VALUE with the
    // near-wall cell constrained separately (deviceWallOmegaG0 + setValues). It must answer the wall-
    // function predicate for the same reason epsilon's does: the solver keys its wall treatment on the BC
    // TYPE, and mapping this to a bare ZeroGradientPatchField left every kOmegaSST case with NO wall
    // faces at all -- no wall nut, so the wall shear and everything downstream of it were wrong.
    if (d.type == "omegaWallFunction")    return std::make_unique<EpsilonWallFunctionPatchField<T>>(p);
    if (d.type == "nutkWallFunction")     return std::make_unique<CalculatedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    // nutkRoughWallFunction: Ks, Cs and `value` are all MUST_READ (Field.C:271-305; fixedValueFvPatchField.H
    // :105 via nutWallFunctionFvPatchScalarField.C:122), and `value` is load-bearing here -- it is the
    // previous nut the first calcNut limits against. A zero-face patch reads no Ks or Cs (Field.C:280-283).
    if (d.type == "nutkRoughWallFunction")
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            const std::string who = "brae: nutkRoughWallFunction on patch " + p.name + ": ";
            if (!d.hasValue)
                throw std::runtime_error(who + "Required entry 'value' : missing -- OpenFOAM requires it, and it "
                                         "is the previous nut the first calcNut limits against.");
            if (!d.roughFormError.empty())
                throw std::runtime_error(who + "`" + d.roughFormError + "` -- Ks and Cs are scalarFields, "
                                         "`uniform <v>` or `nonuniform List<scalar> N (...)`; OpenFOAM stops on "
                                         "any other form (Field.C:213-268).");
            const std::size_t n = static_cast<std::size_t>(p.size);
            auto perFace = [&](bool has, bool uni, scalar uval, const std::vector<scalar>& vals, const char* key)
            {
                if (!has)
                {
                    if (n == 0) return std::vector<scalar>{};
                    throw std::runtime_error(who + "Required entry '" + std::string(key) + "' : missing.");
                }
                if (uni) return std::vector<scalar>(n, uval);
                if (vals.size() != n)
                    throw std::runtime_error(who + "`" + std::string(key) + "` has " + std::to_string(vals.size())
                                             + " values for " + std::to_string(n) + " faces.");
                return vals;
            };
            return std::make_unique<NutkRoughPatchField<T>>(
                p, d.valueUniform, d.uniformValue, d.values,
                perFace(d.hasRoughKs, d.roughKsUniform, d.roughKsUniformValue, d.roughKsValues, "Ks"),
                perFace(d.hasRoughCs, d.roughCsUniform, d.roughCsUniformValue, d.roughCsValues, "Cs"));
        }
        else
        {
            throw std::runtime_error("brae: nutkRoughWallFunction on patch " + p.name + " of a non-scalar field.");
        }
    }
    // alphatWallFunction: alphat_w = rho_w*nut_w/Prt, i.e. the SAME expression deviceAlphat applies in the
    // cells. Nothing is prescribed at the patch, so it is `calculated` exactly like the nut wall functions
    // -- the model writes the value. Without this row a real OF compressible case is refused at load,
    // because every rhoSimpleFoam tutorial with turbulence ships a 0/alphat.
    // OF v2412 registers this as "compressible::alphatWallFunction"; the unqualified spelling is NOT a
    // valid OF type (OF errors out on it). Both are accepted here so a hand-written case is not rejected
    // for a spelling OF would have caught anyway, but the qualified form is the one real cases use.
    if (d.type == "compressible::alphatWallFunction"
     || d.type == "alphatWallFunction")   return std::make_unique<CalculatedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    // alphatJayatillekeWallFunction is NOT the same condition: it adds a thermal-sublayer resistance
    // (the P-function) and gives a different wall heat flux. Accepting it as the simple form would run
    // and converge with the wrong wall heat transfer, so it is refused by name instead -- unless the driver's closure
    // sets it (WallFunctionScope naming carriesAlphatJayatilleke: compressible::alphatJayatillekeWallFunction, a fixedValue
    // whose dictionary constructor reads `value`, alphatJayatillekeWallFunctionFvPatchScalarField.C:170-184)
    if (d.type == "compressible::alphatJayatillekeWallFunction" && (wallFunctionCarried() & carriesAlphatJayatilleke))
    {
        if (!d.hasValue)
        {
            throw std::runtime_error("brae: compressible::alphatJayatillekeWallFunction on patch " + p.name + ": Required "
                                     "entry 'value' : missing (a fixedValue's dictionary constructor reads it).");
        }
        return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    }
    if (d.type == "compressible::alphatJayatillekeWallFunction"
     || d.type == "alphatJayatillekeWallFunction")
    {
        throw std::runtime_error(
            "brae: alphatJayatillekeWallFunction is not implemented (patch " + p.name
            + "). It applies a thermal-sublayer P-function that brae does not have, so treating it as "
              "compressible::alphatWallFunction would give the wrong wall heat flux. Use that instead, or wait "
              "for the Jayatilleke port.");
    }
    // atmospheric rough-wall nut (z0); simpleFoam's device wall nut from deviceBoundaryNut with atmZ0>0, the kOmegaSST
    // closures' from the patch's own z0 and boundNut. z0 is a PatchFunction1 OpenFOAM requires (.C:160); a form brae
    // does not read (a table, a nonuniform list) is named in unsupportedFunction1 and refused here rather than run at
    // the reader's placeholder
    // convectiveHeatTransfer (thermoTools): a fixedValue whose dictionary constructor reads `value` and L
    // (convectiveHeatTransferFvPatchScalarField.C:67-78) and whose updateCoeffs sets a flat-plate heat-transfer
    // coefficient (:106-158). The closure that carries it on alphat (WallFunctionScope naming carriesConvectiveHeatTransfer)
    // reads L and sets the value; every other driver is refused by name rather than hold the file's value.
    if (d.type == "convectiveHeatTransfer")
    {
        if (!(wallFunctionCarried() & carriesConvectiveHeatTransfer))
        {
            throw std::runtime_error("brae: convectiveHeatTransfer on patch " + p.name + ": this solver does not evaluate "
                                     "it on this field (OpenFOAM recomputes the coefficient at every updateCoeffs, "
                                     "convectiveHeatTransferFvPatchScalarField.C:106-158); refusing rather than hold the "
                                     "file's value.");
        }
        if (!d.hasValue)
        {
            throw std::runtime_error("brae: convectiveHeatTransfer on patch " + p.name + ": Required entry 'value' : "
                                     "missing (a fixedValue's dictionary constructor reads it).");
        }
        return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    }
    if (d.type == "atmNutkWallFunction")
    {
        return std::make_unique<AtmNutkWallFunctionPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            atmZ0Faces(p, d, "brae: atmNutkWallFunction on patch " + p.name + ": "),
            d.atmBoundNut);
    }
    // nutURoughWallFunction, atmNutWallFunction and atmNutUWallFunction: what each dictionary constructor reads (NutWallLawSpec),
    // a missing MUST_READ entry refused by name as OpenFOAM's dict.get refuses it. Which closures run the law is each driver's
    // own question; one that does not carries a refusal naming the type.
    if (d.type == "nutURoughWallFunction" || d.type == "atmNutWallFunction" || d.type == "atmNutUWallFunction")
    {
        const std::string who = "brae: " + d.type + " on patch " + p.name + ": ";
        NutWallLawSpec spec;
        if (d.type == "nutURoughWallFunction")
        {
            spec.kind = 7;
            if (!d.hasRoughnessHeight || !d.hasRoughnessConstant || !d.hasRoughnessFactor)
            {
                throw std::runtime_error(who + "roughnessHeight, roughnessConstant and roughnessFactor are each required "
                                         "(nutURoughWallFunctionFvPatchScalarField.C:277-279, dict.get), as a number.");
            }
            spec.roughnessHeight = d.roughnessHeight;
            spec.roughnessConstant = d.roughnessConstant;
            spec.roughnessFactor = d.roughnessFactor;
            spec.maxIter = d.nutMaxIter;
            spec.tolerance = d.hasNutTolerance ? d.nutTolerance : scalar(1.0e-4);
        }
        else
        {
            spec.kind = (d.type == "atmNutWallFunction") ? 8 : 9;
            if (!d.hasAblZ0)
            {
                throw std::runtime_error(who + "Required entry 'z0' : missing (a PatchFunction1 OpenFOAM requires).");
            }
            AtmZ0 z0 = atmZ0Faces(p, d, who);
            spec.z0 = std::move(z0.face);
            spec.z0Time = std::move(z0.time);
            spec.z0Timed = z0.timed;
            if (d.hasZ0Min && d.z0Min < 0)
            {
                throw std::runtime_error(who + "z0Min " + std::to_string(d.z0Min) + " is below 0, which OpenFOAM's "
                                         "getCheckOrDefault refuses (atmNutWallFunctionFvPatchScalarField.C:167-171).");
            }
            spec.z0Min = d.hasZ0Min ? d.z0Min : scalar(1.0e-15);
            spec.boundNut = (d.type == "atmNutUWallFunction") ? atmNutUBoundNut(d.hasAtmBoundNut, d.atmBoundNut, p.name)
                                                               : (d.hasAtmBoundNut ? d.atmBoundNut : true);
        }
        return std::make_unique<NutWallLawPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            std::move(spec));
    }
    // nutTabulatedWallFunction reads u+ from a uniformInterpolationTable in constant/ (uPlusTable, a MUST_READ word,
    // nutUTabulatedWallFunctionFvPatchScalarField.C:149, the table read at :150-162 and interpolated in log10 at :82), and
    // `value` through nutWallFunction's fixedValue base. A driver whose closure evaluates it reads the table (readUPlusTable)
    // and holds a WallFunctionScope naming it; every other driver is refused by name rather than run another velocity law.
    if (d.type == "nutTabulatedWallFunction")
    {
        if (!(wallFunctionCarried() & carriesNutTabulated))
        {
            throw std::runtime_error(
                "brae: nutTabulatedWallFunction on patch " + p.name + ": this solver's turbulence closure does not "
                "evaluate it (u+ from a uniformInterpolationTable in constant/). Refusing rather than run another wall "
                "law.");
        }
        if (d.uPlusTable.empty())
        {
            throw std::runtime_error("brae: nutTabulatedWallFunction on patch " + p.name + ": Entry 'uPlusTable' not "
                                     "found (a MUST_READ word, nutUTabulatedWallFunctionFvPatchScalarField.C:149).");
        }
        if (!d.hasValue)
        {
            throw std::runtime_error("brae: nutTabulatedWallFunction on patch " + p.name + ": Required entry 'value' : "
                                     "missing (nutWallFunctionFvPatchScalarField's fixedValue base reads it).");
        }
        return std::make_unique<NutTabulatedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values, d.uPlusTable);
    }
    // SA wall nut. Device: deviceBoundaryNutSpalding. Host: the model's correctNut recomputes it -- see
    // isNutUSpalding, and SpalartAllmaras_cpp.cu for what taking the field assignment there costs.
    // ...and says its law (NutUSpaldingLawPatchField, kind 1) for the kOmegaSST closures that dispatch on the patch
    if (d.type == "nutUSpaldingWallFunction")
    {
        return std::make_unique<NutUSpaldingLawPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            d.nutTolerance,
            d.nutMaxIter);
    }
    // nutLowReWallFunction: OF calcNut()=0 (resolved viscous sublayer). cf's nutkWallFunction already yields nut=0 for
    // yPlus<yPlusLam, so on the low-Re mesh this BC is used on it is the same; nutUBlendedWallFunction is the same
    // log-law wall-nut family as nutk. Both -> Calculated (device wall nut from deviceBoundaryNut). Validated vs OF.
    // nutUWallFunction and nutLowReWallFunction also say which they are (NutWallLawSpec kind 3 and 4, NutWall::NutU and
    // ::LowRe), so a closure that dispatches on the patch -- the kOmegaSST host's correctNutField -- can tell them from
    // nutkWallFunction; the drivers that dispatch on the type they read keep doing so.
    if (d.type == "nutUWallFunction" || d.type == "nutLowReWallFunction")
    {
        NutWallLawSpec spec;
        spec.kind = (d.type == "nutUWallFunction") ? 3 : 4;
        return std::make_unique<NutWallLawPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            std::move(spec));
    }
    // nutUBlendedWallFunction says its law too (kind 2, NutWall::Blended) with its own exponent n, 4 by default
    // (nutUBlendedWallFunctionFvPatchScalarField.C:173). The law starts from the face's own nut (:95, :103), so a closure
    // that runs it writes the value with setStoredValues.
    if (d.type == "nutUBlendedWallFunction")
    {
        NutWallLawSpec spec;
        spec.kind = 2;
        spec.blendN = d.hasWfBlendN ? d.wfBlendN : scalar(4);
        return std::make_unique<NutWallLawPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            std::move(spec));
    }
