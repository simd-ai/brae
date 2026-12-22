// makePatchFieldImpl (fv_patch_field.cuh), family jump:
//     fan, the AMI jumps, swirlFanVelocity, activeBaffleVelocity, fixedJump, porousBafflePressure
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "fan")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: fan on patch " + p.name;
            if (!d.fanUnsupported.empty())
                throw std::runtime_error(who + " has " + d.fanUnsupported + ", which is not ported.");
            if (p.coupled && p.owner && !d.hasFanJumpTable)
                throw std::runtime_error(
                    who + " has no `jumpTable`, which OpenFOAM's uniformJump reads on the owner side.");
            // the mode as OpenFOAM's constructor resolves it, the older switches included (fanOperatingMode)
            const std::string mode = fanOperatingMode(d);
            FanCurve c;
            if (mode == "velocity")
                c.mode = FanCurve::Mode::Velocity;
            else if (mode == "uniformVelocity")
                c.mode = FanCurve::Mode::UniformVelocity;
            else if (mode == "volumeFlowRate")
                c.mode = FanCurve::Mode::VolFlowRate;
            else if (mode == "nonDimensional")
            {
                // rpm and dm, Function1s of time, required on both sides (Function1<scalar>::New, fanFvPatchField.C:
                // 111-115)
                c.mode = FanCurve::Mode::NonDimensional;
                for (const char* k : {"rpm", "dm"})
                {
                    const auto un = d.geomF1Unparsed.find(k);
                    if (un != d.geomF1Unparsed.end())
                        throw std::runtime_error(who + " in mode nonDimensional gives `" + std::string(k) + " "
                                                 + un->second + " ...`; brae reads a Function1 of time as `constant "
                                                 "<v>`, a bare value, an inline table or a polynomial.");
                    if (d.geomF1.find(k) == d.geomF1.end())
                        throw std::runtime_error(who + " in mode nonDimensional has no `" + std::string(k) + "`, which "
                                                 "OpenFOAM then requires (fanFvPatchField.C:111-115).");
                }
                c.nonDim.rpm = d.geomF1.at("rpm");
                c.nonDim.dm = d.geomF1.at("dm");
            }
            else
                throw std::runtime_error(
                    who + " names `mode " + mode + "`; OpenFOAM's are velocity, uniformVelocity, volumeFlowRate and "
                    "nonDimensional (fanFvPatchField.C:34-41).");
            if (d.hasJumpRelax || d.hasMinJump)
                throw std::runtime_error(
                    who + " sets `relax` or `minJump`. fixedJump's relaxation of the jump, and its floor, are not ported.");
            if (d.phiName != "phi")
                throw std::runtime_error(
                    who + " names `phi " + d.phiName + "`. A MASS flux is divided by rho before the curve is read "
                    "(fanFvPatchFields.C:60-64); only the volumetric `phi` is ported.");
            // without `value` OpenFOAM's constructor evaluates the patch (fanFvPatchField.C:84-87), and the fan's jump
            // looks up `phi`, which the solver creates after p: OpenFOAM stops there
            if (!d.hasValue)
                throw std::runtime_error(who + " has no `value`. OpenFOAM's constructor then evaluates the patch before "
                                         "`phi` exists and stops.");
            c.table = d.fanJumpTable;
            c.hasTable = d.hasFanJumpTable;
            c.thermoRho = d.flowRateRhoName == "thermo:rho";
            const std::size_t nf = static_cast<std::size_t>(p.size);
            c.fileJump.assign(nf, scalar(0));
            if (d.hasJump && d.jumpIsUniform)
                c.fileJump.assign(nf, d.jumpUniform);
            else if (d.hasJump && d.jumpValues.size() == nf)
                c.fileJump = d.jumpValues;
            if (p.coupled)
                return std::make_unique<FanPatchField>(p, std::move(c));
            return std::make_unique<FanPlaceholderPatchField>(p, std::move(c));
        }
        else
        {
            throw std::runtime_error("brae: fan on patch " + p.name + " is ported for a SCALAR field (p) only.");
        }
    }
    // fixedJumpAMI and uniformJumpAMI (jumpCyclicAMIFvPatchField): a jump cyclic over a cyclicAMI pair, carried on p by
    // DeviceSimpleSolver's drivers (carriesJumpCyclic) on the AMI pair they do not couple on the host, through a
    // placeholder with the spec, as fixedJump's is. Its jump is subtracted from the AMI-interpolated neighbour values
    // (jumpCyclicAMIFvPatchField.C:96-133) and from the matrix update's when the operand is the field
    // (jumpCyclicAMIFvPatchFields.C:44-95). interFoam couples the AMI pair on the host: there the jump is
    // JumpCyclicPatchField's, the other side the owner's AMI-interpolated (setOwnerJump), and its device step takes the
    // signed per-face jump into the pair's stencil (deviceLduViewPair).
    if (d.type == "fixedJumpAMI" || d.type == "uniformJumpAMI")
    {
        const std::string who = "brae: " + d.type + " on patch " + p.name;
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!(pressureFamilyCarried() & carriesJumpCyclic))
            {
                throw std::runtime_error(
                    who + " is a jump cyclicAMI whose jump this driver does not carry: simpleFoam's, pimpleFoam's and "
                    "rhoSimpleFoam's default paths carry it on p (DeviceSimpleSolver), interFoam on p_rgh, and no other "
                    "driver does. Its jump is subtracted from the AMI-interpolated neighbour values "
                    "(jumpCyclicAMIFvPatchField.C:96-133) and from the AMI's matrix update "
                    "(jumpCyclicAMIFvPatchFields.C:44-95). Refused rather than run as the plain cyclicAMI.");
            }
            // the patch field refCasts its patch to a cyclicAMIFvPatch (jumpCyclicAMIFvPatchField.H cyclicAMIPatch()):
            // OpenFOAM stops at construction on any other
            if (p.coupled && p.type != "cyclicAMI")
            {
                throw std::runtime_error(who + " sits on a `" + p.type + "` patch; OpenFOAM's jump cyclicAMI refuses "
                                         "any patch but a cyclicAMI at construction. Refused.");
            }
            if (!d.baffleUnsupported.empty())
                throw std::runtime_error(who + " has " + d.baffleUnsupported + ", which is not ported.");
            JumpCyclicSpec s;
            s.ami = true;
            if (d.type == "fixedJumpAMI")
            {
                // the owner's `jump`, read MUST_READ (fixedJumpAMIFvPatchField.C:69-72) and held: the jump from the
                // field's construction
                s.kind = JumpCyclicSpec::Kind::Fixed;
                const std::size_t nf = static_cast<std::size_t>(p.size);
                if (d.hasJump && !d.jumpIsUniform && d.jumpValues.size() != nf)
                    throw std::runtime_error(who + " has a `jump` of " + std::to_string(d.jumpValues.size())
                                             + " values on a patch of " + std::to_string(nf) + " faces.");
                s.hasJump = d.hasJump;
                if (d.hasJump)
                {
                    s.fileJump = d.jumpIsUniform ? std::vector<scalar>(nf, d.jumpUniform) : d.jumpValues;
                }
            }
            else
            {
                // zero from construction (the base constructor fixedJumpAMIFvPatchField(p, iF), :32-41), then the
                // owner's jumpTable(t) at every updateCoeffs (uniformJumpAMIFvPatchField.C:107-121)
                s.kind = JumpCyclicSpec::Kind::Uniform;
                if (!d.fanUnsupported.empty())
                    throw std::runtime_error(who + " has " + d.fanUnsupported + ", which is not ported.");
                s.table = d.fanJumpTable;
                s.hasTable = d.hasFanJumpTable;
                // without a `value` the constructor evaluates the patch (:75-78), and coupledFvPatchField::evaluate runs
                // updateCoeffs first: the jump is the table at the start time from the field's construction
                if (!d.hasValue && d.hasFanJumpTable)
                {
                    s.hasJump = true;
                    s.fileJump.assign(static_cast<std::size_t>(p.size), d.fanJumpTable.value(pressureFamilyStartTime()));
                }
            }
            // a pair the driver couples on the host (interFoam's): the owner's entries checked here, the jump carried by
            // JumpCyclicPatchField, whose other side takes the owner's AMI-interpolated (setOwnerJump)
            if (p.coupled)
            {
                if (p.owner && s.kind == JumpCyclicSpec::Kind::Fixed && !s.hasJump)
                {
                    throw std::runtime_error(who + " has no `jump`, which OpenFOAM reads MUST_READ on the owner side "
                                             "(fixedJumpAMIFvPatchField.C:71).");
                }
                if (p.owner && s.kind == JumpCyclicSpec::Kind::Uniform && !s.hasTable)
                {
                    throw std::runtime_error(who + " has no `jumpTable`, which OpenFOAM reads on the owner side "
                                             "(uniformJumpAMIFvPatchField.C:70-73).");
                }
                return std::make_unique<JumpCyclicPatchField>(p, std::move(s));
            }
            return std::make_unique<JumpPlaceholderPatchField>(p, std::move(s));
        }
        else
        {
            throw std::runtime_error(who + " is a jump of a non-scalar field. A jump cyclicAMI is carried on p and p_rgh "
                                     "only; refused rather than run as the plain cyclicAMI.");
        }
    }
    if (d.type == "swirlFanVelocity")
    {
        const std::string who = "brae: swirlFanVelocity on patch " + p.name;
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!(genericUpdateCarried() & carriesSwirlFanVelocity))
            {
                throw std::runtime_error(
                    who + " is a vector fixedJump on U whose jump is a swirl formed from the pressure difference across "
                    "the pair at every updateCoeffs (swirlFanVelocityFvPatchField.C:37-119, :242-250). This driver does "
                    "not carry it: simpleFoam's, pimpleFoam's and rhoSimpleFoam's default paths (DeviceSimpleSolver) and "
                    "interFoam do.");
            }
            if (!d.swirlUnsupported.empty())
            {
                throw std::runtime_error(who + " has " + d.swirlUnsupported + ", which is not ported.");
            }
            // jumpCyclicFvPatchField refCasts its patch to a cyclicFvPatch (cyclicFvPatchField's constructor), which a
            // cyclicAMI is not: OpenFOAM stops at construction
            if (p.type != "cyclic")
            {
                throw std::runtime_error(who + " sits on a `" + p.type + "` patch; it is a jump cyclic, which OpenFOAM "
                                         "constructs on a cyclic only. Refused.");
            }
            const std::size_t nf = static_cast<std::size_t>(p.size);
            if (d.hasSwirlJump && !d.swirlJumpUniform && d.swirlJumpValues.size() != nf)
            {
                throw std::runtime_error(who + " has a `jump` of " + std::to_string(d.swirlJumpValues.size())
                                         + " values on a patch of " + std::to_string(nf) + " faces.");
            }
            if (!d.valueUniform && d.hasValue && d.values.size() != nf)
            {
                throw std::runtime_error(who + " has a `value` of " + std::to_string(d.values.size())
                                         + " values on a patch of " + std::to_string(nf) + " faces.");
            }
            SwirlFanSpec s;
            s.pName = d.swirlPName;
            s.phiName = d.swirlPhiName;
            s.rhoName = d.swirlRhoName;
            s.rpm = d.swirlRpm;
            s.hasRpm = d.hasSwirlRpm;
            s.fanEff = d.swirlFanEff;
            s.rEff = d.swirlREff;
            s.rInner = d.swirlRInner;
            s.rOuter = d.swirlROuter;
            s.useRealRadius = d.swirlUseRealRadius;
            s.hasJump = d.hasSwirlJump;
            if (d.hasSwirlJump)
            {
                s.fileJump = d.swirlJumpUniform ? std::vector<vector>(nf, d.swirlJumpUniformValue) : d.swirlJumpValues;
            }
            // origin: the entry, else the patch's area-weighted centre, gSum(Cf*magSf)/gSum(magSf) in face order
            // (swirlFanVelocityFvPatchField.C:155-164)
            s.hasOrigin = d.hasSwirlOrigin;
            if (d.hasSwirlOrigin)
            {
                s.origin = d.swirlOrigin;
            }
            else if (nf > 0)
            {
                vector sumCf{0, 0, 0};
                scalar sumA = 0;
                for (std::size_t i = 0; i < nf; ++i)
                {
                    sumCf += p.Cf[i]*p.magSf[i];
                    sumA += p.magSf[i];
                }
                s.origin = sumCf/sumA;
            }
            // the owner's entries: `jump` MUST_READ (fixedJumpFvPatchField.C:83-88) and `rpm` (Function1::New without a
            // default, swirlFanVelocityFvPatchField.C:165-170); without a `value` the constructor evaluates the patch
            // (fixedJumpFvPatchField.C:93-99), whose updateCoeffs looks up `phi` before the solver has created it, and
            // OpenFOAM stops; a non-positive rEff stops OpenFOAM at the first updateCoeffs (:96-103)
            if (p.owner)
            {
                if (!s.hasJump)
                {
                    throw std::runtime_error(who + " has no `jump`, which OpenFOAM reads MUST_READ on the owner side "
                                             "(fixedJumpFvPatchField.C:87).");
                }
                if (!s.hasRpm)
                {
                    throw std::runtime_error(who + " has no `rpm`, which OpenFOAM reads on the owner side "
                                             "(swirlFanVelocityFvPatchField.C:165-170).");
                }
                if (!d.hasValue)
                {
                    throw std::runtime_error(who + " has no `value`. OpenFOAM's constructor then evaluates the patch, "
                                             "whose updateCoeffs looks up `" + s.phiName + "` before the solver has "
                                             "created it, and stops (fixedJumpFvPatchField.C:93-99).");
                }
                if (!s.useRealRadius && s.rEff <= 0)
                {
                    throw std::runtime_error(who + " has rEff " + std::to_string(s.rEff) + "; OpenFOAM stops at the "
                                             "first updateCoeffs on a non-positive effective radius without "
                                             "useRealRadius (swirlFanVelocityFvPatchField.C:96-103).");
                }
            }
            if (p.coupled)
            {
                std::vector<vector> start;
                if (d.hasValue)
                {
                    start = d.valueUniform ? std::vector<vector>(nf, d.uniformValue) : d.values;
                }
                return std::make_unique<SwirlFanCoupledPatchField>(p, std::move(s), start);
            }
            return std::make_unique<SwirlFanPlaceholderPatchField>(p, std::move(s));
        }
        else
        {
            throw std::runtime_error(who + " is on a non-vector field; it is a fixedJump of a velocity "
                                     "(swirlFanVelocityFvPatchField.H). Refused.");
        }
    }
    // activeBaffleVelocity (activeBaffleVelocityFvPatchVectorField.C:86-113) and activePressureForceBaffleVelocity
    // (activePressureForceBaffleVelocityFvPatchVectorField.C:88-126): their dictionary constructors' entries, the value
    // zero whatever the file says
    if (d.type == "activeBaffleVelocity" || d.type == "activePressureForceBaffleVelocity")
    {
        const std::string who = "brae: U patch '" + p.name + "' (" + d.type + "): ";
        if constexpr (std::is_same<T, vector>::value)
        {
            if (!(genericUpdateCarried() & carriesActiveBaffle))
            {
                throw std::runtime_error(
                    who + "its updateCoeffs rescales the face areas of its own wall and of its cyclic pair by the open "
                    "fraction once a time step (activeBaffleVelocityFvPatchVectorField.C:214-286, "
                    "activePressureForceBaffleVelocityFvPatchVectorField.C:242-354), which this solver does not do. "
                    "Refusing rather than hold the baffle at its starting areas.");
            }
            const bool pressureForce = d.type == "activePressureForceBaffleVelocity";
            const std::string where = pressureForce ? "activePressureForceBaffleVelocityFvPatchVectorField.C:88-126"
                                                    : "activeBaffleVelocityFvPatchVectorField.C:86-113";
            const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
            const auto word = [&](
                const std::string& key,
                bool required,
                const std::string& dflt) -> std::string
            {
                const std::vector<std::string>* v = literalEntry(e, key);
                if (!v || v->empty())
                {
                    if (required)
                    {
                        throw std::runtime_error(who + "Required entry '" + key + "' missing (" + where + ").");
                    }
                    return dflt;
                }
                return v->back();
            };
            // dict.get<bool>: a Switch word or 0/1 (OpenFOAM writes the two as 0 and 1)
            const auto requiredBool = [&](const std::string& key) -> bool
            {
                const std::string v = word(key, true, "");
                try
                {
                    return ofSwitchToken(v, key.c_str());
                }
                catch (const std::exception& ex)
                {
                    throw std::runtime_error(who + ex.what() + " (" + where + ").");
                }
            };
            ActiveBaffleVelocityPatchField::Controls c;
            c.pressureForce = pressureForce;
            c.pName = word("p", false, "p");
            c.cyclicPatch = word("cyclicPatch", true, "");
            c.openFraction = requiredScalarEntry(e, "openFraction", who, where);
            c.openingTime = requiredScalarEntry(e, "openingTime", who, where);
            c.maxOpenFractionDelta = requiredScalarEntry(e, "maxOpenFractionDelta", who, where);
            if (pressureForce)
            {
                c.minThresholdValue = requiredScalarEntry(e, "minThresholdValue", who, where);
                c.forceBased = requiredBool("forceBased");
                c.opening = requiredBool("opening");
            }
            else
            {
                // dict.get<label>: a whole number
                const std::string o = word("orientation", true, "");
                std::size_t used = 0;
                long v = 0;
                try
                {
                    v = std::stol(o, &used);
                }
                catch (const std::exception&)
                {
                    used = 0;
                }
                if (used != o.size() || o.empty())
                {
                    throw std::runtime_error(who + "entry 'orientation' is not a label (" + where + ").");
                }
                c.orientation = static_cast<label>(v);
            }
            // the drivers that carry it hand it their own p; another name would be another field
            if (c.pName != "p")
            {
                throw std::runtime_error(who + "names `p " + c.pName + "`; brae hands it the solver's own p.");
            }
            return std::make_unique<ActiveBaffleVelocityPatchField>(p, std::move(c));
        }
        else
        {
            throw std::runtime_error(who + "it is a vector condition, on a velocity field.");
        }
    }
    if (d.type == "fixedJump" || d.type == "uniformJump")
    {
        // fixedJump and uniformJump (JumpCyclicSpec): a jump cyclic on p, carried by DeviceSimpleSolver on the pair its
        // driver does not couple on the host. A vector jump (fixedJump on U, say) is not carried by any driver.
        const std::string who = "brae: " + d.type + " on patch " + p.name;
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!(pressureFamilyCarried() & carriesJumpCyclic))
            {
                throw std::runtime_error(
                    who + " is a jump cyclic whose jump this driver does not carry: simpleFoam's, pimpleFoam's and "
                    "rhoSimpleFoam's default paths carry it on p (DeviceSimpleSolver), interFoam on p_rgh, and no other "
                    "driver does. Refused rather than run as the plain cyclic.");
            }
            if (!d.baffleUnsupported.empty())
                throw std::runtime_error(who + " has " + d.baffleUnsupported + ", which is not ported.");
            if (d.hasJumpRelax || d.hasMinJump)
                throw std::runtime_error(
                    who + " sets `relax` or `minJump`. fixedJump's relaxation of the jump, and its floor "
                    "(fixedJumpFvPatchField.C:136-213), are not ported.");
            JumpCyclicSpec s;
            s.ami = false;          // a cyclic's jump (jumpCyclicFvPatchField); the AMI's are built above
            if (d.type == "fixedJump")
            {
                s.kind = JumpCyclicSpec::Kind::Fixed;
                const std::size_t nf = static_cast<std::size_t>(p.size);
                if (d.hasJump && !d.jumpIsUniform && d.jumpValues.size() != nf)
                    throw std::runtime_error(who + " has a `jump` of " + std::to_string(d.jumpValues.size())
                                             + " values on a patch of " + std::to_string(nf) + " faces.");
                s.hasJump = d.hasJump;
                if (d.hasJump)
                {
                    s.fileJump = d.jumpIsUniform ? std::vector<scalar>(nf, d.jumpUniform) : d.jumpValues;
                }
            }
            else
            {
                s.kind = JumpCyclicSpec::Kind::Uniform;
                if (!d.fanUnsupported.empty())
                    throw std::runtime_error(who + " has " + d.fanUnsupported + ", which is not ported.");
                s.table = d.fanJumpTable;
                s.hasTable = d.hasFanJumpTable;
                // without a `value` the constructor evaluates the patch (uniformJumpFvPatchField.C:77-80), and
                // coupledFvPatchField::evaluate runs updateCoeffs first: the jump is the table at the start time from
                // the field's construction, where with a `value` it is zero until the first updateCoeffs
                if (!d.hasValue && d.hasFanJumpTable)
                {
                    s.hasJump = true;
                    s.fileJump.assign(static_cast<std::size_t>(p.size), d.fanJumpTable.value(pressureFamilyStartTime()));
                }
            }
            // a pair the driver couples on the host (interFoam's): the owner's entries checked here, the device solver's
            // pair loop checks them for the placeholder
            if (p.coupled)
            {
                // fixedJump and uniformJump refCast the patch to a cyclicFvPatch (jumpCyclicFvPatchField), which a
                // cyclicAMI is not: OpenFOAM stops at construction
                if (p.type == "cyclicAMI")
                    throw std::runtime_error(who + " sits on a cyclicAMI patch; OpenFOAM's jump cyclic refuses it at "
                                             "construction (fixedJumpAMI and uniformJumpAMI are the AMI's). Refused.");
                if (p.owner && s.kind == JumpCyclicSpec::Kind::Fixed && !s.hasJump)
                    throw std::runtime_error(who + " has no `jump`, which OpenFOAM reads MUST_READ on the owner side "
                                             "(fixedJumpFvPatchField.C:87).");
                if (p.owner && s.kind == JumpCyclicSpec::Kind::Uniform && !s.hasTable)
                    throw std::runtime_error(who + " has no `jumpTable`, which OpenFOAM reads on the owner side "
                                             "(uniformJumpFvPatchField.C:75).");
                return std::make_unique<JumpCyclicPatchField>(p, std::move(s));
            }
            return std::make_unique<JumpPlaceholderPatchField>(p, std::move(s));
        }
        else
        {
            throw std::runtime_error(who + " is a jump of a non-scalar field. A jump cyclic is carried on p only "
                                     "(DeviceSimpleSolver); refused rather than run as the plain cyclic.");
        }
    }
    if (d.type == "porousBafflePressure")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const std::string who = "brae: porousBafflePressure on patch " + p.name;
            // DeviceSimpleSolver's drivers (carriesJumpCyclic): the pair is carried on the device, the host patch a
            // placeholder with the spec. The checks below are the coupled path's, on the entries OpenFOAM reads.
            if (!p.coupled && (pressureFamilyCarried() & carriesJumpCyclic))
            {
                if (!d.baffleUnsupported.empty())
                    throw std::runtime_error(who + " has " + d.baffleUnsupported + ", which is not ported.");
                if (!d.hasBaffleD || !d.hasBaffleI || !d.hasBaffleLength)
                    throw std::runtime_error(
                        who + " needs `D`, `I` and `length`; OpenFOAM reads all three without a default "
                        "(porousBafflePressureFvPatchField.C:61-63).");
                // without `value` the constructor evaluates the patch (:66-71), whose updateCoeffs looks up `phi` and the
                // turbulence model, which the solver creates after p: OpenFOAM stops there
                if (!d.hasValue)
                    throw std::runtime_error(who + " has no `value`. OpenFOAM's constructor then evaluates the patch "
                                             "before `phi` exists and stops.");
                if (d.hasJumpRelax || d.hasMinJump)
                    throw std::runtime_error(
                        who + " sets `relax` or `minJump`. fixedJump's relaxation of the jump, and its floor, "
                        "are not ported.");
                if (d.phiName != "phi")
                    throw std::runtime_error(who + " names `phi " + d.phiName + "`; only the solver's `phi` is ported.");
                if (!d.flowRateRhoName.empty() && d.flowRateRhoName != "rho")
                    throw std::runtime_error(who + " names `rho " + d.flowRateRhoName + "`; only the solver's `rho` is "
                                             "ported.");
                JumpCyclicSpec s;
                s.kind = JumpCyclicSpec::Kind::Porous;
                s.ami = false;      // porousBafflePressure is a fixedJump, over a cyclic only
                s.D = d.baffleD;
                s.I = d.baffleI;
                s.length = d.baffleLength;
                s.uniformJump = d.uniformJump;
                return std::make_unique<JumpPlaceholderPatchField>(p, std::move(s));
            }
            if (!p.coupled)
                throw std::runtime_error(
                    who + " needs the cyclic pair it sits on COUPLED, and this patch is not (its mesh type is `"
                    + p.type + "`, or the driver never attached the coupling). It is ported in interFoam's "
                    "host loop only; refused rather than run as a wall.");
            if (!d.baffleUnsupported.empty())
                throw std::runtime_error(who + " has " + d.baffleUnsupported + ", which is not ported.");
            if (!d.hasBaffleD || !d.hasBaffleI || !d.hasBaffleLength)
                throw std::runtime_error(
                    who + " needs `D`, `I` and `length`; OpenFOAM reads all three without a default "
                    "(porousBafflePressureFvPatchField.C:68-70).");
            if (p.owner && !d.hasJump)
                throw std::runtime_error(
                    who + " has no `jump` entry, which OpenFOAM reads MUST_READ on the owner side "
                    "(fixedJumpFvPatchField.C:75).");
            if (d.hasJumpRelax || d.hasMinJump)
                throw std::runtime_error(
                    who + " sets `relax` or `minJump`. fixedJump's relaxation of the jump, and its floor, "
                    "are not ported.");
            if (d.phiName != "phi")
                throw std::runtime_error(
                    who + " names `phi " + d.phiName + "`. A MASS flux is divided by rho before the jump "
                    "is formed (porousBafflePressureFvPatchField.C:136-139); only the volumetric `phi` "
                    "is ported.");
            if (!d.flowRateRhoName.empty() && d.flowRateRhoName != "rho")
                throw std::runtime_error(
                    who + " names `rho " + d.flowRateRhoName + "`, and interFoam's density field is `rho`.");
            const std::size_t nf = static_cast<std::size_t>(p.size);
            if (d.hasJump && !d.jumpIsUniform && d.jumpValues.size() != nf)
                throw std::runtime_error(
                    who + " has a `jump` of " + std::to_string(d.jumpValues.size()) + " values on a patch of "
                    + std::to_string(nf) + " faces.");
            const std::vector<scalar> readJump = (d.hasJump && !d.jumpIsUniform)
                                               ? d.jumpValues
                                               : std::vector<scalar>(nf, d.jumpUniform);
            return std::make_unique<PorousBafflePressurePatchField>(p, d.baffleD, d.baffleI, d.baffleLength,
                                                                    d.uniformJump, readJump);
        }
        else
        {
            throw std::runtime_error("brae: porousBafflePressure on patch " + p.name + " is a SCALAR condition.");
        }
    }
