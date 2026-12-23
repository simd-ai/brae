// set-up: the jump pairs on p (fan, fixedJump, uniformJump, porousBafflePressure; the AMI jumps)
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // fan pairs (FanPatchField on p): the owner patch, both sides' runs in cyc_'s face order, the two sides' cells and
        // weights, and the file's jump, which stands until the first pressure assembly. BRAE_CONTROL_FAN_JUMP_IGNORED=1:
        // no jump anywhere, the plain cyclic (tests/pimple_fan_vs_openfoam.sh's control).
        {
            std::vector<label> start(fvp.size(), -1);
            std::vector<const CyclicInterface*> byPatch(fvp.size(), nullptr);
            label off = 0;
            for (const auto& c : cyclics)
            {
                start[static_cast<std::size_t>(c.patch)] = off;
                byPatch[static_cast<std::size_t>(c.patch)] = &c;
                off += static_cast<label>(c.faceCells.size());
            }
            for (const auto& c : cyclics)
            {
                const std::size_t pi = static_cast<std::size_t>(c.patch);
                const std::size_t ni = static_cast<std::size_t>(c.nbrPatch);
                // a fan, or fixedJump, uniformJump or porousBafflePressure (jumpSpec): the jump cyclics this pair carries
                const JumpCyclicSpec* specHere = p.boundary[pi]->jumpSpec();
                const JumpCyclicSpec* specThere = p.boundary[ni]->jumpSpec();
                const bool fanHere = p.boundary[pi]->fanCurve() != nullptr || specHere != nullptr;
                const bool fanThere = p.boundary[ni]->fanCurve() != nullptr || specThere != nullptr;
                // fixedJumpAMI and uniformJumpAMI refCast the patch to a cyclicAMIFvPatch (jumpCyclicAMIFvPatchField.H,
                // cyclicAMIPatch()), which a cyclic is not: OpenFOAM stops at construction
                for (const JumpCyclicSpec* sp : {specHere, specThere})
                {
                    if (sp && sp->ami)
                    {
                        throw std::runtime_error(
                            "brae: " + std::string(sp->typeName()) + " on the cyclic pair '" + fvp[pi].name + "' / '"
                            + fvp[ni].name + "' of p. It is a jump over a cyclicAMI pair, and OpenFOAM's patch field "
                            "refuses any other patch type at construction. Refused.");
                    }
                }
                if (fanHere != fanThere)
                {
                    throw std::runtime_error(
                        "brae: patch '" + fvp[fanHere ? pi : ni].name + "' of p is a jump cyclic and its cyclic neighbour '"
                        + fvp[fanHere ? ni : pi].name + "' is not. A jump cyclic carries its jump on both sides "
                        "(jumpCyclicFvPatchField.C:104-108); refused rather than apply it to one.");
                }
                // the other side reads the owner's jump through its own class (fixedJumpFvPatchField.C:156-170 refCasts
                // the neighbour): one kind on both sides
                if (fanHere && ((specHere == nullptr) != (specThere == nullptr)
                                || (specHere && specHere->kind != specThere->kind)))
                {
                    throw std::runtime_error(
                        "brae: the cyclic pair '" + fvp[pi].name + "' / '" + fvp[ni].name + "' of p carries two different "
                        "jump conditions; each side reads the owner's jump through its own class "
                        "(fixedJumpFvPatchField.C:156-170), which brae does not mix. Refused.");
                }
                // the OWNER side, as cyclicPolyPatch::owner(): index() < neighbPatchID(). This driver does not couple its
                // host patches (FvPatch::owner stays unset), so it is read off the pair
                if (!fanHere || c.patch > c.nbrPatch)
                {
                    continue;
                }
                if (!specHere && !p.boundary[pi]->fanCurve()->hasTable)
                {
                    throw std::runtime_error("brae: fan on patch '" + fvp[pi].name + "' has no `jumpTable`, which OpenFOAM's "
                                             "uniformJump reads on the owner side.");
                }
                // the entries only the owner reads (fixedJumpFvPatchField.C:83-91, uniformJumpFvPatchField.C:71-76)
                if (specHere && specHere->kind == JumpCyclicSpec::Kind::Fixed && !specHere->hasJump)
                {
                    throw std::runtime_error("brae: fixedJump on patch '" + fvp[pi].name + "' has no `jump`, which OpenFOAM "
                                             "reads MUST_READ on the owner side (fixedJumpFvPatchField.C:87).");
                }
                if (specHere && specHere->kind == JumpCyclicSpec::Kind::Uniform && !specHere->hasTable)
                {
                    throw std::runtime_error("brae: uniformJump on patch '" + fvp[pi].name + "' has no `jumpTable`, which "
                                             "OpenFOAM reads on the owner side (uniformJumpFvPatchField.C:75).");
                }
                // porousBafflePressure's laminar nu on the patch is the viscosity model's (turbModel.nu(patchi),
                // porousBafflePressureFvPatchField.C:152-169): the constant nu of a Newtonian fluid is what this solver
                // carries; a generalized-Newtonian nu varies with the strain rate on the patch
                if (specHere && specHere->kind == JumpCyclicSpec::Kind::Porous && ctl_.gnPowerLaw)
                {
                    throw std::runtime_error("brae: porousBafflePressure on patch '" + fvp[pi].name + "' reads the laminar "
                                             "nu on the patch, which a generalized-Newtonian viscosity makes the strain "
                                             "rate's; not carried. Refused.");
                }
                const CyclicInterface* nc = byPatch[ni];
                if (!nc || nc->faceCells.size() != c.faceCells.size() || c.ami || !c.amiOffsets.empty())
                {
                    throw std::runtime_error(
                        "brae: fan on patch '" + fvp[pi].name + "': its neighbour is not a one-to-one cyclic of the same "
                        "size, and the device carries a jump across a one-to-one pair only.");
                }
                FanPair f;
                if (specHere)
                {
                    f.isFan = false;
                    f.spec = *specHere;
                }
                else
                {
                    f.curve = *p.boundary[pi]->fanCurve();
                }
                f.ownPatch = static_cast<label>(pi);
                f.nbrPatch = static_cast<label>(ni);
                f.ownStart = start[pi];
                f.nbrStart = start[ni];
                f.n = static_cast<label>(c.faceCells.size());
                f.ownCells = c.faceCells;
                f.nbrCells = c.nbrFaceCells;
                f.ownW = c.weights;
                f.nbrW = nc->weights;
                fanPairs_.push_back(std::move(f));
            }
            if (!fanPairs_.empty())
            {
                if (!amis.empty())
                {
                    throw std::runtime_error(
                        "brae: a fan on a mesh that also carries a cyclicAMI pair. The pressure operator built for both "
                        "(deviceLduViewCyclicAmi) carries no jump; refused rather than solve the plain cyclic.");
                }
                // zero until the first pressure assembly: OpenFOAM's fan never reads the file's `jump` (FanPatchField).
                // CONTROL BRAE_CONTROL_FAN_FILE_JUMP=1: the file's jump instead
                pJumpHost_.assign(static_cast<std::size_t>(off), scalar(0));
                if (std::getenv("BRAE_CONTROL_FAN_FILE_JUMP") != nullptr)
                {
                    for (const FanPair& f : fanPairs_)
                    {
                        if (!f.isFan)
                        {
                            continue;
                        }
                        for (label i = 0; i < f.n; ++i)
                        {
                            const scalar J = f.curve.fileJump[static_cast<std::size_t>(i)];
                            pJumpHost_[static_cast<std::size_t>(f.ownStart + i)] = J;
                            pJumpHost_[static_cast<std::size_t>(f.nbrStart + i)] = -J;
                        }
                    }
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_FAN_FILE_JUMP): the fan starts from the file's jump. "
                                "This run is deliberately wrong. ***\n");
                }
                // fixedJump: the owner's `jump` from the field's construction (fixedJumpFvPatchField.C:83-88), so the first
                // momentum predictor's grad(p) reads it; uniformJump and porousBafflePressure start at zero, as the fan,
                // but for a uniformJump with no `value`, which its constructor evaluated (the factory's fileJump)
                for (const FanPair& f : fanPairs_)
                {
                    if (f.isFan || f.spec.kind == JumpCyclicSpec::Kind::Porous || !f.spec.hasJump)
                    {
                        continue;
                    }
                    for (label i = 0; i < f.n; ++i)
                    {
                        const scalar J = f.spec.fileJump[static_cast<std::size_t>(i)];
                        pJumpHost_[static_cast<std::size_t>(f.ownStart + i)] = J;
                        pJumpHost_[static_cast<std::size_t>(f.nbrStart + i)] = -J;
                    }
                }
                pJumpPending_ = pJumpHost_;
                // CONTROL BRAE_CONTROL_JUMP_IGNORED=1: no fixedJump, uniformJump or porousBafflePressure jump anywhere, the
                // plain cyclic (the bc rows' fail-proof)
                static const bool jumpIgnored = std::getenv("BRAE_CONTROL_JUMP_IGNORED") != nullptr;
                bool anyJump = false;
                for (const FanPair& f : fanPairs_)
                {
                    anyJump = anyJump || !f.isFan;
                }
                if (jumpIgnored && anyJump)
                {
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_JUMP_IGNORED): the jump cyclics' jump is never applied. "
                                "This run is deliberately wrong. ***\n");
                }
                else if (std::getenv("BRAE_CONTROL_FAN_JUMP_IGNORED") == nullptr)
                {
                    pJump_.copyFrom(pJumpHost_);
                }
                else
                {
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_FAN_JUMP_IGNORED): the fan's jump is never applied. "
                                "This run is deliberately wrong. ***\n");
                }
            }
        }
        // fixedJumpAMI and uniformJumpAMI on p (the placeholder's JumpCyclicSpec with `ami`): the pair, its two runs in ami_'s
        // source-face order, and the neighbour side's stencil onto the owner's faces (AmiJumpPair). CONTROL
        // BRAE_CONTROL_JUMP_IGNORED=1, the cyclic jumps' fail-proof: no jump on any cyclicAMI pair either, the plain
        // cyclicAMI.
        {
            std::vector<label> amiStart(fvp.size(), -1);
            std::vector<const AMIInterface*> amiBy(fvp.size(), nullptr);
            label aoff = 0;
            for (const auto& a : amis)
            {
                amiStart[static_cast<std::size_t>(a.patch)] = aoff;
                amiBy[static_cast<std::size_t>(a.patch)] = &a;
                aoff += static_cast<label>(a.ownCell.size());
            }
            for (const auto& a : amis)
            {
                const std::size_t pi = static_cast<std::size_t>(a.patch);
                const std::size_t ni = static_cast<std::size_t>(a.nbrPatch);
                const JumpCyclicSpec* specHere = p.boundary[pi]->jumpSpec();
                const JumpCyclicSpec* specThere = p.boundary[ni]->jumpSpec();
                if (p.boundary[pi]->fanCurve() || p.boundary[ni]->fanCurve())
                {
                    throw std::runtime_error(
                        "brae: a fan on the cyclicAMI pair '" + fvp[pi].name + "' / '" + fvp[ni].name + "' of p. fan is a "
                        "jump CYCLIC (fanFvPatchField derives from uniformJumpFvPatchField), which OpenFOAM refuses on a "
                        "cyclicAMI patch at construction. Refused.");
                }
                if ((specHere == nullptr) != (specThere == nullptr))
                {
                    throw std::runtime_error(
                        "brae: patch '" + fvp[specHere ? pi : ni].name + "' of p is a jump cyclicAMI and its neighbour '"
                        + fvp[specHere ? ni : pi].name + "' is not. A jump cyclicAMI's neighbour reads the owner's jump "
                        "through its own class (fixedJumpAMIFvPatchField.C:115-119 refCasts it); refused rather than "
                        "apply it to one side.");
                }
                if (!specHere)
                {
                    continue;
                }
                // fixedJump, uniformJump and porousBafflePressure refCast the patch to a cyclicFvPatch, which a cyclicAMI
                // is not: OpenFOAM stops at construction
                if (!specHere->ami || !specThere->ami)
                {
                    throw std::runtime_error(
                        "brae: " + std::string((!specHere->ami ? specHere : specThere)->typeName()) + " on the cyclicAMI "
                        "pair '" + fvp[pi].name + "' / '" + fvp[ni].name + "' of p. It is a jump over a cyclic pair, and "
                        "OpenFOAM's patch field refuses a cyclicAMI patch at construction. Refused.");
                }
                if (specHere->kind != specThere->kind)
                {
                    throw std::runtime_error(
                        "brae: the cyclicAMI pair '" + fvp[pi].name + "' / '" + fvp[ni].name + "' of p carries "
                        + specHere->typeName() + " on one side and " + specThere->typeName() + " on the other; the "
                        "neighbour reads the owner's jump through its own class (fixedJumpAMIFvPatchField.C:115-119). "
                        "Refused.");
                }
                // the OWNER side, cyclicAMIPolyPatch::owner(): index() < neighbPatchID()
                if (a.patch > a.nbrPatch)
                {
                    continue;
                }
                if (specHere->kind == JumpCyclicSpec::Kind::Fixed && !specHere->hasJump)
                {
                    throw std::runtime_error("brae: fixedJumpAMI on patch '" + fvp[pi].name + "' has no `jump`, which "
                                             "OpenFOAM reads MUST_READ on the owner side (fixedJumpAMIFvPatchField.C:71).");
                }
                if (specHere->kind == JumpCyclicSpec::Kind::Uniform && !specHere->hasTable)
                {
                    throw std::runtime_error("brae: uniformJumpAMI on patch '" + fvp[pi].name + "' has no `jumpTable`, "
                                             "which OpenFOAM reads on the owner side (uniformJumpAMIFvPatchField.C:70-73).");
                }
                // a cyclicACMI patch is a coupledFvPatch, not a cyclicAMIFvPatch (cyclicACMIFvPatch.H), so the jump
                // cyclicAMI's refCast fails on it
                if (a.acmi)
                {
                    throw std::runtime_error("brae: " + std::string(specHere->typeName()) + " on the cyclicACMI patch '"
                                             + fvp[pi].name + "', which OpenFOAM's jump cyclicAMI refuses. Refused.");
                }
                // OpenFOAM's interpolate with low-weight correction blends in the patch's own values where the AMI
                // weight sum is below lowWeightCorrection (jumpCyclicAMIFvPatchField.C:107-119); brae's AMI applies none
                const AMIInterface* nb = amiBy[ni];
                if (!nb || nb->nbrFace.size() != nb->nbrCell.size() || nb->srcOffset.size() != nb->ownCell.size() + 1)
                {
                    throw std::runtime_error("brae: " + std::string(specHere->typeName()) + " on patch '" + fvp[pi].name
                                             + "': the neighbour side's AMI stencil carries no face addressing, which "
                                             "its interpolation of the owner's jump reads. Refused.");
                }
                AmiJumpPair f;
                f.spec = *specHere;
                f.ownPatch = static_cast<label>(pi);
                f.nbrPatch = static_cast<label>(ni);
                f.ownStart = amiStart[pi];
                f.nbrStart = amiStart[ni];
                f.nOwn = static_cast<label>(a.ownCell.size());
                f.nNbr = static_cast<label>(nb->ownCell.size());
                f.nbrOff = nb->srcOffset;
                f.nbrFace = nb->nbrFace;
                f.nbrW = nb->weight;
                amiJumpPairs_.push_back(std::move(f));
            }
            if (!amiJumpPairs_.empty())
            {
                // fixedJumpAMI: the owner's `jump` from construction; uniformJumpAMI: zero, or the table at the start time
                // without a `value` (the factory's fileJump)
                pAmiJumpHost_.assign(static_cast<std::size_t>(aoff), scalar(0));
                for (const AmiJumpPair& f : amiJumpPairs_)
                {
                    if (f.spec.hasJump)
                    {
                        setAmiJumpPair(f, f.spec.fileJump, pAmiJumpHost_);
                    }
                }
                pAmiJumpPending_ = pAmiJumpHost_;
                static const bool amiJumpIgnored = std::getenv("BRAE_CONTROL_JUMP_IGNORED") != nullptr;
                if (amiJumpIgnored)
                {
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_JUMP_IGNORED): the jump cyclicAMIs' jump is never "
                                "applied. This run is deliberately wrong. ***\n");
                }
                else
                {
                    pAmiJump_.copyFrom(pAmiJumpHost_);
                }
            }
        }
