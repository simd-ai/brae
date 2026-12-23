// inter_case_bc_coupled.H -- the coupled patches: refusals and the owner's jump
//
// PART OF buildInterFields (inter_case_cpp.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The coupled patches: a coupled type whose coupling is not attached refused, the owner's jump handed to the other
// side (p_rgh's fixedJump family, U's swirlFanVelocity) and p_rgh evaluated again, and every pairing of a coupled
// patch with a part of interFoam not run across one refused by name.
//
// These lines were cut verbatim from inter_case_cpp.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_case_cpp.cu, verbatim ----
    // --- coupled patches ----------------------------------------------------------------------
    // A cyclic is a real coupled patch here ONLY when the caller attached its coupling to the mesh patch
    // (attachCyclicCoupling): then the shared factory built a CoupledCyclicPatchField and every operator
    // on this path branches on FvPatch::coupled. Without it the factory's placeholder is a zeroGradient
    // and the pair would run as two walls, silently -- so that is refused, and so is every coupled
    // type the operators do not carry, and every pairing of a cyclic with a part of interFoam that was
    // never run across one.
    {
        const FvPatch* firstCoupled = nullptr;
        for (const FvPatch& q : patches)
        {
            if (isCoupledInterfaceType(q.type) && !q.coupled)
            {
                throw std::runtime_error(
                    "brae interFoam: patch `" + q.name + "` is " + q.type + " and its coupling is not "
                    "attached. The host loop couples a translational `cyclic` (a baffle pair included) "
                    "once attachCyclicCoupling() has filled the mesh patch, a coincident cyclicACMI "
                    "pair once cpu::cyclicACMI::setup() has, and a cyclicAMI pair once "
                    "cpu::cyclicAMIFvPatch::setup() has; processor patches are not ported here. Refused "
                    "rather than run as two walls.");
            }
            if (q.coupled && !firstCoupled)
            {
                firstCoupled = &q;
            }
        }
        // A JUMP IS THE OWNER'S: fixedJumpFvPatchField::jump() on the other side returns the owner's, so
        // the file's `jump` on the owner is handed across before anything reads it
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (!patches[pi].coupled || !patches[pi].owner) continue;
            if (const std::vector<scalar>* j = f.p_rgh.boundary[pi]->coupledJump())
            {
                f.p_rgh.boundary[static_cast<std::size_t>(patches[pi].nbrPatch)]->setOwnerJump(*j);
            }
            // ...and a swirlFanVelocity's on U (the owner's `jump`, SwirlFanCoupledPatchField)
            if (const std::vector<vector>* j = f.U.boundary[pi]->coupledJump())
            {
                f.U.boundary[static_cast<std::size_t>(patches[pi].nbrPatch)]->setOwnerJump(*j);
            }
        }
        f.p_rgh.evaluateBoundary();
        if (firstCoupled)
        {
            const std::string who = "brae interFoam: the case has the cyclic patch `" + firstCoupled->name + "` AND ";
            // WHICH PAIRS ARE COUPLED AGAIN AFTER A MOVE. A cyclicAMI is (cyclic_ami_cpp, through the
            // driver's mesh update). A cyclicACMI is too, now: interMeshUpdate re-runs
            // cpu::cyclicACMI::setup on the moved points -- resetAMI() then scalePatchFaceAreas(),
            // which is what cyclicACMIFvPatch::movePoints does -- and attachCyclicCoupling behind it,
            // so a PLAIN CYCLIC in the same mesh is re-coupled with it and its weights and deltas are
            // the moved geometry's. Without an ACMI nothing re-runs attachCyclicCoupling, so a plain
            // cyclic on a mesh that moves is still refused: its weights would be the start's.
            bool hasACMI = false;
            for (const FvPatch& q : patches)
            {
                hasACMI = hasACMI || q.type == "cyclicACMI";
            }
            bool allRecoupled = true;
            for (const FvPatch& q : patches)
            {
                allRecoupled = allRecoupled
                            && (!q.coupled || q.type == "cyclicAMI" || q.type == "cyclicACMI" || hasACMI);
            }
            if (f.dynamicMesh && !allRecoupled)
                throw std::runtime_error(who + "a moving mesh. The pair's weights and deltas are taken once.");
            // ...AND THE MECHANISM, which this refusal did not name until the MRF-beside-refinement unit
            // went looking for what setMRFFaces does that buildZone does not. Its last statement is
            // syncTools::syncFaceList(mesh_, faceType, maxEqOp<label>()) (MRFZone.C:123), and that
            // function's cyclic half is OUTSIDE the parRun block that closes at syncToolsTemplates.C:1222
            // -- "Do the cyclics." at :1224 runs IN SERIAL TOO. So a cyclic face takes the MAX of its own
            // and its partner's faceType: a face whose own cell is outside the zone but whose PARTNER's
            // cell is inside it is type 2 in OpenFOAM, and lands in excludedFaces_. brae's buildZone has no
            // sync, so that face is type 0 and lands in neither list. VERIFIED that this refusal reaches
            // such a case: validation/interFoamCyclic with a 100-cell cellZone and an MRFProperties on it
            // stops here by name -- once the p_rgh fixedFluxPressure is taken out, because THAT refusal
            // fires first and hid this one on the fixture.
            if (!f.mrfZones.empty())
                throw std::runtime_error(who + "an active MRF zone. MRF's face lists do not carry coupled faces here: "
                    "setMRFFaces ends in syncTools::syncFaceList with maxEqOp (MRFZone.C:123), whose cyclic half runs "
                    "in serial too (syncToolsTemplates.C:1224), so a face whose PARTNER's cell is in the zone is "
                    "excluded in OpenFOAM and in neither list here.");
            if (anyFvOption)
                throw std::runtime_error(who + "an active fvOption. Nothing holds the two together against OpenFOAM.");
            if (f.waves.any)
                throw std::runtime_error(who + "a wave condition. Nothing holds the two together against OpenFOAM.");
            // EVERY CLOSURE THE READER BUILDS IS CARRIED ACROSS A PAIR NOW. This refused anything but
            // kEpsilon; what it hid was that the host kOmegaSST folded the pair's boundaryCoeffs into
            // its source (they are interface coefficients the solver multiplies by the neighbour's
            // psi, not a constant) and rebuilt DkEff/DomegaEff on those faces from a `calculated` nut
            // instead of keeping fvc::interpolate's value. Both are fixed and all three closures are
            // gated on validation/interFoamCyclic -- profiles `sst` and `les`, each against its own
            // walled control. The DEVICE closure is a separate question and refuses by name
            // (inter_driver_device.cu).
            // THE SEGREGATED MOMENTUM SOLVE AND THE LIMITED grad(U) carry a coupled patch through the
            // interface stencil (solveVector, cellLimitedGrad) and are gated across a cyclicAMI
            // (tests/interfoam_ami_vs_openfoam.sh); across a cyclic or cyclicACMI no gate holds them
            for (const FvPatch& q : patches)
            {
                if (!q.coupled || q.type == "cyclicAMI" || q.type == "cyclicPeriodicAMI") continue;
                if (f.momentumPredictorOn)
                    throw std::runtime_error(
                        "brae interFoam: the case runs a momentum predictor across the coupled patch `" + q.name
                        + "` (" + q.type + "). fvMatrix::solveSegregated's coupled source is gated across a "
                        "cyclicAMI only; refused rather than run ungated.");
                // `cellLimited grad(U)` ACROSS A PLAIN CYCLIC runs now. The refusal said
                // cellLimitedGrad's coupled range was gated across a cyclicAMI only, which was true:
                // the code walked the patch, nothing held it on a translational pair.
                // validation/interFoamCyclic `sstLim` holds it -- grad(U), grad(k) and grad(omega)
                // all `cellLimited Gauss linear 1` on a `corrected` laplacian, both arms.
            }
            // THE OTHER GRADIENTS' ENTRIES. Every one is gated on damBreak (`gradLsqLimited`, `nHatLimited`),
            // which has no coupled patch; the limiter's coupled range is the one limitPass that grad(U)'s
            // cyclicAMI gate holds, and nothing holds a least-squares stencil across any coupled patch.
            {
                const std::pair<const char*, GradChoice> sites[] = {
                    {"grad(alpha)", f.gradAlpha1},
                    {"grad(alpha2)", f.gradAlpha2},
                    {"grad(p_rgh)", f.gradPrgh},
                    {"grad(pcorr)", f.gradPcorr},
                    {"grad(rho)", f.gradRho},
                    {"nHat", f.interface.nHatGrad},
                };
                for (const FvPatch& q : patches)
                {
                    if (!q.coupled) continue;
                    const bool ami = q.type == "cyclicAMI" || q.type == "cyclicPeriodicAMI";
                    if (f.gradULeastSq)
                        throw std::runtime_error(
                            "brae interFoam: fvSchemes takes grad(U) leastSquares across the coupled patch `" + q.name
                            + "` (" + q.type + "). No gate holds a least-squares stencil across a coupled patch; "
                            "refused rather than run ungated.");
                    for (const auto& site : sites)
                    {
                        if (site.second.leastSquares || (!ami && site.second.cellLimitK > scalar(0)))
                            throw std::runtime_error(
                                std::string("brae interFoam: fvSchemes takes ") + site.first + " "
                                + (site.second.leastSquares ? "leastSquares" : "cellLimited")
                                + " across the coupled patch `" + q.name + "` (" + q.type + "). The gradient "
                                "entries are gated on damBreak, which has none, and the limiter's coupled range "
                                "across a cyclicAMI only; refused rather than run ungated.");
                    }
                }
            }
            // gaussLaplacianScheme adds the deferred non-orthogonal correction on a coupled face too (its
            // correction vectors are not zero there): fvm::laplacianNonOrthSource assembles it and
            // laplacianCorrFluxCoupled hands it to the pressure flux
        }
    }
