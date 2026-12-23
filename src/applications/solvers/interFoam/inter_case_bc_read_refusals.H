// inter_case_bc_read_refusals.H -- alpha's and U's files read, and their read-time refusals
//
// PART OF buildInterFields (inter_case_cpp.cu), INCLUDED IN PLACE inside it; not a standalone header.
// createFields.H's reads of the phase fraction and U (createFields.H:17-29, the mixture's alpha1 at :35): the
// field files read, the registered names the flow-rate conditions look up, and the read-time refusals -- the
// frozen-BC and expression guards, useImplicit, and U's types this loop does not carry on a moving mesh, under a
// ddt scheme it does not port, or as an expression.
//
// These lines were cut verbatim from inter_case_cpp.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_case_cpp.cu, verbatim ----
    // --- the read fields ----------------------------------------------------------------------
    // THE WAVE CONDITIONS ARE CLAIMED HERE, on this reader's own copy of the file data, and nowhere
    // else: the shared factory refuses both type names, so no other solver can build one frozen.
    FieldData<scalar> alphaData = readField<scalar>(startDir + "/" + f.alphaName);
    // a timeVaryingMappedFixedValue U patch with more than one boundaryData time: both loops interpolate it at the step's
    // time at the momentum assembly (updateTimeVaryingMappedU), so the reader reads the table on U
    timeVaryingMappedTableFields() = {"U"};
    // ...and the volScalarFields OpenFOAM's interFoam registers, for flowRateInletVelocity's and
    // flowRateOutletVelocity's `rho <name>` (flowRateDensity): MEASURED with local OpenFOAM v2412 on the row
    // fixture (laminar), at every update of U's patches (a codedFixedValue printing db().sortedNames("volScalarField"))
    registeredScalarFields() = {
        "alpha.air", "alpha.water", "alpha.water_0", "gh", "interfaceProperties:K", "nu", "nu1", "nu2", "p", "p_rgh",
        "rho", "rho_0"
    };
    FieldData<vector> UData = readField<vector>(startDir + "/U");
    // THE FROZEN-BC GUARD, which interFoam did not have. The shared factory ACCEPTS fixedMean,
    // fanPressure, codedFixedValue and codedMixed on the strength of a per-step update its own comment
    // promises, and only some drivers keep that promise -- gpuPimpleFoam maintains all four,
    // gpuSimpleFoam the coded pair. interFoam maintains NONE of them (no collectFixedMean, no
    // collectFanPressure, no setupCodedBCs anywhere in this tree), so such a patch was built from the
    // file `value` and never touched again: OpenFOAM's fixedMean rescales patchInternalField every
    // updateCoeffs to hold the prescribed mean (fixedMeanFvPatchField.C), and brae held the file's
    // value for the whole run with nothing said. simpleFoam and rhoSimpleFoam have called this guard
    // at their read sites for exactly this reason; interFoam was the driver that did not.
    // `codedMaintained`: the device loop runs codedFixedValue and codedMixed on U and p_rgh, and exprFixedValue and
    // exprMixed on p_rgh (inter_coded_bc_cpp.cuh); not on alpha, whose patches the MULES sub-cycles update
    // `fixedMeanMaintained`: the device loop's alpha hooks update fixedMean on alpha (inter_fixed_mean_cpp.cuh); the host
    // loop refuses it at its start
    refuseFrozenPerStepBC(alphaData, f.alphaName, "interFoam", /*codedMaintained=*/false,
                          /*fluxVelocityMaintained=*/false, /*fanMaintained=*/false, /*fixedMeanMaintained=*/true);
    refuseFrozenExpressionBC(alphaData, f.alphaName, "interFoam");
    // `useImplicit true` (refuseUseImplicit): alpha is a solved matrix only in the MULESCorr pre-solve
    // (VoF/alphaEqn.H:99-122, alpha1Eqn.solve()); the explicit MULES solve builds none. MEASURED (Arrhenius 6892426):
    // variableHeightFlowRate on the inlet with it stopped OpenFOAM's interFoam under MULESCorr yes, "Not implemented"
    refuseUseImplicit(alphaData, f.alphaName, "interFoam", nullptr,
                      f.alphaCtl.MULESCorr ? nullptr
                                           : "with MULESCorr off interFoam solves no matrix of alpha (VoF/alphaEqn.H:99)");
    // the synthetic-turbulence inlets on U: both loops draw them once a time index at UEqn's assembly
    // (TurbulentInletDraws, turbulent_inlet_draws_cpp.cuh)
    // advective and acousticWaveTransmissive ARE maintained on U: the device loop's U hook rebuilds them where OpenFOAM's
    // updateCoeffs runs (updateAdvectivePatches); the host loop refuses them at its start (inter_driver_cpp.cu)
    // ...and the mapped family on U: the device loop's U hook updates it at the momentum assembly and at each corrector's
    // U.correctBoundaryConditions() that finds it no longer updated() (InterMappedU, inter_mapped_cpp.cuh); the host loop
    // refuses it at its start. The heat-addition inlet is a T condition, which interFoam has no field for
    refuseFrozenPerStepBC(UData, "U", "interFoam", /*codedMaintained=*/true, /*fluxVelocityMaintained=*/true,
                          /*fanMaintained=*/false, /*fixedMeanMaintained=*/false, /*mappedMaintained=*/true,
                          /*advectiveMaintained=*/true, /*turbulentInletMaintained=*/true);
    // `useImplicit true` on U stops OpenFOAM only where U is solved, `if (pimple.momentumPredictor())` (UEqn.H:16-31).
    // MEASURED (Arrhenius 6892426): freestream on U with it, momentumPredictor no: 0 from OpenFOAM without it
    refuseUseImplicit(UData, "U", "interFoam", nullptr,
                      f.momentumPredictorOn ? nullptr
                                            : "with momentumPredictor off interFoam solves no matrix of U (UEqn.H:16-31)");
    // the samplers are resolved once, on the mesh as read (InterMappedU's constructor); mappedPatchBase re-resolves its map
    // when the mesh moves or changes (mappedPatchBase::map()), which is not ported
    for (const auto& b : UData.boundary)
    {
        const bool mappedType = b.type == "mapped" || b.type == "mappedField" || b.type == "mappedFlowRate"
                             || b.type == "outletMappedUniformInlet" || b.type == "mappedMixed"
                             || b.type == "mappedMixedField" || b.type == "mappedFixedInternalValue"
                             || b.type == "mappedFixedPushedInternalValue" || b.type == "mappedVelocityFlux";
        if (mappedType && f.meshIsDynamic)
        {
            throw std::runtime_error("brae interFoam: U patch `" + b.name + "` is " + b.type + " on a moving or refining "
                                     "mesh: its sampling is resolved once on the mesh as read, where OpenFOAM's "
                                     "mappedPatchBase re-resolves it as the mesh changes; not ported.");
        }
    }
    for (const auto& b : UData.boundary)
    {
        if (b.type != "advective" && b.type != "acousticWaveTransmissive") continue;
        const std::string w = "brae interFoam: U patch `" + b.name + "` is " + b.type;
        // the form updateCoeffs takes is the scheme U's own name looks up, mesh.ddtScheme("U") (advectiveFvPatchField.C:
        // 180-183): Euler's and CrankNicolson's is ported (:211-220, :269-278); backward's reads U.oldTime().oldTime()'s
        // patch values (:222-232), which this loop does not keep, localEuler's the patch's rDeltaT (:233-256); any other
        // scheme is OpenFOAM's FatalError (:257-265)
        const std::string ddtU = ddtSchemeFor(caseDir, "U");
        const std::string word = ddtU.substr(0, ddtU.find(' '));
        if (word != "Euler" && word != "CrankNicolson")
        {
            throw std::runtime_error(
                w + " under the ddt scheme `" + ddtU + "` (the entry U's name looks up). OpenFOAM's advective forms "
                "Euler, CrankNicolson, backward and localEuler and stops on any other (advectiveFvPatchField.C:257-265, "
                ":307-315); this loop ports the Euler and CrankNicolson form only.");
        }
        if (f.lts)
        {
            throw std::runtime_error(w + " with ddtSchemes localEuler: its local-time-step branch (rDeltaT on the patch, "
                                     "advectiveFvPatchField.C:233-256) is not ported.");
        }
        if (f.meshIsDynamic)
        {
            throw std::runtime_error(w + " on a moving or refining mesh: the old-time patch values it reads are not "
                                     "mapped and the flux it reads moves with the mesh; not ported.");
        }
        // advectionSpeed() divides a MASS flux by the patch's rho (advectiveFvPatchField.C:156-162); interFoam's U
        // conditions read `phi`, a volume flux, and the hook hands this one no other (acousticWaveTransmissive reads no
        // flux at all, .C:103-107)
        if (b.type == "advective" && b.phiName != "phi")
        {
            throw std::runtime_error(w + " on `phi " + b.phiName + "`; this loop hands it interFoam's volume flux `phi` "
                                     "only.");
        }
    }
    // ...but the expression pair on U is not run: brae's patch-expression evaluator returns scalars
    // (patchExprFunction1.cuh), and U's expressions are vectors
    for (const auto& b : UData.boundary)
    {
        if (b.type == "exprFixedValue" || b.type == "exprMixed")
        {
            throw std::runtime_error(
                "brae interFoam: U patch `" + b.name + "` is " + b.type + ", whose expressions OpenFOAM evaluates at every "
                "updateCoeffs (exprFixedValueFvPatchField.C:187-223, exprMixedFvPatchField.C:285-383); brae's "
                "patch-expression evaluator returns scalars, and U's are vectors. interFoam runs the expression conditions "
                "on p_rgh. Refusing rather than hold the patch at its file value.");
        }
    }
    // pressureInletOutletParSlipVelocity's updateCoeffs reads U's cells (.C:130-131), fluxCorrectedVelocity's evaluate
    // and pressurePIDControlInletVelocity's updateCoeffs the flux (fluxCorrectedVelocityFvPatchVectorField.C:94-121,
    // pressurePIDControlInletVelocityFvPatchVectorField.C:211-332): the device loop's U hook carries them
    // (inter_velocity_updates_cpp.cuh) on interFoam's static mesh. On a moving mesh the flux the hook hands them is the
    // absolute one at some calls and the relative one at others (tellUAbsoluteFlux), which is not verified for these
    for (const auto& b : UData.boundary)
    {
        if (f.meshIsDynamic && (b.type == "pressureInletOutletParSlipVelocity" || b.type == "fluxCorrectedVelocity"
                                || b.type == "pressurePIDControlInletVelocity" || b.type == "fixedShearStress"))
        {
            throw std::runtime_error(
                "brae interFoam: U patch `" + b.name + "` is " + b.type + " on a moving or adaptive mesh, which is not "
                "ported: its update reads the flux and the faces as they move.");
        }
    }
