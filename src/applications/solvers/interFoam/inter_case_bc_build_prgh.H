// inter_case_bc_build_prgh.H -- p_rgh's file read, its refusals, its patch fields built
//
// PART OF buildInterFields (inter_case_cpp.cu), INCLUDED IN PLACE inside it; not a standalone header.
// createFields.H's p_rgh (createFields.H:3-15): the file read, fanPressure claimed, the frozen-BC, freestream,
// expression and useImplicit guards, the patch fields built under the pressure family's scope, and the jump
// conditions' starting values.
//
// These lines were cut verbatim from inter_case_cpp.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_case_cpp.cu, verbatim ----
    FieldData<scalar> prghData = readField<scalar>(startDir + "/p_rgh");
    // fanPressure IS maintained here (inter_fan_pressure_cpp.cuh): claimed before the guard, which refuses it for
    // every driver that leaves p0 where the file put it
    const std::vector<ClaimedFanPressure> fanClaims = claimFanPressure(prghData, startDir + "/p_rgh", patches);
    // a fan's jump IS maintained here too: both loops' pressure assemblies set it from the curve (inter_peqn_cpp.cu,
    // inter_driver_device.cu), so the guard is told this driver keeps fan and fanPressure
    refuseFrozenPerStepBC(prghData, "p_rgh", "interFoam", /*codedMaintained=*/true, /*fluxVelocityMaintained=*/false,
                          /*fanMaintained=*/true);
    refuseFreestreamPressureUName(prghData, startDir + "/p_rgh");
    refuseFrozenExpressionBC(prghData, "p_rgh", "interFoam");
    // ...and `useImplicit true` on p_rgh, the pressure equation's solved field (pEqn.H:50). MEASURED (Arrhenius
    // 6892426): prghPressure on the outlet with it stopped OpenFOAM's interFoam, "Not implemented" (polyPatch.H:352)
    refuseUseImplicit(prghData, "p_rgh", "interFoam");
    {
        // rotatingTotalPressure's rotation on p_rgh is carried by both loops' totalPressure update (the patch object's
        // updateFromPatchVelocity, at the time setPressureFamilyTime gives it), so the factory is told this driver builds it
        // ...and fixedJump's and uniformJump's jump on a cyclic pair (JumpCyclicPatchField, updateUniformJumps)
        // ...and U10's p_rgh conditions that read the mixture's rho, the phase fraction or g, which both loops update
        // at every p_rgh assembly (updatePrghFamily)
        PressureFamilyScope carried(carriesRotatingTotalPressure | carriesSyringePressure | carriesPlenumPressure
                                    | carriesJumpCyclic | carriesPhaseConditions,
                                    std::function<scalar()>([&startDir]()
                                    {
                                        return startTimeOf(startDir);
                                    }));
        // the shared factory builds an expression patch only where its driver evaluates the expressions at every
        // update (fv_patch_field.cuh, patchExpressionsEvaluated): this one does on p_rgh, and on no other field it builds
        const bool exprBefore = patchExpressionsEvaluated();
        patchExpressionsEvaluated() = true;
        try
        {
            f.p_rgh = buildField<scalar>(prghData, patches, nC);
        }
        catch (...)
        {
            patchExpressionsEvaluated() = exprBefore;
            throw;
        }
        patchExpressionsEvaluated() = exprBefore;
    }
    for (const PatchFieldData<scalar>& pd : prghData.boundary)
    {
        const bool jumpType = pd.type == "fan" || pd.type == "fixedJump" || pd.type == "uniformJump"
                           || pd.type == "porousBafflePressure";
        if (!jumpType || !pd.hasValue)
        {
            continue;
        }
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].name != pd.name)
            {
                continue;
            }
            const std::size_t n = static_cast<std::size_t>(patches[pi].size);
            std::vector<scalar> v = pd.valueUniform ? std::vector<scalar>(n, pd.uniformValue) : pd.values;
            if (v.size() == n)
            {
                f.prghJumpStartValues.push_back({static_cast<label>(pi), std::move(v)});
            }
        }
    }
