// fv_patch_field.cuh, family basic:
//     fvPatchField, the base class, and fixedValue
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

template <typename T>
class fvPatchField
{
public:
    explicit fvPatchField(const FvPatch& p) : patch_(p), value_(p.size) {}
    virtual ~fvPatchField() = default;

    // Coupled (processor) patches post their exchange here; others no-op. The owning field
    // calls initEvaluate on all patches, then Pstream::waitAll(), then evaluate on all.
    virtual void initEvaluate(const std::vector<T>& /*internal*/) {}
    virtual void evaluate(const std::vector<T>& internal) = 0;
    virtual bool fixesValue() const = 0;

    // OpenFOAM fvPatchField::assignable() -- "may this patch's value be OVERWRITTEN by an assignment to
    // the field?". Defaults true; false for the fixedValue and mixed families
    // (fvPatchField.H:193, fixedValueFvPatchField.H:169, mixedFvPatchField.H:200). NOT for the
    // transform family: transformFvPatchField.H:120 answers TRUE, and symmetry, wedge and partialSlip
    // inherit that. brae answers false on a symmetry plane and a wedge anyway -- see those classes.
    //
    // This is NOT the same question as fixesValue(), and conflating them is a silent error:
    //   * slip / partialSlip are NOT assignable but do NOT fix a value;
    //   * inletOutlet derives from mixed but OVERRIDES assignable() back to TRUE
    //     (inletOutletFvPatchField.H:164); outletInlet derives from the same base and does not.
    // constrainHbyA (simpleFoam/pEqn.H:3) branches on assignable(); adjustPhi (pEqn.H:6) branches on
    // fixesValue(). Using one for the other changes which patches keep U's boundary value in HbyA.
    virtual bool assignable() const { return true; }
    // A DIFFERENT question from assignable(), and the one a whole-field ASSIGNMENT actually asks:
    // does OpenFOAM's `operator=` write this patch's value? `alpha1 = 0.5*alpha1 + 0.5*alpha10`
    // (VoF/alphaEqn.H:202) reaches each patch through its own VIRTUAL operator=:
    // GeometricBoundaryField::operator= forwards to FieldField::operator=, which assigns element by
    // element, and nothing on that path consults assignable() (GeometricBoundaryField.C). So what
    // decides is whether the type inherits the EMPTY operator= of fixedValueFvPatchField.H:202-204 or
    // mixedFvPatchField.H:303-305 -- a patch that does keeps whatever its last evaluate() left.
    //
    // Keying that on assignable() instead is wrong in both directions: a symmetry plane and a wedge
    // answer false here in brae (deliberately -- see those classes) where OpenFOAM assigns them, and
    // inletOutlet answers true while OpenFOAM's operator= is a re-blend rather than a copy
    // (inletOutletFvPatchField.C:143-152; exact as a copy only because its valueFraction is
    // 1 - pos0(phip), so 0 or 1). MEASURED on RAS/damBreakLeakage's host arm: keyed on assignable(),
    // the faithful assignment skips the two symmetry patches entirely -- they take neither the average
    // nor an evaluate -- and reads alpha 5.5577e-09 / U 4.5723e-06, the SAME number whichever patches
    // are named, because that skip is common to every arm. Keyed here, the same case reads alpha
    // 3.4528e-13 / U 4.9734e-12, which is the gate's own floor.
    virtual bool ofAssignmentWritesValue() const { return true; }
    // constrainPressure's dispatch (OF: isA<updateablePatchTypes::updateableSnGrad>, constrainPressure.C:62).
    // Only fixedFluxPressure overrides; the setter on anything else is a wiring error, not a no-op.
    // alphaContactAngle: theta0 in DEGREES, or < 0 on any other patch. interfaceProperties'
    // correctContactAngle finds its patches through this rather than through a dynamic_cast, so a
    // second contact-angle model (dynamic, temperature-dependent) is a new return value here and not
    // a new branch at every call site.
    virtual scalar contactAngleTheta0() const { return scalar(-1); }
    // ...and its angle in degrees on every face, which correctContactAngle asks for at every curvature pass
    // (alphaContactAngleTwoPhaseFvPatchScalarField::theta, interfaceProperties.C:72-75): theta0 on every face of a
    // constant angle. A moving one reads what the driver told it before the pass: U on the patch and in its face
    // cells, and the time.
    virtual std::vector<scalar> contactAngleThetaDeg(const std::vector<vector>& nHatp) const
    {
        return std::vector<scalar>(nHatp.size(), contactAngleTheta0());
    }
    virtual bool contactAngleNeedsTelling() const { return false; }
    virtual void tellContactAngle(
        const std::vector<vector>&,
        const std::vector<vector>&,
        scalar) {}
    // DOES evaluate() REPEAT: called again on the same cells, with the same flux told and nothing else told in
    // between, does it leave the value and the state the first call left? True for a class whose evaluate is a
    // function of the cells and of what the patch was told. FALSE BY DEFAULT -- a class nobody has answered for
    // is taken not to -- and false for one that reads its own last value or whose inputs the solver rewrites
    // between two evaluates (a contact angle's gradient, which interfaceProperties::correct() moves and which
    // its own `limit gradient` re-clamps against the value) -- and, for a class that extrapolates a `value`-less
    // entry at its first evaluate with cells, false until that evaluate has been made. Asked of alpha's patches
    // before the device alpha step leaves out the mixture.correct() that repeats its last corrector's
    // (device_inter_alpha_step.cu), which is after buildInterFields has evaluated every one of them.
    virtual bool evaluateRepeats() const { return false; }

    virtual bool updateableSnGrad() const { return false; }
    virtual void updateSnGrad(const std::vector<T>&)
    {
        throw std::runtime_error("brae: updateSnGrad called on patch '" + patch_.name +
                                 "', which is not an updateable-snGrad boundary condition.");
    }
    // Has updateSnGrad EVER been called? An updateable-snGrad patch KEEPS the gradient the last
    // constrainPressure gave it, and an explicit fvc::snGrad(p) between two pressure equations reads
    // exactly that -- so a caller that needs "a gradient" there may supply OpenFOAM's construction
    // value, zero, only while this is false. True on every patch that has no such gradient.
    virtual bool snGradEverSet() const { return true; }

    // Is this specifically an inletOutlet? adjustPhi (pEqn.H) branches on
    // `Up.fixesValue() && !isA<inletOutletFvPatchVectorField>(Up)` -- it needs BOTH questions, because
    // mixedFvPatchField::fixesValue() is TRUE (mixedFvPatchField.H:197) and inletOutlet inherits it, so
    // without the exclusion an inletOutlet outlet would be counted as a FIXED outflow and adjustPhi would
    // have nothing adjustable left to balance against.
    virtual bool isInletOutlet() const { return false; }

    // OpenFOAM's updateCoeffs() for a flux-conditional BC. inletOutlet sets valueFraction = neg(phi) from
    // the patch flux (inletOutletFvPatchField.C), which it reaches through the object registry; brae's
    // host path has no registry, so the SOLVER pushes the flux in once per iteration, exactly where
    // OpenFOAM would have looked it up. A no-op on every other patch type.
    virtual void updateFromFlux(const std::vector<scalar>& /*phip*/) {}

    // OF's flowRateInletVelocity RECOMPUTES its value in updateCoeffs, from the registered rho's PATCH
    // field -- not from the face cells, and not from `rhoInlet`, which is only the fallback for a solver
    // that registers no rho (flowRateInletVelocityFvPatchVectorField.C:updateCoeffs/updateValues):
    //     avgU = -flowRate/gSum(rho*magSf);   value = avgU*n      n = patch().nf(), OUTWARD
    // A patch that is not one does nothing here. `time` is db().time().timeOutputValue(), the argument
    // OpenFOAM hands the flow rate's Function1 (flowRate_->value(t)); a caller that has no time passes
    // nothing, and a time-dependent rate then refuses rather than being evaluated at an invented one.
    virtual void updateFromDensity(
        const std::vector<scalar>& /*rhop*/,
        scalar                     /*time*/ = std::numeric_limits<scalar>::quiet_NaN()) {}

    // OF's updateCoeffs() for the two patches whose value is a function of the patch VELOCITY:
    //   totalPressure                  p_b = p0 - 0.5*rho*neg(phi)*magSqr(U_b)
    //                                  (totalPressureFvPatchScalarField.C, psiName_ == "none" branch)
    //   pressureInletOutletVelocity    outflow extrapolates; inflow fixes only the TANGENTIAL component,
    //                                  so U_b = n*(n & U_cell)
    //
    // Neither is reachable from the field's own evaluate(): a scalar p patch cannot see U at all, and
    // piov needs the flux sign as well as the cell velocity. So the solver pushes them in, exactly where
    // OpenFOAM's updateCoeffs would have looked them up in the object registry -- the same arrangement
    // updateFromFlux and updateFromDensity already use.
    //
    // BOTH velocities are passed because OpenFOAM uses a DIFFERENT one for each: totalPressure's `Up` is
    // U's PATCH field, while piov's is patchInternalField(). Passing one for both would be wrong on
    // whichever it was not.
    //
    // This exists because both classes carried a comment saying the DEVICE recomputes their value each
    // step (see them below) and nothing on the host ever did, so each behaved as a read-and-hold seed
    // for an entire run. validation/rhoTP carries both, and diverged through the OF-mirror driver
    // (T 3.79e+38, U 3.09e+20) where OpenFOAM converges in 411 iterations.
    virtual void updateFromPatchVelocity(
        const std::vector<vector>& /*Ub*/,
        const std::vector<vector>& /*Ucell*/,
        const std::vector<scalar>& /*rhob*/) {}
    // DOES updateFromPatchVelocity READ `Ucell`? A caller that would gather the cells' velocity for every face of
    // every patch asks first: of the patch classes one reads it (pressureInletOutletVelocity, on a vector field).
    virtual bool readsPatchCellVelocity() const
    {
        return false;
    }
    // OpenFOAM's operator=(const fvPatchField&) where it OUTLIVES the evaluate after it: interFoam's
    // `U = HbyA + rAU()*fvc::reconstruct(...)` (pEqn.H), whose boundary value is the cells' new velocity (every term
    // of it is extrapolated on the patch), then U.correctBoundaryConditions() on the corrector where the patch is
    // still updated() from the momentum assembly, so the evaluate runs no updateCoeffs. A fixedValue class that
    // overrides operator= keeps what it was assigned there; mixed's evaluate re-forms its value, and fixedValue's
    // own operator= does nothing (fixedValueFvPatchField.H:204). `pif` is the patch's cells' velocity.
    virtual void assignFromCellsWhileUpdated(const std::vector<vector>& /*pif*/) {}

    // The CONSTRUCTION-time half of the same thing, and it is a different branch. OF's dict constructor
    // calls evaluate() -> updateCoeffs() only when the case supplies no `value`, so the inlet is already
    // at avgU*n before createFields.H builds phi from it. When the case DOES supply a `value` OF keeps it
    // verbatim and replaces it at the first momentum assembly instead. sbMatched gives no value;
    // angledDuct gives `uniform (0 0 0)`, which makes OF's first inlet mass flux exactly zero. Taking
    // either branch for both was measured at 303x on the convective boundaryCoeffs.
    // `time` is the start time -- OpenFOAM's constructor evaluates at timeOutputValue() then.
    virtual void updateAtConstruction(
        const std::vector<scalar>& /*rhop*/,
        scalar                     /*time*/ = std::numeric_limits<scalar>::quiet_NaN()) {}

    // THE FILE'S `value` UNTIL THE FIRST UPDATE, for a class whose evaluate() is OpenFOAM's updateCoeffs. OpenFOAM's
    // dictionary constructor of such a condition reads the `value` entry when there is one and evaluates only when there
    // is none (uniformNormalFixedValueFvPatchVectorField.C:60-63, rotatingWallVelocityFvPatchVectorField.C:63-67,
    // MappedFile through timeVaryingMappedFixedValueFvPatchField.C), and nothing evaluates a field as it is read
    // (GeometricField.C:500-535, readFields :53-73): createPhi's fvc::flux(U) and turbulence->validate()'s fvc::grad(U)
    // read the file's value, and the condition's own value replaces it at the first fvMatrix constructed on the field
    // (fvMatrix.C:396). A driver that has evaluated the field calls startFromValue() on every patch to put the file's
    // value back, builds its device boundary from that, and hands firstUpdateValues() to the device at the first
    // assembly (DeviceSimpleSolver::applyMappedStart). A class that keeps no file value, or has none, does nothing.
    virtual void startFromValue() {}
    virtual bool startPending() const { return false; }
    // the values the first update gives, while the file's value stands; the current value otherwise
    virtual const std::vector<T>& firstUpdateValues() const { return value_; }
    // A pending start whose first update moves the COEFFICIENTS and leaves the file's value standing until the field's
    // first evaluate: OpenFOAM's uniformFixedGradient and uniformMixed with a `value`. Their dictionary constructors bypass
    // the base class's (uniformFixedGradientFvPatchField.C:66 takes fixedGradientFvPatchField(p, iF), gradient_ zero at
    // fixedGradientFvPatchField.C:68-76; uniformMixedFvPatchField.C:70 takes mixedFvPatchField(p, iF, Foam::zero),
    // refValue, refGrad and valueFraction zero at mixedFvPatchField.C:97-110), read the value and evaluate only without one
    // (uniformFixedGradientFvPatchField.C:74-81, uniformMixedFvPatchField.C:111-118). updateCoeffs sets the coefficients
    // (uniformFixedGradientFvPatchField.C:131-151, uniformMixedFvPatchField.C:174-216) and does not touch the value, which
    // only evaluate() replaces (fixedGradientFvPatchField.C:182-195, mixedFvPatchField.C:232-250). So a driver that
    // honours this holds the value on the device past the first update, with the coefficients zero before it. A driver
    // that cannot must not call startFromValue (startMappedFromValue). Not firstUpdateValues: that is a fixed-value hook.
    virtual bool startHeldToEvaluate() const { return false; }
    // ...and whether startFromValue would start such a hold: the patch carries a `value` OpenFOAM keeps until the first
    // evaluate. For a driver that runs the hold on a field it does not hand over at an update (rhoSimpleFoam's T, through
    // the energy boundary), so it can start these patches and no other (startHeldFromValue)
    virtual bool keepsFileValue() const { return false; }

    // OF's turbulent inlets RECOMPUTE their refValue in updateCoeffs, from the patch fields as they stand
    // at that moment -- they do not carry the value the case file was written with:
    //   turbulentIntensityKineticEnergyInlet:      refValue = 1.5*intensity^2*magSqr(Up)
    //   turbulentMixingLengthDissipationRateInlet: refValue = (Cmu^0.75/mixingLength)*kp^1.5
    //   turbulentMixingLengthFrequencyInlet:       refValue = sqrt(kp)/(Cmu^0.25*mixingLength)
    // Any other patch does nothing here. `coeffDictCmu` is the turbulence model's coeffDict `Cmu` and
    // `coeffDictHasCmu` whether that dict carries one at all -- both inlets ask the MODEL first and fall
    // back to their own default only when it has no entry (see TurbulentInletPatchField).
    virtual void updateTurbulentInlet(
        const std::vector<vector>& /*Up*/,
        const std::vector<scalar>& /*kp*/,
        scalar                     /*coeffDictCmu*/,
        bool                       /*coeffDictHasCmu*/) {}

    // Laplacian/gradient matrix coupling: snGrad = gradientInternalCoeffs * phi_P
    // + gradientBoundaryCoeffs. Default (zeroGradient/empty/calculated) contributes nothing.
    virtual std::vector<T> gradientInternalCoeffs() const { return std::vector<T>(patch_.size, T{}); }
    virtual std::vector<T> gradientBoundaryCoeffs() const { return std::vector<T>(patch_.size, T{}); }

    // OF fvPatchField::snGrad() -- deltaCoeffs*(value - patchInternalField) on the base class
    // (fvPatchField.C), and a DIFFERENT expression on several derived ones, which is why this is a
    // virtual and not a formula at the call site.
    //
    // WHY IT CANNOT BE (value - patchInternalField)*deltaCoeffs EVERYWHERE. Those agree only while
    // `value` is the evaluate() of the coefficients the patch currently holds. OpenFOAM runs updateCoeffs
    // inside the fvMatrix constructor and evaluates only later, at the solve's correctBoundaryConditions,
    // so during an assembly a mixed patch holds a NEW valueFraction beside a value blended with the OLD
    // one -- and gaussGrad::correctBoundaryConditions (gaussGrad.C) asks for snGrad() right there,
    // mid-assembly. Rebuilt from OpenFOAM's own state, naca0012's freestreamVelocity inlet read a
    // boundary grad(U) 6.4e-04 out under the inline formula, the dev2 tensor with it, and fvc::div of
    // that tensor -- the explicit half of divDevRhoReff -- 3.0e-07 out, while the diagonal,
    // off-diagonals, internalCoeffs and boundaryCoeffs were all exact to 1e-15 (queue item 25).
    virtual std::vector<T> snGrad(const std::vector<T>& internal) const
    {
        const std::vector<T> pif = patchInternalField(internal);
        std::vector<T> r(static_cast<std::size_t>(patch_.size), T{});
        for (label i = 0; i < patch_.size; ++i)
            r[i] = patch_.deltaCoeffs[i] * (value_[i] - pif[i]);
        return r;
    }

protected:
    // snGrad rebuilt from the matrix coefficients, for the classes where OpenFOAM defines them to satisfy
    //     snGrad == gradientInternalCoeffs*patchInternalField + gradientBoundaryCoeffs
    // (mixed: gic = -vf*deltaCoeffs, gbc = vf*deltaCoeffs*refValue + (1-vf)*refGrad, so the sum is
    // mixedFvPatchField::snGrad's lerp exactly; directionMixed the same by construction). Reusing them
    // keeps ONE expression per class instead of a second copy free to drift from the one the laplacian is
    // gated on. NOT valid on the base/calculated family, whose coefficients are zero while their snGrad
    // is not -- hence a helper the classes opt into, not the default.
    std::vector<T> snGradFromCoeffs(const std::vector<T>& internal) const
    {
        const std::vector<T> pif = patchInternalField(internal);
        const std::vector<T> gic = gradientInternalCoeffs();
        const std::vector<T> gbc = gradientBoundaryCoeffs();
        std::vector<T> r(static_cast<std::size_t>(patch_.size), T{});
        for (label i = 0; i < patch_.size; ++i) r[i] = cmptMul(gic[i], pif[i]) + gbc[i];
        return r;
    }

public:

    // BC category for the on-device evaluator: 0 = extrapolated (zeroGradient/empty: value tracks the
    // internal cell, valueIC=1, gradIC=0); 1 = fixedValue (fixedValue/noSlip: value=ref, valueIC=0,
    // gradIC=-deltaCoeffs); 2 = calculated (value=ref but extrapolated coeffs).
    virtual int bcCategory() const { return 0; }
    // Is this an epsilonWallFunction? OpenFOAM's epsilon wall treatment keys on the BC TYPE, not on the
    // patch type: createAveragingWeights counts the adjacent faces whose epsilon field carries an
    // epsilonWallFunction, so a `wall` patch with a plain fixedValue or zeroGradient epsilon must NOT
    // contribute a wall constraint or an averaging weight. brae otherwise maps the type to zeroGradient
    // and would lose that distinction.
    virtual bool isTurbulenceWallFunction() const { return false; }
    // Is this nut patch a nutUSpaldingWallFunction? It reads as `calculated` to the matrix -- the value is
    // supplied, not derived from a gradient -- but a model's correctNut must NOT overwrite it with the
    // nut_ = f(nuTilda) field assignment: correctBoundaryConditions() lets the wall function recompute it
    // from Spalding's law, and for SpalartAllmaras (nuTilda fixedValue 0 at a wall) the assignment would
    // otherwise leave the wall with NO eddy viscosity at all.
    virtual bool isNutUSpalding() const { return false; }
    // nutUSpaldingWallFunction's Newton controls; any other patch asked for them is a caller's error
    virtual scalar nutUTolerance() const { throw std::logic_error("nutUTolerance: not a nutUSpaldingWallFunction patch"); }
    virtual label nutUMaxIter() const { throw std::logic_error("nutUMaxIter: not a nutUSpaldingWallFunction patch"); }
    // Is this nut patch a nutkRoughWallFunction? Its per-face Ks and Cs when it is, null otherwise: the
    // model's correctNut reads them, and the patch's own PREVIOUS value, to form the new wall nut.
    virtual const std::vector<scalar>* nutkRoughKs() const { return nullptr; }
    virtual const std::vector<scalar>* nutkRoughCs() const { return nullptr; }
    // Is this nut patch an atmNutkWallFunction? Its per-face z0 when it is, null otherwise, and its boundNut: the
    // kOmegaSST closures' correctNut reads them to form the wall nut (atmNutkWallFunctionFvPatchScalarField.C:44-103).
    virtual const std::vector<scalar>* atmNutkZ0() const { return nullptr; }
    virtual bool atmNutkBoundNut() const { return false; }
    // Is this nut patch a nutURoughWallFunction, atmNutWallFunction or atmNutUWallFunction? What its dictionary
    // constructor read when it is (NutWallLawSpec), null otherwise: the closures' correctNut reads it to form the wall nut.
    virtual const NutWallLawSpec* nutWallLaw() const { return nullptr; }
    // Is this nut patch a nutTabulatedWallFunction? Its uPlusTable's name when it is, null otherwise; and the table once a
    // driver whose closure evaluates it has attached one (null until then), which the closures' correctNut reads
    virtual const std::string* uPlusTableName() const { return nullptr; }
    virtual const NutTabulatedTable* nutTabulated() const { return nullptr; }
    // Is this k patch a kLowReWallFunction? Its own entries when it is, null otherwise: the closure sets the patch value
    // from them where kEqn is constructed (kLowReWallFunctionFvPatchScalarField.C:138-197).
    virtual const KLowReSpec* kLowReWall() const { return nullptr; }
    // Is this epsilon or omega patch an atmEpsilonWallFunction or atmOmegaWallFunction? Its per-face z0 when it is, null
    // otherwise: the wall treatment forms epsilon (omega) and G over y + z0 there (atmEpsilonWallFunctionFvPatchScalarField.C
    // :86-115, atmOmegaWallFunctionFvPatchScalarField.C:84-100).
    virtual const std::vector<scalar>* atmWallZ0() const { return nullptr; }
    // Is z0 on this atmospheric wall function's patch (any of the five) a table of time? The table when it is, null otherwise:
    // its per-face z0 above holds the value at the time the field was read, and the driver writes the value at the current
    // time into its device copy once a step (atmNutkWallFunctionFvPatchScalarField.C:71-72 evaluates z0_->value(t) at every
    // calcNut)
    virtual const Function1* atmZ0Time() const { return nullptr; }
    // The wall-function coefficients THIS patch carries (see WallFunctionCoeffs): set from the patch's
    // own dictionary by makePatchField, read by the model's wall treatment for the field it belongs to.
    const WallFunctionCoeffs& wallCoeffs() const { return wallCoeffs_; }
    // The NAME of the flux this condition's updateCoeffs looks up -- its `phi` entry, default "phi".
    // brae's conditions are TOLD their flux (updateFromFlux); this says which one the case asked for,
    // so a solver carrying more than one can hand over the right one or refuse the name.
    const std::string& fluxName() const { return fluxName_; }
    void setFluxName(const std::string& n) { fluxName_ = n; }
    void setWallCoeffs(const WallFunctionCoeffs& c) { wallCoeffs_ = c; }
    // The patch's REFERENCE value -- inletValue / outletValue / freestreamValue / refValue -- as opposed
    // to its current value(). For most BCs the two are the same object and this returns value(); the
    // read-and-hold family below overrides it. The device boundary builder needs the reference, because
    // that is what its mixed/inletOutlet evaluators blend TOWARDS; handing it value() only worked while
    // the two were kept identical, and stops working the moment a field carries the value OF wrote.
    virtual std::vector<T> refValues() const { return value_; }
    // wedge (axisymmetric constraint): the HALF-angle and FULL-angle rotation tensors, or null on every
    // other patch type. The device builder reads them to set the per-component valueFraction and to
    // recompute the rotated value each step.
    virtual const tensor* wedgeFaceT() const { return nullptr; }
    // A mixed patch whose valueFraction is the freestream family's flow-angle formula, recomputed at every updateCoeffs
    // (freestreamVelocityFvPatchVectorField.C:106, freestreamPressureFvPatchScalarField.C:119). A plain `mixed` keeps the
    // valueFraction its dictionary gave (mixedFvPatchField.C, updateCoeffs changes nothing)
    virtual bool freestreamValueFraction() const { return false; }
    // advective (AdvectivePatchField): a mixed patch whose refValue and valueFraction the driver rebuilds from the old-time
    // patch values and the flux at every updateCoeffs. A driver that does not is refused by name (frozen_bc_guard.cuh)
    virtual bool isAdvective() const { return false; }
    virtual const tensor* wedgeCellT() const { return nullptr; }
    // flowRateInletVelocity: the dict flow rate AS ONE NUMBER, for the drivers that take it once. A rate
    // that depends on time (a `coded` Function1) has no one number, and the patch refuses by name here --
    // the one place every such driver reads it -- rather than hand over a value it would then freeze.
    virtual scalar flowRateValue() const { return 0.0; }
    // ...and the rate OpenFOAM evaluates at every updateCoeffs, flowRate_->value(time), for the drivers
    // that carry the time (the rhoSimpleFoam OF-mirror arms). NaN time refuses on a time-dependent rate.
    virtual scalar flowRateAt(scalar /*time*/) const { return 0.0; }
    // OF uniformFixedValue::updateCoeffs on a patch whose uniformValue is an `expression` PatchFunction1
    // (uniformFixedValueFvPatchField.C updateCoeffs: operator==(refValueFunc_->value(t))): the expression
    // is evaluated over the registered fields AS THEY STAND and the result becomes the stored value. The
    // solver calls this where OpenFOAM's updateCoeffs runs -- for T, inside the energy conditions'
    // updateCoeffs (energy_boundary.cuh), once per iteration -- with the context standing in for the
    // object registry. A no-op on every other patch.
    virtual void updateFromPatchExpression(const PatchExprContext& /*ctx*/, scalar /*arg*/) {}
    // The expression itself: for the CUDA driver, which evaluates it on the host and pushes the result
    // to the device patch, and for the createFields refusal on fields whose updateCoeffs no brae step
    // reproduces. Null on every other patch.
    virtual const PatchExprFunction1* patchExpression() const { return nullptr; }
    // Is this a flowRateInletVelocity at all, and is its rate a MASS rate? bcCategory() answers neither:
    // it reports 9 for the mass form and a plain fixedValue 1 for the volumetric one, so a driver keying
    // on 9 builds no flow-rate mask for a volumetric inlet and never updates it -- measured on a
    // rhoSimpleFoam fixture as U 4.33e-03 against real OpenFOAM at iteration 1, with the inlet frozen at
    // 0/U's seed 50 where OpenFOAM computes 50.687834608. OpenFOAM recomputes BOTH forms every
    // updateCoeffs (flowRateInletVelocityFvPatchVectorField.C:201-237; the volumetric branch passes
    // one{} rather than skipping). The divisor is the only difference: gSum(rho*magSf) for a mass rate,
    // gSum(magSf) for a volumetric one.
    virtual bool isFlowRateInlet() const { return false; }
    virtual bool flowRateIsMass()  const { return true; }
    // OF's `rhoInlet`, default -VGREAT meaning "not given" (flowRateInletVelocityFvPatchVectorField.C:64).
    // It is the divisor ONLY where no rho field is registered -- i.e. on the incompressible solvers, where
    // updateCoeffs takes the .C:233 branch; with rho registered (rhoSimpleFoam) OpenFOAM ignores it, and
    // with neither it is a FatalError (.C:225-231).
    virtual scalar flowRateRhoInlet() const { return -1.0; }
    // Did the case file supply a `value`? OF's dict constructor keeps it when present and only evaluates
    // when absent (.C:93-97), so this says whether the patch is still carrying the file's seed.
    virtual bool flowRateHadValue() const { return false; }
    virtual const char* patchName() const { return ""; }
    // variableHeightFlowRateInletVelocity: a fixedValue the DRIVER refreshes where OpenFOAM's updateCoeffs
    // does, from the named phase field's STORED values on this patch. `alphaFieldName` is the `alpha` entry.
    virtual bool isVariableHeightFlowRateInlet() const { return false; }
    virtual const std::string& alphaFieldName() const { static const std::string none; return none; }
    virtual void updateFromAlphaPatch(const std::vector<scalar>&, scalar) {}
    // outletPhaseMeanVelocity: a mixed U condition whose updateCoeffs reads the phase field's STORED patch
    // values and U's own face CELLS at that instant (outletPhaseMeanVelocityFvPatchVectorField.C:130-163).
    // The driver calls it where OpenFOAM runs U's updateCoeffs; Sf and magSf are the mesh's whole arrays.
    virtual bool isOutletPhaseMeanVelocity() const { return false; }
    virtual void updatePhaseMean(
        const std::vector<scalar>&,
        const std::vector<T>&,
        const std::vector<vector>&,
        const std::vector<scalar>&)
    {
        throw std::runtime_error("brae: updatePhaseMean on a patch that is not an outletPhaseMeanVelocity.");
    }
    // variableHeightFlowRate: a mixed condition whose refValue follows the face CELL, so no loop that
    // uploads refValue once can carry it
    virtual bool isVariableHeightFlowRate() const { return false; }
    // DOES THIS CLASS'S updateCoeffs() END IN evaluate()? It decides whether the patch is still
    // `updated()` after a matrix assembly: fvMatrix's constructor runs updateCoeffs, which sets the flag,
    // and only an evaluate clears it. pressureInletOutletVelocity (and fixedNormalInletOutletVelocity,
    // fluxCorrectedVelocity) call directionMixed::evaluate() at the end of their updateCoeffs, so they
    // are never left updated; mixed, inletOutlet and the permeable wall are. See
    // PressureStepInput::uPatchesUpdatedAtEntry for what the flag then does to the first corrector.
    virtual bool updateCoeffsEvaluates() const { return false; }
    // The two permeable-wall conditions read the named phase field's STORED values on their own patch
    // at every updateCoeffs. brae's patches cannot look a field up: the driver hands the values over.
    virtual bool needsAlphaPatchValues() const { return false; }
    virtual void updateFromAlphaValues(const std::vector<scalar>&) {}
    // prghPermeableAlphaTotalPressure: refValue and valueFraction, which its updateSnGrad rebuilds from
    // rho, phi and U on the patch and gh at the face centres, just before it takes the gradient
    virtual bool isPrghPermeableAlphaTotalPressure() const { return false; }
    virtual void updatePermeableTotalPressure(
        const std::vector<scalar>&,
        const std::vector<scalar>&,
        const std::vector<vector>&,
        const std::vector<scalar>&) {}
    // prghPressure, prghTotalPressure, alphaFixedPressure and phaseHydrostaticPressure: the updateCoeffs the
    // fvMatrix constructor runs at every p_rgh assembly (fvMatrix.C:396), from rho's, phi's and U's patch values as
    // they stand there, g and ghRef. The driver calls it there.
    virtual bool isPrghPressureFamily() const { return false; }
    virtual void updatePrghPressure(
        const std::vector<scalar>&,
        const std::vector<scalar>&,
        const std::vector<vector>&,
        const vector&,
        scalar)
    {
        throw std::runtime_error("brae: updatePrghPressure on a patch that is not a p_rgh pressure condition.");
    }
    // interstitialInletVelocity: a fixedValue the driver refreshes where OpenFOAM's updateCoeffs runs, from the
    // named phase field's stored patch values (updateFromAlphaPatch, as variableHeightFlowRateInletVelocity's)
    virtual bool isInterstitialInletVelocity() const { return false; }

    // turbulentIntensityKineticEnergyInlet / turbulentMixingLengthDissipationRateInlet: which one, and
    // its coefficient (the intensity, or the mixing length). Exposed for the same reason
    // flowRateValue() is -- the DEVICE projection has to rebuild these per boundary face and cannot
    // reach into the patch object otherwise.
    //
    // Returning -1 rather than a valid kind on every other patch type matters: the device closure takes
    // these as MASKS, and a null mask is not "no such patch", it is silently no turbulent inlet at all
    // (see the note on KEpsilonInput). A caller that cannot tell the two apart cannot refuse.
    virtual int    turbulentInletKind() const { return -1; }
    virtual scalar turbulentInletCoefficient() const { return 0.0; }

    // symmetryPlane/symmetry needs PER-COMPONENT device categories for vectors (the wall-normal component
    // is reflected = fixedValue 0, the tangential components are zeroGradient). The device builder keys on
    // this flag + the face normal; scalars are plain zeroGradient so it is a no-op for them.
    virtual bool isSymmetry() const { return false; }
    // partialSlip and fixedNormalSlip (TransformSlipPatchField below), the two transform conditions that are
    // symmetry's projection plus a value: per face the slip fraction v, the reference R it pulls towards and the
    // normal speed un it imposes, value = (1 - v)*(I - nn).U_c + v*R + n*un. Null on every other patch (and on a
    // symmetry or slip, where v = un = 0), so the device's symmetry faces keep their own update untouched.
    virtual const std::vector<scalar>* slipFractionPtr() const { return nullptr; }
    virtual const std::vector<vector>* slipReferencePtr() const { return nullptr; }
    virtual const std::vector<scalar>* slipNormalSpeedPtr() const { return nullptr; }
    // fixedNormalInletOutletVelocity (FixedNormalInletOutletVelocityPatchField below): 1 with fixTangentialInflow false,
    // 2 with it true, 0 on every other patch. Its refValue, the normalVelocity's value, is slipReferencePtr().
    virtual int fixedNormalInletOutletMode() const { return 0; }

    // Convection/value matrix coupling: faceValue = valueInternalCoeffs * phi_P
    // + valueBoundaryCoeffs. Default (zeroGradient/empty/calculated) = (1, 0).
    virtual std::vector<T> valueInternalCoeffs() const { return std::vector<T>(patch_.size, tUniform<T>(1)); }
    virtual std::vector<T> valueBoundaryCoeffs() const { return std::vector<T>(patch_.size, T{}); }

    // Mixed (Robin) BC support for the device builder (bcCategory 5): the per-face valueFraction (null = not mixed)
    // and the freestream sign (true = velocity vf=0.5-0.5 U.n/|U|, false = pressure vf=0.5+0.5 U.n/|U|).
    virtual const std::vector<scalar>* valueFractionPtr() const { return nullptr; }
    // True where the dictionary constructor leaves valueFraction 1 on an inletOutlet-derived patch
    // (atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega}FvPatchField.C: `valueFraction() = 1`), whose snGrad() before the
    // first updateCoeffs is then (refValue - patchInternalField)*deltaCoeffs; inletOutlet's own is 0
    // (inletOutletFvPatchField.C:78-79), and so is that snGrad. The construction state, whatever updates followed.
    virtual bool constructedFullyFixed() const { return false; }
    virtual bool mixedVelocitySign() const { return true; }
    // fixedGradient's prescribed normal gradient; null for every other BC, so the device refGrad stays 0
    // and zeroGradient behaves exactly as before.
    virtual const std::vector<T>* refGradPtr() const { return nullptr; }
    // pressureInletOutletVelocity's `tangentialVelocity` as the case gave it, once a solver has claimed
    // it (null everywhere else): the device builder refuses a patch that carries one.
    virtual const std::vector<T>* tangentialVelocityPtr() const { return nullptr; }
    // ...and the refValue OpenFOAM makes from it at construction, which is what the inflow value blends
    virtual const std::vector<T>* tangentialRefPtr() const { return nullptr; }

    const std::vector<T>& value() const { return value_; }
    // THE STATE A MESH CHANGE HAS TO MAP, for a gate to compare against OpenFOAM's own. Empty where the
    // type does not carry it, which is how OpenFOAM's dump writes a patch whose isA<> test misses -- so
    // an empty list here and there means the same thing rather than hiding a missing comparison.
    virtual std::vector<T> mappedRefValues() const { return {}; }
    virtual std::vector<scalar> mappedValueFraction() const { return {}; }
    virtual std::vector<T> mappedGradient() const { return {}; }
    virtual std::vector<T> mappedP0() const { return {}; }
    // ...and the setters a GATE needs. Everything a case writes for these is `uniform`, so a comparison
    // of the mapped state against OpenFOAM's passes whatever the mapping does -- measured: the
    // fail-proofs on mixed's valueFraction and totalPressure's p0 were both GREEN until the gate wrote a
    // per-face pattern into both sides first. These exist for that, and do nothing where the type has no
    // such state.
    virtual void setMappedRefValues(const std::vector<T>&) {}
    virtual void setMappedValueFraction(const std::vector<scalar>&) {}
    virtual void setMappedGradient(const std::vector<T>&) {}
    virtual void setMappedP0(const std::vector<T>&) {}
    void setValue(const std::vector<T>& v) { value_ = v; }   // e.g. nutkWallFunction writing nut at walls

    // Replace the value the patch HOLDS, not merely the one it currently exposes. OF's operator==(...)
    // on a fixedValue or calculated patch replaces the stored value, so a later evaluate() reproduces it.
    // setValue writes value_ ALONE, and both families rebuild value_ from their stored copy on the next
    // evaluate() -- which silently reverted a corrected flowRateInletVelocity inlet to the `rhoInlet`
    // seed, at a measured 24% of the case's prescribed mass flow. Use this whenever the new value has to
    // survive an evaluateBoundary().
    virtual void setStoredValues(std::vector<T> v) { value_ = std::move(v); }
    // fvPatchField::operator== -- the VALUE assigned on any class, bypassing whatever setStoredValues means
    // for it (the reference on the mixed and extrapolated families). GeometricField::relax reaches every
    // patch this way (GeometricField.C:1420); the next evaluate() recomputes the value as OpenFOAM's does.
    virtual void assignValue(std::vector<T> v) { value_ = std::move(v); }
    // Coupled-patch neighbour (halo) values for the matrix; non-coupled patches return value().
    virtual const std::vector<T>& patchNeighbourField() const { return value_; }

    // THE OF-MIRROR COUPLING (FvPatch::coupled, see fv_patch.cuh). coupled() is OpenFOAM's: the patch
    // takes its face value from the cell on the other side, its matrix boundaryCoeffs are INTERFACE
    // coefficients and never a source, and every interpolation across it starts from the two cells.
    // patchNeighbourField(internal) is LIVE -- gathered from the field it is handed, not from the last
    // evaluate() -- because that is what OpenFOAM's is, and it is where a jump enters: a jump cyclic's
    // is the neighbour cell's value LESS the jump (jumpCyclicFvPatchField.C, patchNeighbourField).
    virtual bool coupled() const { return false; }
    virtual std::vector<T> patchNeighbourField(const std::vector<T>& /*internal*/) const
    {
        throw std::runtime_error(
            "brae: patchNeighbourField(internal) asked of patch '" + patch_.name + "', which is not coupled.");
    }
    // The jump this SIDE subtracts from the neighbour cell, already signed (the owner's jump on the
    // owner, its negative on the other side); null on a patch without one. The interface update of a
    // linear solve applies it only when it is handed the field itself (jumpCyclicFvPatchFields.C,
    // "only apply jump to original field").
    virtual const std::vector<T>* coupledJump() const { return nullptr; }
    // Store the OWNER's jump; the other side negates it as it takes it.
    virtual void setOwnerJump(const std::vector<T>& /*ownerJump*/) {}
    // porousBafflePressure: the OWNER's jump, rebuilt from the flux, the laminar viscosity and the
    // density on its own patch -- what its updateCoeffs computes and setJump stores. The driver hands
    // the result to both sides through setOwnerJump, because in OpenFOAM the other side reads the
    // owner's (fixedJumpFvPatchField::jump()).
    virtual bool isPorousBafflePressure() const { return false; }
    virtual std::vector<scalar> porousBaffleJump(
        const std::vector<scalar>& /*phip*/,
        const std::vector<scalar>& /*nup*/,
        const std::vector<scalar>& /*rhop*/) const
    {
        return {};
    }
    // fan: its jump curve (FanCurve), from which the driver computes the OWNER's jump at every pressure assembly and hands
    // the other side its negative; null on every other patch field
    virtual const FanCurve* fanCurve() const { return nullptr; }
    // fixedJump, uniformJump and porousBafflePressure on a patch the driver does not couple on the host (JumpCyclicSpec);
    // null on every other patch field
    virtual const JumpCyclicSpec* jumpSpec() const { return nullptr; }
    // swirlFanVelocity on U (SwirlFanSpec); null on every other patch field
    virtual const SwirlFanSpec* swirlFanSpec() const { return nullptr; }
    const FvPatch&        patch() const { return patch_; }

    std::vector<T> patchInternalField(const std::vector<T>& internal) const
    {
        std::vector<T> pif(patch_.size);
        for (label i = 0; i < patch_.size; ++i)
            pif[i] = internal[patch_.faceCells[i]];
        return pif;
    }

    // fvPatchField<Type>::autoMap (fvPatchField.C:244-300). What a patch field does when the mesh under
    // it changes: map every face that has a source, and fill the ones that do NOT from the patch's own
    // internal field -- a zero-gradient fill, which is what fvPatchMapper's -1 entries get.
    //
    // A PATCH THAT WAS EMPTY takes the internal field outright (:250-257), without consulting the
    // addressing at all.
    //
    // `internal` is the field's NEW cell values, already mapped: OpenFOAM maps the internal field first
    // (MapGeometricFields does the internal field, then the boundary), so patchInternalField here reads
    // the new mesh's values through the new patch's faceCells.
    //
    // EVERY OVERRIDE BELOW CALLS THIS FIRST and then maps its own per-face state, exactly as OpenFOAM's
    // do -- and the state is mapped by mapFieldThrough, NOT by this, because only the VALUE gets the
    // zero-gradient fill (mixedFvPatchField.C:180-190 against fvPatchField.C:244).
    // IS THIS TYPE'S autoMap WRITTEN? False in the base, and true only where the class has been read
    // against OpenFOAM's own autoMap and its per-face state mapped with it. A mesh change over a patch
    // field that answers false is REFUSED by name rather than run with a stale or short state vector --
    // which is the defect this project keeps finding, and the reason the base cannot just map `value_`
    // and hope: every brae patch field that reads a member vector in its evaluate() needs that vector
    // mapped too, and OpenFOAM's own class is the authority for which ones those are.
    virtual bool autoMapComplete() const { return false; }

    virtual void autoMap(
        const FvPatchFieldMapping& pm,
        const std::vector<T>&      internal)
    {
        if (value_.empty())
        {
            value_.assign(static_cast<std::size_t>(patch_.size), T{});
            if (patch_.size) value_ = patchInternalField(internal);
            return;
        }
        mapFieldThrough(value_, pm, T{});
        if (!pm.hasUnmapped()) return;
        const std::vector<T> pif = patchInternalField(internal);
        if (pm.direct)
        {
            for (std::size_t i = 0; i < pm.directAddressing.size() && i < value_.size(); ++i)
            {
                if (pm.directAddressing[i] < 0) value_[i] = pif[i];
            }
            return;
        }
        for (std::size_t i = 0; i < pm.addressing.size() && i < value_.size(); ++i)
        {
            if (pm.addressing[i].empty()) value_[i] = pif[i];
        }
    }

protected:
    const FvPatch& patch_;
    std::vector<T> value_;
    WallFunctionCoeffs wallCoeffs_;
    std::string fluxName_ = "phi";
};

// fixedValue: value is prescribed (uniform or per-face).
template <typename T>
class FixedValuePatchField : public fvPatchField<T>
{
public:
    FixedValuePatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals)
        : fvPatchField<T>(p), uniform_(uniform), uniformValue_(uval), values_(std::move(vals))
    {
        // A nonuniform patch whose list does not cover the patch used to read PAST the vector in
        // evaluate() -- found as a segfault when a fixture's fixedMean patch shipped no `value` entry.
        // OpenFOAM refuses the same file (fvPatchField reads "value" with readEntry, which fatals).
        if (!uniform_ && static_cast<label>(values_.size()) != p.size)
            throw std::runtime_error(
                "brae: patch '" + p.name + "' (fixedValue family) has " +
                std::to_string(values_.size()) + " values for " + std::to_string(p.size) +
                " faces -- the file's `value` entry is missing or short. OpenFOAM refuses this too.");
    }
    void evaluate(const std::vector<T>&) override
    {
        for (label i = 0; i < this->patch_.size; ++i)
            this->value_[i] = uniform_ ? uniformValue_ : values_[i];
    }
    void setStoredValues(std::vector<T> v) override
    {
        uniform_ = false;
        values_  = std::move(v);
        evaluate({});
    }
    bool fixesValue() const override { return true; }
    // the stored value again
    bool evaluateRepeats() const override { return true; }
    bool assignable() const override { return false; }   // OF fixedValueFvPatchField.H:169
    // OF fixedValueFvPatchField.H:202-204 -- operator= is declared and EMPTY
    bool ofAssignmentWritesValue() const override { return false; }
    int  bcCategory() const override { return 1; }

    std::vector<T> gradientInternalCoeffs() const override        // -deltaCoeffs
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = tUniform<T>(-this->patch_.deltaCoeffs[i]);
        return r;
    }
    std::vector<T> gradientBoundaryCoeffs() const override        // deltaCoeffs * refValue
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = (uniform_ ? uniformValue_ : values_[i]) * this->patch_.deltaCoeffs[i];
        return r;
    }
    std::vector<T> valueInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); } // 0
    std::vector<T> valueBoundaryCoeffs() const override            // the fixed value
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = uniform_ ? uniformValue_ : values_[i];
        return r;
    }
    // OpenFOAM's fixedValue needs no autoMap of its own -- its VALUE is the field. brae keeps the file's
    // per-face list apart from the evaluated value, so the list is mapped here too or evaluate() reads a
    // stale one.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        if (!uniform_) mapFieldThrough(values_, pm, T{});
    }

private:
    bool           uniform_;
    T              uniformValue_;
    std::vector<T> values_;
};

