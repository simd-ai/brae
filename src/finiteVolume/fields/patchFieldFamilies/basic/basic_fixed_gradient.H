// fv_patch_field.cuh, family basic:
//     fixedGradient
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// fixedGradient: the normal gradient is prescribed, the value follows.
//     value = patchInternalField + gradient/deltaCoeffs        (fixedGradientFvPatchField.C:191)
// In the matrix it is EXACTLY zeroGradient plus a source: valueInternalCoeffs 1 and
// gradientInternalCoeffs 0 are the same as zeroGradient's, and only the boundary coefficients pick up the
// gradient (valueBoundaryCoeffs = g/deltaCoeffs, gradientBoundaryCoeffs = g -- .C:205,216,224,232). That is
// why the device side carries a per-face refGrad that is simply ZERO for zeroGradient: one code path, and
// every existing zeroGradient patch keeps its exact behaviour.
template <typename T>
class FixedGradientPatchField : public fvPatchField<T>
{
public:
    FixedGradientPatchField(const FvPatch& p, bool uniform, const T& g, const std::vector<T>& gs)
        : fvPatchField<T>(p), uniform_(uniform), gUniform_(g), gValues_(gs)
    {
        grad_.assign(static_cast<std::size_t>(p.size), T{});
        for (label i = 0; i < p.size; ++i)
            grad_[static_cast<std::size_t>(i)] =
                uniform_ ? gUniform_
                         : (static_cast<std::size_t>(i) < gValues_.size() ? gValues_[static_cast<std::size_t>(i)] : T{});
    }
    void evaluate(const std::vector<T>& internal) override
    {
        const std::vector<T> pif = this->patchInternalField(internal);
        this->value_.resize(pif.size());
        for (std::size_t i = 0; i < pif.size(); ++i)
            this->value_[i] = pif[i] + grad_[i] / this->patch_.deltaCoeffs[i];
        // the evaluate has replaced the file's value (startFromValue)
        startPending_ = false;
    }
    // uniformFixedGradient's `value` (finishGenericEntry gives the entry fixedGradient's type; the factory hands the value
    // over only under that genericType): the file's value until U's or p's first evaluate, the gradient zero until the
    // first update (fvPatchField::startHeldToEvaluate). MEASURED on the bc_rows channel (uniformGradient 100 on p's inlet,
    // value 0): simpleFoam p 1.588e-02 from OpenFOAM at step 20 with the evaluated value from the start, and OpenFOAM's own
    // plain fixedGradient on the same entries 4.9e-12 from that brae run (Arrhenius 6712045, a local v2412 run); held,
    // 3.0e-12 (6715969). CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the evaluated value from the start, as before
    // (1.588e-02 again, 6715593).
    void setStartValue(std::vector<T> v)
    {
        startValue_ = std::move(v);
    }
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        this->value_ = startValue_;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    bool startHeldToEvaluate() const override { return startPending_; }
    bool keepsFileValue() const override { return startValue_.size() == static_cast<std::size_t>(this->patch_.size); }
    bool fixesValue() const override { return false; }          // the VALUE is not fixed; the gradient is
    // cell + gradient/delta: repeats while nothing moves the gradient (a contact angle answers for itself)
    bool evaluateRepeats() const override { return true; }
    // OF fixedGradientFvPatchField::snGrad() returns gradient_ (its .H) -- the prescribed gradient, not
    // one re-derived from a value that may predate the last time the solver set it. fixedFluxPressure
    // derives from this and has its gradient overwritten by constrainPressure every assembly.
    std::vector<T> snGrad(const std::vector<T>&) const override { return grad_; }
    const std::vector<T>* refGradPtr() const override { return &grad_; }

    // THE BOUNDARY COEFFICIENTS, which this class described and did not implement. The comment above has
    // named them since it was written -- valueBoundaryCoeffs = g/deltaCoeffs, gradientBoundaryCoeffs = g,
    // citing fixedGradientFvPatchField.C -- while the class overrode only evaluate(), fixesValue() and
    // refGradPtr(), so both fell through to the BASE, which returns zeros and documents itself as
    // "Default (zeroGradient/empty/calculated) contributes nothing".
    //
    // The consequence was that on the HOST every fixedGradient patch was discretised as zeroGradient:
    // fvm::laplacian and fvc::snGrad build their patch contribution from exactly these two, so a
    // prescribed gradient reached the matrix nowhere. The DEVICE path has carried it correctly all along
    // through DeviceBoundary::refGrad and is gated against OpenFOAM at 1.3e-15
    // (validation/bc_vs_openfoam.sh), so the two lineages disagreed on the same boundary condition.
    //
    // OF: fixedGradientFvPatchField.C:216 and :232.
    std::vector<T> valueBoundaryCoeffs() const override
    {
        std::vector<T> v(static_cast<std::size_t>(this->patch_.size));
        for (label i = 0; i < this->patch_.size; ++i)
            v[static_cast<std::size_t>(i)] =
                grad_[static_cast<std::size_t>(i)] / this->patch_.deltaCoeffs[i];
        return v;
    }
    std::vector<T> gradientBoundaryCoeffs() const override { return grad_; }

    // OF writes `gradient() = ...` directly on the patch. gradientEnergy does it every updateCoeffs
    // (gradientEnergyFvPatchScalarField.C:111-116), rebuilding he's prescribed gradient from T's snGrad
    // and the CURRENT Cpv, so the energy boundary needs a public setter and not only
    // fixedFluxPressure's updateSnGrad(), which is gated behind updateableSnGrad().
    void setGradient(std::vector<T> g) { grad_ = std::move(g); }

protected:
    std::vector<T> grad_;   // writable by fixedFluxPressure's updateSnGrad

    // fixedGradientFvPatchField::autoMap (:106-113) maps the base and then `gradient_`. brae holds the
    // gradient twice -- the live one and the file's -- and both are read by evaluate().
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        mapFieldThrough(grad_, pm, T{});
        if (!gValues_.empty()) mapFieldThrough(gValues_, pm, T{});
    }

    std::vector<T> mappedGradient() const override { return grad_; }

    void setMappedGradient(const std::vector<T>& v) override { grad_ = v; gValues_ = v; }

private:
    bool uniform_;
    T gUniform_;
    std::vector<T> gValues_;
    std::vector<T> startValue_;   // uniformFixedGradient's `value`, empty otherwise
    bool startPending_ = false;
};

// fixedFluxPressure (OF fixedFluxPressureFvPatchScalarField): a fixedGradient p whose gradient the
// SOLVER sets every pressure assembly -- constrainPressure.C:60-77 computes
//     snGrad = (phiHbyA_b - rho_b*MRF.relative(Sf_b & U_b)) / (magSf_b * rhorAU_b)
// and hands it to updateSnGrad; the BC itself carries no formula. A driver that builds it and never
// calls updateSnGrad runs a stale (usually zero) gradient under this name, which OpenFOAM makes a
// FatalError ("updateSnGrad MUST be called before updateCoeffs()",
// fixedFluxPressureFvPatchScalarField.C:150-163) -- and so does this class, at coefficient time.
// It replaced a silent factory mapping to zeroGradient that the OF-mirror envelopes had to refuse
// around by substring. evaluate() stays unguarded on purpose: OF evaluates the construction-time
// gradient (the file's, or zero) before any solve, and so must brae's evaluateBoundary passes.
