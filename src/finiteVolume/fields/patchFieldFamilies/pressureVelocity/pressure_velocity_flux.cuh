// fv_patch_field.cuh, family pressureVelocity:
//     the pressure-driven velocity inlets (pressureInletVelocity and its relatives)
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// THE PRESSURE-DRIVEN VELOCITY INLETS: the velocity a face takes from the flux the pressure solve leaves there.
//   pressureInletVelocity                fixedValue n*phi/magSf (pressureInletVelocityFvPatchVectorField.C:105-137)
//   pressureInletUniformVelocity         that, then nf*gSum(Sf & U_b)/gSum(magSf)
//                                        (pressureInletUniformVelocityFvPatchVectorField.C:93-107)
//   pressureDirectedInletVelocity        fixedValue inletDir*phi/((n & inletDir)*magSf)
//                                        (pressureDirectedInletVelocityFvPatchVectorField.C:138-164)
//   pressureDirectedInletOutletVelocity  mixed: refValue as the directed inlet's, valueFraction neg(phi)
//                                        (pressureDirectedInletOutletVelocityFvPatchVectorField.C:146-182)
//   pressureNormalInletOutletVelocity    mixed: refValue n*phi/magSf, valueFraction neg(phi)
//                                        (pressureNormalInletOutletVelocityFvPatchVectorField.C:112-148)
// with phi/(rho_b*...) under a mass flux. Every one is assignable (their .H:155, :137, :168, :169, :164), so
// constrainHbyA leaves HbyA's own extrapolated value on its faces (constrainHbyA.C:56-69). The two fixedValue kinds
// are carried as a mixed field whose valueFraction is 1, which gives fixedValue's four coefficients. The dictionary
// constructors read `value` MUST_READ; the inlet-outlet pair start from refValue = value, valueFraction 0
// (pressureDirectedInletOutletVelocityFvPatchVectorField.C:74-89, pressureNormalInletOutletVelocityFvPatchVectorField.C:
// 72-91), the fixedValue kinds from the value itself.
// The host side runs updateCoeffs when it is told the flux (updateFromFlux), as interFoam tells it: a volumetric flux.
// The SIMPLE-family device driver runs the same update on the device (DeviceSimpleSolver::updatePressureFluxU).
enum class PressureFluxKind : int
{
    Inlet = 1,
    InletUniform = 2,
    Directed = 3,
    DirectedInletOutlet = 4,
    NormalInletOutlet = 5
};

class PressureFluxVelocityPatchField : public MixedPatchField<vector>
{
public:
    // OpenFOAM's members are two words and, for the directed pair, inletDir_, which its mapping constructor maps
    // (pressureDirectedInletVelocityFvPatchVectorField.C:64); its updateCoeffs looks phi up every call
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<vector>& internal) override
    {
        MixedPatchField<vector>::autoMap(pm, internal);
        mapFieldThrough(phi_, pm, scalar(0));
        if (!dir_.empty()) mapFieldThrough(dir_, pm, vector{0, 0, 0});
    }

    // every one overrides operator= (pressureInletVelocityFvPatchVectorField.C:150-156 and the others' own), so an
    // assignment writes the patch's value; its updateCoeffs replaces it at the next evaluate
    bool ofAssignmentWritesValue() const override { return true; }
    PressureFluxVelocityPatchField(
        const FvPatch& p,
        PressureFluxKind kind,
        std::vector<vector> direction,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p, /*uniform=*/false, vector{0, 0, 0}, readValue,
                                  /*velocitySign=*/true, /*freestream=*/false, readValue),
          kind_(kind),
          dir_(std::move(direction))
    {
        const bool io = kind == PressureFluxKind::DirectedInletOutlet || kind == PressureFluxKind::NormalInletOutlet;
        this->vf_.assign(static_cast<std::size_t>(p.size), io ? scalar(0) : scalar(1));
    }
    bool assignable() const override { return true; }
    PressureFluxKind kind() const { return kind_; }

    // the three fixedValue kinds' operator=, which the evaluate of a still-updated() patch leaves in place:
    //   pressureInletVelocity          n*(n & pvf)        (pressureInletVelocityFvPatchVectorField.C:152-158)
    //   pressureInletUniformVelocity   nf*gSum(Sf & pvf)/gSum(magSf)
    //                                                     (pressureInletUniformVelocityFvPatchVectorField.C:109-115)
    //   pressureDirectedInletVelocity  inletDir*(inletDir & pvf)
    //                                                     (pressureDirectedInletVelocityFvPatchVectorField.C:188-194)
    // The inlet-outlet pair are mixed: their evaluate re-forms the value, so the assignment is lost there. MEASURED on
    // the bc_rows interFoam fixture (momentumPredictor no, the top open to the atmosphere): with the assignment dropped
    // U on the top 6.6e-03 from OpenFOAM (pressureInletVelocity) and U 1.2e-05 (pressureInletUniformVelocity), with it
    // 3.2e-10 and 1.0e-10 (Arrhenius 6716068, 6716067).
    // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_ASSIGN_DROPPED=1: the assignment dropped, the assembly's value kept
    void assignFromCellsWhileUpdated(const std::vector<vector>& pif) override
    {
        static const bool dropped = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_ASSIGN_DROPPED") != nullptr;
        const bool io = kind_ == PressureFluxKind::DirectedInletOutlet || kind_ == PressureFluxKind::NormalInletOutlet;
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (dropped || io || pif.size() != n)
        {
            return;
        }
        std::vector<vector> v(n, vector{0, 0, 0});
        if (kind_ == PressureFluxKind::InletUniform)
        {
            scalar flux = 0;
            scalar area = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const label f = static_cast<label>(i);
                const vector Sf = this->patch_.nf[f]*this->patch_.magSf[f];
                flux += Sf.x*pif[i].x + Sf.y*pif[i].y + Sf.z*pif[i].z;
                area += this->patch_.magSf[f];
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                v[i] = (this->patch_.nf[static_cast<label>(i)]*flux)/area;
            }
        }
        else
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                const vector a = kind_ == PressureFluxKind::Directed ? dir_[i] : this->patch_.nf[static_cast<label>(i)];
                v[i] = a*(a.x*pif[i].x + a.y*pif[i].y + a.z*pif[i].z);
            }
        }
        // valueFraction 1: the evaluate that follows leaves refValue, which is now the assigned value
        this->value_ = v;
        this->setRefValues(std::move(v));
    }
    // inletDirection per face, for the directed pair (empty for the others)
    const std::vector<vector>& direction() const { return dir_; }

    // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN=1: never rebuilt, the dictionary's state for the whole run (the same
    // control the device driver's update takes)
    void updateFromFlux(const std::vector<scalar>& phip) override
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        phi_ = phip;
        rebuild();
    }

private:
    void rebuild()
    {
        const std::size_t n = static_cast<std::size_t>(this->patch_.size);
        if (phi_.size() < n) return;
        const bool directed = kind_ == PressureFluxKind::Directed || kind_ == PressureFluxKind::DirectedInletOutlet;
        const bool io = kind_ == PressureFluxKind::DirectedInletOutlet || kind_ == PressureFluxKind::NormalInletOutlet;
        std::vector<vector> ref(n, vector{0, 0, 0});
        std::vector<scalar> vf(n, scalar(1));
        for (std::size_t i = 0; i < n; ++i)
        {
            const label f = static_cast<label>(i);
            const vector nf = this->patch_.nf[f];
            if (directed)
            {
                const vector d = dir_[i];
                const scalar ndmagS = (nf.x*d.x + nf.y*d.y + nf.z*d.z)*this->patch_.magSf[f];
                ref[i] = (d*phi_[i])/ndmagS;
            }
            else
            {
                ref[i] = (nf*phi_[i])/this->patch_.magSf[f];
            }
            if (io)
            {
                vf[i] = (phi_[i] < scalar(0)) ? scalar(1) : scalar(0);
            }
        }
        // the patch's mean normal velocity on every face, nf*gSum(Sf & U_b)/gSum(magSf). Sf is nf*magSf here: the host
        // patch keeps no Sf, and the product differs from the mesh's Sf in the last bit
        if (kind_ == PressureFluxKind::InletUniform)
        {
            scalar flux = 0;
            scalar area = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const label f = static_cast<label>(i);
                const vector Sf = this->patch_.nf[f]*this->patch_.magSf[f];
                flux += Sf.x*ref[i].x + Sf.y*ref[i].y + Sf.z*ref[i].z;
                area += this->patch_.magSf[f];
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                ref[i] = (this->patch_.nf[static_cast<label>(i)]*flux)/area;
            }
        }
        // THE THREE fixedValue KINDS MOVE THEIR STORED VALUE HERE: their updateCoeffs ends in operator==
        // (pressureInletVelocityFvPatchVectorField.C:119, pressureInletUniformVelocityFvPatchVectorField.C:103,
        // pressureDirectedInletVelocityFvPatchVectorField.C:151), so the value fvc::grad(U) reads after the momentum
        // assembly is already the new flux's, where a mixed condition's stored value waits for the evaluate. MEASURED
        // on the bc_rows interFoam fixture (the top open to the atmosphere), pressureInletVelocity: U 4.5e-06 from
        // OpenFOAM with the value moved at the evaluate only, 3.2e-10 with it moved here (Arrhenius 6716068, 6716067).
        // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_VALUE_AT_EVALUATE=1: the stored value moves at the evaluate only
        static const bool atEvaluate = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_VALUE_AT_EVALUATE") != nullptr;
        if (!io && !atEvaluate)
        {
            this->value_ = ref;
        }
        this->setRefValues(std::move(ref));
        this->setValueFraction(std::move(vf));
    }

    PressureFluxKind kind_;
    std::vector<vector> dir_;
    std::vector<scalar> phi_;
};

