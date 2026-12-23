// fv_patch_field.cuh, family turbulentInlets:
//     turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet on a vector
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// turbulentDigitalFilterInlet on a velocity (turbulentDigitalFilterInletFvPatchField.C): a fixedValue holding the value
// read until its first updateCoeffs, which initialises the generator (the box, its AMI) and then, at each new time index,
// replaces the value with the generator's (cpu::dfm::Generator). The driver calls it at the momentum assembly, where
// OpenFOAM's U boundary updates first in a step: DeviceSimpleSolver (pimpleFoam, simpleFoam, rhoSimpleFoam's default path),
// interFoam's loops and rhoCentralFoam's CUDA arm (TurbulentInletDraws); any other driver refuses it (frozen_bc_guard.cuh).
class TurbulentDigitalFilterInletPatchField : public FixedValuePatchField<vector>
{
public:
    TurbulentDigitalFilterInletPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        std::shared_ptr<cpu::dfm::Generator> generator)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          generator_(std::move(generator))
    {
    }
    const std::shared_ptr<cpu::dfm::Generator>& generator() const
    {
        return generator_;
    }
    // the generator's box and its AMI belong to the patch as it is; a topological change is refused rather than run on
    // them (OpenFOAM's autoMap maps mean and R and keeps the box)
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    std::shared_ptr<cpu::dfm::Generator> generator_;
};

// turbulentDFSEMInlet (turbulentDFSEMInletFvPatchVectorField.C): a fixedValue holding the value read until its first
// updateCoeffs, which seeds the eddies (cpu::dfsem::Generator); each new time index then convects them and replaces the value.
// Driven where the digital-filter inlet is, at the same point; refused elsewhere (frozen_bc_guard.cuh).
class TurbulentDFSEMInletPatchField : public FixedValuePatchField<vector>
{
public:
    TurbulentDFSEMInletPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        std::shared_ptr<cpu::dfsem::Generator> generator)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          generator_(std::move(generator))
    {
    }
    const std::shared_ptr<cpu::dfsem::Generator>& generator() const
    {
        return generator_;
    }
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    std::shared_ptr<cpu::dfsem::Generator> generator_;
};

// turbulentInlet on a vector field (turbulentInletFvPatchField.C; named apart from TurbulentInletPatchField, brae's class for
// the RAS intensity and mixing-length inlets): a fixedValue whose updateCoeffs, once a time index, blends
// the value it holds towards referenceField plus a random fluctuation (cpu::turbulentInlet::State). Driven where the DFSEM
// inlet is, at the same point; refused elsewhere (frozen_bc_guard.cuh).
class TurbulentFluctuationInletPatchField : public FixedValuePatchField<vector>
{
public:
    TurbulentFluctuationInletPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        std::shared_ptr<cpu::turbulentInlet::State> state)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          state_(std::move(state))
    {
    }
    const std::shared_ptr<cpu::turbulentInlet::State>& state() const
    {
        return state_;
    }
    // the mapping constructor maps referenceField_ (.C:84-112): a refinement would have to as well
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    std::shared_ptr<cpu::turbulentInlet::State> state_;
};

