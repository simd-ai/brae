// fv_patch_field.cuh, family pressureVelocity:
//     pressureInletOutletParSlipVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// pressureInletOutletParSlipVelocity (unit U12): a mixed condition that lets the flow in with the cell's tangential
// velocity and the flux's normal one, and lets it out at zero gradient. Its updateCoeffs (.C:117-156) sets
//     refValue      = (I - nn) & pif + n*phi/magSf        (n*phi/(rho*magSf) under a mass flux)
//     valueFraction = neg(phi)
// and does NOT evaluate: the stored value moves at the next evaluate, which blends with that refValue whatever the cells
// have become since. The dictionary constructor reads `value` MUST_READ, and starts refValue at it and valueFraction at
// 0 (.C:83-86); assignment is fvPatchField's own (.C:172-178), and the patch is assignable (.H:165). Only the device
// drivers of simpleFoam, pimpleFoam and rhoSimpleFoam carry the update (DeviceSimpleSolver::updatePermeableU), from U's
// cells at the instant OpenFOAM's updateCoeffs reads them; the host classes' updateFromFlux has no cells to read and
// refuses by name.
class PressureInletOutletParSlipVelocityPatchField : public MixedPatchField<vector>
{
public:
    PressureInletOutletParSlipVelocityPatchField(
        const FvPatch& p,
        std::vector<vector> readValue)
        : MixedPatchField<vector>(p,
                                  /*uniform=*/false,
                                  vector{0, 0, 0},
                                  readValue,
                                  /*velocitySign=*/true,
                                  /*freestream=*/false,
                                  readValue)
    {
        this->vf_.assign(static_cast<std::size_t>(p.size), scalar(0));
    }
    bool assignable() const override
    {
        return true;
    }
    bool ofAssignmentWritesValue() const override
    {
        return true;
    }
    void updateFromFlux(const std::vector<scalar>&) override
    {
        throw std::runtime_error(
            "brae: patch " + this->patch_.name + " is pressureInletOutletParSlipVelocity, whose update reads U's cells "
            "(.C:130-131), which this path does not hand it; only the device drivers of simpleFoam, pimpleFoam and "
            "rhoSimpleFoam carry it.");
    }
};

