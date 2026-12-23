// fv_patch_field.cuh, family jump:
//     porousBafflePressure, fan and the jump cyclics, their placeholders, swirlFanVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// porousBafflePressure (OF porousBafflePressureFvPatchField, a fixedJump cyclic): the pressure drop of a
// porous baffle of zero thickness, Darcy-Forchheimer in the velocity NORMAL to it
// (porousBafflePressureFvPatchField.C:125-189):
//     Un   = phi_p/magSf                  (and gAverage(Un) on every face under `uniformJump`)
//     jump = -sign(Un)*(D*nu_p + I*0.5*|Un|)*|Un|*length
//     jump *= rho_p                       when the field has the dimensions of PRESSURE, as p_rgh has
// nu_p is the turbulence model's LAMINAR nu on the patch and rho_p the field named `rho`; both are the
// stored patch values of a cyclic, the two cells' interpolated. sign() is OpenFOAM's: +1 at zero. Only
// the OWNER side computes it (fixedJump::setJump is a no-op on the other), so this class returns the
// jump and the driver stores it on both sides.
class PorousBafflePressurePatchField : public CoupledCyclicPatchField<scalar>
{
public:
    PorousBafflePressurePatchField(
        const FvPatch& p,
        scalar D,
        scalar I,
        scalar length,
        bool uniformJump,
        const std::vector<scalar>& readJump)
        : CoupledCyclicPatchField<scalar>(p),
          D_(D),
          I_(I),
          length_(length),
          uniformJump_(uniformJump)
    {
        // the file's `jump`, which stands until the first pressure assembly replaces it. Each side
        // starts from its own entry; buildInterFields then gives the other side the owner's.
        this->setOwnerJump(readJump);
    }

    bool isPorousBafflePressure() const override { return true; }
    // FALSE inherited from CoupledCyclicPatchField, deliberately: the blocker is that base's coupling, not
    // this class's own state. D_/I_/length_/uniformJump_ are per-patch dictionary numbers and jump_ is the
    // base's, so there would be nothing extra to map even once a cyclic can be mapped at all.
    bool autoMapComplete() const override { return false; }

    std::vector<scalar> porousBaffleJump(
        const std::vector<scalar>& phip,
        const std::vector<scalar>& nup,
        const std::vector<scalar>& rhop) const override
    {
        const FvPatch& p = this->patch_;
        const std::size_t n = static_cast<std::size_t>(p.size);
        if (phip.size() < n || nup.size() < n || rhop.size() < n)
        {
            throw std::runtime_error(
                "brae: porousBafflePressure on patch '" + p.name + "' needs phi, the laminar nu and rho on "
                "every face of the patch; it was handed fewer.");
        }
        std::vector<scalar> Un(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            Un[i] = phip[i]/p.magSf[i];
        }
        // CONTROL BRAE_CONTROL_POROUS_JUMP_PER_FACE=1: uniformJump left out, each face's jump from its own Un (unit VTP)
        static const bool perFace = std::getenv("BRAE_CONTROL_POROUS_JUMP_PER_FACE") != nullptr;
        if (uniformJump_ && n > 0 && !perFace)
        {
            scalar sum = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                sum += Un[i];
            }
            const scalar avg = sum/static_cast<scalar>(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                Un[i] = avg;
            }
        }
        std::vector<scalar> jump(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const scalar magUn = std::fabs(Un[i]);
            const scalar sgn = (Un[i] >= scalar(0)) ? scalar(1) : scalar(-1);
            jump[i] = -sgn*(D_*nup[i] + I_*scalar(0.5)*magUn)*magUn*length_;
            jump[i] = jump[i]*rhop[i];
        }
        return jump;
    }

private:
    scalar D_;
    scalar I_;
    scalar length_;
    bool uniformJump_;
};

// fan on a COUPLED patch (a driver that called attachCyclicCoupling): the coupled cyclic, carrying its curve (FanCurve).
// No such driver maintains a fan's jump, and each refuses one at its read site (refuseFrozenPerStepBC).
class FanPatchField : public CoupledCyclicPatchField<scalar>
{
public:
    FanPatchField(
        const FvPatch& p,
        FanCurve curve)
        : CoupledCyclicPatchField<scalar>(p),
          curve_(std::move(curve))
    {
        this->setOwnerJump(std::vector<scalar>(static_cast<std::size_t>(p.size), scalar(0)));
    }

    const FanCurve* fanCurve() const override { return &curve_; }
    // FALSE, as porousBafflePressure's: the blocker is the coupled base's map, not this class's state
    bool autoMapComplete() const override { return false; }

    // the step's time, which mode nonDimensional reads rpm and dm at (setPressureFamilyClock)
    void setFanTime(scalar t)
    {
        curve_.setTime(t);
    }

private:
    FanCurve curve_;
};

// fixedJump or uniformJump on a pair the driver couples on the host (interFoam's): the base's jump_, from the owner's `jump`
// for fixedJump (MUST_READ, fixedJumpFvPatchField.C:83-88), zero for uniformJump until the first pressure assembly sets it
// from the table at the step's time (uniformJumpFvPatchField.C:111-125; setPressureFamilyClock gives the time, the driver's
// pressure assembly calls uniformJumpNow and stores the owner's jump on both sides, as it does porousBafflePressure's)
class JumpCyclicPatchField : public CoupledCyclicPatchField<scalar>
{
public:
    JumpCyclicPatchField(
        const FvPatch& p,
        JumpCyclicSpec spec)
        : CoupledCyclicPatchField<scalar>(p),
          spec_(std::move(spec))
    {
        const std::size_t n = static_cast<std::size_t>(p.size);
        // a cyclicAMI's other side reads no entry and holds zero of its own size until the owner's jump is handed across
        // (the driver's setOwnerJump); interpolating its own zeros through the AMI would read the owner's face count
        if (!p.owner && !p.amiOffsets.empty())
        {
            this->jump_.assign(n, scalar(0));
            return;
        }
        this->setOwnerJump(spec_.hasJump && !jumpIgnored() ? spec_.fileJump : std::vector<scalar>(n, scalar(0)));
    }

    const JumpCyclicSpec* jumpSpec() const override { return &spec_; }
    // FALSE, as porousBafflePressure's: the blocker is the coupled base's map, not this class's state
    bool autoMapComplete() const override { return false; }

    void setJumpTime(scalar t)
    {
        time_ = t;
        timeSet_ = true;
    }

    // uniformJump's updateCoeffs on the owner: jumpTable at the time the driver gave.
    // CONTROL BRAE_CONTROL_UNIFORM_JUMP_FROZEN=1: the table at the first update's time, held
    std::vector<scalar> uniformJumpNow()
    {
        if (!timeSet_)
        {
            throw std::runtime_error("brae: uniformJump on patch '" + this->patch_.name + "' was updated before the "
                                     "driver gave it the step's time (setPressureFamilyClock).");
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_UNIFORM_JUMP_FROZEN") != nullptr;
        if (!firstSet_)
        {
            firstTime_ = time_;
            firstSet_ = true;
        }
        const scalar v = jumpIgnored() ? scalar(0) : spec_.table.value(frozen ? firstTime_ : time_);
        return std::vector<scalar>(static_cast<std::size_t>(this->patch_.size), v);
    }

    // CONTROL BRAE_CONTROL_JUMP_IGNORED=1: no jump on the pair, the plain cyclic (the bc rows' fail-proof)
    static bool jumpIgnored()
    {
        static const bool ignored = std::getenv("BRAE_CONTROL_JUMP_IGNORED") != nullptr;
        return ignored;
    }

private:
    JumpCyclicSpec spec_;
    scalar time_ = 0;
    bool timeSet_ = false;
    scalar firstTime_ = 0;
    bool firstSet_ = false;
};

// uniformJump's updateCoeffs on every host-coupled pair at a pressure assembly (fvMatrix's constructor runs it,
// fvMatrix.C:396): the owner's jump from its table, the other side the owner's, as the drivers store porousBafflePressure's
template <typename PatchList>
inline void updateUniformJumps(
    PatchList& boundary,
    const std::vector<FvPatch>& patches)
{
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        auto* jp = dynamic_cast<JumpCyclicPatchField*>(boundary[pi].get());
        if (!jp || !patches[pi].owner || jp->jumpSpec()->kind != JumpCyclicSpec::Kind::Uniform)
        {
            continue;
        }
        const std::vector<scalar> jump = jp->uniformJumpNow();
        boundary[pi]->setOwnerJump(jump);
        boundary[static_cast<std::size_t>(patches[pi].nbrPatch)]->setOwnerJump(jump);
    }
}

// fan on a patch the driver does NOT couple on the host -- gpuPimpleFoam's, whose device solver carries every cyclic pair
// (CyclicInterface) and the fan's jump with it (DeviceSimpleSolver::computeFanJump): the host placeholder a plain cyclic
// gets there (zeroGradient, isCoupledInterfaceType), carrying the curve
class FanPlaceholderPatchField : public ZeroGradientPatchField<scalar>
{
public:
    FanPlaceholderPatchField(
        const FvPatch& p,
        FanCurve curve)
        : ZeroGradientPatchField<scalar>(p),
          curve_(std::move(curve))
    {
    }

    const FanCurve* fanCurve() const override { return &curve_; }

private:
    FanCurve curve_;
};

// fixedJump, uniformJump or porousBafflePressure on a patch the driver does NOT couple on the host: the host placeholder a
// plain cyclic gets there (zeroGradient, isCoupledInterfaceType), carrying the jump's spec for the device solver, which
// carries the pair (DeviceSimpleSolver::computeFanJump). Built only for a driver that says it carries them
// (carriesJumpCyclic); every other refuses the type by name in the factory.
class JumpPlaceholderPatchField : public ZeroGradientPatchField<scalar>
{
public:
    JumpPlaceholderPatchField(
        const FvPatch& p,
        JumpCyclicSpec spec)
        : ZeroGradientPatchField<scalar>(p),
          spec_(std::move(spec))
    {
    }

    const JumpCyclicSpec* jumpSpec() const override { return &spec_; }

private:
    JumpCyclicSpec spec_;
};

// swirlFanVelocity on a pair the driver does NOT couple on the host: the host placeholder a plain cyclic's U gets there
// (zeroGradient), carrying the spec for DeviceSimpleSolver, which forms the jump and carries it in U's gradients and
// writes the patch. Built only for a driver that says it carries it (carriesSwirlFanVelocity).
class SwirlFanPlaceholderPatchField : public ZeroGradientPatchField<vector>
{
public:
    SwirlFanPlaceholderPatchField(
        const FvPatch& p,
        SwirlFanSpec spec)
        : ZeroGradientPatchField<vector>(p),
          spec_(std::move(spec))
    {
    }

    const SwirlFanSpec* swirlFanSpec() const override { return &spec_; }

private:
    SwirlFanSpec spec_;
};

// swirlFanVelocity on a pair the driver couples on the host (interFoam's): the coupled cyclic with its jump_ the
// owner's file `jump` from construction (fixedJumpFvPatchField.C:83-88; the other side takes the owner's negated
// through setOwnerJump), which the driver replaces at every updateCoeffs with the swirl it forms from the spec
class SwirlFanCoupledPatchField : public CoupledCyclicPatchField<vector>
{
public:
    SwirlFanCoupledPatchField(
        const FvPatch& p,
        SwirlFanSpec spec,
        const std::vector<vector>& startValue)
        : CoupledCyclicPatchField<vector>(p),
          spec_(std::move(spec))
    {
        if (p.owner && spec_.hasJump)
        {
            this->setOwnerJump(spec_.fileJump);
        }
        // the file's `value`, which stands until the first evaluate (fixedJumpFvPatchField.C:93-99, readValueEntry)
        if (!startValue.empty())
        {
            this->value_ = startValue;
        }
    }

    const SwirlFanSpec* swirlFanSpec() const override { return &spec_; }

private:
    SwirlFanSpec spec_;
};

