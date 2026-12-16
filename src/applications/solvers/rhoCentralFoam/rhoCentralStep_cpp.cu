// rhoCentralStep_cpp.cu -- the host reference arm. See the header.
//
// rhoCentralFoam.C, static mesh, !LTS, inviscid:
//   102-210  fluxes                      centralFluxes (rhoCentralFlux_cpp.cu)
//   222-286  cells                       the four stages of rhoCentralCellUpdate.cuh, a loop each
//   195      phi                         an inletOutlet patch of U, T or p is switched on this step's boundary phi
//                                        (switchInletOutlet) before each of the evaluations below
//   232      U.correctBoundaryConditions brae's patch fields, pressureInletOutletVelocity updated on this step's phi
//                                        first; on a transform face transformPatchU
//   233, 265-271  rhoU_b, e_b, T_b, psi_b, rhoE_b   updatePatchFace (rhoCentralPatchUpdate.cuh), with T's patches
//                                        evaluated on the cells' old T, as the energy BCs' Tw.evaluate() sees them --
//                                        or T_b itself where T is a transform; rho_b the new cell rho on a
//                                        constraint patch (patchRhoMid)
//   287-288  p.correctBoundaryConditions, rho_b = psi_b*p_b
// Every cell update reads only its own cell and the fluxes, so all cells first and then all patches is the same
// arithmetic as OpenFOAM's field-by-field order.
#include "rhoCentralStep_cpp.cuh"
#include "rhoCentralCellUpdate.cuh"
#include "rhoCentralCreateFields_cpp.cuh"
#include "rhoCentralFlux_cpp.cuh"
#include "rhoCentralPatchUpdate.cuh"

#include <vector>

namespace brae {
namespace cpu {
namespace rhoCentral {

using namespace brae::rhoCentral;

namespace {

// pressureInletOutletVelocityFvPatchVectorField::updateCoeffs, which U.correctBoundaryConditions() runs at :232:
// valueFraction = neg(phi)*(I - n n) on this step's flux, then directionMixed's evaluate on the cells' U as the explicit
// update left it -- U_cell on an outflow face, n*(n & U_cell) on an inflow one (the shared host class forms the value).
// The device arm does the same with deviceUpdatePressureInletOutletVelocity (rhoCentralStep.cu). Without this call
// the host patch kept the value it was read with for the whole run. phiB is flat in patch order, as switchInletOutlet's;
// every other patch class ignores both calls.
void updatePressureInletOutletVelocity(GeometricField<vector>& U, const std::vector<scalar>& phiB,
                                       const std::vector<vector>& Ucells, const Case& cs)
{
    std::size_t k0 = 0;
    for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
    {
        const std::size_t n = static_cast<std::size_t>(cs.patches[pi].size);
        fvPatchField<vector>& b = *U.boundary[pi];
        if (b.readsPatchCellVelocity())
        {
            std::vector<vector> Ucell(n);
            for (std::size_t i = 0; i < n; ++i) Ucell[i] = Ucells[cs.bCell[k0 + i]];
            b.updateFromFlux(std::vector<scalar>(phiB.begin() + k0, phiB.begin() + k0 + n));
            b.updateFromPatchVelocity(b.value(), Ucell, {});
        }
        k0 += n;
    }
}

// permeableAlphaPressureInletOutletVelocity (`alpha none`), the same update: refValue (phi/(rho_b*magSf))*n and
// valueFraction neg(phi) on this step's MASS flux (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C:140-158).
// rho_b is rho's patch field as :288 left it the step before (the start's psi_b*p_b first): rho is `calculated`
// (createFields.H:27-37, thermo.rho()), so :224's solve does not move it before :232. The device arm runs
// permeableVelocityKernel (rhoCentralStep.cu).
void updatePermeableAlphaVelocity(
    GeometricField<vector>& U,
    const std::vector<scalar>& phiB,
    const std::vector<scalar>& rhoB,
    const Case& cs)
{
    std::size_t k0 = 0;
    for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
    {
        const std::size_t n = static_cast<std::size_t>(cs.patches[pi].size);
        auto* b = dynamic_cast<PermeableAlphaPressureInletOutletVelocityPatchField*>(U.boundary[pi].get());
        if (b)
        {
            b->updateFromMassFlux(std::vector<scalar>(phiB.begin() + k0, phiB.begin() + k0 + n),
                                  std::vector<scalar>(rhoB.begin() + k0, rhoB.begin() + k0 + n));
        }
        k0 += n;
    }
}

class HostArm final : public Arm
{
public:
    HostArm(const Case& cs, State& s, PatchFields& pf, int control)
        : cs_(cs), s_(s), pf_(pf), control_(control), TfixesValue_(cs.nB)
    {
        for (label k = 0; k < cs.nB; ++k) TfixesValue_[k] = pf.T.boundary[cs.bPatch[k]]->fixesValue() ? 1 : 0;
    }

    void step(scalar deltaT) override
    {
        const Case& cs = cs_;
        State& s = s_;
        const HostFluxes f = centralFluxes(cs, s, deltaT, control_);
        // the flux every inletOutlet patch switches on (rhoCentralFoam.C:195; the controls feed it another)
        const std::vector<scalar>* phiSwitch = &f.phiB;
        if (cs.ioU || cs.ioP || cs.ioT)
        {
            for (label k = 0; k < cs.nB; ++k)   // the diagnostic: which way this step's flux goes on those faces
                if (cs.bInletOutlet[k])
                {
                    ++ioFaceSteps_;
                    if (f.phiB[k] < 0) ++ioInflow_;
                }
            if (control_ == controlInletOutletInverted)
            {
                phiCtrl_.resize(cs.nB);
                for (label k = 0; k < cs.nB; ++k) phiCtrl_[k] = -f.phiB[k];
                phiSwitch = &phiCtrl_;
            }
            else if (control_ == controlLaggedPhi)
            {
                if (phiCtrl_.empty()) phiCtrl_ = f.phiB;   // the first step has no step before: its own
                phiSwitch = &phiCtrl_;
            }
        }
        StepReport rep;
        rep.CoNum = f.CoNum;
        rep.meanCoNum = f.meanCoNum;
        bndMass_ += deltaT*f.bndMass;
        bndMom_ += deltaT*f.bndMom;
        bndEnergy_ += deltaT*f.bndEnergy;

        const scalar rDeltaT = 1.0/deltaT;
        const std::vector<scalar>& V = cs.g.V();
        Told_ = s.T;
        // the four stages of rhoCentralCellUpdate.cuh, each over every cell (OpenFOAM's field-at-a-time order)
        for (label i = 0; i < cs.nC; ++i)                                          // :224-231
        {
            const MomentumNew n = momentumStage(rDeltaT, V[i], f.divPhi[i], f.divPhiUp[i].x, f.divPhiUp[i].y,
                                                f.divPhiUp[i].z, cs.sd.valid(0), cs.sd.valid(1), cs.sd.valid(2),
                                                s.rho[i], s.rhoU[i].x, s.rhoU[i].y, s.rhoU[i].z);
            s.rho[i] = n.rho;
            s.rhoU[i] = vector{n.rhoUx, n.rhoUy, n.rhoUz};
            s.U[i] = vector{n.Ux, n.Uy, n.Uz};
        }
        for (label i = 0; i < cs.nC; ++i)                                          // :258-264
        {
            const EnergyNew n = energyStage(rDeltaT, V[i], f.divPhiEp[i], s.rhoE[i], s.rho[i], s.U[i].x, s.U[i].y,
                                            s.U[i].z);
            s.rhoE[i] = n.rhoE;
            s.e[i] = n.e;
        }
        for (label i = 0; i < cs.nC; ++i)                                          // :266
        {
            const ThermoNew n = thermoStage(s.e[i], s.p[i], s.T[i], cs.gas);
            s.T[i] = n.T;
            s.psi[i] = n.psi;
            rep.status |= n.status;
        }
        for (label i = 0; i < cs.nC; ++i)                                          // :284-286
        {
            s.p[i] = pressureStage(s.rho[i], s.psi[i]);
            rep.status |= physicalStatus(s.rho[i], s.p[i], s.T[i], s.e[i]);
        }

        if (cs.ioU) switchInletOutlet(pf_.U, *phiSwitch, cs);
        if (cs.ioT) switchInletOutlet(pf_.T, *phiSwitch, cs);
        if (cs.ioP) switchInletOutlet(pf_.p, *phiSwitch, cs);
        if (cs.piovU) updatePressureInletOutletVelocity(pf_.U, f.phiB, s.U, cs);
        if (!cs.permFaces.empty())
        {
            updatePermeableAlphaVelocity(pf_.U, f.phiB, s.rhoB, cs);
        }
        evaluatePatches(pf_.U, s.U, cs, s.UB);       // :232
        for (label k = 0; k < cs.nB; ++k)            // ...a transform face in OpenFOAM's arithmetic, as the device's
            if (cs.bUTransform[k])
                s.UB[k] = transformPatchU(cs.bUTransform[k], cs.bUR[k], s.U[cs.bCell[k]], control_);
        // :265, Tw.evaluate() inside the energy BCs, before thermo.correct(): on the cells' old T (the control: new)
        evaluatePatches(pf_.T, control_ == controlInletOutletNewT ? s.T : Told_, cs, TbEval_);
        for (label k = 0; k < cs.nB; ++k)
        {
            const label c = cs.bCell[k];
            const PatchNew b = updatePatchFace(TfixesValue_[k],
                                               patchRhoMid(cs.bRhoConstraint[k], s.rho[c], s.rhoB[k], control_),
                                               s.UB[k].x, s.UB[k].y, s.UB[k].z, s.e[c],
                                               cs.bTseedOwn[k] ? s.TB[k] : TbEval_[k], s.pB[k], cs.gas);
            s.rhoUB[k] = vector{b.rhoUx, b.rhoUy, b.rhoUz};
            s.eB[k] = b.e;
            s.TB[k] = b.T;
            s.psiB[k] = b.psi;
            s.rhoEB[k] = b.rhoE;
            rep.status |= b.status;
        }
        evaluatePatches(pf_.p, s.p, cs, s.pB);       // :287
        for (label k = 0; k < cs.nB; ++k) s.rhoB[k] = s.psiB[k]*s.pB[k];   // :288
        if (control_ == controlLaggedPhi) phiCtrl_ = f.phiB;                 // what the next step will switch on

        reports_.push_back(rep);
    }

    std::vector<StepReport> flush() override
    {
        std::vector<StepReport> r;
        r.swap(reports_);
        return r;
    }
    int pending() const override { return static_cast<int>(reports_.size()); }
    int window() const override { return 1; }
    void download(State&) override {}
    void boundaryOutflow(scalar& mass, vector& mom, scalar& energy) const override
    {
        mass = bndMass_;
        mom = bndMom_;
        energy = bndEnergy_;
    }
    void inletOutletInflow(long long& inflow, long long& faceSteps) const override
    {
        inflow = ioInflow_;
        faceSteps = ioFaceSteps_;
    }

private:
    const Case& cs_;
    State& s_;
    PatchFields& pf_;
    int control_;
    std::vector<int> TfixesValue_;
    std::vector<scalar> Told_, TbEval_, phiCtrl_;
    long long ioInflow_ = 0, ioFaceSteps_ = 0;
    std::vector<StepReport> reports_;
    scalar bndMass_ = 0, bndEnergy_ = 0;
    vector bndMom_{0, 0, 0};
};

} // namespace

std::unique_ptr<Arm> makeHostArm(const Case& cs, State& s, PatchFields& pf, int control)
{
    return std::make_unique<HostArm>(cs, s, pf, control);
}

} // namespace rhoCentral
} // namespace cpu
} // namespace brae
