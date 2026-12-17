#pragma once
#include "compressibleRAS.cuh"
// rhoCentralViscous.cuh -- rhoCentralFoam's viscous correctors on the device arm (milestone G).
//
// OpenFOAM v2412 rhoCentralFoam.C, when max(thermo.mu()) > 0 (createFieldRefs.H), in the step's order:
//   :220-221  tauMC = muEff*dev2(T(fvc::grad(U)))            from U as the step starts, cells and patch faces
//   :222-232  (the caller) rho and rhoU explicit, U = rhoU/rho, U.correctBoundaryConditions()
//   :234-244  solve(fvm::ddt(rho, U) - fvc::ddt(rho, U) - fvm::laplacian(muEff, U) - fvc::div(tauMC)); rhoU = rho*U
//   :246-253  sigmaDotU = (interpolate(muEff)*magSf*snGrad(U) + dotInterpolate(Sf, tauMC)) & (a_pos*U_pos + a_neg*U_neg)
//   :258-271  (the caller) rhoE explicit with - fvc::div(sigmaDotU); e, e.correctBoundaryConditions(), thermo.correct()
//   :273-282  solve(fvm::ddt(rho, e) - fvc::ddt(rho, e) - fvm::laplacian(alphaEff, e)); (the caller) thermo.correct(),
//             rhoE = rho*(e + 0.5*magSqr(U))
//
// Built from brae's shared pieces, none copied: deviceGaussGradFused (grad(U), grad(e)), deviceBoundaryGradU
// (gaussGrad's patch correction), deviceScaledDev2T (muEff*dev2(T(.))), deviceDotInterpolateSf, deviceDiv
// (surfaceIntegrate), deviceLaplacianGammaMagSf (+ deviceLaplacianCorrFlux / deviceFaceDivSource, the corrected
// scheme's explicit part), deviceEulerFvmDdtRho / deviceEulerFvcDdtRhoSub, deviceBCLaplacianCoeffsFace (U's patches),
// deviceFold, deviceNormFactorInto and deviceSymGaussSeidelFused (smoothSolver with OpenFOAM's sequential
// GaussSeidel sweep), deviceSnGradInternal. rhoCentralFoam's own: the order above, e's patch coefficients from T's
// (fixedEnergy, gradientEnergy, mixedEnergy, heThermo's heBoundaryTypes), and sigmaDotU's patch faces.
//
// constTransport: muEff and alphaEff are constant and the laplacian matrices are built once. sutherland (milestone H):
// muEff from the T the step starts from and alphaEff from the T of its first thermo.correct(), the laplacians rebuilt on
// their linear interpolates each step. Wedge patches: wedgeFvPatchField's snGrad and coefficients (cellT, half the
// deltaCoeffs), through the shared deviceUpdateWedge / deviceWedgeLaplacianBC.
#include "rhoCentralControls.cuh"
#include "rhoCentralFlux.cuh"
#include "rhoCentralState.cuh"

#include "device_boundary.cuh"
#include "device_buffer.cuh"
#include "device_ldu.cuh"
#include "device_mesh.cuh"

namespace brae {
namespace gpu {
namespace rhoCentral {

class ViscousCorrectors
{
public:
    // pair: the coupled pair's faces (Case::pCoupled), null on a mesh without one
    ViscousCorrectors(const brae::rhoCentral::Case& cs, const DeviceMesh& dm, int control,
                      const DeviceCyclic* pair = nullptr);

    // :220-221 and the old-time copies. F as the step starts; dbU's stored values are U's patch values.
    void beginStep(const DeviceFields& F, const DeviceVectorBoundary& dbU);
    // :234-244 on the U the explicit update left, its patches evaluated (the caller's U.correctBoundaryConditions).
    // Leaves U solved on the cells and rhoU = rho*U there; the caller evaluates U's patches again.
    // rDT: localEuler's per-cell rDeltaT (milestone I), null for Euler
    void solveU(DeviceFields& F, DeviceVectorBoundary& dbU, scalar rDeltaT, brae::rhoCentral::StepReport& rep,
                const DeviceBuffer<scalar>* rDT = nullptr);
    // :246-253 then its fvc::div (over V), from the corrected U with its patches evaluated
    const DeviceBuffer<scalar>& divSigmaDotU(const DeviceFields& F, const DeviceVectorBoundary& dbU,
                                             const DeviceFluxes& X);
    // :273-277 on the e the explicit update left (its patches evaluated, thermo corrected). Leaves e solved on the
    // cells; the caller evaluates its patches, corrects the thermo and sets rhoE.
    void solveE(DeviceFields& F, const DeviceBoundary& dbT, scalar rDeltaT, brae::rhoCentral::StepReport& rep,
                const DeviceBuffer<scalar>* rDT = nullptr);
    // milestone I: tauMC's patch values (packed [(i*3+j)*nB + k]), which maxwellSlipU's curvature term reads, and the
    // refValue of e's mixedEnergy faces (smoluchowskiJumpT), which e's matrix reads
    const DeviceBuffer<scalar>& tauB() const { return tauB_; }
    void setMixedEnergyRef(const DeviceBuffer<scalar>* eRef) { eRef_ = eRef; }
    // gradientEnergy's gradient on a zeroGradient or fixedGradient T face, mixedEnergy's refGrad on a mixed one:
    // Cpv(p_b, Tw)*Tw.snGrad() or Cpv(p_b, Tw)*Tw.refGrad() at the e matrix's construction
    // (gradientEnergyFvPatchScalarField.C:111-116, mixedEnergyFvPatchScalarField.C:122-128). Null: every such face's is 0
    void setEnergyGradient(const DeviceBuffer<scalar>* eGrad) { eGrad_ = eGrad; }
    // the patch T that alphahe()'s CpByCpv() reads at the e matrix's construction, where it is not T_b (null: T_b)
    void setAlphaheGammaT(const DeviceBuffer<scalar>* Tb) { TbGamma_ = Tb; }
    // RAS (milestone J): muEff and alphaEff from the turbulence model (null: laminar)
    void setTurbulence(gpu::compressibleRAS::KOmegaSST* t) { turb_ = t; }
    // e's energyJump across the pair (Case::tJumps), signed per face of the pair as the device arm last updated it
    // (null: none). e's neighbour value across the pair is e_nbr - jump in its gradient and in its matrix's interface,
    // where the operand is e itself (jumpCyclicFvPatchField.C:93-129, jumpCyclicFvPatchFields.C:63-81)
    void setPairEnergyJump(const DeviceBuffer<scalar>* j) { eJump_ = j; }
    // U's swirlFanVelocity jump across the pair (Case::swirls), signed per face of the pair and component as the device
    // arm last formed it (null: none). U's neighbour value across the pair is U_nbr - jump in grad(U) (:221, and the
    // corrected schemes' gradients) and in snGrad(U) (:251), the coupled patch's patchNeighbourField
    // (jumpCyclicFvPatchField.C:93-129); in the U solve through its boundary source, not its interface (fvMatrixSolve.C:
    // 155-213, jumpCyclicFvPatchFields.C:100-159)
    void setPairVelocityJump(
        const DeviceBuffer<scalar>* jx,
        const DeviceBuffer<scalar>* jy,
        const DeviceBuffer<scalar>* jz)
    {
        uJump_[0] = jx;
        uJump_[1] = jy;
        uJump_[2] = jz;
    }
    // a moving mesh (milestone K): fvm::ddt's old-time terms on V0 (null on a static mesh), and the geometry the
    // correctors hold (the non-orthogonal switch, a constant mu's laplacian coefficients) rebuilt after a move
    void setMovingV0(const DeviceBuffer<scalar>* V0) { V0_ = V0; }
    void geometryChanged();
    // the opening baffles moved some boundary and pair areas in the mesh and the pair (the caller's, in place) between
    // :221 and :241: Sf & tauMC and its divergence formed again on them from the tauMC beginStep kept
    void areasChanged();
    void laminarMu(const DeviceFields& F, DeviceBuffer<scalar>& muC, DeviceBuffer<scalar>& muB) const;
    const DeviceBuffer<scalar>& rhoOld() const { return rho0_; }
    // The step's viscous fluxes INTO the domain through the patches, times deltaT, added to inflow[0..3] (x, y, z
    // momentum, energy): U's laplacian boundary flux plus Sf & tauMC_b, and sigmaDotU_b plus e's. Diagnostics.
    void boundaryInflow(const DeviceFields& F, scalar deltaT, DeviceBuffer<double>& inflow);
    // What the implicit correctors leave unconserved: deltaT*sum over the cells of b - A x (lduMatrix::residual) after
    // each solve, summed over the run -- x, y, z momentum and energy. A converged solve leaves round-off; the
    // tutorials' relTol 0.01 leaves more, the same as OpenFOAM's algorithm does (the totals move by minus this).
    void solveResidual(double out[4]) const { foldAccount(); for (int k = 0; k < 4; ++k) out[k] = solveRes_[k]; }
    // The same remainder unsigned, deltaT*sum|b - A x| (the actual, unnormalized algebraic residual), and the largest
    // error, over the run's solves, of the identity each solve satisfies (x the solved field, x_p the field before it):
    //   sum_c rho_c V_c (x_c - x_p,c) = deltaT*[sum_b (bC_b - iC_b x_c(b)) (+ sum_b Sf_b & tauMC_b for U)] - deltaT*sum_c r_c
    // relative to sum_c rho_c V_c |U_c| (momentum) or |e_c| (energy): the signs, the volume weights and the patch contributions checked one solve
    // at a time. x, y, z momentum and energy.
    void solveResidualL1(double out[4]) const { foldAccount(); for (int k = 0; k < 4; ++k) out[k] = solveResL1_[k]; }
    void solveIdentity(double out[4]) const { foldAccount(); for (int k = 0; k < 4; ++k) out[k] = identityMax_[k]; }

private:
    void geometry();
    // Sf & tauMC on every face (dTau_, dTauB_, tauPair_) and fvc::div(tauMC) (divTau_), from tauC_ and tauB_
    void formTauFluxes();
    // a coupled pair (Case::pCoupled): its faces' gradient terms, Sf & tauMC_f, the laplacians' interface coefficients
    // (held negated, DeviceLduView::cycCoeff) and sigmaDotU on them
    const DeviceCyclic* pair_ = nullptr;
    DeviceBuffer<scalar> tauPair_[3], cycU_, cycE_, sigmaPair_, pairFfc_;
    bool pairNonOrth_ = false;   // some pair face's nonOrthCorrectionVector is not exactly zero
    const DeviceBuffer<scalar>* eJump_ = nullptr;
    const DeviceBuffer<scalar>* uJump_[3] = {nullptr, nullptr, nullptr};
    // grad(U)'s pair terms, each component with its own jump (uJump_)
    void addPairGradU(const DeviceBuffer<scalar>* const* vol);
    // jump: a jump cyclic's signed jump on the pair's faces, applied to every field named (null: none)
    void addPairGrad(int nFields, const DeviceBuffer<scalar>* const* vol, DeviceBuffer<scalar>* gx,
                     DeviceBuffer<scalar>* gy, DeviceBuffer<scalar>* gz, const DeviceBuffer<scalar>* jump = nullptr);
    void addPairLaplacian(const DeviceBuffer<scalar>* gammaC, scalar gamma, DeviceBuffer<scalar>& diag,
                          DeviceBuffer<scalar>& negCoeff);
    void addPairDiv(const DeviceBuffer<scalar>& faceValues, DeviceBuffer<scalar>& div);
    void addPairCorr(const DeviceBuffer<scalar>* gammaC, scalar gamma, const DeviceBuffer<scalar>& gx,
                     const DeviceBuffer<scalar>& gy, const DeviceBuffer<scalar>& gz, DeviceBuffer<scalar>& lapCorr);
    const DeviceBuffer<scalar>* V0_ = nullptr;
    const brae::rhoCentral::Case& cs_;
    const DeviceMesh& dm_;
    int control_;
    int nC_, nIF_, nB_;
    int valid_[3];
    bool nonOrth_ = false;   // some nonOrthCorrectionVector is not exactly zero: the corrected schemes' explicit parts
    scalar mu_, alphaEff_;

    DeviceBuffer<scalar> muC_, muB_, muF_, alphaF_, negMuB_, negAlphaB_, ones_;
    DeviceBuffer<scalar> lapDiagU_, negUpperU_, lapDiagE_, negUpperE_;
    DeviceBuffer<scalar> rho0_, U0_[3], e0_;
    DeviceBuffer<scalar> gx_[3], gy_[3], gz_[3], gradU_, gradB_, tauC_, tauB_;
    const DeviceBuffer<scalar>* eRef_ = nullptr;   // mixedEnergy's refValue on T's mixed faces (milestone I)
    const DeviceBuffer<scalar>* eGrad_ = nullptr;
    const DeviceBuffer<scalar>* TbGamma_ = nullptr;
    gpu::compressibleRAS::KOmegaSST* turb_ = nullptr;
    DeviceBuffer<scalar> dTau_[3], dTauB_[3], divTau_[3];
    DeviceBuffer<scalar> diagD_, diagM_, src_[3], lapCorr_, ffc_, iC_[3], bC_[3], diagC_[3], b_[3], dnf_[3];
    DeviceLduView A_[3];
    DeviceBuffer<scalar> snG_[3], snGB_[3], sigma_, sigmaB_, divSigma_;
    DeviceBuffer<scalar> ge_[3], srcE_, diagE_, iCe_, bCe_, diagCE_, bE_, dnfE_;
    // the faces of T's turbulentTemperatureRadCoupledMixed patches carrying useImplicit (ThermalPatch::useImplicit), 1 on
    // each over the flat boundary faces: out of e's boundary diagonal and source at its solve (solveE). Empty: none
    DeviceBuffer<label> implicitOutE_;
    DeviceLduView AE_;
    DeviceBuffer<int> uKind_, Tconstraint_;
    DeviceBuffer<tensor> uR_;
    DeviceBuffer<label> bCell_;
    DeviceBuffer<scalar> res_;
    mutable double solveRes_[4] = {0, 0, 0, 0};
    mutable double solveResL1_[4] = {0, 0, 0, 0};
    mutable double identityMax_[4] = {0, 0, 0, 0};
    // account()'s reductions, kept on the device until read: five a solve (sum r, sum|r|, the identity's lhs, scale and
    // patch sum, deviceDotInto/deviceSumMagInto: deviceDot's and deviceSumMag's kernels) beside the solve's slot and
    // rDeltaT; foldAccount() brings them down in one copy and folds them into the totals in the order the solves ran,
    // the arithmetic account() did when it read each one back at once (five waits a solve, 1.2 ms of LadenburgJet60psi's
    // 3.9 ms step)
    static constexpr int kAccountLog = 4096;
    mutable DeviceBuffer<scalar> accLog_;
    mutable std::vector<std::pair<int, scalar>> accPending_;
    void foldAccount() const;
    DeviceBuffer<scalar> xp_[4], idC_, idM_, idB_, onesB_;
    // sutherland (milestone H): mu and alphahe per cell and face, the laplacians rebuilt each step; wedge patches
    bool sutherland_ = false, wedge_ = false;
    DeviceBuffer<scalar> alphaC_, alphaB_, gms_, upper_;
    DeviceBuffer<tensor> cellT_;
    void rebuildLaplacian(const DeviceBuffer<scalar>& gammaC, DeviceBuffer<scalar>& diag, DeviceBuffer<scalar>& negUpper,
                          DeviceBuffer<scalar>& gammaF);
    // after a solve: its remainder, unsigned remainder and identity error into slot k
    void account(int k, const DeviceLduView& A, const DeviceBuffer<scalar>& x, const DeviceBuffer<scalar>& b,
                 const DeviceBuffer<scalar>& rho, const DeviceBuffer<scalar>& iC, const DeviceBuffer<scalar>& bC,
                 const DeviceBuffer<scalar>* tauB, scalar rDeltaT, const DeviceBuffer<scalar>* const* scale);
};

} // namespace rhoCentral
} // namespace gpu
} // namespace brae
