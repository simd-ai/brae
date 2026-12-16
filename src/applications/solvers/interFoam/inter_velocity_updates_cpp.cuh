#pragma once
// fixedShearStress, fluxCorrectedVelocity, pressureInletOutletParSlipVelocity and pressurePIDControlInletVelocity on
// interFoam's U. The shared factory builds the first, second and fourth only under a GenericUpdateScope naming them,
// which buildInterFields opens for U; the device loop's U hook makes their updates here, on the host patch objects, at
// the instants OpenFOAM's updateCoeffs and evaluate run on U; the host loop refuses all four at its start
// (inter_driver_cpp.cu).
//
// When OpenFOAM runs them in interFoam (the same instants as freestreamVelocity's, inter_freestream_cpp.cuh):
//   updateCoeffs  the fvMatrix constructor at the momentum assembly (fvMatrix.C:396), and U.correctBoundaryConditions()
//                 after each pressure corrector (pEqn.H) where the patch is no longer updated() -- not after the first
//                 corrector of a pass with no predictor, nor at the predictor solve's own evaluate (fvPatchField.C:
//                 336-345)
//   evaluate      every U.correctBoundaryConditions(): fluxCorrectedVelocity's evaluate replaces the normal component
//                 with the flux's there, updated() or not (fluxCorrectedVelocityFvPatchVectorField.C:94-121)

#include "fv_patch_field.cuh"
#include "fv_geometry.cuh"
#include "geometric_field.cuh"
#include "primitive_mesh.cuh"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae
{
namespace cpu
{
namespace interFoam
{

// the U patches whose update this unit makes: the first one's name and type, or an empty name
inline std::pair<std::string, std::string> firstCarriedVelocityPatch(
    const GeometricField<vector>& U,
    const std::vector<FvPatch>& fvp)
{
    for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
    {
        const fvPatchField<vector>* b = U.boundary[pi].get();
        if (dynamic_cast<const FixedShearStressPatchField*>(b))
        {
            return {fvp[pi].name, "fixedShearStress"};
        }
        if (dynamic_cast<const FluxCorrectedVelocityPatchField*>(b))
        {
            return {fvp[pi].name, "fluxCorrectedVelocity"};
        }
        if (dynamic_cast<const PressureInletOutletParSlipVelocityPatchField*>(b))
        {
            return {fvp[pi].name, "pressureInletOutletParSlipVelocity"};
        }
        if (dynamic_cast<const PressurePIDControlInletVelocityPatchField*>(b))
        {
            return {fvp[pi].name, "pressurePIDControlInletVelocity"};
        }
        // ...and swirlFanVelocity, whose jump the device loop's U hook forms (inter_driver_device.cu, InterSwirlFan)
        if (b && b->swirlFanSpec())
        {
            return {fvp[pi].name, "swirlFanVelocity"};
        }
        // ...and the opening baffles, whose open fraction and areas the device loop moves (inter_driver_device.cu,
        // interBaffleUpdate)
        if (const auto* ab = dynamic_cast<const ActiveBaffleVelocityPatchField*>(b))
        {
            return {fvp[pi].name, ab->controls().pressureForce ? "activePressureForceBaffleVelocity" : "activeBaffleVelocity"};
        }
    }
    return {std::string(), std::string()};
}

inline bool hasPidControl(const GeometricField<vector>& U)
{
    for (const auto& b : U.boundary)
    {
        if (dynamic_cast<const PressurePIDControlInletVelocityPatchField*>(b.get()))
        {
            return true;
        }
    }
    return false;
}

inline bool hasFixedShearStress(const GeometricField<vector>& U)
{
    for (const auto& b : U.boundary)
    {
        if (dynamic_cast<const FixedShearStressPatchField*>(b.get()))
        {
            return true;
        }
    }
    return false;
}

// The PID controller's state as its dictionary constructor leaves it (pressurePIDControlInletVelocityFvPatchVectorField.C
// :146-150): Q = -gSum(value & Sf) of the value read, error and errorIntegral read (the factory's Controls), the old ones
// zero, the time index the construction's -- the run's start index. A zone face on a boundary is refused by name:
// faceZoneAverage takes it from the patch values of a master face (...Templates.C:58-66), which this loop does not form.
inline void startPidControl(
    GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    long startTimeIndex)
{
    for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
    {
        auto* pid = dynamic_cast<PressurePIDControlInletVelocityPatchField*>(U.boundary[pi].get());
        if (!pid)
        {
            continue;
        }
        const std::string who = "brae interFoam: U patch `" + fvp[pi].name + "` (pressurePIDControlInletVelocity): ";
        const auto& c = pid->controls();
        for (const std::vector<label>* zone : {&c.upstreamFaces, &c.downstreamFaces})
        {
            for (const label f : *zone)
            {
                if (f < 0 || f >= m.nFaces())
                {
                    throw std::runtime_error(who + "a faceZone names face " + std::to_string(f)
                                             + ", which the mesh does not have.");
                }
                if (f >= m.nInternalFaces())
                {
                    throw std::runtime_error(who + "a faceZone holds boundary face " + std::to_string(f)
                                             + "; brae averages a zone's internal faces only.");
                }
            }
        }
        const std::vector<vector>& v = pid->value();
        scalar q = 0;
        for (label i = 0; i < fvp[pi].size; ++i)
        {
            const vector& sf = g.Sf()[static_cast<std::size_t>(fvp[pi].start + i)];
            const vector& u = v[static_cast<std::size_t>(i)];
            q += u.x*sf.x + u.y*sf.y + u.z*sf.z;
        }
        PressurePIDControlInletVelocityPatchField::State& s = pid->state();
        s.Q = -q;
        s.error = c.error;
        s.errorIntegral = c.errorIntegral;
        s.oldQ = 0;
        s.oldError = 0;
        s.oldErrorIntegral = 0;
        s.timeIndex = startTimeIndex;
        s.set = true;
    }
}

// fixedShearStress's updateCoeffs (fixedShearStressFvPatchVectorField.C:99-126): nuEff the momentum transport's on the
// patch (nut_b + the mixture's nu_b, incompressibleTwoPhaseMixture.H:151-154; laminar the mixture's alone), the cells as
// they stand, ry the patch's deltaCoeffs, and
//     U_b = tauHat*(tauHat & (tau0*(1/(ry*nuEff)) + U_c)),   tauHat = tau0/(mag(tau0) + ROOTVSMALL)
// set with operator== (fixedValue). CONTROL BRAE_CONTROL_FIXED_SHEAR_STRESS_FROZEN=1: the patch held at its first value
// (the variable DeviceSimpleSolver::updateFixedShearStressU reads).
inline void updateFixedShearStress(
    GeometricField<vector>& U,
    const std::vector<std::vector<scalar>>& nuEffB,
    const std::vector<FvPatch>& fvp)
{
    static const bool frozen = std::getenv("BRAE_CONTROL_FIXED_SHEAR_STRESS_FROZEN") != nullptr;
    if (frozen)
    {
        return;
    }
    const scalar rootVSmall = 1.0e-150;   // ROOTVSMALL, double precision
    for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
    {
        auto* fss = dynamic_cast<FixedShearStressPatchField*>(U.boundary[pi].get());
        if (!fss)
        {
            continue;
        }
        const FvPatch& q = fvp[pi];
        if (pi >= nuEffB.size() || nuEffB[pi].size() != static_cast<std::size_t>(q.size))
        {
            throw std::runtime_error("brae interFoam: fixedShearStress on U patch `" + q.name + "` has no nuEff on its "
                                     "faces to update from.");
        }
        const vector tau0 = fss->tau0();
        const scalar d = mag(tau0) + rootVSmall;
        const vector tauHat{tau0.x/d, tau0.y/d, tau0.z/d};
        std::vector<vector> v(static_cast<std::size_t>(q.size));
        for (label i = 0; i < q.size; ++i)
        {
            const std::size_t j = static_cast<std::size_t>(i);
            const vector& uc = U.internal[static_cast<std::size_t>(q.faceCells[i])];
            const scalar s = 1.0/(q.deltaCoeffs[j]*nuEffB[pi][j]);
            const vector t{tau0.x*s + uc.x, tau0.y*s + uc.y, tau0.z*s + uc.z};
            const scalar th = tauHat.x*t.x + tauHat.y*t.y + tauHat.z*t.z;
            v[j] = vector{tauHat.x*th, tauHat.y*th, tauHat.z*th};
        }
        fss->setStoredValues(std::move(v));
    }
}

// pressureInletOutletParSlipVelocity's updateCoeffs (pressureInletOutletParSlipVelocityFvPatchVectorField.C:117-156) on
// interFoam's volume flux:
//     refValue      = (U_c - n*(U_c & n)) + n*phi/magSf
//     valueFraction = neg(phi)
// and no evaluate: the stored value moves at the next evaluate, which blends that refValue with the cells as they then
// stand. CONTROL BRAE_CONTROL_PARSLIP_NO_TANGENTIAL=1: the cells' tangential part left out of refValue (the inflow faces
// fixed to the flux's normal velocity alone, which is the rows' wrong form's inflow, pressureInletOutletVelocity).
inline void updateParSlip(
    GeometricField<vector>& U,
    const std::vector<std::vector<scalar>>& phiB,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp)
{
    static const bool noTangential = std::getenv("BRAE_CONTROL_PARSLIP_NO_TANGENTIAL") != nullptr;
    for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
    {
        auto* ps = dynamic_cast<PressureInletOutletParSlipVelocityPatchField*>(U.boundary[pi].get());
        if (!ps)
        {
            continue;
        }
        const FvPatch& q = fvp[pi];
        if (pi >= phiB.size() || phiB[pi].size() != static_cast<std::size_t>(q.size))
        {
            throw std::runtime_error("brae interFoam: pressureInletOutletParSlipVelocity on U patch `" + q.name
                                     + "` has no flux on its faces to update from.");
        }
        std::vector<vector> ref(static_cast<std::size_t>(q.size));
        std::vector<scalar> vf(static_cast<std::size_t>(q.size));
        for (label i = 0; i < q.size; ++i)
        {
            const std::size_t j = static_cast<std::size_t>(i);
            const vector& n = q.nf[j];
            const scalar magSf = g.magSf()[static_cast<std::size_t>(q.start + i)];
            const scalar phip = phiB[pi][j];
            vector ut = U.internal[static_cast<std::size_t>(q.faceCells[i])];
            const scalar un = ut.x*n.x + ut.y*n.y + ut.z*n.z;
            ut = vector{ut.x - n.x*un, ut.y - n.y*un, ut.z - n.z*un};
            if (noTangential)
            {
                ut = vector{0, 0, 0};
            }
            ref[j] = vector{ut.x + (n.x*phip)/magSf, ut.y + (n.y*phip)/magSf, ut.z + (n.z*phip)/magSf};
            // neg(s) = (s < 0) ? 1 : 0 (Scalar.H)
            vf[j] = phip < scalar(0) ? scalar(1) : scalar(0);
        }
        ps->setRefValues(std::move(ref));
        ps->setValueFraction(std::move(vf));
    }
}

// pressurePIDControlInletVelocity's updateCoeffs (pressurePIDControlInletVelocityFvPatchVectorField.C:211-332) on
// interFoam's volume flux (rho 1, .C:236-239), with p's cells as OpenFOAM's registered p stands at the call:
//   a new time index first rolls Q, error and errorIntegral into their old values (.C:228-234);
//   Q = -gSum(U_b & Sf) of the value before this update (.C:258);
//   the zones' area and area-weighted centre and linearInterpolate(p) (...Templates.C:34-75, .C:40-63), whence L, L/A
//   and the measured drop (.C:261-277);
//   QTarget and QMeasured, transient (.C:300-306), the errors (.C:316-318), and U_b = -nf*(QTarget + P*error
//   + I*errorIntegral + D*errorDifferential)/A (.C:321-329), with operator==.
// CONTROL BRAE_CONTROL_PID_CONTROL_FROZEN=1: the patch held at its file value (the variable DeviceSimpleSolver's reads).
inline void updatePidControl(
    GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp,
    const std::vector<scalar>& p,
    long timeIndex,
    scalar deltaT)
{
    static const bool frozen = std::getenv("BRAE_CONTROL_PID_CONTROL_FROZEN") != nullptr;
    if (frozen)
    {
        return;
    }
    const scalar vSmall = 1.0e-300;   // VSMALL, double precision
    for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
    {
        auto* pid = dynamic_cast<PressurePIDControlInletVelocityPatchField*>(U.boundary[pi].get());
        if (!pid)
        {
            continue;
        }
        const FvPatch& q = fvp[pi];
        PressurePIDControlInletVelocityPatchField::State& s = pid->state();
        if (!s.set)
        {
            throw std::runtime_error("brae interFoam: pressurePIDControlInletVelocity on U patch `" + q.name
                                     + "` was updated before its construction state was formed.");
        }
        if (p.size() != static_cast<std::size_t>(m.nCells()))
        {
            throw std::runtime_error("brae interFoam: pressurePIDControlInletVelocity on U patch `" + q.name
                                     + "` was handed no p on the cells.");
        }
        const auto& c = pid->controls();
        if (s.timeIndex != timeIndex)
        {
            s.timeIndex = timeIndex;
            s.oldQ = s.Q;
            s.oldError = s.error;
            s.oldErrorIntegral = s.errorIntegral;
        }
        const scalar rho = 1;
        const std::vector<vector>& v = pid->value();
        scalar patchA = 0;
        scalar flux = 0;
        for (label i = 0; i < q.size; ++i)
        {
            const std::size_t f = static_cast<std::size_t>(q.start + i);
            patchA += g.magSf()[f];
        }
        for (label i = 0; i < q.size; ++i)
        {
            const std::size_t f = static_cast<std::size_t>(q.start + i);
            const vector& sf = g.Sf()[f];
            const vector& u = v[static_cast<std::size_t>(i)];
            flux += u.x*sf.x + u.y*sf.y + u.z*sf.z;
        }
        s.Q = -flux;
        // faceZoneAverage over a zone's internal faces (...Templates.C:51-58, :73), of the face centres and of
        // linearInterpolate(p) = lambda*(p_P - p_N) + p_N (surfaceInterpolationScheme.C:270)
        const auto average = [&](
            const std::vector<label>& zone,
            scalar& area,
            vector& xAvg,
            scalar& pAvg)
        {
            area = 0;
            xAvg = vector{0, 0, 0};
            pAvg = 0;
            for (const label f : zone)
            {
                const std::size_t fi = static_cast<std::size_t>(f);
                const scalar da = g.magSf()[fi];
                const vector& cf = g.Cf()[fi];
                const std::size_t own = static_cast<std::size_t>(m.owner()[fi]);
                const std::size_t nei = static_cast<std::size_t>(m.neighbour()[fi]);
                const scalar w = g.weights()[fi];
                const scalar pf = w*(p[own] - p[nei]) + p[nei];
                area += da;
                xAvg = vector{xAvg.x + da*cf.x, xAvg.y + da*cf.y, xAvg.z + da*cf.z};
                pAvg += da*pf;
            }
            const scalar div = area + vSmall;
            xAvg = vector{xAvg.x/div, xAvg.y/div, xAvg.z/div};
            pAvg /= div;
        };
        scalar Aa = 0;
        scalar Ab = 0;
        vector xa{0, 0, 0};
        vector xb{0, 0, 0};
        scalar pa = 0;
        scalar pb = 0;
        average(c.upstreamFaces, Aa, xa, pa);
        average(c.downstreamFaces, Ab, xb, pb);
        const vector dx{xa.x - xb.x, xa.y - xb.y, xa.z - xb.z};
        const scalar L = std::sqrt(dx.x*dx.x + dx.y*dx.y + dx.z*dx.z);
        const scalar LbyALinear = L/(Aa - Ab)*std::log(Aa/Ab);
        const scalar LbyAStep = L/2*(1/Aa + 1/Ab);
        const scalar LbyA = (1 - c.shapeFactor)*LbyALinear + c.shapeFactor*LbyAStep;
        const scalar deltaP = pa - pb;
        const scalar a = (1/(Ab*Ab) - 1/(Aa*Aa))/(2*rho);
        // interFoam's mesh is never steady (its ddt scheme is Euler, CrankNicolson or localEuler; the readers refuse
        // steadyState), so the transient branch (.C:299-306)
        const scalar b = LbyA/deltaT;
        const scalar cc = -LbyA/deltaT*s.oldQ;
        const scalar QTarget = (-b + std::sqrt(b*b - 4*a*(cc - c.deltaP)))/(2*a);
        const scalar QMeasured = (-b + std::sqrt(b*b - 4*a*(cc - deltaP)))/(2*a);
        s.error = QTarget - QMeasured;
        s.errorIntegral = s.oldErrorIntegral + 0.5*(s.error + s.oldError);
        const scalar errorDifferential = s.oldError - s.error;
        const scalar k = QTarget + c.P*s.error + c.I*s.errorIntegral + c.D*errorDifferential;
        std::vector<vector> nv(static_cast<std::size_t>(q.size));
        for (label i = 0; i < q.size; ++i)
        {
            const std::size_t j = static_cast<std::size_t>(i);
            const vector& n = q.nf[j];
            nv[j] = vector{(-n.x*k)/patchA, (-n.y*k)/patchA, (-n.z*k)/patchA};
        }
        pid->setStoredValues(std::move(nv));
    }
}

// fluxCorrectedVelocity's evaluate after zeroGradient's (fluxCorrectedVelocityFvPatchVectorField.C:94-121) on interFoam's
// volume flux: U_b - n*(n & U_b) + n*phi/magSf, U_b the cells' value the zeroGradient evaluate has just left. CONTROL
// BRAE_CONTROL_FLUX_CORRECTED_U_ZERO_GRADIENT=1: zeroGradient's value alone (the variable DeviceSimpleSolver's reads).
inline void evaluateFluxCorrected(
    GeometricField<vector>& U,
    const std::vector<std::vector<scalar>>& phiB,
    const FvGeometry& g,
    const std::vector<FvPatch>& fvp)
{
    static const bool zeroGradientOnly = std::getenv("BRAE_CONTROL_FLUX_CORRECTED_U_ZERO_GRADIENT") != nullptr;
    if (zeroGradientOnly)
    {
        return;
    }
    for (std::size_t pi = 0; pi < fvp.size() && pi < U.boundary.size(); ++pi)
    {
        auto* fc = dynamic_cast<FluxCorrectedVelocityPatchField*>(U.boundary[pi].get());
        if (!fc)
        {
            continue;
        }
        const FvPatch& q = fvp[pi];
        if (pi >= phiB.size() || phiB[pi].size() != static_cast<std::size_t>(q.size))
        {
            throw std::runtime_error("brae interFoam: fluxCorrectedVelocity on U patch `" + q.name + "` has no flux on "
                                     "its faces to evaluate with.");
        }
        std::vector<vector> v = fc->value();
        for (label i = 0; i < q.size; ++i)
        {
            const std::size_t j = static_cast<std::size_t>(i);
            const vector& n = q.nf[j];
            const scalar magSf = g.magSf()[static_cast<std::size_t>(q.start + i)];
            const scalar phip = phiB[pi][j];
            const vector u = v[j];
            const scalar nu = n.x*u.x + n.y*u.y + n.z*u.z;
            v[j] = vector{(u.x - n.x*nu) + (n.x*phip)/magSf,
                          (u.y - n.y*nu) + (n.y*phip)/magSf,
                          (u.z - n.z*nu) + (n.z*phip)/magSf};
        }
        fc->setValue(std::move(v));
    }
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
