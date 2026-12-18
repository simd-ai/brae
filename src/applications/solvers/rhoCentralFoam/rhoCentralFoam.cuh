#pragma once
// rhoCentralFoam's driver: rhoCentralFoam.C's main() -- start-up, the time loop, the writes -- held once for both
// arms. An arm is the step itself: the host reference (rhoCentralStep_cpp.cu) or the device (rhoCentralStep.cu).
#include "rhoCentralControls.cuh"
#include "rhoCentralState.cuh"

#include "pcg.cuh"   // SolverPerformance
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>

namespace brae {
namespace rhoCentral {

// The step of rhoCentralFoam.C:102-288 (static mesh, !LTS, runTime already advanced), on one arm.
class Arm
{
public:
    virtual ~Arm() = default;

    // advance the state one step of `deltaT` (runTime.deltaTValue() after setDeltaT.H and ++runTime: the Euler
    // ddt's 1/deltaT and the Courant numbers' scale); its report is kept until flush()
    virtual void step(scalar deltaT) = 0;
    // runTime.timeOutputValue() after ++runTime, for the conditions that sample a Function1 of time at their update
    // (uniformTotalPressure's p0, rotatingTotalPressure's omega); an arm that carries none ignores it
    virtual void setTime(scalar /*time*/) {}
    // the state syringePressure and plenumPressure carry, as their write() emits it, per p patch (ams; plenumDensity and
    // plenumTemperature); an arm that carries none returns none
    virtual std::map<std::string, std::string> pressureFamilyEntries(int /*precision*/) const { return {}; }
    // the codedMixed (U, p), exprMixed (p) and externalWallHeatFluxTemperature (T) patches' state, as
    // mixedFvPatchField::write emits it before the value (refValue, refGradient, valueFraction, source), per patch of
    // `field`; an arm that carries none returns none
    virtual std::map<std::string, std::string> mixedStateEntries(
        const std::string& /*field*/,
        int /*precision*/) const
    {
        return {};
    }
    // the reports of the steps since the last flush, in step order
    virtual std::vector<StepReport> flush() = 0;
    virtual int pending() const = 0;
    // how many reports the arm keeps before it must be flushed
    virtual int window() const = 0;
    // the state into `s` (the device arm copies it back; the host arm's is already there)
    virtual void download(State& s) = 0;
    // deltaT * the sum over steps of what left through the boundary: mass, momentum, energy (diagnostics)
    virtual void boundaryOutflow(scalar& mass, vector& mom, scalar& energy) const = 0;
    // over the steps and the faces where U, p or T is inletOutlet: how many took the inflow branch (phi < 0), of all
    virtual void inletOutletInflow(long long& inflow, long long& faceSteps) const = 0;
    virtual std::size_t deviceBytes() const { return 0; }
    // mesh.update() after ++runTime (milestone K): the CUDA arm's; returns the motion solver's solve (its log line)
    virtual SolverPerformance moveMesh(scalar /*time*/, scalar /*deltaT*/, label /*timeIndex*/)
    {
        throw std::runtime_error("brae rhoCentralFoam: this arm does not move a mesh.");
    }
    // the largest discrete space-conservation residual |V - V0 - deltaT*sum(meshPhi)|/V over the run (a diagnostic)
    virtual scalar gclMax() const { return 0; }
    // RAS (milestone J): the model's fields for writing; false when laminar
    struct TurbulenceOut { std::vector<scalar> k, kB, omega, omegaB, nut, nutB, alphat, alphatB; };
    virtual bool turbulenceFields(TurbulenceOut& /*o*/) const { return false; }
    // LTS (milestone I): the cells' rDeltaT as the last step's setRDeltaT.H left it; null when not LTS
    virtual const std::vector<scalar>* rDeltaT() const { return nullptr; }
    // maxwellSlipU's mixed state for writing (refValue, valueFraction), one entry a face in Case::msFaces order, as the
    // last updateCoeffs left them; false when the case has no maxwellSlipU patch
    virtual bool maxwellSlipState(std::vector<vector>& /*refValue*/, std::vector<scalar>& /*valueFraction*/) const
    {
        return false;
    }
    // the viscous correctors' unconserved remainder, deltaT*sum(b - A x) over the run (milestone G); 0 inviscid
    virtual void solveResidual(vector& mom, scalar& energy) const { mom = vector{0, 0, 0}; energy = 0; }
    // the remainder unsigned, and the per-solve identity's largest error (rhoCentralViscous.cuh); 0 inviscid
    virtual void solveResidualL1(vector& mom, scalar& energy) const { mom = vector{0, 0, 0}; energy = 0; }
    virtual void solveIdentity(vector& mom, scalar& energy) const { mom = vector{0, 0, 0}; energy = 0; }
};

// Integral diagnostics of a state: totals of V*rho, V*rhoU, V*rhoE, and the extrema the positivity check reads.
struct Integrals
{
    long double mass = 0, energy = 0;
    long double mom[3] = {0, 0, 0};
    scalar minRho = 0, minP = 0, minT = 0, minE = 0;
    scalar maxRho = 0, maxP = 0, maxT = 0, maxMagU = 0;
    // sum over the cells of ulp(|q|)*V: one unit in the last place of each cell's total, the scale of one rounding
    // of the conservative update (diag roundoff); for momentum, of |rhoU| in every component
    long double ulpMass = 0, ulpEnergy = 0;
    long double ulpMom[3] = {0, 0, 0};
};
Integrals integrals(const Case& cs, const State& s);

// Writes <caseDir>/<clock's time name>: uniform/time first (Time::writeTimeDict; left out under the control
// noUniformTime), then U, p, T, rho as OpenFOAM's AUTO_WRITE fields, at the case's writePrecision.
void writeTime(const Case& cs, const State& s, const RunClock& clock, bool uniformTime = true);

// The whole run. onDevice selects the arm; control is a gate's negative control (rhoCentralState.cuh says which arm).
int runRhoCentralFoam(const std::string& caseDir, bool onDevice, int control);

} // namespace rhoCentral
} // namespace brae
