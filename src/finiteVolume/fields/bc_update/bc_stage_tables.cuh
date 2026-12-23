#pragma once
// brae::bc -- THE BOUNDARY-CONDITION INSTANTS OF EACH SOLVER, in OpenFOAM v2412's order (bc_stages.cuh).
//
// One table per solver's flow part and one per turbulence closure; a schedule declares the solver's, then its
// closure's (declareSolver). Every row names its OpenFOAM file and line. The paths are relative to
//   SF  applications/solvers/incompressible/simpleFoam      PF  applications/solvers/incompressible/pimpleFoam
//   RS  applications/solvers/compressible/rhoSimpleFoam     RC  applications/solvers/compressible/rhoCentralFoam
//   IF  applications/solvers/multiphase/interFoam           VoF applications/solvers/multiphase/VoF
//   TM  src/TurbulenceModels/turbulenceModels               TH  src/thermophysicalModels/basic
// A row is an instant at which the driver calls StageSchedule::run; loops (outer, pressure and non-orthogonal
// correctors, alpha sub-cycles) repeat their rows, and a row inside an `if` of the OpenFOAM source (the momentum
// solve under momentumPredictor, the viscous half of rhoCentralFoam) runs only where that branch does.
//
// What OpenFOAM does between the rows does not touch a boundary condition: fvc operators read the stored patch values,
// UEqn.relax() and fvOptions.constrain() the matrix, setReference the matrix, adjustPhi the flux (a reduction, not a
// boundary update).
#include "bc_stages.cuh"

namespace brae {
namespace bc {

constexpr BcField kNoField = BcField::count;

// simpleFoam.C:98-117 -- UEqn.H, pEqn.H, laminarTransport.correct() (Newtonian: nothing), turbulence->correct()
inline constexpr StageSpec kSimpleFoamStages[] = {
    {Instant::timeAdvance, BcEvent::timeAdvance, kNoField, "SF/simpleFoam.C:98 simple.loop()"},
    {Instant::UAssignMRF, BcEvent::assign, BcField::U, "SF/UEqn.H:3 (MRF)"},
    {Instant::UConstruct, BcEvent::construct, BcField::U, "SF/UEqn.H:5"},
    {Instant::UEvaluateSolve, BcEvent::evaluate, BcField::U, "SF/UEqn.H:21 (momentumPredictor)"},
    {Instant::HbyAConstrain, BcEvent::constrain, BcField::U, "SF/pEqn.H:3"},
    {Instant::pConstrain, BcEvent::constrain, BcField::p, "SF/pEqn.H:21"},
    {Instant::pConstruct, BcEvent::construct, BcField::p, "SF/pEqn.H:28 (each non-orthogonal pass)"},
    {Instant::pEvaluateSolve, BcEvent::evaluate, BcField::p, "SF/pEqn.H:33 (each non-orthogonal pass)"},
    {Instant::pAssignRelax, BcEvent::assign, BcField::p, "SF/pEqn.H:44"},
    {Instant::UAssignCorrect, BcEvent::assign, BcField::U, "SF/pEqn.H:47"},
    {Instant::UEvaluateCorrect, BcEvent::evaluate, BcField::U, "SF/pEqn.H:48"},
};

// pimpleFoam.C:136-182 -- ++runTime, then per outer corrector UEqn.H, pEqn.H per pressure corrector, and the closure
// where turbCorr() (turbOnFinalIterOnly: the final outer corrector only)
inline constexpr StageSpec kPimpleFoamStages[] = {
    {Instant::timeAdvance, BcEvent::timeAdvance, kNoField, "PF/pimpleFoam.C:136 ++runTime"},
    {Instant::meshUpdate, BcEvent::evaluate, BcField::U,
     "PF/pimpleFoam.C:143-158 (dynamic mesh: controlledUpdate, correctPhi.H -> CorrectPhi/correctUphiBCs.C:58)"},
    {Instant::UAssignMRF, BcEvent::assign, BcField::U, "PF/UEqn.H:3 (MRF)"},
    {Instant::UConstruct, BcEvent::construct, BcField::U, "PF/UEqn.H:5"},
    {Instant::UEvaluateSolve, BcEvent::evaluate, BcField::U, "PF/UEqn.H:21 (momentumPredictor)"},
    {Instant::HbyAConstrain, BcEvent::constrain, BcField::U, "PF/pEqn.H:2"},
    {Instant::pConstrain, BcEvent::constrain, BcField::p, "PF/pEqn.H:36"},
    {Instant::pConstruct, BcEvent::construct, BcField::p, "PF/pEqn.H:43 (each non-orthogonal pass)"},
    {Instant::pEvaluateSolve, BcEvent::evaluate, BcField::p, "PF/pEqn.H:48 (each non-orthogonal pass)"},
    {Instant::pAssignRelax, BcEvent::assign, BcField::p, "PF/pEqn.H:59"},
    {Instant::UAssignCorrect, BcEvent::assign, BcField::U, "PF/pEqn.H:61"},
    {Instant::UEvaluateCorrect, BcEvent::evaluate, BcField::U, "PF/pEqn.H:62"},
};

// rhoSimpleFoam.C:70-87 -- UEqn.H, EEqn.H, pEqn.H (or pcEqn.H under consistent), turbulence->correct()
inline constexpr StageSpec kRhoSimpleFoamStages[] = {
    {Instant::timeAdvance, BcEvent::timeAdvance, kNoField, "RS/rhoSimpleFoam.C:70 simple.loop()"},
    {Instant::UAssignMRF, BcEvent::assign, BcField::U, "RS/UEqn.H:3 (MRF)"},
    {Instant::UConstruct, BcEvent::construct, BcField::U, "RS/UEqn.H:5"},
    {Instant::UEvaluateSolve, BcEvent::evaluate, BcField::U, "RS/UEqn.H:19"},
    {Instant::heConstruct, BcEvent::construct, BcField::he, "RS/EEqn.H:4"},
    {Instant::TEvaluateInEnergy, BcEvent::evaluate, BcField::T,
     "TH/derivedFvPatchFields/fixedEnergy/fixedEnergyFvPatchScalarField.C:108 (and gradientEnergy, mixedEnergy)"},
    {Instant::heEvaluateSolve, BcEvent::evaluate, BcField::he, "RS/EEqn.H:26"},
    {Instant::thermoCorrect, BcEvent::thermoCorrect, BcField::T, "RS/EEqn.H:30"},
    {Instant::rhoAssignThermoFirst, BcEvent::assign, BcField::rho, "RS/pcEqn.H:1 (consistent only)"},
    {Instant::HbyAConstrain, BcEvent::constrain, BcField::U, "RS/pEqn.H:3 (pcEqn.H:5)"},
    {Instant::pConstrain, BcEvent::constrain, BcField::p, "RS/pEqn.H:12 (pcEqn.H:16)"},
    {Instant::pConstruct, BcEvent::construct, BcField::p,
     "RS/pEqn.H:61, transonic :30 (pcEqn.H:72, :38), each non-orthogonal pass"},
    {Instant::pEvaluateSolve, BcEvent::evaluate, BcField::p,
     "RS/pEqn.H:72, transonic :44 (pcEqn.H:83, :52), each non-orthogonal pass"},
    {Instant::pAssignRelax, BcEvent::assign, BcField::p, "RS/pEqn.H:84 (pcEqn.H:97)"},
    {Instant::UAssignCorrect, BcEvent::assign, BcField::U, "RS/pEqn.H:86"},
    {Instant::UEvaluateCorrect, BcEvent::evaluate, BcField::U, "RS/pEqn.H:87 (pcEqn.H:100)"},
    {Instant::pEvaluateLimited, BcEvent::evaluate, BcField::p,
     "RS/pEqn.H:102 (pcEqn.H:115), where pressureControl.limit (:90) or the closed volume moved p"},
    {Instant::rhoAssignThermo, BcEvent::assign, BcField::rho, "RS/pEqn.H:105, relax :109 (pcEqn.H:118, :122)"},
};

// interFoam.C:105-171 -- ++runTime, then per outer corrector the mesh update, alphaEqnSubCycle.H, mixture.correct(),
// UEqn.H, pEqn.H per pressure corrector, the closure where turbCorr()
inline constexpr StageSpec kInterFoamStages[] = {
    {Instant::timeAdvance, BcEvent::timeAdvance, kNoField, "IF/interFoam.C:105 ++runTime"},
    {Instant::meshUpdate, BcEvent::evaluate, BcField::U, "IF/interFoam.C:112-141 (dynamic mesh, correctPhi.H)"},
    {Instant::alphaSubCycleTime, BcEvent::timeAdvance, BcField::alpha1,
     "VoF/alphaEqnSubCycle.H:19-23 (nAlphaSubCycles > 1: the sub-step's time and index)"},
    {Instant::alphaConstruct, BcEvent::construct, BcField::alpha1, "VoF/alphaEqn.H:103 (MULESCorr)"},
    {Instant::alphaEvaluateSolve, BcEvent::evaluate, BcField::alpha1, "VoF/alphaEqn.H:122 (MULESCorr)"},
    {Instant::alphaEvaluateLimiter, BcEvent::evaluate, BcField::alpha1,
     "VoF/alphaEqn.H:136, :183 (MULES::correct, CMULESTemplates.C:75), :210 (explicitSolve, MULESTemplates.C:168, :80)"},
    {Instant::alphaContactAngle, BcEvent::constrain, BcField::alpha1,
     "VoF/alphaEqn.H:154, :225 mixture.correct() -> interfaceProperties.C:253 calculateK, :102 acap.evaluate()"},
    {Instant::alphaRhoAssign, BcEvent::assign, BcField::rho, "VoF/alphaEqnSubCycle.H:36"},
    {Instant::mixtureCorrect, BcEvent::constrain, BcField::alpha1, "IF/interFoam.C:154"},
    {Instant::UAssignMRF, BcEvent::assign, BcField::U, "IF/UEqn.H:1 (MRF)"},
    {Instant::UConstruct, BcEvent::construct, BcField::U, "IF/UEqn.H:3"},
    {Instant::UEvaluateSolve, BcEvent::evaluate, BcField::U, "IF/UEqn.H:18 (momentumPredictor)"},
    {Instant::HbyAConstrain, BcEvent::constrain, BcField::U, "IF/pEqn.H:12"},
    {Instant::pConstrain, BcEvent::constrain, BcField::p_rgh, "IF/pEqn.H:39"},
    {Instant::pConstruct, BcEvent::construct, BcField::p_rgh, "IF/pEqn.H:45 (each non-orthogonal pass)"},
    {Instant::pEvaluateSolve, BcEvent::evaluate, BcField::p_rgh, "IF/pEqn.H:50 (each non-orthogonal pass)"},
    {Instant::pAssignRelax, BcEvent::assign, BcField::p_rgh, "IF/pEqn.H:56"},
    {Instant::UAssignCorrect, BcEvent::assign, BcField::U, "IF/pEqn.H:58"},
    {Instant::UEvaluateCorrect, BcEvent::evaluate, BcField::U, "IF/pEqn.H:59"},
    {Instant::pAssignFromPrgh, BcEvent::assign, BcField::p, "IF/pEqn.H:72 (and :82 where p needs a reference)"},
};

// rhoCentralFoam.C:93-290 -- no boundary is evaluated before the explicit flux, which reads the values the previous
// step left (rho's from :288, rhoU's from :233 or :243, e's and psi's from :265-266 or :277-280)
inline constexpr StageSpec kRhoCentralFoamStages[] = {
    {Instant::timeAdvance, BcEvent::timeAdvance, kNoField, "RC/rhoCentralFoam.C:93 ++runTime (:190 under LTS)"},
    {Instant::meshUpdate, BcEvent::timeAdvance, kNoField, "RC/rhoCentralFoam.C:96 mesh.update()"},
    {Instant::rhoConstruct, BcEvent::construct, BcField::rho, "RC/rhoCentralFoam.C:224"},
    {Instant::rhoEvaluateSolve, BcEvent::evaluate, BcField::rho, "RC/rhoCentralFoam.C:224"},
    {Instant::rhoUConstruct, BcEvent::construct, BcField::rhoU, "RC/rhoCentralFoam.C:227"},
    {Instant::rhoUEvaluateSolve, BcEvent::evaluate, BcField::rhoU, "RC/rhoCentralFoam.C:227"},
    {Instant::UAssignFromRhoU, BcEvent::assign, BcField::U, "RC/rhoCentralFoam.C:229-231 (cells)"},
    {Instant::UEvaluateFromRhoU, BcEvent::evaluate, BcField::U, "RC/rhoCentralFoam.C:232"},
    {Instant::rhoUAssignBoundary, BcEvent::assign, BcField::rhoU, "RC/rhoCentralFoam.C:233"},
    {Instant::UConstruct, BcEvent::construct, BcField::U, "RC/rhoCentralFoam.C:237 (viscous)"},
    {Instant::UEvaluateSolve, BcEvent::evaluate, BcField::U, "RC/rhoCentralFoam.C:237 (viscous)"},
    {Instant::rhoUAssign, BcEvent::assign, BcField::rhoU, "RC/rhoCentralFoam.C:243 (viscous)"},
    {Instant::rhoEConstruct, BcEvent::construct, BcField::rhoE, "RC/rhoCentralFoam.C:257"},
    {Instant::rhoEEvaluateSolve, BcEvent::evaluate, BcField::rhoE, "RC/rhoCentralFoam.C:257"},
    {Instant::eAssignFromRhoE, BcEvent::assign, BcField::he, "RC/rhoCentralFoam.C:264"},
    {Instant::eEvaluateFromRhoE, BcEvent::evaluate, BcField::he, "RC/rhoCentralFoam.C:265"},
    {Instant::TEvaluateInEnergy, BcEvent::evaluate, BcField::T,
     "inside :265 and :275, fixedEnergyFvPatchScalarField.C:108 (gradientEnergy, mixedEnergy)"},
    {Instant::thermoCorrect, BcEvent::thermoCorrect, BcField::T, "RC/rhoCentralFoam.C:266"},
    {Instant::rhoEAssignBoundary, BcEvent::assign, BcField::rhoE, "RC/rhoCentralFoam.C:267"},
    {Instant::eConstructViscous, BcEvent::construct, BcField::he, "RC/rhoCentralFoam.C:275 (viscous)"},
    {Instant::eEvaluateSolveViscous, BcEvent::evaluate, BcField::he, "RC/rhoCentralFoam.C:275 (viscous)"},
    {Instant::thermoCorrectViscous, BcEvent::thermoCorrect, BcField::T, "RC/rhoCentralFoam.C:280 (viscous)"},
    {Instant::rhoEAssign, BcEvent::assign, BcField::rhoE, "RC/rhoCentralFoam.C:281 (viscous)"},
    {Instant::pAssignFromRho, BcEvent::assign, BcField::p, "RC/rhoCentralFoam.C:285-286 (cells)"},
    {Instant::pEvaluateFromRho, BcEvent::evaluate, BcField::p, "RC/rhoCentralFoam.C:287"},
    {Instant::rhoAssignBoundary, BcEvent::assign, BcField::rho, "RC/rhoCentralFoam.C:288"},
};

// ---- the closures: turbulence->correct() --------------------------------------------------------------------------

// kEpsilon::correct (RNGkEpsilon and realizableKE have the same order of boundary events)
inline constexpr StageSpec kKEpsilonStages[] = {
    {Instant::dissipationUpdateCoeffs, BcEvent::updateCoeffs, BcField::epsilon, "TM/RAS/kEpsilon/kEpsilon.C:247"},
    {Instant::dissipationConstruct, BcEvent::construct, BcField::epsilon, "TM/RAS/kEpsilon/kEpsilon.C:252"},
    {Instant::dissipationEvaluateSolve, BcEvent::evaluate, BcField::epsilon, "TM/RAS/kEpsilon/kEpsilon.C:268"},
    {Instant::dissipationBound, BcEvent::assign, BcField::epsilon,
     "TM/RAS/kEpsilon/kEpsilon.C:270 -> src/finiteVolume/cfdTools/general/bound/bound.C:59"},
    {Instant::kConstruct, BcEvent::construct, BcField::k, "TM/RAS/kEpsilon/kEpsilon.C:273"},
    {Instant::kEvaluateSolve, BcEvent::evaluate, BcField::k, "TM/RAS/kEpsilon/kEpsilon.C:288"},
    {Instant::kBound, BcEvent::assign, BcField::k, "TM/RAS/kEpsilon/kEpsilon.C:290"},
    {Instant::nutEvaluate, BcEvent::evaluate, BcField::nut, "TM/RAS/kEpsilon/kEpsilon.C:292 -> :46"},
};

// kOmegaSSTBase::correct
inline constexpr StageSpec kKOmegaSSTStages[] = {
    {Instant::dissipationUpdateCoeffs, BcEvent::updateCoeffs, BcField::omega, "TM/Base/kOmegaSST/kOmegaSSTBase.C:541"},
    {Instant::dissipationConstruct, BcEvent::construct, BcField::omega, "TM/Base/kOmegaSST/kOmegaSSTBase.C:570"},
    {Instant::dissipationEvaluateSolve, BcEvent::evaluate, BcField::omega, "TM/Base/kOmegaSST/kOmegaSSTBase.C:593"},
    {Instant::dissipationBound, BcEvent::assign, BcField::omega, "TM/Base/kOmegaSST/kOmegaSSTBase.C:595"},
    {Instant::kConstruct, BcEvent::construct, BcField::k, "TM/Base/kOmegaSST/kOmegaSSTBase.C:600"},
    {Instant::kEvaluateSolve, BcEvent::evaluate, BcField::k, "TM/Base/kOmegaSST/kOmegaSSTBase.C:618"},
    {Instant::kBound, BcEvent::assign, BcField::k, "TM/Base/kOmegaSST/kOmegaSSTBase.C:620"},
    {Instant::nutEvaluate, BcEvent::evaluate, BcField::nut, "TM/Base/kOmegaSST/kOmegaSSTBase.C:623 -> :124"},
};

// SpalartAllmarasBase::correct
inline constexpr StageSpec kSpalartAllmarasStages[] = {
    {Instant::nuTildaConstruct, BcEvent::construct, BcField::nuTilda,
     "TM/Base/SpalartAllmaras/SpalartAllmarasBase.C:466"},
    {Instant::nuTildaEvaluateSolve, BcEvent::evaluate, BcField::nuTilda,
     "TM/Base/SpalartAllmaras/SpalartAllmarasBase.C:485"},
    {Instant::nuTildaBound, BcEvent::assign, BcField::nuTilda, "TM/Base/SpalartAllmaras/SpalartAllmarasBase.C:487"},
    {Instant::nuTildaEvaluate, BcEvent::evaluate, BcField::nuTilda,
     "TM/Base/SpalartAllmaras/SpalartAllmarasBase.C:488"},
    {Instant::nutEvaluate, BcEvent::evaluate, BcField::nut, "TM/Base/SpalartAllmaras/SpalartAllmarasBase.C:491"},
};

// a compressible closure's correctNut ends in alphat's evaluate (EddyDiffusivity), after nut's
inline constexpr StageSpec kCompressibleAlphatStages[] = {
    {Instant::alphatEvaluate, BcEvent::evaluate, BcField::alphat,
     "src/TurbulenceModels/compressible/EddyDiffusivity/EddyDiffusivity.C:39"},
};

enum class Closure
{
    laminar,
    kEpsilon,
    kOmegaSST,
    SpalartAllmaras
};

enum class Solver
{
    simpleFoam,
    pimpleFoam,
    rhoSimpleFoam,
    interFoam,
    rhoCentralFoam
};

template <std::size_t N>
inline void declareTable(StageSchedule& s, const StageSpec (&t)[N])
{
    s.declare(t, static_cast<int>(N));
}

// A solver's schedule: its flow table, then its closure's (where its loop calls turbulence->correct()), then alphat's
// for a compressible closure
inline void declareSolver(StageSchedule& s, Solver solver, Closure closure)
{
    switch (solver)
    {
    case Solver::simpleFoam: declareTable(s, kSimpleFoamStages); break;
    case Solver::pimpleFoam: declareTable(s, kPimpleFoamStages); break;
    case Solver::rhoSimpleFoam: declareTable(s, kRhoSimpleFoamStages); break;
    case Solver::interFoam: declareTable(s, kInterFoamStages); break;
    case Solver::rhoCentralFoam: declareTable(s, kRhoCentralFoamStages); break;
    }
    switch (closure)
    {
    case Closure::laminar: break;
    case Closure::kEpsilon: declareTable(s, kKEpsilonStages); break;
    case Closure::kOmegaSST: declareTable(s, kKOmegaSSTStages); break;
    case Closure::SpalartAllmaras: declareTable(s, kSpalartAllmarasStages); break;
    }
    if (closure != Closure::laminar && (solver == Solver::rhoSimpleFoam || solver == Solver::rhoCentralFoam))
    {
        declareTable(s, kCompressibleAlphatStages);
    }
}

} // namespace bc
} // namespace brae
