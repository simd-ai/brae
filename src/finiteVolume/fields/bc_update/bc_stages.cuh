#pragma once
// brae::bc -- BOUNDARY-CONDITION UPDATE STAGES: the instants of a solver's step at which OpenFOAM updates or evaluates
// boundary conditions, in OpenFOAM's order, and the work the boundary-condition families register for them.
//
// OpenFOAM's conditions do not know which solver runs them. They react to a handful of events on their own field:
//   construct      an fvMatrix of the field is built: the constructor runs psi.boundaryFieldRef().updateCoeffs()
//                  (src/finiteVolume/fvMatrices/fvMatrix/fvMatrix.C, the fvMatrix(psi, dims) constructor);
//   updateCoeffs   a model calls X.boundaryFieldRef().updateCoeffs() itself (kEpsilon::correct on epsilon,
//                  kOmegaSSTBase::correct on omega, at the top of correct());
//   evaluate       X.correctBoundaryConditions(), fvMatrix::solve's own included: GeometricBoundaryField::evaluate,
//                  which runs each patch's updateCoeffs where it is not updated() and then its evaluate, which clears
//                  the flag (src/finiteVolume/fields/fvPatchFields/fvPatchField/fvPatchField.C, evaluate);
//   assign         X = expr, X.boundaryFieldRef() == expr, X.relax(): patch values replaced through operator= or
//                  operator==, no updateCoeffs;
//   constrain      constrainHbyA (reads U's patch values), constrainPressure (sets fixedFluxPressure's gradient);
//   thermoCorrect  thermo.correct(): T and the energy's patch values recomputed from each other;
//   timeAdvance    runTime++: the time a Function1 of time is evaluated at, and the time index a once-a-step class
//                  compares with its curTimeIndex_.
// A solver is then described, for its boundaries, by the ordered list of the events its source makes (a StageSpec
// table, bc_stage_tables.cuh, OpenFOAM v2412 file:line on every row), and a family by the events it reacts to.
//
// THE updated() FLAG. fvPatchField::updateCoeffs returns at once when the patch is updated(); construct and
// updateCoeffs set the flag, evaluate clears it. So whether a condition's updateCoeffs runs at an evaluate depends on
// what happened to its field since the last evaluate: after the momentum assembly with no momentum solve in between,
// pEqn.H's first U.correctBoundaryConditions() finds U still updated() and keeps the assembly's coefficients. The
// schedule keeps that flag per field and hands it to every item (StageContext::fieldUpdated); an item registered
// UpdateRule::guarded is skipped where OpenFOAM's guard would skip its updateCoeffs. Two kinds of class ignore the
// guard and register UpdateRule::always: those whose evaluate re-derives the value whatever the flag (symmetry, wedge,
// fluxCorrectedVelocity), and those whose updateCoeffs never sets the flag or ends in its own evaluate (swirlFanVelocity,
// pressureInletOutletVelocity).
//
// COST. Registration is setup-only. StageSchedule::run is a host loop over the items registered at the instant -- the
// families present in the case, usually none to five -- each a plain function-pointer call: no virtual dispatch, no
// allocation, no device call of its own. The work an item does is the update the driver calls directly today, so the
// kernels, copies and waits are the same ones in the same order (tests/test_bc_update_interface.cu counts them).
//
// THE ORDER IS EXPLICIT AND THE SAME ON EVERY RANK. Items run in registration order, and registration depends only on
// what every rank knows alike (the solver, the patch list, the fields' types), never on local face counts: the
// collectives an item makes (bc_patch_global.cuh) then pair up across ranks by construction.
#include "cf_types.cuh"
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {
namespace bc {

enum class BcField : unsigned char
{
    U,
    p,
    p_rgh,
    alpha1,
    k,
    epsilon,
    omega,
    nuTilda,
    nut,
    he,      // h or e, the thermo's energy
    T,
    rho,
    alphat,
    rhoU,    // rhoCentralFoam's conserved variables
    rhoE,
    count
};

inline const char* fieldName(BcField f)
{
    static const char* const names[] = {"U", "p", "p_rgh", "alpha1", "k", "epsilon", "omega", "nuTilda", "nut",
                                        "he", "T", "rho", "alphat", "rhoU", "rhoE"};
    const int i = static_cast<int>(f);
    return i >= 0 && i < static_cast<int>(BcField::count) ? names[i] : "?";
}

enum class BcEvent : unsigned char
{
    timeAdvance,
    updateCoeffs,
    construct,
    evaluate,
    assign,
    constrain,
    thermoCorrect,
    count
};

inline unsigned eventBit(BcEvent e)
{
    return 1u << static_cast<unsigned>(e);
}

inline const char* eventName(BcEvent e)
{
    static const char* const names[] = {"timeAdvance", "updateCoeffs", "construct", "evaluate", "assign", "constrain",
                                        "thermoCorrect"};
    const int i = static_cast<int>(e);
    return i >= 0 && i < static_cast<int>(BcEvent::count) ? names[i] : "?";
}

inline const char* fieldNameOrNone(BcField f)
{
    return f == BcField::count ? "-" : fieldName(f);
}

// whether OpenFOAM's updated() guard decides if updateCoeffs runs at this event
inline bool eventConsultsUpdated(BcEvent e)
{
    return e == BcEvent::construct || e == BcEvent::updateCoeffs || e == BcEvent::evaluate;
}

// THE INSTANTS. One name per distinct OpenFOAM instant across the solvers that declare tables (bc_stage_tables.cuh);
// a solver declares the subset its source has, in its order, each at most once. A driver calls
// StageSchedule::run(instant) at the line of its loop that stands for that instant: the loop structure (outer,
// pressure, non-orthogonal and alpha sub-cycle correctors) stays the driver's own code.
enum class Instant : unsigned char
{
    timeAdvance,               // runTime++ (simple.loop(), ++runTime)
    meshUpdate,                // mesh.update(), and correctPhi's correctUphiBCs: U's fixesValue patches evaluated
    // interFoam's alpha step (VoF/alphaEqnSubCycle.H, VoF/alphaEqn.H)
    alphaSubCycleTime,         // the sub-cycle's clock: the sub-step's time and time index
    alphaConstruct,            // MULESCorr: alpha1Eqn's fvMatrix
    alphaEvaluateSolve,        // alpha1Eqn.solve()
    alphaEvaluateLimiter,      // MULES::correct / MULES::explicitSolve: psi.correctBoundaryConditions()
    alphaContactAngle,         // the alpha step's mixture.correct(): interfaceProperties::calculateK, acap.evaluate()
    alphaRhoAssign,            // rho == alpha1*rho1 + alpha2*rho2
    mixtureCorrect,            // the solver's mixture.correct() after the alpha step: the contact angle again
    // the momentum equation (UEqn.H)
    UAssignMRF,                // MRF.correctBoundaryVelocity(U): the rotating zones' wall patches set (MRF only)
    UConstruct,                // tUEqn's fvMatrix: U's updateCoeffs at the momentum assembly
    UEvaluateSolve,            // solve(UEqn == ...): U.correctBoundaryConditions() at the end of the solve
    // the energy equation (EEqn.H; rhoCentralFoam's viscous e equation)
    heConstruct,               // the energy's fvMatrix: he's updateCoeffs
    TEvaluateInEnergy,         // ...inside which fixedEnergy / gradientEnergy / mixedEnergy evaluate T's patch (Tw.evaluate())
    heEvaluateSolve,           // EEqn.solve()
    thermoCorrect,             // thermo.correct(): T_b from he_b, or he_b from T_b where T fixes its value
    // the pressure corrector (pEqn.H, pcEqn.H)
    rhoAssignThermoFirst,      // rhoSimpleFoam's pcEqn.H: rho = thermo.rho() before HbyA
    HbyAConstrain,             // constrainHbyA: U's patch values read for HbyA's patches
    pConstrain,                // constrainPressure: fixedFluxPressure's gradient from the flux
    pConstruct,                // fvm::laplacian(rAtU, p): p's updateCoeffs, every non-orthogonal pass
    pEvaluateSolve,            // pEqn.solve(): p.correctBoundaryConditions(), every non-orthogonal pass
    pAssignRelax,              // p.relax(): operator==, the patch values blended
    UAssignCorrect,            // U = HbyA - rAtU*fvc::grad(p): U's patches through operator=
    UEvaluateCorrect,          // U.correctBoundaryConditions() after it
    pEvaluateLimited,          // rhoSimpleFoam: p.correctBoundaryConditions() after pressureControl.limit / closed volume
    rhoAssignThermo,           // rho = thermo.rho(), rho.relax()
    pAssignFromPrgh,           // interFoam: p == p_rgh + rho*gh
    // the turbulence closure (turbulence->correct()); `dissipation` is epsilon (kEpsilon) or omega (kOmegaSST)
    dissipationUpdateCoeffs,   // epsilon_.boundaryFieldRef().updateCoeffs() / omega_'s, at the top of correct()
    dissipationConstruct,
    dissipationEvaluateSolve,
    dissipationBound,          // bound(): boundaryFieldRef() = max(..., lower bound), where the bound fires
    kConstruct,
    kEvaluateSolve,
    kBound,
    nuTildaConstruct,
    nuTildaEvaluateSolve,
    nuTildaBound,
    nuTildaEvaluate,           // SpalartAllmaras' explicit nuTilda_.correctBoundaryConditions() after bound
    nutEvaluate,               // correctNut(): nut.correctBoundaryConditions()
    alphatEvaluate,            // EddyDiffusivity::correctNut: alphat_.correctBoundaryConditions()
    // rhoCentralFoam (rhoCentralFoam.C)
    rhoConstruct,              // solve(fvm::ddt(rho) + fvc::div(phi)): rho's fvMatrix...
    rhoEvaluateSolve,          // ...and its solve's evaluate
    rhoUConstruct,
    rhoUEvaluateSolve,
    UAssignFromRhoU,           // U.ref() = rhoU()/rho(): cells only
    UEvaluateFromRhoU,         // U.correctBoundaryConditions()
    rhoUAssignBoundary,        // rhoU.boundaryFieldRef() == rho.boundaryField()*U.boundaryField()
    rhoUAssign,                // viscous: rhoU = rho*U
    rhoEConstruct,
    rhoEEvaluateSolve,
    eAssignFromRhoE,           // e = rhoE/rho - 0.5*magSqr(U)
    eEvaluateFromRhoE,         // e.correctBoundaryConditions(), T's patches inside (TEvaluateInEnergy)
    rhoEAssignBoundary,        // rhoE.boundaryFieldRef() == rho.boundaryField()*(e.boundaryField() + 0.5*magSqr(U.boundaryField()))
    eConstructViscous,         // viscous: the e equation's fvMatrix, T's patches inside its energy conditions
    eEvaluateSolveViscous,
    thermoCorrectViscous,
    rhoEAssign,                // viscous: rhoE = rho*(e + 0.5*magSqr(U))
    pAssignFromRho,            // p.ref() = rho()/psi(): cells only
    pEvaluateFromRho,          // p.correctBoundaryConditions()
    rhoAssignBoundary,         // rho.boundaryFieldRef() == psi.boundaryField()*p.boundaryField()
    count
};

struct StageSpec
{
    Instant instant;
    BcEvent event;
    BcField field;        // BcField::count for an event on no field (timeAdvance)
    const char* ofSite;   // OpenFOAM v2412, file:line
};

enum class UpdateRule : unsigned char
{
    guarded,   // updateCoeffs behind OpenFOAM's updated() guard: skipped where the field is still updated()
    always     // run at every instant it is registered for, whatever the flag
};

// What an item is told at its instant
struct StageContext
{
    Instant instant = Instant::count;
    BcEvent event = BcEvent::count;
    BcField field = BcField::count;
    bool fieldUpdated = false;   // the field's updated() as this event finds it
    int outer = 0;               // outer (PIMPLE) corrector
    int corrector = 0;           // pressure corrector
    int nonOrth = 0;             // non-orthogonal pass
    int subCycle = 0;            // alpha sub-cycle
    bool momentumPredictor = true;
    bool finalIter = false;
    scalar time = 0;
    long timeIndex = 0;
};

using StageFn = void (*)(void* owner, const StageContext& ctx);

struct StageItem
{
    StageFn fn = nullptr;
    void* owner = nullptr;
    UpdateRule rule = UpdateRule::guarded;
    const char* family = "";
};

// A family, for the capability question: which (field, event) pairs its updates need. A solver carries the family
// when its table has every one of them; the factory's carried-family masks (fv_patch_field.cuh's GenericUpdateScope,
// PressureFamilyScope, WallFunctionScope bits) can then be the OR of the families a solver carries, rather than a
// literal each driver keeps.
struct FamilySpec
{
    const char* name;
    BcField field;
    unsigned events;          // eventBit()s
    unsigned genericCarried;  // GenericUpdateCarried bits, 0 if none
    unsigned pressureCarried; // PressureFamilyCarried bits
    unsigned wallCarried;     // WallFunctionCarried bits
};

inline bool tableHas(const StageSpec* table, int n, BcField f, BcEvent e)
{
    for (int i = 0; i < n; ++i)
    {
        if (table[i].field == f && table[i].event == e)
        {
            return true;
        }
    }
    return false;
}

inline bool solverCarries(const StageSpec* table, int n, const FamilySpec& fam)
{
    for (unsigned e = 0; e < static_cast<unsigned>(BcEvent::count); ++e)
    {
        if ((fam.events & (1u << e)) && !tableHas(table, n, fam.field, static_cast<BcEvent>(e)))
        {
            return false;
        }
    }
    return true;
}

class StageSchedule
{
public:
    // The solver's instants, in OpenFOAM's order. Setup only; may be called more than once to append (a flow table,
    // then the closure's).
    void declare(const StageSpec* specs, int n)
    {
        refuseIfSealed("declare");
        for (int i = 0; i < n; ++i)
        {
            const int k = static_cast<int>(specs[i].instant);
            if (k < 0 || k >= static_cast<int>(Instant::count))
            {
                throw std::logic_error("brae: a stage table names an instant out of range");
            }
            if (spec_[k] != nullptr)
            {
                throw std::logic_error("brae: a stage table names one instant twice");
            }
            spec_[k] = &specs[i];
            order_.push_back(specs[i].instant);
        }
    }

    bool has(Instant i) const
    {
        return spec_[static_cast<int>(i)] != nullptr;
    }

    const std::vector<Instant>& order() const
    {
        return order_;
    }

    const StageSpec* spec(Instant i) const
    {
        return spec_[static_cast<int>(i)];
    }

    // A family's work at one instant (setup). An instant this solver does not have is refused by name: the family's
    // update would never run, and the condition would hold its file value.
    void add(Instant i, StageFn fn, void* owner, UpdateRule rule, const char* family)
    {
        refuseIfSealed("add");
        if (!has(i))
        {
            throw std::runtime_error(std::string("brae: the boundary-condition family '") + family
                                     + "' updates at an instant this solver does not have");
        }
        items_[static_cast<int>(i)].push_back(StageItem{fn, owner, rule, family});
    }

    // ...or at every instant of the table with one of `events` on field f, in the table's order (setup). Returns the
    // number of instants it was registered at.
    int addOnEvents(BcField f, unsigned events, StageFn fn, void* owner, UpdateRule rule, const char* family)
    {
        int n = 0;
        for (const Instant i : order_)
        {
            const StageSpec& s = *spec_[static_cast<int>(i)];
            if (s.field == f && (events & eventBit(s.event)))
            {
                add(i, fn, owner, rule, family);
                ++n;
            }
        }
        return n;
    }

    void seal()
    {
        sealed_ = true;
    }

    bool sealed() const
    {
        return sealed_;
    }

    std::size_t itemCount(Instant i) const
    {
        return items_[static_cast<int>(i)].size();
    }

    // The field's updated() flag, as the events so far have left it. Every field starts not updated (a patch field is
    // constructed with updated_ false).
    bool updated(BcField f) const
    {
        return updated_[static_cast<int>(f)];
    }

    // RUN AN INSTANT: each item in registration order (a guarded one only where OpenFOAM's guard lets updateCoeffs
    // run), then the field's flag as the event leaves it. Per step, at the driver's line for the instant.
    void run(Instant i, StageContext ctx)
    {
        const StageSpec* s = spec_[static_cast<int>(i)];
        if (s == nullptr)
        {
            throw std::logic_error("brae: a driver ran a boundary-condition instant its table does not declare");
        }
        const int f = static_cast<int>(s->field);
        const bool hasField = f >= 0 && f < static_cast<int>(BcField::count);
        ctx.instant = i;
        ctx.event = s->event;
        ctx.field = s->field;
        ctx.fieldUpdated = hasField && updated_[f];
        const bool guardSkips = hasField && eventConsultsUpdated(s->event) && updated_[f];
        const std::vector<StageItem>& items = items_[static_cast<int>(i)];
        for (std::size_t k = 0; k < items.size(); ++k)
        {
            const StageItem& it = items[k];
            if (guardSkips && it.rule == UpdateRule::guarded)
            {
                continue;
            }
            it.fn(it.owner, ctx);
        }
        if (hasField && (s->event == BcEvent::construct || s->event == BcEvent::updateCoeffs))
        {
            updated_[f] = true;
        }
        else if (hasField && s->event == BcEvent::evaluate)
        {
            updated_[f] = false;
        }
        if (trace)
        {
            trace->push_back(i);
        }
    }

    // A record of the instants run, for a gate that compares the sequence with OpenFOAM's. Null: nothing kept.
    std::vector<Instant>* trace = nullptr;

private:
    void refuseIfSealed(const char* what) const
    {
        if (sealed_)
        {
            throw std::logic_error(std::string("brae: StageSchedule::") + what + " after seal(): the boundary-condition "
                                   "schedule is fixed at setup");
        }
    }

    const StageSpec* spec_[static_cast<int>(Instant::count)] = {};
    std::vector<StageItem> items_[static_cast<int>(Instant::count)];
    std::vector<Instant> order_;
    bool updated_[static_cast<int>(BcField::count)] = {};
    bool sealed_ = false;
};

} // namespace bc
} // namespace brae
