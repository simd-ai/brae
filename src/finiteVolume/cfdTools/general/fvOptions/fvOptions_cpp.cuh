#pragma once
// _cpp REFERENCE -- OpenFOAM's fvOptions framework, plus explicitPorositySource/DarcyForchheimer.
//
// provenance:
//   openfoam:
//     fvOption.H / fvOptionList.C        the option list and its three hooks
//     cellSetOption.C                    selectionMode / cellZone / cellSet / all
//     explicitPorositySource.C:addSup    porosityEqn built, then `eqn -= porosityEqn`
//     porosityModel.C:addResistance      transformModelData then correct(UEqn)
//     DarcyForchheimer.C:correct         kinematic UEqn -> apply(..., one, nu, U)
//     DarcyForchheimerTemplates.C:apply  the resistance itself
//     DarcyForchheimer.C:calcTransformModelData   D = csys(diag(d)),  F = csys(diag(0.5*f))
//   brae:
//     reference: src/finiteVolume/cfdTools/general/fvOptions/fvOptions_cpp.cu
//     tests:     tests/test_fvoptions_cpp.cu, tests/fvoptions_vs_openfoam.sh
//
// THIS IS A FRAMEWORK PLUS ONE SOURCE, and the split is deliberate. ofscan counts 46 fv::option
// implementations; the framework (dictionary, cell selection, the three hooks UEqn.H and pEqn.H call)
// is shared by all of them, and each source is separate work. Reading the framework as "fvOptions is
// supported" would be exactly the silent-substitution failure this port exists to prevent, so an option
// whose `type` is not implemented is REFUSED BY NAME rather than skipped.
//
// THE THREE HOOKS, from simpleFoam's own text:
//     UEqn.H:11   == fvOptions(U)                 a source/sink on the momentum equation
//     UEqn.H:17   fvOptions.constrain(UEqn)       setValues-style constraints
//     UEqn.H:23   fvOptions.correct(U)            post-solve field manipulation
// Only the first is implemented here; the other two are refused when an option needs them.
//
// THE SIGN, which passes through two negations and is worth stating once. explicitPorositySource builds
// a porosityEqn and does `eqn -= porosityEqn` into the fvOptions matrix; simpleFoam then writes
// `UEqn == fvOptions(U)`, i.e. UEqn - optionsEqn. The two negations cancel, so the NET effect on the
// momentum matrix is the porosity equation as written:
//     diag[c]   += V[c]*isoCd
//     source[c] -= V[c]*((Cd - I*isoCd) & U[c])
// A port that applied only one of the negations gets a porosity that ACCELERATES the flow.
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "ldu_matrix.cuh"
#include <map>
#include <string>
#include <vector>

namespace brae {
namespace cpu {
namespace fvOptions {

// One fv::option. Only explicitPorositySource/DarcyForchheimer is implemented; `unsupported` carries the
// type name of anything else so the caller can refuse it by name.
struct Option
{
    // A rotorDiskSource: implemented, but its parameters and geometry come from readFvOptions
    // and the mesh rather than from this list. Recorded so the driver knows one is present.
    bool rotorDisk = false;
        bool actuationDisk = false;   // actuationDiskSource: built from readFvOptions, not from here

    std::string        name;
    std::string        type;
    bool               active = true;
    std::vector<label> cells;                 // resolved by cellSetOption's rules; empty => all cells
    bool               allCells = false;
    // ...AND THE SELECTION ITSELF, kept because OpenFOAM RE-SELECTS rather than maps. cellSetOption::
    // isActive() re-runs setCellSelection() whenever the mesh is topoChanging (cellSetOption.C:383-396),
    // so after a topology change the cells come from the selection again and not from the labels it gave
    // last time: a cellZone resolves against the LIVE, renumbered zone (:278-300), where the labels
    // themselves would name a fraction of it -- a split zone cell gains its seven children.
    // `cellSet` is the one mode where re-selecting and keeping are the same numbers, and that too is
    // OpenFOAM's own behaviour: it reads the set from disk again (:269-276), in the ORIGINAL numbering.
    std::string        selectionMode;         // all | cellZone | cellSet, as the dictionary spells it
    std::string        selectionName;         // the zone or set it names
    std::string        unsupported;           // non-empty => this option's type is not implemented

    // DarcyForchheimer, already transformed into the global frame with the 0.5 folded into F.
    tensor D{};
    tensor F{};

    // fixedCoeff (porosityModels::fixedCoeff), the OTHER explicitPorositySource model. Its resistance is
    //     Cd = rho*(alpha + beta*|U|),  Udiag += V*tr(Cd),  Usource -= V*((Cd - I*tr(Cd)) & U)
    // (fixedCoeff.C:apply). alpha and beta are diagonal in the coordinate system's frame and transformed
    // into the global one exactly as d and f are. `rho` is NOT the local density: fixedCoeff::correct
    // reads `rhoRef` from the dict when the equation is force-dimensioned and uses 1 otherwise, which is
    // the same dispatch-on-dimensions DarcyForchheimer makes.
    // fvOptions CONSTRAINTS. These are not source terms: OpenFOAM applies them as eqn.setValues(cells,
    // values), which forces the value in those cells AND removes the coupling from their neighbours'
    // equations. Overwriting the field after the solve is NOT the same thing -- the neighbours would have
    // been solved against the unconstrained value.
    //   fixedTemperatureConstraint (mode uniform): setValues(cells, he(p, Tuniform, cells))
    //   FixedValueConstraint<scalar>:              setValues(cells, fieldValues[field])
    enum class Constraint { none, fixedTemperature, scalarFixedValue };
    Constraint constraint = Constraint::none;
    scalar     Tuniform   = 0.0;
    std::vector<std::pair<std::string, scalar>> fieldValues;

    bool   fixedCoeff = false;
    tensor alpha{};
    tensor beta{};
    scalar rhoRef = 1.0;

    // THE MANGROVE PAIR (src/waveModels/fvOptions): a vegetation drag and added mass on U, and the
    // turbulence it produces on k and epsilon, both over cellZones listed under `regions`.
    //   multiphaseMangrovesSource.C:36-101      dragCoeff = 0.5*Cd*a*N*|U|, inertiaCoeff =
    //                                           0.25*(Cm + 1)*pi*a^2*N, per region, assigned in order
    //   multiphaseMangrovesSource.C:125-143     addSup(rho, eqn): eqn += -Sp(rho*dragCoeff, U)
    //                                                                   - rho*inertiaCoeff*ddt(U)
    //   multiphaseMangrovesTurbulenceModel.C    kCoeff = Ckp*Cd*a*N*|U|, epsilonCoeff = Cep*Cd*a*N*|U|;
    //                                           addSup(eqn): eqn += -Sp(coeff, k or epsilon)
    enum class Mangroves { none, source, turbulence };
    Mangroves mangroves = Mangroves::none;
    struct MangroveRegion
    {
        std::string        name;
        std::vector<label> cells;
        scalar a = 1;
        scalar N = 1;
        scalar Cm = 1;
        scalar Cd = 1;
        scalar Ckp = 1;
        scalar Cep = 1;
    };
    std::vector<MangroveRegion> mangroveRegions;
};

struct OptionList
{
    std::vector<Option> options;
    bool empty() const { return options.empty(); }
    // The first ACTIVE option whose type this port does not implement, or "" when all are implemented.
    //
    // `implementedByCaller` names types the CALLING DRIVER applies OUTSIDE this list. The catch-all in
    // read() marks every type it does not build an Option for -- which is right, because a driver that
    // does nothing with an option must refuse it -- but the rhoSimpleFoam mirror applies
    // limitTemperature in its own energy step (rhoSimpleFoam_cpp.cu, and device_fvoptions.cu's
    // limitEnergyKernel on the CUDA arm), so for that driver the catch-all was refusing a case brae
    // runs. The list is a CALLER's promise, not a global exemption: every other driver still refuses
    // the same type by passing nothing.
    std::string firstUnsupported(const std::vector<std::string>& implementedByCaller = {}) const;
};

// Read system/fvOptions or constant/fvOptions (OpenFOAM looks in both). Absent file => empty list.
OptionList read(const std::string& caseDir, const PrimitiveMesh& m);

// A cellSetOption's time window (cellSetOption.C:436-440), from its coefficients, held against the case's run
// [startTime, endTime] on pimpleFoam's rule (gpuPimpleFoam.cu:197-205): "" with no window, a negative timeStart (always
// on, cellSetOptionI.H:43-52) or one that covers the run; else why the option, applied at every step, cannot be
// carried. A timeStart with no duration stops OpenFOAM (:438-440)
std::string windowNotCovering(const std::string& caseDir, const FoamDict& coeffs);

// ...and the SAME resolution again on the mesh as it stands now, which is what OpenFOAM does at every
// topology change. `zones` is the LIVE cellZone map -- the caller's, carried through the change -- and
// `polyMeshDir` is only read by the cellSet mode, which is the one OpenFOAM re-reads from disk too.
// Every ACTIVE option is re-selected; an inactive one is left alone, as OpenFOAM's isActive() short-
// circuits before the refresh.
void reselect(
    OptionList&                                      list,
    const std::map<std::string, std::vector<label>>& zones,
    const std::string&                               polyMeshDir);

// UEqn.H's `== fvOptions(U)`, for a KINEMATIC momentum equation (nu, not mu -- DarcyForchheimer.C
// dispatches on UEqn.dimensions() and takes the `one`/nu branch when the equation is not in force units).
void addSup(
    const OptionList&             opts,
    FvVectorMatrix&               UEqn,
    const GeometricField<vector>& U,
    scalar                        nu,
    const FvGeometry&             g,
    // TRUE for a FORCE-dimensioned momentum equation, which is rhoSimpleFoam's. Both porosity models
    // branch on UEqn.dimensions() in OpenFOAM: fixedCoeff::correct reads `rhoRef` from the dict when the
    // equation is in force units and uses 1 otherwise (fixedCoeff.C:202-207). Passing this rather than
    // inspecting dimensions keeps the _cpp reference free of a dimension set it does not carry.
    bool                          forceDimensions = false,
    // COMPRESSIBLE DarcyForchheimer takes PER-CELL fields, not the scalar nu:
    //     Cd = mu[celli]*D + (rho[celli]*mag(U[celli]))*F     (DarcyForchheimerTemplates.C:53)
    // with mu the LAMINAR dynamic viscosity ("thermo:mu", DarcyForchheimer.C:64) and rho the solver's.
    // Null keeps the incompressible kinematic form (rho = geometricOneField, mu slot carrying nu).
    // Passing forceDimensions=true with a DF option and NO muCell is refused -- the previous behaviour
    // was nu = 0, which zeroed the whole Darcy term and ran the Forchheimer half without rho, silently.
    const std::vector<scalar>*    rhoCell = nullptr,
    const std::vector<scalar>*    muCell  = nullptr,
    // U.oldTime() and the time step, for the one source with a time derivative in it -- the mangroves'
    // added mass, rho*inertiaCoeff*ddt(U) (Euler). A mangrove source without them, or without rhoCell,
    // is refused: a steady driver has no ddt to give, and dropping the term would be a different case.
    const std::vector<vector>*    UOld    = nullptr,
    scalar                        deltaT  = 0);

// fvOptions(k) / fvOptions(epsilon) for a SCALAR transport equation, `field` its name: the mangroves'
// turbulence source, -Sp(coeff, field), moved to the matrix as diag += V*coeff. U is the registry's `U`,
// as multiphaseMangrovesTurbulenceModel looks it up. `rhoCell` non-null is the density-weighted lineage
// (addSup(rho, eqn)), which no gate holds and is refused.
void addSup(
    const OptionList&           opts,
    FvScalarMatrix&             eqn,
    const std::string&          field,
    const std::vector<vector>&  U,
    const FvGeometry&           g,
    const std::vector<scalar>*  rhoCell = nullptr);

// fvOptions.constrain(eqn) for a SCALAR equation. `field` is the name the equation solves ("e"/"h" for
// energy, "k", "epsilon", ...); a constraint that does not name it does nothing. The energy equation
// takes fixedTemperatureConstraint, whose value is he(p, Tuniform) -- so the caller supplies the
// conversion rather than this file carrying a thermo.
void constrain(
    const OptionList&           opts,
    FvScalarMatrix&             eqn,
    std::vector<scalar>&        psi,   // setValues writes the constrained value into it, as OF does
    const std::string&          field,
    const PrimitiveMesh&        m,
    const std::vector<FvPatch>& patches,
    // he(p, T) for the fixedTemperatureConstraint; unused by the others. Null means an energy constraint
    // is refused rather than applied with a temperature where an energy belongs -- which is exactly the
    // mistake the EEqn gate caught once already. It takes the CELL PRESSURE as well as T, because
    // OpenFOAM's value is `thermo.he(thermo.p(), Tuni, cells_)` (fixedTemperatureConstraint.C:125-126):
    // a field over p. It used to be he(T) alone, which the caller filled with the perfect-gas closed form
    // -- right for hConst and wrong for a liquid (stage H3.6).
    scalar                    (*heOfPT)(scalar p, scalar T) = nullptr,
    // ...and the pressure it is evaluated at, per cell. Required whenever heOfPT is.
    const std::vector<scalar>*  pCell = nullptr);

} // namespace fvOptions
} // namespace cpu
} // namespace brae
