#pragma once
// radiationP1_cpp.cuh -- OpenFOAM v2412's P1 radiation model as rhoSimpleFoam reaches it through the `radiation`
// fvOption: the host reference the device module is gated against.
//
// provenance:
//   openfoam:
//     src/thermophysicalModels/radiation/radiationModels/P1/P1.C:53-120     G MUST_READ, qr READ_IF_PRESENT, a_ e_ E_
//     src/thermophysicalModels/radiation/radiationModels/P1/P1.C:207-247    calculate(): the G equation and qr
//     src/thermophysicalModels/radiation/radiationModels/P1/P1.C:250-269    Rp(), Ru()
//     src/thermophysicalModels/radiation/radiationModels/radiationModel/radiationModel.C:226-262   correct(), Sh()
//     src/thermophysicalModels/radiation/derivedFvPatchFields/MarshakRadiation/
//         MarshakRadiationFvPatchScalarField.C:69-89, :121-165
//     src/thermophysicalModels/radiation/derivedFvPatchFields/MarshakRadiationFixedTemperature/
//         MarshakRadiationFixedTemperatureFvPatchScalarField.C:69-86, :140-182
//     src/finiteVolume/finiteVolume/laplacianSchemes/gaussLaplacianScheme/gaussLaplacianSchemes.C   the scalar laplacian
//   brae:
//     dictionaries: radiation_properties.cuh
//     tests: tests/test_radiation_p1_cpp.cu against the instrumented model of tools/dumpP1
//
// THE ORDER OF THE ARITHMETIC IS OPENFOAM'S, on purpose: this is the oracle the device module is gated against at
// machine precision, so every expression below keeps the association of the OpenFOAM line it cites.
#include "radiation_properties.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "ldu_matrix.cuh"
#include "pcg.cuh"
#include "primitive_mesh.cuh"

#include <string>
#include <vector>

namespace brae {
namespace radiation {

// The two Marshak conditions P1 updates on G, read from G's own entries
enum class MarshakKind
{
    none,
    marshak,
    marshakFixedTemperature
};

struct MarshakPatch
{
    MarshakKind         kind = MarshakKind::none;
    std::vector<scalar> Trad;   // MarshakRadiationFixedTemperature's, per face
};

// The G equation's own discretisation and solver, from the case
struct P1Numerics
{
    // laplacian(gammaRad,G): `Gauss linear <snGrad>`. corrected: nonOrthDeltaCoeffs and the explicit correction;
    // uncorrected: nonOrthDeltaCoeffs alone; orthogonal: deltaCoeffs (correctedSnGrad.H, uncorrectedSnGrad.H,
    // orthogonalSnGrad.H)
    bool        corrected = true;
    bool        nonOrthCoeffs = true;
    std::string laplacianScheme;
    std::string gradScheme;
    // solvers/G (lduMatrixSolver.C:192-208 defaults)
    std::string solver;
    std::string preconditioner;
    std::string smoother;
    scalar      tolerance = 1e-6;
    scalar      relTol = 0;
    int         maxIter = 1000;
    int         minIter = 0;
    int         nSweeps = 1;
};

// The model's state between calls, as P1's members hold it
struct P1Model
{
    RadiationProperties         props;
    BoundaryRadiationProperties boundaryProps;
    P1Numerics                  numerics;
    GeometricField<scalar>      G;
    std::vector<MarshakPatch>   marshak;
    // qr: calculated, written; internal 0 unless read (P1.C:67-79)
    std::vector<scalar>              qr;
    std::vector<std::vector<scalar>> qrBoundary;
    // a_, e_, E_ as calculate() leaves them, cells and patch faces (a_ is written, P1.C:81-93)
    std::vector<scalar>              a, e, E;
    std::vector<std::vector<scalar>> aBoundary, eBoundary, EBoundary;
    // gammaRad and sigmaEff of the last calculate(), kept for the gate; OpenFOAM deregisters gammaRad as calculate()
    // returns
    std::vector<scalar>              gamma, sigmaEff;
    std::vector<std::vector<scalar>> gammaBoundary;
    // the last G equation as assembled (before the solve folds the boundary) and its solve
    FvScalarMatrix                   GEqn;
    SolverPerformance                performance;
    // radiationModel::firstIter_ (radiationModel.C:234)
    bool                             firstIter = true;
};

// The P1 model of a case: G read from <timeDir>/G (MUST_READ) with its Marshak conditions as their constructors leave
// them, qr from <timeDir>/qr when present, the boundary emissivities and the G equation's schemes and solver. Refuses by
// name what it does not port.
P1Model readP1Model(
    const std::string& caseDir,
    const std::string& timeDir,
    const RadiationProperties& props,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches);

// MarshakRadiation::updateCoeffs and MarshakRadiationFixedTemperature::updateCoeffs on every Marshak patch of G: the
// temperature's patch values (by patch), gammaRad's patch values and the emissivity give refValue and valueFraction
void updateMarshakCoeffs(
    P1Model& model,
    const std::vector<std::vector<scalar>>& TBoundary,
    const std::vector<FvPatch>& patches);

// The G equation as P1::calculate builds it (P1.C:224-231), its patches updated first (the fvMatrix constructor)
FvScalarMatrix assembleGEqn(
    P1Model& model,
    const std::vector<scalar>& T,
    const std::vector<std::vector<scalar>>& TBoundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches);

// P1::calculate (P1.C:207-247): the model fields, gammaRad, the G solve and qr on the uncoupled patches
void calculate(
    P1Model& model,
    const std::vector<scalar>& T,
    const std::vector<std::vector<scalar>>& TBoundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches);

// radiationModel::correct (radiationModel.C:226-244): calculate() at the first call and every solverFreq-th time index.
// Returns whether it calculated.
bool correct(
    P1Model& model,
    label timeIndex,
    const std::vector<scalar>& T,
    const std::vector<std::vector<scalar>>& TBoundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches);

// P1::Rp (P1.C:250-258): 4 eCont sigma, per cell
std::vector<scalar> Rp(
    const P1Model& model,
    label nCells);

// P1::Ru (P1.C:261-269): aCont G - ECont, per cell
std::vector<scalar> Ru(
    const P1Model& model);

// radiationModel::Sh (radiationModel.C:247-262) as the fvMatrix it returns: its diagonal and source, extensive
struct ShMatrix
{
    std::vector<scalar> diag;
    std::vector<scalar> source;
};

ShMatrix Sh(
    const P1Model& model,
    const std::vector<scalar>& T,
    const std::vector<scalar>& he,
    const std::vector<scalar>& Cpv,
    const FvGeometry& g);

} // namespace radiation
} // namespace brae
