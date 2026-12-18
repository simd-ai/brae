#pragma once
// OpenFOAM's compressible RAS turbulence model as a compressible solver constructs it -- compressible::turbulenceModel::
// New(rho, U, phi, thermo) (rhoCentralFoam's createFields.H) -- the case half: what the model reads at construction.
//
// provenance (OpenFOAM v2412):
//   src/TurbulenceModels/turbulenceModels/turbulenceModel.C, RASModel.C:61-99 (the RAS dict: model, turbulence,
//       kMin/omegaMin, the <model>Coeffs sub-dictionary read by optionalSubDict)
//   src/TurbulenceModels/compressible/EddyDiffusivity/EddyDiffusivity.C:34-40, :70-95 (alphat MUST_READ, Prt from the
//       coeffDict, default 1.0)
//   src/TurbulenceModels/turbulenceModels/Base/kOmegaSST/kOmegaSSTBase.C (the constructor: k_, omega_ MUST_READ; nut_
//       from eddyViscosity, MUST_READ; F1's wall distance from wallDist::New(mesh), meshWave)
//   the patch fields' own classes: kqRWallFunction (zeroGradient), omegaWallFunction, nutkWallFunction,
//       compressible::alphatWallFunction (its own Prt), calculated, fixedValue, inletOutlet, the constraint types
//   src/finiteVolume/fvMesh/wallDist/nearWallDist (the wall functions' y), patchDistMethods meshWave (the cells' y)
//
// The model itself -- kOmegaSSTBase -- is brae's shared closure (kOmegaSST.cuh), which OpenFOAM's every compressible
// solver runs too; compressibleRAS.cuh is the layer OpenFOAM's CompressibleTurbulenceModel and EddyDiffusivity are.
// This file builds what both read, from the case, and refuses what it does not port by name.
#include "cf_types.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "foam_dict.cuh"
#include "komega_sst_coeffs.cuh"
#include "alphat_wall_function.cuh"   // AlphatJayatillekeCase
#include "nut_wall_function.cuh"   // NutWallLawCase, the nutURough/atmNut/atmNutU law per boundary face
#include "primitive_mesh.cuh"
#include <string>
#include <vector>

namespace brae {
namespace compressibleRAS {

// one equation's div(phi,<field>) as the closure takes it
struct DivScheme
{
    bool   bounded = false;
    bool   limitedLinear = false;
    scalar limiterCoeff = 1.0;
    bool   linearUpwind = false;
    // `Gauss linearUpwind <name>`: the gradient it NAMES, looked up in gradSchemes as linearUpwind.H's constructor
    // looks it up (mesh.gradScheme(name)), and that entry's cellLimited coefficient (0: unlimited Gauss linear)
    std::string luGradName;
    scalar luGradK = 0.0;
};

struct SolveCtl
{
    scalar tol = 1e-10, relTol = 0;
    int    maxIter = 1000, minIter = 0, nSweeps = 1;
    bool   symmetric = false;   // symGaussSeidel; GaussSeidel otherwise
};

struct Case
{
    bool   on = false;                 // simulationType RAS
    std::string model;                 // kOmegaSST
    KOmegaSSTCoeffs co;
    scalar Prt = 1.0;                  // EddyDiffusivity, from kOmegaSSTCoeffs
    // the fields as read, with their patch classes (fv_patch_field.cuh), and their patch values flat
    GeometricField<scalar> k, omega, nut, alphat;
    std::vector<scalar> kB, omegaB, nutB, alphatB;
    // wall distance: meshWave for the cells (F1, F2), nearWallDist for the wall-function faces
    std::vector<scalar> yCell;
    // per boundary face (flat, patch order, no coupled patch)
    std::vector<label>  wfMask, f1One, nutCalc, nutKind, alphatMask;
    // copiedFixedValue on k: 1 on its faces; any = some k patch is one (KOmegaSSTInput::copiedKMask)
    std::vector<label>  copiedK;
    bool                anyCopiedK = false;
    // nut's and alphat's constraint patches (symmetryPlane, symmetry, wedge, slip, empty): their correctBoundary-
    // Conditions() after correctNut sets the patch to the face cell's value (a scalar's transform is the identity)
    std::vector<label>  constraintFace, bCell;
    std::vector<scalar> yBnd, nutCmu25, nutKappa, nutE, nutYplLam, alphatPrt;
    // atmNutkWallFunction's z0 and boundNut per boundary face (atmNutkWallFunctionFvPatchScalarField.C:150-160), zero
    // off such a patch; any = some nut patch is one, so the closure takes the two buffers
    std::vector<scalar> atmZ0;
    std::vector<label>  atmBoundNut;
    bool                anyAtmNutk = false;
    // nutURoughWallFunction / atmNutWallFunction / atmNutUWallFunction: each boundary face's law (nutWallLawCaseOf), a
    // default entry off such a patch; any = some nut patch is one
    std::vector<NutWallLawCase> nutLaw;
    bool                anyNutLaw = false;
    // nutkWallFunction / nutUWallFunction's blender and exponent per boundary face (-1 off such a patch); any = some face
    // runs a blender other than their default, stepwise
    std::vector<label>  nutBlend;
    std::vector<scalar> nutBlendN;
    bool                anyNutBlend = false;
    // nutkRoughWallFunction: Ks, Cs and pow025(Cmu) per boundary face, zero off such a patch; any = some nut patch is one.
    // Its limiter's history is the wall nut as correctNut is entered (KOmegaSSTInput::nutBndFace)
    std::vector<scalar> roughKs;
    std::vector<scalar> roughCs;
    std::vector<scalar> roughCmu25;
    bool                anyRough = false;
    std::vector<char>   wfPatch;       // per patch: omega's patch is a turbulence wall function
    // kLowReWallFunction on k: 1 on its faces, the patch's coefficients and the near-wall y per boundary face
    // (KOmegaSSTInput::kLowReMask); any = some k patch is one
    std::vector<label>          kLowReMask;
    std::vector<KLowReWallCase> kLowReCo;
    std::vector<scalar>         kLowReY;
    bool                        anyKLowRe = false;
    // atmOmegaWallFunction on omega: each patch's z0 (empty off such a patch, and no entry at all when no patch is one),
    // for fillAtmWallZ0
    std::vector<std::vector<scalar>> atmOmegaZ0;
    // the atmospheric wall functions whose z0 is a table of time: (patch index, table) for atmOmega, and the boundary faces
    // of atmNutk's z0 (atmZ0) and of the laws (nutLaw) for atmNut and atmNutU, rewritten at the step's time (deviceApplyAtmZ0)
    std::vector<std::pair<std::size_t, Function1>> atmOmegaZ0Time;
    std::vector<AtmZ0Slot> atmNutkZ0Slots;
    std::vector<AtmZ0Slot> nutLawZ0Slots;
    // extrapolatedCalculated on nut: 1 on its faces, whose nut_.correctBoundaryConditions() at correctNut sets the face
    // cell's value (extrapolatedCalculatedFvPatchField.C:100-113); any = some nut patch is one
    std::vector<label>  nutExtrap;
    bool                anyNutExtrap = false;
    // the thermal conditions on alphat that the wrapper sets after correctNut (alphat_wall_function.cuh): per boundary face
    // 1 compressible::alphatJayatillekeWallFunction, 2 convectiveHeatTransfer, 0 neither; their coefficients; any = some
    std::vector<label>                 alphatThermal;
    std::vector<AlphatJayatillekeCase> alphatJay;
    std::vector<scalar>                alphatConvL;
    bool                               anyAlphatThermal = false;
    // nutTabulatedWallFunction on nut: 1 on its faces, and the one u+ table they read (constant/<uPlusTable>)
    std::vector<label>   nutTab;
    bool                 anyNutTab = false;
    std::string          nutTableName;
    UPlusTableCase       nutTable;
    std::vector<scalar>  nutTableData;
    // fvSchemes, fvSolution
    DivScheme kDiv, omegaDiv;
    bool correctedLaplacian = true;
    SolveCtl kSolve, omegaSolve;
    // kOmegaSSTBase::correct's omegaEqn.relax() and kEqn.relax() (kOmegaSSTBase.C:590, :616): fvMatrix::relax()
    // relaxes an equation when relaxationFactors names a factor for it or a default (solution.C:330-418) -- even a
    // factor of 1, which still applies the diagonal-dominance clamp. rhoCentralFoam never sets finalIteration, so the
    // names are `omega` and `k` themselves.
    bool   relaxK = false, relaxOmega = false;
    scalar relaxKFactor = 1.0, relaxOmegaFactor = 1.0;
};

// ONE fvSchemes ENTRY AS OPENFOAM RESOLVES IT (schemesLookupDetail.C:76-89 over dictionary::csearch, dictionarySearch.C):
// the statement whose keyword IS `key`, else the LAST quoted (regular-expression) keyword that matches it, else
// `default` -- `none` included, which no consumer accepts. White space collapsed; empty when nothing answers. A quoted
// keyword is a pattern to OpenFOAM, not the name: `"reconstruct(rho)"` (parentheses a group) does not answer for
// reconstruct(rho). Shared by rhoCentralControls.cu and this reader so the two resolve one file one way.
std::string ofSchemeStatement(const std::string& caseDir, const std::string& block, const std::string& key);

// Reads constant/turbulenceProperties; on `simulationType RAS` builds the model's case (fields from `startDir`), refusing
// what the port does not run. `U` is the velocity field as the solver built it (its wall patches give the wall
// velocity). `refuse` throws with a message naming the input.
// `fvSolution` and `turbulenceProperties`, when given, are the caller's own objects (so its unread-entry audit sees what
// this reader asks); null reads the files here.
Case readCase(const std::string& caseDir, const std::string& startDir, const PrimitiveMesh& m, const FvGeometry& g,
              const std::vector<FvPatch>& patches, const GeometricField<vector>& U, bool lts,
              const FoamDict* fvSolution = nullptr, const FoamDict* turbulenceProperties = nullptr);

} // namespace compressibleRAS
} // namespace brae
