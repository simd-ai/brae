#include "radiationP1_cpp.cuh"
#include "solver_norm.cuh"   // refuseSolverNormNone

#include "fvc.cuh"
#include "fvm.cuh"
#include "foam_field_reader.cuh"
#include "scheme_parse.cuh"
#include "smooth_solver_cpp.cuh"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace brae {
namespace radiation {

namespace {

scalar pow4Of(scalar s)
{
    // pow4(s) = sqr(sqr(s)) (Scalar.H)
    const scalar s2 = s*s;
    return s2*s2;
}

scalar pow3Of(scalar s)
{
    // pow3(s) = s*sqr(s) (Scalar.H)
    return s*(s*s);
}

std::vector<std::string> words(const std::string& s)
{
    std::istringstream is(s);
    std::vector<std::string> out;
    std::string w;
    while (is >> w)
    {
        out.push_back(w);
    }
    return out;
}

// laplacian(gammaRad,G), named-then-default (gaussLaplacianScheme reads `Gauss <interpolation> <snGrad>`)
void readLaplacianScheme(
    const std::string& caseDir,
    P1Numerics& n)
{
    const std::string key = "laplacian(gammaRad,G)";
    const std::string st = fvSchemesStatement(caseDir, "laplacianSchemes", key);
    n.laplacianScheme = st;
    const std::string who = "brae: fvSchemes laplacianSchemes `" + key + "` (or its default) is `" + st + "`: ";
    const std::vector<std::string> w = words(st);
    if (w.empty())
    {
        throw std::runtime_error("brae: fvSchemes laplacianSchemes has neither `" + key + "` nor a default; OpenFOAM's "
                                 "lookup stops there (P1.C:226, fvm::laplacian).");
    }
    if (w.size() != 3 || w[0] != "Gauss" || w[1] != "linear")
    {
        throw std::runtime_error(who + "the radiation's G equation takes `Gauss linear <corrected|uncorrected|"
                                 "orthogonal>`; another interpolation of gammaRad or a limited snGrad is not ported. "
                                 "Refused.");
    }
    if (w[2] == "corrected")
    {
        n.corrected = true;
        n.nonOrthCoeffs = true;
    }
    else if (w[2] == "uncorrected")
    {
        n.corrected = false;
        n.nonOrthCoeffs = true;
    }
    else if (w[2] == "orthogonal")
    {
        n.corrected = false;
        n.nonOrthCoeffs = false;
    }
    else
    {
        throw std::runtime_error(who + "snGrad `" + w[2] + "` is not ported for G (corrected, uncorrected, orthogonal "
                                 "are). Refused.");
    }
    if (n.corrected)
    {
        // correctedSnGrad::fullGradCorrection takes fvc::grad(G) under `grad(G)`, named-then-default
        // (correctedSnGrad.C:52-66)
        const std::string gs = fvSchemesStatement(caseDir, "gradSchemes", "grad(G)");
        n.gradScheme = gs;
        const std::vector<std::string> gw = words(gs);
        if (gw.size() != 2 || gw[0] != "Gauss" || gw[1] != "linear")
        {
            throw std::runtime_error("brae: fvSchemes gradSchemes `grad(G)` (or its default) is `" + gs + "`: the "
                                     "corrected laplacian of G takes its non-orthogonal correction from grad(G), which "
                                     "brae ports as `Gauss linear` only here. Refused.");
        }
    }
}

// solvers/G (fvSolution), which fvMatrix::solve reads by the field's name (fvMatrixSolve.C)
void readGSolver(
    const std::string& caseDir,
    P1Numerics& n)
{
    const std::string path = caseDir + "/system/fvSolution";
    const FoamDict fvSolution = readDict(path);
    const FoamDict* solvers = fvSolution.subDict("solvers");
    const FoamDict* s = solvers ? solvers->subDict("G") : nullptr;
    if (!s)
    {
        throw std::runtime_error("brae: " + path + " has no solver entry for G, which P1 solves (P1.C:224); OpenFOAM "
                                 "stops there (`keyword G is undefined`).");
    }
    refuseSolverNormNone(s, "G", "brae's P1 radiation model");
    n.solver = s->wordOr("solver", "");
    n.preconditioner = s->wordHeadOr("preconditioner", "");
    n.smoother = s->wordHeadOr("smoother", "");
    n.tolerance = s->scalarOr("tolerance", n.tolerance);
    n.relTol = s->scalarOr("relTol", n.relTol);
    n.maxIter = s->intOr("maxIter", n.maxIter);
    n.minIter = s->intOr("minIter", n.minIter);
    n.nSweeps = s->intOr("nSweeps", n.nSweeps);
    const bool pcgDic = (n.solver == "PCG" && n.preconditioner == "DIC");
    const bool gs = (n.solver == "smoothSolver" && (n.smoother == "GaussSeidel" || n.smoother == "symGaussSeidel"));
    if (!pcgDic && !gs)
    {
        throw std::runtime_error("brae: solvers/G is `" + n.solver + "` (preconditioner `" + n.preconditioner
                                 + "`, smoother `" + n.smoother + "`): the P1 model's G solve is ported for PCG with "
                                 "DIC and smoothSolver with GaussSeidel or symGaussSeidel. Refused rather than solve "
                                 "G with another method.");
    }
}

// G's Marshak entries, re-read from G's own file (the T name, Trad)
std::vector<MarshakPatch> readMarshakPatches(
    const FieldData<scalar>& fd,
    const std::vector<FvPatch>& patches)
{
    std::vector<MarshakPatch> out(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        const PatchFieldData<scalar>* d = findPatchEntry(fd, p);
        if (!d)
        {
            continue;
        }
        if (d->type != "MarshakRadiation" && d->type != "MarshakRadiationFixedTemperature")
        {
            continue;
        }
        const std::string who = "brae: G patch '" + p.name + "' (" + d->type + "): ";
        const FoamDict e = patchEntryDict(d->sourcePath, p, who);
        if (d->type == "MarshakRadiation")
        {
            out[pi].kind = MarshakKind::marshak;
            // TName_(dict.getOrDefault<word>("T", "T")) (MarshakRadiationFvPatchScalarField.C:78): the patch field it
            // looks up by name at every update. rhoSimpleFoam has no temperature field but T
            const std::string TName = thermalWordOr(e, "T", "T");
            if (TName != "T")
            {
                throw std::runtime_error(who + "its `T " + TName + "` names a field rhoSimpleFoam does not hold; "
                                         "OpenFOAM's lookupPatchField stops there (`Cannot find field " + TName + "`).");
            }
        }
        else
        {
            out[pi].kind = MarshakKind::marshakFixedTemperature;
            // Trad_("Trad", dict, p.size()) (MarshakRadiationFixedTemperatureFvPatchScalarField.C:78): a scalarField,
            // MUST_READ
            out[pi].Trad = thermalFieldEntry(e, "Trad", p.size, who, false);
        }
    }
    return out;
}

// gammaRad, a_, sigmaEff, e_ and E_ on a patch: the arithmetic of the cells on the patch faces, from the constant models
// (calculated patches of the uniform fields absorptionEmissionModel and scatterModel build)
std::vector<std::vector<scalar>> uniformOnPatches(
    scalar v,
    const std::vector<FvPatch>& patches)
{
    std::vector<std::vector<scalar>> out(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        out[pi].assign(static_cast<std::size_t>(patches[pi].size), v);
    }
    return out;
}

} // namespace

P1Model readP1Model(
    const std::string& caseDir,
    const std::string& timeDir,
    const RadiationProperties& props,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    (void)g;
    if (props.model != "P1")
    {
        throw std::runtime_error("brae: readP1Model called for radiation model `" + props.model + "`.");
    }
    P1Model model;
    model.props = props;
    const label nC = m.nCells();
    // G_ MUST_READ (P1.C:53-64), its patches built by their dictionary constructors
    const std::string GPath = timeDir + "/G";
    {
        std::ifstream f(GPath.c_str());
        if (!f.good())
        {
            throw std::runtime_error("brae: " + GPath + " is missing; P1 reads G MUST_READ (P1.C:53-64), and OpenFOAM "
                                     "stops there.");
        }
    }
    const FieldData<scalar> Gfd = readField<scalar>(GPath);
    {
        RadiationPatchScope scope;
        model.G = buildField<scalar>(Gfd, patches, nC);
    }
    // the value each condition's constructor leaves: fixedValue its `value`, zeroGradient the cells (zeroGradientFvPatch
    // Field.C's dictionary constructor evaluates), the Marshak pair as built above (mixed's evaluate waits for its first
    // update). brae's fixedValue holds 0 until evaluated, which the first corrected laplacian's grad(G) would read:
    // MEASURED, the skew arm of tests/test_radiation_p1_cpp.cu, the outlet's constructed G 0 against OpenFOAM's 2000
    // without this (Arrhenius 6893708)
    model.G.evaluateBoundary();
    model.marshak = readMarshakPatches(Gfd, patches);
    const scalar sigma = stefanBoltzmann();
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (model.marshak[pi].kind != MarshakKind::marshakFixedTemperature)
        {
            continue;
        }
        // refValue = 4 sigma pow4(Trad), value = refValue (MarshakRadiationFixedTemperatureFvPatchScalarField.C:80-85)
        auto* mp = dynamic_cast<MixedPatchField<scalar>*>(model.G.boundary[pi].get());
        if (!mp)
        {
            throw std::runtime_error("brae: G patch '" + patches[pi].name + "' was not built as a mixed condition.");
        }
        const std::vector<scalar>& Trad = model.marshak[pi].Trad;
        std::vector<scalar> ref(Trad.size());
        for (std::size_t i = 0; i < Trad.size(); ++i)
        {
            ref[i] = (4.0*sigma)*pow4Of(Trad[i]);
        }
        mp->setRefValues(ref);
        mp->setValue(ref);
    }
    // qr_ READ_IF_PRESENT, calculated 0 otherwise (P1.C:67-79)
    model.qr.assign(static_cast<std::size_t>(nC), scalar(0));
    model.qrBoundary = uniformOnPatches(scalar(0), patches);
    {
        const std::string qrPath = timeDir + "/qr";
        std::ifstream f(qrPath.c_str());
        if (f.good())
        {
            GeometricField<scalar> qr = buildField<scalar>(readField<scalar>(qrPath), patches, nC);
            model.qr = qr.internal;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                model.qrBoundary[pi] = qr.boundary[pi]->value();
            }
        }
    }
    std::vector<std::string> names;
    for (const FvPatch& p : patches)
    {
        names.push_back(p.name);
    }
    model.boundaryProps = readBoundaryRadiationProperties(caseDir, names);
    readLaplacianScheme(caseDir, model.numerics);
    readGSolver(caseDir, model.numerics);
    // a_, e_, E_ start as zero fields (P1.C:81-119) until calculate() assigns them
    model.a.assign(static_cast<std::size_t>(nC), scalar(0));
    model.e.assign(static_cast<std::size_t>(nC), scalar(0));
    model.E.assign(static_cast<std::size_t>(nC), scalar(0));
    model.aBoundary = uniformOnPatches(scalar(0), patches);
    model.eBoundary = uniformOnPatches(scalar(0), patches);
    model.EBoundary = uniformOnPatches(scalar(0), patches);
    return model;
}

void updateMarshakCoeffs(
    P1Model& model,
    const std::vector<std::vector<scalar>>& TBoundary,
    const std::vector<FvPatch>& patches)
{
    const scalar sigma = stefanBoltzmann();
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const MarshakPatch& mk = model.marshak[pi];
        if (mk.kind == MarshakKind::none)
        {
            continue;
        }
        const FvPatch& p = patches[pi];
        auto* mp = dynamic_cast<MixedPatchField<scalar>*>(model.G.boundary[pi].get());
        if (!mp)
        {
            throw std::runtime_error("brae: G patch '" + p.name + "' was not built as a mixed condition.");
        }
        const std::size_t n = static_cast<std::size_t>(p.size);
        // refValue() = 4.0*sigma*pow4(Tp) (MarshakRadiationFvPatchScalarField.C:133) or of Trad
        // (MarshakRadiationFixedTemperatureFvPatchScalarField.C:154)
        const std::vector<scalar>& Tp = (mk.kind == MarshakKind::marshak) ? TBoundary[pi] : mk.Trad;
        if (Tp.size() != n)
        {
            throw std::runtime_error("brae: G patch '" + p.name + "': the temperature has " + std::to_string(Tp.size())
                                     + " values for " + std::to_string(n) + " faces.");
        }
        std::vector<scalar> ref(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            ref[i] = (4.0*sigma)*pow4Of(Tp[i]);
        }
        // the emissivity of boundaryRadiationProperties (lookup: one scalar, lookup.C:64-76); OpenFOAM's FatalError for a
        // patch it does not name (boundaryRadiationProperties.C:202-206)
        const scalar emissivity = boundaryEmissivity(model.boundaryProps, pi, p.name);
        // Ep = emissivity/(2.0*(scalar(2) - emissivity)); valueFraction = 1.0/(1.0 + gamma*deltaCoeffs/Ep)
        // (MarshakRadiationFvPatchScalarField.C:150-153)
        const scalar Ep = emissivity/(2.0*(scalar(2) - emissivity));
        std::vector<scalar> vf(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            vf[i] = 1.0/(1.0 + model.gammaBoundary[pi][i]*p.deltaCoeffs[i]/Ep);
        }
        mp->setRefValues(ref);
        mp->setRefGrad(std::vector<scalar>(n, scalar(0)));
        mp->setValueFraction(vf);
    }
}

FvScalarMatrix assembleGEqn(
    P1Model& model,
    const std::vector<scalar>& T,
    const std::vector<std::vector<scalar>>& TBoundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nC = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& V = g.V();
    const std::vector<scalar>& magSf = g.magSf();
    const std::vector<scalar>& w = g.weights();
    const P1Numerics& num = model.numerics;

    // fvMatrix's constructor updates psi's patches first (fvMatrix.C:395-399): the Marshak coefficients
    updateMarshakCoeffs(model, TBoundary, patches);

    // gammaMagSf = interpolate(gamma)*magSf (gaussLaplacianSchemes.C), linear: lambda*(P - N) + N
    // (surfaceInterpolationScheme.C:270), the patch value on an uncoupled patch
    SurfaceScalarField gammaf;
    gammaf.internal.resize(static_cast<std::size_t>(nIf));
    for (label f = 0; f < nIf; ++f)
    {
        gammaf.internal[f] = w[f]*(model.gamma[own[f]] - model.gamma[nei[f]]) + model.gamma[nei[f]];
    }
    gammaf.boundary.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        if (p.coupled)
        {
            throw std::runtime_error("brae: patch '" + p.name + "' is coupled; the P1 model's G equation is ported on "
                                     "uncoupled patches. Refused.");
        }
        gammaf.boundary[pi] = model.gammaBoundary[pi];
    }

    FvScalarMatrix M;
    M.diag.assign(static_cast<std::size_t>(nC), scalar(0));
    M.source.assign(static_cast<std::size_t>(nC), scalar(0));
    M.upper.resize(static_cast<std::size_t>(nIf));
    M.lower.resize(static_cast<std::size_t>(nIf));
    // fvmLaplacianUncorrected (gaussLaplacianScheme.C:46-85): upper = deltaCoeffs*gammaMagSf, then negSumDiag
    const std::vector<scalar>& dc = num.nonOrthCoeffs ? g.nonOrthDeltaCoeffs() : g.deltaCoeffs();
    for (label f = 0; f < nIf; ++f)
    {
        const scalar gammaMagSf = gammaf.internal[f]*magSf[f];
        const scalar coeff = dc[f]*gammaMagSf;
        M.upper[f] = coeff;
        M.lower[f] = coeff;
    }
    for (label f = 0; f < nIf; ++f)
    {
        M.diag[own[f]] -= M.lower[f];
        M.diag[nei[f]] -= M.upper[f];
    }
    fvm::laplacianBoundaryCoeffs(M, gammaf, model.G, g, patches, num.corrected, num.nonOrthCoeffs);
    if (num.corrected)
    {
        // source -= V*fvc::div(gammaMagSf*correction(G)) (gaussLaplacianSchemes.C, G not fluxRequired), correction =
        // nonOrthCorrectionVectors & linear interpolate(grad(G)) (correctedSnGrad.C:52-66, dotInterpolate at
        // surfaceInterpolationScheme.C:270); zero on uncoupled patches, whose correction vectors are zero
        const std::vector<vector> gradG = fvc::gaussGrad(model.G, m, g, patches);
        const std::vector<vector>& cv = g.nonOrthCorrectionVectors();
        std::vector<scalar> surfInt(static_cast<std::size_t>(nC), scalar(0));
        for (label f = 0; f < nIf; ++f)
        {
            const vector& gP = gradG[own[f]];
            const vector& gN = gradG[nei[f]];
            const vector gf{w[f]*(gP.x - gN.x) + gN.x, w[f]*(gP.y - gN.y) + gN.y, w[f]*(gP.z - gN.z) + gN.z};
            const scalar corr = cv[f].x*gf.x + cv[f].y*gf.y + cv[f].z*gf.z;
            const scalar gammaMagSf = gammaf.internal[f]*magSf[f];
            const scalar flux = gammaMagSf*corr;
            surfInt[own[f]] += flux;
            surfInt[nei[f]] -= flux;
        }
        for (label c = 0; c < nC; ++c)
        {
            // fvc::surfaceIntegrate divides by V (fvcSurfaceIntegrate.C:77); the source takes V times it
            const scalar divC = surfInt[c]/V[c];
            M.source[c] -= V[c]*divC;
        }
    }
    // - fvm::Sp(a_, G_): fvm::Sp's diagonal V*a (fvmSup.C), subtracted (fvMatrix::operator-=)
    for (label c = 0; c < nC; ++c)
    {
        M.diag[c] -= V[c]*model.a[c];
    }
    // == -4.0*(e_*sigma*pow4(T_)) - E_: source += V*rhs (fvMatrix.C, operator-(tmp<fvMatrix>, tmp<volField>))
    const scalar sigma = stefanBoltzmann();
    for (label c = 0; c < nC; ++c)
    {
        const scalar rhs = (-4.0)*((model.e[c]*sigma)*pow4Of(T[c])) - model.E[c];
        M.source[c] += V[c]*rhs;
    }
    return M;
}

void calculate(
    P1Model& model,
    const std::vector<scalar>& T,
    const std::vector<std::vector<scalar>>& TBoundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nC = m.nCells();
    const RadiationProperties& rp = model.props;
    // a_ = absorptionEmission_->a() = aDisp + aCont, e_ and E_ alike (P1.C:210-212, absorptionEmissionModel.C:63-158);
    // the dispersed phase is the base model's zero
    const scalar a = scalar(0) + rp.absorptivity;
    const scalar e = scalar(0) + rp.emissivity;
    const scalar E = scalar(0) + rp.E;
    model.a.assign(static_cast<std::size_t>(nC), a);
    model.e.assign(static_cast<std::size_t>(nC), e);
    model.E.assign(static_cast<std::size_t>(nC), E);
    model.aBoundary = uniformOnPatches(a, patches);
    model.eBoundary = uniformOnPatches(e, patches);
    model.EBoundary = uniformOnPatches(E, patches);
    // sigmaEff: constantScatter's sigma*(3.0 - C) (constantScatter.C:67-76), noScatter's 0
    const scalar sigmaEff = rp.constantScatter ? rp.scatterSigma*(3.0 - rp.scatterC) : scalar(0);
    // gammaRad = 1.0/(3.0*a_ + sigmaEff + a0), a0 = ROOTVSMALL (P1.C:215-222)
    const scalar a0 = 1.0e-150;
    const scalar gamma = 1.0/((3.0*a + sigmaEff) + a0);
    model.sigmaEff.assign(static_cast<std::size_t>(nC), sigmaEff);
    model.gamma.assign(static_cast<std::size_t>(nC), gamma);
    model.gammaBoundary = uniformOnPatches(gamma, patches);

    model.GEqn = assembleGEqn(model, T, TBoundary, m, g, patches);
    // solve(GEqn): fvMatrix<scalar>::solveSegregated with solvers/G, then G.correctBoundaryConditions()
    // (fvScalarMatrix.C, fvMatrixSolve.C)
    const P1Numerics& num = model.numerics;
    if (num.solver == "PCG")
    {
        model.performance = pcg(model.GEqn, model.G.internal, m, patches, num.tolerance, num.relTol, num.maxIter,
                                num.minIter);
    }
    else
    {
        model.performance = smoothSolver(model.GEqn, model.G.internal, m, patches, num.smoother == "symGaussSeidel",
                                         num.tolerance, num.relTol, num.maxIter, num.minIter, num.nSweeps);
    }
    model.G.evaluateBoundary();

    // qrBf[patchi] = -gammaBf[patchi]*GBf[patchi].snGrad() on every uncoupled patch (P1.C:234-246)
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        if (p.coupled)
        {
            continue;
        }
        const std::size_t n = static_cast<std::size_t>(p.size);
        std::vector<scalar> sn;
        const auto* mp = dynamic_cast<const MixedPatchField<scalar>*>(model.G.boundary[pi].get());
        if (mp)
        {
            // mixedFvPatchField::snGrad = lerp(refGrad, (refValue - patchInternalField)*deltaCoeffs, valueFraction)
            // (mixedFvPatchField.C:255-263), lerp(a, b, t) = (1 - t)*a + t*b (Scalar.H:326-329)
            const std::vector<scalar> pif = mp->patchInternalField(model.G.internal);
            const std::vector<scalar> ref = mp->refValues();
            const std::vector<scalar>& vf = *mp->valueFractionPtr();
            const std::vector<scalar>* rg = mp->refGradPtr();
            sn.resize(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar refGrad = rg ? (*rg)[i] : scalar(0);
                sn[i] = (scalar(1) - vf[i])*refGrad + vf[i]*((ref[i] - pif[i])*p.deltaCoeffs[i]);
            }
        }
        else
        {
            sn = model.G.boundary[pi]->snGrad(model.G.internal);
        }
        model.qrBoundary[pi].resize(n);
        for (std::size_t i = 0; i < n && i < sn.size(); ++i)
        {
            model.qrBoundary[pi][i] = (-model.gammaBoundary[pi][i])*sn[i];
        }
    }
}

bool correct(
    P1Model& model,
    label timeIndex,
    const std::vector<scalar>& T,
    const std::vector<std::vector<scalar>>& TBoundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    if (model.firstIter || (timeIndex % model.props.solverFreq == 0))
    {
        calculate(model, T, TBoundary, m, g, patches);
        model.firstIter = false;
        return true;
    }
    return false;
}

std::vector<scalar> Rp(
    const P1Model& model,
    label nCells)
{
    // 4.0*absorptionEmission_->eCont()*physicoChemical::sigma (P1.C:250-258)
    const scalar v = (4.0*model.props.emissivity)*stefanBoltzmann();
    return std::vector<scalar>(static_cast<std::size_t>(nCells), v);
}

std::vector<scalar> Ru(
    const P1Model& model)
{
    // a*G - E with aCont and ECont (P1.C:261-269)
    const std::vector<scalar>& G = model.G.internal;
    std::vector<scalar> out(G.size());
    for (std::size_t c = 0; c < G.size(); ++c)
    {
        out[c] = model.props.absorptivity*G[c] - model.props.E;
    }
    return out;
}

ShMatrix Sh(
    const P1Model& model,
    const std::vector<scalar>& T,
    const std::vector<scalar>& he,
    const std::vector<scalar>& Cpv,
    const FvGeometry& g)
{
    // Ru() - fvm::Sp(4.0*Rp()*T3/Cpv, he) - Rp()*T3*(T_ - 4.0*he/Cpv), T3 = pow3(T_) (radiationModel.C:247-262):
    // fvm::Sp puts V*sp on the diagonal; `DimensionedField - fvMatrix` negates it and subtracts V*Ru from the source
    // (fvMatrix.C:2636-2646); `fvMatrix - volField` adds V*field to the source
    const std::vector<scalar>& V = g.V();
    const std::size_t nC = T.size();
    const std::vector<scalar> rp = Rp(model, static_cast<label>(nC));
    const std::vector<scalar> ru = Ru(model);
    ShMatrix S;
    S.diag.resize(nC);
    S.source.resize(nC);
    for (std::size_t c = 0; c < nC; ++c)
    {
        const scalar T3 = pow3Of(T[c]);
        const scalar sp = ((4.0*rp[c])*T3)/Cpv[c];
        S.diag[c] = -(V[c]*sp);
        const scalar explicitPart = (rp[c]*T3)*(T[c] - (4.0*he[c])/Cpv[c]);
        S.source[c] = -(V[c]*ru[c]);
        S.source[c] += V[c]*explicitPart;
    }
    return S;
}

} // namespace radiation
} // namespace brae
