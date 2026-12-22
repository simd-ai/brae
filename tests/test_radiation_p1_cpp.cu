// test_radiation_p1_cpp.cu <oracle case> -- the P1 radiation model's host reference (radiationP1_cpp) against
// OpenFOAM v2412's own intermediates, dumped by an instrumented copy of the model (tools/dumpP1: P1.C with writes added,
// its equations untouched) from a rhoSimpleFoam run of the same case.
//
// For each dumped iteration it starts the model from OpenFOAM's state at that iteration's radiation solve -- T and G on
// the cells and patches -- and compares, each against OpenFOAM's number:
//   the model fields      a, e, E, sigmaEff, gammaRad (cells and patches)
//   the Marshak update    refValue and valueFraction on every Marshak patch, deltaCoeffs on every patch
//   the G equation        diag, upper, lower, source, internalCoeffs and boundaryCoeffs per patch, before the solve
//   the solve             G on the cells and patches after it, qr on every patch
//   the energy source     Rp, Ru and the matrix Sh returns (diag, source), on OpenFOAM's G and T, he, Cpv
// On the first iteration it also checks the G patch values its Marshak conditions are constructed with.
//
// THE DEVICE MODULE (device_P1.cu) runs the same solve from the same state: G on the cells and patches and qr on every
// patch held to OpenFOAM's at the solve's bound, and its -Sh in the EEqn against the host's Sh on the device's G.
//
// CONTROLS, each of which must FAIL the bound its quantity is held to (a gate that cannot fail proves nothing):
//   no emission           e = 0 in the G equation's right-hand side: the source moves
//   one emissivity        the top wall's emissivity taken as 1: its valueFraction moves
//   no correction         the explicit non-orthogonal correction dropped (an arm whose mesh has one): the source moves
//   Sh sign               the explicit part of Sh added with the wrong sign: Sh's source moves
//
// Regenerate the oracle with tests/radiation/p1_oracle.sh.
#include "radiationP1_cpp.cuh"
#include "device_P1.cuh"
#include "thermo_parse.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "primitive_mesh.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

using namespace brae;

namespace {

int failures = 0;

std::vector<scalar> readList(const std::string& p)
{
    std::ifstream f(p.c_str());
    if (!f.good())
    {
        std::fprintf(stderr, "missing oracle file %s\n", p.c_str());
        std::exit(2);
    }
    std::vector<scalar> v;
    std::string line;
    while (std::getline(f, line))
    {
        if (line.empty()) continue;
        v.push_back(std::stod(line));
    }
    return v;
}

// max|a - b| over max|b|: the difference on the field's own scale
scalar relDiff(
    const std::vector<scalar>& a,
    const std::vector<scalar>& b)
{
    if (a.size() != b.size())
    {
        return 1e300;
    }
    scalar num = 0;
    scalar den = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        num = std::max(num, std::fabs(a[i] - b[i]));
        den = std::max(den, std::fabs(b[i]));
    }
    if (den == 0)
    {
        return num;
    }
    return num/den;
}

void check(
    const std::string& what,
    const std::vector<scalar>& brae,
    const std::vector<scalar>& of,
    scalar bound)
{
    const scalar d = relDiff(brae, of);
    const bool ok = d <= bound;
    if (!ok)
    {
        ++failures;
    }
    std::printf("  %-44s %-4s %.3e  (bound %.0e, %zu values)\n", what.c_str(), ok ? "ok" : "FAIL", d, bound, of.size());
}

// An absolute difference, for a number that is already a ratio on its own scale
void checkAbs(
    const std::string& what,
    scalar brae,
    scalar of,
    scalar bound)
{
    const scalar d = std::fabs(brae - of);
    const bool ok = d <= bound;
    if (!ok)
    {
        ++failures;
    }
    std::printf("  %-44s %-4s %.3e  (absolute, bound %.0e)\n", what.c_str(), ok ? "ok" : "FAIL", d, bound);
}

// A control: the same comparison, which must FAIL
void control(
    const std::string& what,
    const std::vector<scalar>& brae,
    const std::vector<scalar>& of,
    scalar bound)
{
    const scalar d = relDiff(brae, of);
    const bool failed = d > bound;
    if (!failed)
    {
        ++failures;
    }
    std::printf("  CONTROL %-36s %-4s %.3e  (must exceed %.0e)\n", what.c_str(), failed ? "ok" : "FAIL", d, bound);
}

std::vector<int> dumpedIterations(const std::string& dir)
{
    std::vector<int> out;
    DIR* d = opendir(dir.c_str());
    if (!d)
    {
        return out;
    }
    while (dirent* e = readdir(d))
    {
        const std::string n = e->d_name;
        if (!n.empty() && n.find_first_not_of("0123456789") == std::string::npos)
        {
            out.push_back(std::stoi(n));
        }
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace

int main(
    int argc,
    char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <oracle case>\n", argv[0]);
        return 2;
    }
    const std::string caseDir = argv[1];
    PrimitiveMesh m;
    m.read(caseDir + "/constant/polyMesh");
    FvGeometry g;
    g.build(m);
    const std::vector<FvPatch> patches = buildPatches(m, g);
    const label nC = m.nCells();
    const DeviceMesh dm = buildDeviceMesh(m, g, patches);
    const ThermoCoeffs thermo = readThermoCoeffs(caseDir);

    // Bounds. Every quantity below is computed by the same operations in the same order as OpenFOAM's line, so the
    // assembled numbers are held at the last bits of a double (4 ulp of the field's scale). The solve is not one
    // operation: G and what is built from it are held at the solve's own tolerance (1e-15 relTol 0 in the oracle's
    // fvSolution) times the system's condition, measured below and bounded at 1e-12.
    const scalar exact = 1e-15;
    const scalar solved = 1e-12;

    const radiation::RadiationProperties props = radiation::readRadiationProperties(caseDir, true);
    const std::vector<int> iters = dumpedIterations(caseDir + "/dumpP1");
    if (iters.empty())
    {
        std::fprintf(stderr, "no dumped iterations under %s/dumpP1\n", caseDir.c_str());
        return 2;
    }
    bool anyCorrection = false;
    for (const int it : iters)
    {
        const std::string D = caseDir + "/dumpP1/" + std::to_string(it) + "/";
        std::printf("iteration %d\n", it);
        auto patchList = [&](const std::string& name, std::size_t pi) -> std::vector<scalar>
        {
            return readList(D + name + "@" + patches[pi].name);
        };
        const std::vector<scalar> T = readList(D + "T");
        std::vector<std::vector<scalar>> TB(patches.size());
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].type == "empty") continue;
            TB[pi] = patchList("T", pi);
        }

        // the model as P1's constructor leaves it, then OpenFOAM's G at this iteration's solve
        auto freshModel = [&]() -> radiation::P1Model
        {
            radiation::P1Model model = radiation::readP1Model(caseDir, caseDir + "/0", props, m, g, patches);
            model.G.internal = readList(D + "G0");
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                if (patches[pi].type == "empty") continue;
                model.G.boundary[pi]->setValue(patchList("G0", pi));
            }
            return model;
        };
        if (it == 1)
        {
            // the constructed G: the file's internalField and each condition's constructor value
            radiation::P1Model model = radiation::readP1Model(caseDir, caseDir + "/0", props, m, g, patches);
            check("constructed G", model.G.internal, readList(D + "G0"), exact);
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                if (patches[pi].type == "empty") continue;
                check("constructed G@" + patches[pi].name, model.G.boundary[pi]->value(), patchList("G0", pi), exact);
            }
        }
        radiation::P1Model model = freshModel();
        radiation::calculate(model, T, TB, m, g, patches);

        check("a", model.a, readList(D + "a"), exact);
        check("e", model.e, readList(D + "e"), exact);
        check("E", model.E, readList(D + "E"), exact);
        check("sigmaEff", model.sigmaEff, readList(D + "sigmaEff"), exact);
        check("gammaRad", model.gamma, readList(D + "gammaRad"), exact);
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].type == "empty") continue;
            const std::string pn = patches[pi].name;
            check("gammaRad@" + pn, model.gammaBoundary[pi], patchList("gammaRad", pi), exact);
            check("deltaCoeffs@" + pn, patches[pi].deltaCoeffs, patchList("deltaCoeffs", pi), exact);
            if (model.marshak[pi].kind != radiation::MarshakKind::none)
            {
                const auto* mp = dynamic_cast<const MixedPatchField<scalar>*>(model.G.boundary[pi].get());
                check("refValue@" + pn, mp->refValues(), patchList("G_refValue", pi), exact);
                check("valueFraction@" + pn, *mp->valueFractionPtr(), patchList("G_valueFraction", pi), exact);
            }
        }
        const FvScalarMatrix& M = model.GEqn;
        check("GEqn diag", M.diag, readList(D + "GEqn_diag"), exact);
        check("GEqn upper", M.upper, readList(D + "GEqn_upper"), exact);
        check("GEqn lower", M.lower, readList(D + "GEqn_lower"), exact);
        check("GEqn source", M.source, readList(D + "GEqn_source"), exact);
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].type == "empty") continue;
            const std::string pn = patches[pi].name;
            check("GEqn internalCoeffs@" + pn, M.internalCoeffs[pi], patchList("GEqn_internalCoeffs", pi), exact);
            check("GEqn boundaryCoeffs@" + pn, M.boundaryCoeffs[pi], patchList("GEqn_boundaryCoeffs", pi), exact);
        }
        {
            // OpenFOAM's solve, for the log: solver, initial and final residual, iterations
            std::ifstream pf((D + "GEqn_perf").c_str());
            std::string sname;
            double r0 = 0;
            double r1 = 0;
            int n = 0;
            pf >> sname >> r0 >> r1 >> n;
            std::printf("  solve: OpenFOAM %s initial %.6e final %.3e in %d; brae initial %.6e final %.3e in %d\n",
                        sname.c_str(), r0, r1, n, model.performance.initialResidual, model.performance.finalResidual,
                        model.performance.nIterations);
            // The initial residual is normalised by OpenFOAM's normFactor, so it is compared as an absolute number on
            // that scale. Relative to itself it measures a cancellation: at iteration 5 of the orth arm |b - A x| is
            // 6.8e-06 of the normFactor, and the source's last-bit differences (1.9e-16) showed as 5.8e-12 of it, an
            // absolute 4.0e-17 (Arrhenius 6893708)
            checkAbs("G solve initial residual", model.performance.initialResidual, r0, exact);
        }
        check("G (solved)", model.G.internal, readList(D + "G"), solved);
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].type == "empty") continue;
            const std::string pn = patches[pi].name;
            check("G@" + pn + " (solved)", model.G.boundary[pi]->value(), patchList("G", pi), solved);
            check("qr@" + pn + " (solved)", model.qrBoundary[pi], patchList("qr", pi), solved);
        }

        // Sh on OpenFOAM's own G, T, he and Cpv: the formula alone
        const std::vector<scalar> TSh = readList(D + "T_Sh");
        const std::vector<scalar> he = readList(D + "he");
        const std::vector<scalar> Cpv = readList(D + "Cpv");
        radiation::P1Model onOF = freshModel();
        onOF.G.internal = readList(D + "G");
        onOF.props = props;
        check("Rp", radiation::Rp(onOF, nC), readList(D + "Rp"), exact);
        check("Ru", radiation::Ru(onOF), readList(D + "Ru"), exact);
        const radiation::ShMatrix S = radiation::Sh(onOF, TSh, he, Cpv, g);
        check("Sh diag", S.diag, readList(D + "Sh_diag"), exact);
        check("Sh source", S.source, readList(D + "Sh_source"), exact);
        // ...and on brae's own G
        const radiation::ShMatrix Sb = radiation::Sh(model, TSh, he, Cpv, g);
        check("Sh source (brae's G)", Sb.source, readList(D + "Sh_source"), solved);

        // the device module from the same state
        {
            radiation::P1Model dh = freshModel();
            const FieldData<scalar> Gfd = readField<scalar>(caseDir + "/0/G");
            radiation::DeviceP1 dev(dh, Gfd, m, patches, dm);
            std::vector<scalar> TBflat;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                const std::size_t n = static_cast<std::size_t>(patches[pi].size);
                for (std::size_t i = 0; i < n; ++i)
                {
                    TBflat.push_back(TB[pi].size() == n ? TB[pi][i] : scalar(0));
                }
            }
            const DeviceBuffer<scalar> Td(T);
            const DeviceBuffer<scalar> TBd(TBflat);
            dev.calculate(dm, Td, TBd);
            std::printf("  device PCG: %d iterations, initial residual %.6e\n", dev.performance().nIterations,
                        dev.performance().initialResidual);
            check("device G (solved)", dev.GCells(), readList(D + "G"), solved);
            const std::vector<scalar> Gb = dev.GPatchValues();
            const std::vector<scalar> qrb = dev.qrPatchValues();
            std::size_t off = 0;
            for (std::size_t pi = 0; pi < patches.size(); ++pi)
            {
                const std::size_t n = static_cast<std::size_t>(patches[pi].size);
                if (patches[pi].type != "empty")
                {
                    const std::vector<scalar> GbP(Gb.begin() + off, Gb.begin() + off + n);
                    const std::vector<scalar> qrP(qrb.begin() + off, qrb.begin() + off + n);
                    check("device G@" + patches[pi].name + " (solved)", GbP, patchList("G", pi), solved);
                    check("device qr@" + patches[pi].name + " (solved)", qrP, patchList("qr", pi), solved);
                }
                off += n;
            }
            // -Sh into a zero matrix, on the dump's T and he (p does not enter a perfect gas's Cpv)
            const DeviceBuffer<scalar> TShd(TSh);
            const DeviceBuffer<scalar> hed(he);
            const DeviceBuffer<scalar> pd(std::vector<scalar>(static_cast<std::size_t>(nC), scalar(1e5)));
            DeviceBuffer<scalar> diag(std::vector<scalar>(static_cast<std::size_t>(nC), scalar(0)));
            DeviceBuffer<scalar> source(std::vector<scalar>(static_cast<std::size_t>(nC), scalar(0)));
            dev.subtractSh(dm, TShd, hed, pd, thermo, diag, source);
            radiation::P1Model onDev = freshModel();
            onDev.G.internal = dev.GCells();
            const radiation::ShMatrix Sd = radiation::Sh(onDev, TSh, he, Cpv, g);
            std::vector<scalar> negDiag = diag.host();
            std::vector<scalar> negSource = source.host();
            for (label c = 0; c < nC; ++c)
            {
                negDiag[c] = -negDiag[c];
                negSource[c] = -negSource[c];
            }
            check("device Sh diag", negDiag, Sd.diag, exact);
            check("device Sh source", negSource, Sd.source, exact);
        }

        // CONTROLS
        {
            radiation::P1Model c = freshModel();
            c.props.emissivity = 0;
            radiation::calculate(c, T, TB, m, g, patches);
            control("no emission: GEqn source", c.GEqn.source, readList(D + "GEqn_source"), exact);
        }
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].name != "top" || model.marshak[pi].kind == radiation::MarshakKind::none) continue;
            if (model.boundaryProps.emissivity[pi] == scalar(1)) continue;
            radiation::P1Model c = freshModel();
            c.boundaryProps.emissivity[pi] = 1;
            radiation::calculate(c, T, TB, m, g, patches);
            const auto* mp = dynamic_cast<const MixedPatchField<scalar>*>(c.G.boundary[pi].get());
            control("one emissivity: valueFraction@top", *mp->valueFractionPtr(), patchList("G_valueFraction", pi),
                    exact);
        }
        if (model.numerics.corrected)
        {
            radiation::P1Model c = freshModel();
            c.numerics.corrected = false;
            radiation::calculate(c, T, TB, m, g, patches);
            if (relDiff(c.GEqn.source, readList(D + "GEqn_source")) > exact)
            {
                anyCorrection = true;
                control("no correction: GEqn source", c.GEqn.source, readList(D + "GEqn_source"), exact);
            }
        }
        {
            radiation::ShMatrix w = radiation::Sh(onOF, TSh, he, Cpv, g);
            const std::vector<scalar>& V = g.V();
            const std::vector<scalar> rp = radiation::Rp(onOF, nC);
            for (label c = 0; c < nC; ++c)
            {
                // the explicit part subtracted instead of added
                const scalar T3 = TSh[c]*(TSh[c]*TSh[c]);
                const scalar x = (rp[c]*T3)*(TSh[c] - (4.0*he[c])/Cpv[c]);
                w.source[c] -= 2.0*(V[c]*x);
            }
            control("Sh sign: Sh source", w.source, readList(D + "Sh_source"), exact);
        }
    }
    if (!anyCorrection)
    {
        std::printf("note: no dumped iteration carries a non-orthogonal correction; the no-correction control did not "
                    "run on this case.\n");
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
