// timeVaryingMappedFixedValue's mapping, against the properties OpenFOAM's own pipeline guarantees.
//
// OF's DEFAULT is planar Delaunay interpolation (pointToPointPlanarInterpolation); brae ran 3D
// nearest for everything -- a silent substitution that staircases any profile coarser than the mesh.
// The SHARP check needs no oracle run: barycentric interpolation reproduces a LINEAR field exactly,
// and nearest cannot (it returns station values verbatim), so one synthetic profile discriminates the
// two mappings. The steady-scope refusals (multi-dir table, setAverage, sample readers, non-constant
// offset, run time below the table) are each exercised by mutation.
//
// "EXACTLY" HOLDS ONLY WITHOUT OPENFOAM'S PERTURBATION. pointToPointPlanarInterpolation.C:215-221 moves
// every boundaryData point, in the local frame, by perturb*(a random point of the bounding box - its
// centre) before triangulating, perturb being the entry's `perturb` (MappedFile.C:48, default 1e-5),
// while the values stay where they were. The stencil then reproduces the PERTURBED positions, so a
// linear field comes back exact only to perturbBound() below. These checks used to read 1e-12 because
// brae triangulated the unperturbed points; that was the defect, not a property of OpenFOAM's mapping.
// The `perturb 0` arm keeps the 1e-12 check, which also proves the entry reaches the mapping.
#include "foam_field_reader.cuh"
#include "fv_patch_field.cuh"
#include "fv_patch.cuh"
#include "planar_interpolation.cuh"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace brae;

static int failures = 0;
static void check(const std::string& what, bool ok)
{
    if (!ok) ++failures;
    std::printf("  %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
}

static const std::string BASE = "/tmp/brae_tvm_mapping";

// One synthetic case: 6 y-stations duplicated at two z (the pitzDailyExptInlet shape), value 2 + 3y.
static void writeCase(const std::string& tag, const std::string& patchEntryExtras,
                      const std::string& timeDir = "0", const std::string& fieldTime = "0")
{
    const std::string c = BASE + "/" + tag;
    std::filesystem::create_directories(c + "/" + fieldTime);
    std::filesystem::create_directories(c + "/constant/boundaryData/inlet/" + timeDir);
    {
        std::ofstream f(c + "/constant/boundaryData/inlet/points");
        f << "12\n(\n";
        for (int zi = 0; zi < 2; ++zi)
            for (int j = 0; j < 6; ++j)
                f << "(0 " << 0.1*j << " " << 0.05*zi << ")\n";
        f << ")\n";
    }
    {
        std::ofstream f(c + "/constant/boundaryData/inlet/" + timeDir + "/T");
        f << "12\n(\n";
        for (int zi = 0; zi < 2; ++zi)
            for (int j = 0; j < 6; ++j)
                f << (2.0 + 3.0*(0.1*j)) << "\n";
        f << ")\n";
    }
    {
        std::ofstream f(c + "/" + fieldTime + "/T");
        f << "FoamFile { version 2.0; format ascii; class volScalarField; object T; }\n"
          << "dimensions [0 0 0 1 0 0 0];\ninternalField uniform 300;\n"
          << "boundaryField {\n  inlet { type timeVaryingMappedFixedValue; "
          << patchEntryExtras << " value uniform 300; }\n}\n";
    }
}

static FvPatch midPatch()   // face centres BETWEEN the y-stations, inside the point cloud's z-band
{
    FvPatch p;
    p.name = "inlet";
    p.type = "patch";
    p.size = 5;
    for (label i = 0; i < 5; ++i)
    {
        p.faceCells.push_back(0);
        p.deltaCoeffs.push_back(1.0);
        p.nf.push_back(vector{1, 0, 0});
        p.magSf.push_back(1.0);
        p.Cf.push_back(vector{0, 0.05 + 0.1*i, 0.025});   // midway between stations, mid-z
    }
    return p;
}

// The most a field linear in space, of gradient magnitude gradMag, can be off after OpenFOAM's
// perturbation of the source points, for a destination point inside their hull:
//   - each point moves, in the local frame, by perturb*(r - bbMid) with r in the local bounding box,
//     so by at most D = 0.5*perturb*|box diagonal|. The points are planar, so the box has two in-plane
//     extents, each no longer than the set's diameter: D <= 0.5*perturb*sqrt(2)*diam;
//   - the destination lies in the original hull, so within D of the perturbed one (the same convex
//     combination of the moved points is in it and at most D away), and the search takes the nearest
//     point of the triangulation, which is the hull;
//   - the stencil's weights are non-negative and sum to 1 and reproduce that nearest point (barycentric
//     inside a triangle, linear along an edge, the vertex itself);
// so |value - exact| <= gradMag*(D + D) <= sqrt(2)*perturb*gradMag*diam, plus round-off.
static double perturbBound(
    const std::vector<vector>& pts,
    double perturb,
    double gradMag)
{
    double diam = 0;
    for (const vector& a : pts)
    {
        for (const vector& b : pts)
        {
            diam = std::fmax(diam, std::sqrt(magSqr(a - b)));
        }
    }
    return std::sqrt(2.0)*perturb*gradMag*diam + 1e-12;
}

// The synthetic case's 12 source points, as writeCase writes them
static std::vector<vector> casePoints()
{
    std::vector<vector> pts;
    for (int zi = 0; zi < 2; ++zi)
    {
        for (int j = 0; j < 6; ++j)
        {
            pts.push_back(vector{0, 0.1*j, 0.05*zi});
        }
    }
    return pts;
}

// pitzDailyExptInlet's boundaryData, in shape: the 35 y-stations of the v2412 tutorial's
// constant/boundaryData/inlet/points at x = -0.0206, written at z = 0 and again at z = 0.173, the z = 0
// row first. The mesh's inlet face centres lie ON the z = 0 row, so on the hull of the points -- where
// brae's old triangulation went wrong (epsilon 2008.5 and 865.5 on the third and fourth faces, OpenFOAM
// 3886.0 and 1517.9).
static const double ladderY[35] = {
    0.000125, 0.000375, 0.000625, 0.000875, 0.001125, 0.001375, 0.001625, 0.001875, 0.00220314,
    0.00263672, 0.00312852, 0.00368638, 0.00431918, 0.00503697, 0.00585116, 0.0067747, 0.00782229,
    0.00901059, 0.0103585, 0.0118874, 0.0134739, 0.0149487, 0.0162845, 0.0174943, 0.0185901,
    0.0195826, 0.0204815, 0.0212956, 0.022033, 0.0227009, 0.0233059, 0.0238537, 0.0243499,
    0.0247994, 0.0252065};

static std::vector<vector> ladderPoints()
{
    std::vector<vector> pts;
    for (int zi = 0; zi < 2; ++zi)
    {
        for (double y : ladderY)
        {
            pts.push_back(vector{-0.0206, y, 0.173*zi});
        }
    }
    return pts;
}

// Linear interpolation along the station row at height y, the end station's value beyond either end
template <typename F>
static double rowLinear(
    double y,
    F g)
{
    if (y <= ladderY[0]) return g(ladderY[0]);
    if (y >= ladderY[34]) return g(ladderY[34]);
    for (int k = 0; k < 34; ++k)
    {
        if (y <= ladderY[k + 1])
        {
            const double t = (y - ladderY[k])/(ladderY[k + 1] - ladderY[k]);
            return (1.0 - t)*g(ladderY[k]) + t*g(ladderY[k + 1]);
        }
    }
    return g(ladderY[34]);
}

// The planar values at destination points dst of a profile g(y) held identically on both rows
template <typename F>
static std::vector<scalar> ladderValues(
    const std::vector<vector>& dst,
    double perturb,
    F g)
{
    const std::vector<vector> pts = ladderPoints();
    std::vector<scalar> vals(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i)
    {
        vals[i] = g(pts[i].y);
    }
    const std::vector<planarInterp::Weights> W = planarInterp::planarWeights(pts, dst, perturb);
    return planarInterp::interpolate(W, vals);
}

struct R { bool threw = false; std::string msg; std::vector<scalar> v; };
static R run(const std::string& tag, const std::string& fieldTime = "0")
{
    R r;
    try
    {
        const FieldData<scalar> fd = readField<scalar>(BASE + "/" + tag + "/" + fieldTime + "/T");
        FvPatch p = midPatch();
        auto pf = makePatchField<scalar>(p, fd.boundary.at(0));
        pf->evaluate({});
        r.v = pf->value();
    }
    catch (const std::exception& e) { r.threw = true; r.msg = e.what(); }
    return r;
}

int main()
{
    std::filesystem::remove_all(BASE);

    // ---- the DEFAULT mapping reproduces a linear profile to the perturbation's bound ------------
    // The bound was 1e-12 when brae triangulated the unperturbed points (see the header): OpenFOAM
    // perturbs them by the default 1e-5 of the bounding box, which moves a linear value by up to
    // perturbBound. The lower check is the control that the perturbation is applied at all: without
    // it the value is exact to round-off, as the `perturb 0` arm below shows.
    const double linBound = perturbBound(casePoints(), 1e-5, 3.0);
    writeCase("planar", "");
    {
        const R r = run("planar");
        check("the default mapping builds", !r.threw);
        double dMax = 0;
        for (int i = 0; i < 5 && !r.threw; ++i)
            dMax = std::fmax(dMax, std::fabs((double)r.v[i] - (2.0 + 3.0*(0.05 + 0.1*i))));
        std::printf("     max |planar - exact linear| = %.3e (bound %.3e)\n", dMax, linBound);
        check("planar (the OF default) reproduces the linear profile to the perturbation's bound",
              !r.threw && dMax < linBound);
        check("...and the default perturbation is applied (the value is not exact to round-off)",
              !r.threw && dMax > 1e-12);
    }

    // ---- `perturb 0`: the case's entry reaches the mapping, and a linear profile is exact --------
    writeCase("planar0", "perturb 0; ");
    {
        const R r = run("planar0");
        check("the planar mapping with perturb 0 builds", !r.threw);
        double dMax = 0;
        for (int i = 0; i < 5 && !r.threw; ++i)
            dMax = std::fmax(dMax, std::fabs((double)r.v[i] - (2.0 + 3.0*(0.05 + 0.1*i))));
        std::printf("     max |planar, perturb 0 - exact linear| = %.3e\n", dMax);
        check("perturb 0 reproduces the linear profile EXACTLY (the entry is read, not the default)",
              !r.threw && dMax < 1e-12);
    }

    // ---- mapMethod nearest staircases -- proving the dispatch is real, not two names one path ----
    writeCase("nearest", "mapMethod nearest; ");
    {
        const R r = run("nearest");
        check("mapMethod nearest builds", !r.threw);
        double dMax = 0;
        for (int i = 0; i < 5 && !r.threw; ++i)
            dMax = std::fmax(dMax, std::fabs((double)r.v[i] - (2.0 + 3.0*(0.05 + 0.1*i))));
        std::printf("     max |nearest - exact linear| = %.3e (a half-step is 0.15)\n", dMax);
        check("...and STAIRCASES the same profile (the two mappings differ)", !r.threw && dMax > 0.1);
    }

    // ---- constant offset is added after mapping ---------------------------------------------------
    // Was 1e-12: the mapped value carries the default perturbation (linBound), the offset adds nothing to it
    writeCase("offset", "offset constant 10; ");
    {
        const R r = run("offset");
        check("a constant offset is applied after mapping",
              !r.threw && std::fabs((double)r.v[0] - (2.0 + 3.0*0.05 + 10.0)) < linBound);
    }

    // ---- A MESH CHANGE RE-INTERPOLATES, it does not carry the parent's value ----------------------
    //
    // OpenFOAM's MappedFile<Type>::autoMap (MappedFile.C:228-248) maps the sample values and then throws
    // the interpolator away -- `filterFieldPtr_.reset(nullptr); mapperPtr_.reset(nullptr);
    // sampleIndex_ = labelPair(-1,-1)` -- so the next updateCoeffs interpolates the table at the patch's
    // NEW face centres. brae used to keep only the interpolated result, so a refinement handed each child
    // its parent's value: a staircase of the parent faces, on a patch that had just been refined to
    // resolve exactly that.
    //
    // NO ORACLE RUN IS NEEDED, for the same reason as the arms above: barycentric interpolation is exact
    // on a linear profile, so 2 + 3y at the CHILD's own centre is the answer and the parent's value is a
    // measurable 3*0.025 = 0.075 away. That distance is the control -- if the arm ever reads zero for it,
    // the children are not displaced from their parents and the split is vacuous. "Exact" is to linBound,
    // OpenFOAM's perturbation (the check read 1e-12 while brae triangulated unperturbed points); the
    // control's 0.07 is still 0.005 below 0.075, far more than twice linBound.
    {
        writeCase("refine", "");
        const FieldData<scalar> fd = readField<scalar>(BASE + "/refine/0/T");
        FvPatch p = midPatch();                    // 5 parent faces, mid-station
        auto pf = makePatchField<scalar>(p, fd.boundary.at(0));
        pf->evaluate({});
        const std::vector<scalar> parent = pf->value();

        // the patch is refined IN PLACE, which is what the refine driver does before it maps the carried
        // fields (updatePatchesInPlace, then mapCarriedFields): each face splits in two in y
        FvPatchFieldMapping pm;
        pm.direct = true;
        FvPatch child;
        child.name = p.name;
        child.type = p.type;
        child.size = 10;
        for (label i = 0; i < 5; ++i)
        {
            for (int h = 0; h < 2; ++h)
            {
                child.faceCells.push_back(0);
                child.deltaCoeffs.push_back(1.0);
                child.nf.push_back(vector{1, 0, 0});
                child.magSf.push_back(0.5);
                child.Cf.push_back(vector{0, 0.025 + 0.05*h + 0.1*i, 0.025});
                pm.directAddressing.push_back(i);   // both children map from their parent
            }
        }
        p = child;                                 // the field holds a reference, so this is the new patch
        pf->autoMap(pm, {});
        pf->evaluate({});
        const std::vector<scalar> mapped = pf->value();

        check("the mapped patch field is the new patch's size", mapped.size() == 10);
        double dExact = 0;
        double dParent = 0;
        for (std::size_t k = 0; k < mapped.size() && mapped.size() == 10; ++k)
        {
            const double y = 0.025 + 0.05*(k % 2) + 0.1*(k / 2);
            dExact = std::fmax(dExact, std::fabs((double)mapped[k] - (2.0 + 3.0*y)));
            dParent = std::fmax(dParent, std::fabs((double)mapped[k] - (double)parent[k / 2]));
        }
        std::printf("     max |child - exact linear at the CHILD centre| = %.3e\n", dExact);
        std::printf("     max |child - the PARENT's value|               = %.3e (the staircase, 0.075)\n",
                    dParent);
        check("a refined patch is re-interpolated at the CHILDREN's face centres",
              mapped.size() == 10 && dExact < linBound);
        check("...and that is measurably NOT the parent's value (the arm can witness)",
              mapped.size() == 10 && dParent > 0.07);
    }

    // ---- a two-row ladder shaped like pitzDailyExptInlet's, sampled ON its z = 0 row -------------
    //
    // Between two stations of the row the hull edge joining them is in any triangulation of the ladder
    // that has no zero-area triangle, and a point on it takes that edge's two vertices -- as an edge
    // (weights 1 - s and s) or inside the triangle with a third weight of round-off size. So without
    // the perturbation the planar value is the linear interpolation along the row, whatever the
    // profile; beyond either end of the row the nearest feature is the end station, whose value it
    // takes. A curved profile, steep near the wall like the case's epsilon, makes a wrong triangle
    // visible: any other stencil mixes in stations whose values differ by thousands.
    //
    // WITH OpenFOAM's default perturbation a curved profile has no such bound: the row's points are no
    // longer collinear, so geompack can make slivers of three neighbouring stations, and a face centre
    // inside one takes a share of the third -- OpenFOAM's own answer, and why the perturbation has to
    // be OpenFOAM's to the bit. What the perturbed arm can bound is a LINEAR profile, by perturbBound,
    // with the control that it is not exact (the perturbation is applied).
    {
        std::vector<vector> dstAll;
        std::vector<vector> dstInside;
        dstAll.push_back(vector{-0.0206, 0.00005, 0});     // below the first station
        dstAll.push_back(vector{-0.0206, 0.0254, 0});      // above the last
        for (int k = 0; k < 34; ++k)
        {
            for (int q = 1; q <= 3; ++q)
            {
                const double y = ladderY[k] + 0.25*q*(ladderY[k + 1] - ladderY[k]);
                dstAll.push_back(vector{-0.0206, y, 0});
                dstInside.push_back(vector{-0.0206, y, 0});
            }
        }

        auto curved = [](double y) { return 1.0e4*std::exp(-y/0.002) + 10.0; };
        auto linear = [](double y) { return 2.0 + 300.0*y; };

        // perturb 0: the row's own linear interpolation, to round-off
        try
        {
            const std::vector<scalar> v = ladderValues(dstAll, 0.0, curved);
            double dMax = 0;
            double gMax = 0;
            for (std::size_t i = 0; i < dstAll.size(); ++i)
            {
                dMax = std::fmax(dMax, std::fabs((double)v[i] - rowLinear(dstAll[i].y, curved)));
                gMax = std::fmax(gMax, std::fabs(rowLinear(dstAll[i].y, curved)));
            }
            std::printf("     ladder, perturb 0: max |planar - row-linear| = %.3e of a profile up to %.3e\n",
                        dMax, gMax);
            check("ladder, perturb 0: the hull row's linear interpolation (and its end values beyond it)",
                  dMax < 1e-12*gMax);
        }
        catch (const std::exception& e)
        {
            std::printf("     ladder, perturb 0 threw: %s\n", e.what());
            check("ladder, perturb 0: the hull row's linear interpolation (and its end values beyond it)", false);
        }

        // perturb 1e-5 (MappedFile.C:48's default): a linear profile, to the perturbation's bound
        try
        {
            const std::vector<scalar> v = ladderValues(dstInside, 1.0e-5, linear);
            const double bound = perturbBound(ladderPoints(), 1.0e-5, 300.0);
            double dMax = 0;
            for (std::size_t i = 0; i < dstInside.size(); ++i)
            {
                dMax = std::fmax(dMax, std::fabs((double)v[i] - linear(dstInside[i].y)));
            }
            std::printf("     ladder, perturb 1e-5: max |planar - exact linear| = %.3e (bound %.3e)\n",
                        dMax, bound);
            check("ladder, perturb 1e-5: a linear profile to the perturbation's bound", dMax < bound);
            check("...and the perturbation is applied (not exact to round-off)", dMax > 1e-12*10.0);
        }
        catch (const std::exception& e)
        {
            std::printf("     ladder, perturb 1e-5 threw: %s\n", e.what());
            check("ladder, perturb 1e-5: a linear profile to the perturbation's bound", false);
        }
    }

    // ---- the refusals, each by name ---------------------------------------------------------------
    writeCase("twodirs", "");
    std::filesystem::create_directories(BASE + "/twodirs/constant/boundaryData/inlet/1");
    { std::ofstream f(BASE + "/twodirs/constant/boundaryData/inlet/1/T"); f << "12\n(\n"; for (int i=0;i<12;++i) f << "5\n"; f << ")\n"; }
    { const R r = run("twodirs");
      check("a multi-dir time table is refused (steady pseudo-time)", r.threw && r.msg.find("time directories") != std::string::npos); }

    writeCase("setavg", "setAverage true; ");
    { const R r = run("setavg");
      check("setAverage true is refused by name", r.threw && r.msg.find("setAverage") != std::string::npos); }

    writeCase("sfmt", "sampleFormat someReader; ");
    { const R r = run("sfmt");
      check("sampleFormat is refused by name", r.threw && r.msg.find("sampleFormat") != std::string::npos); }

    writeCase("offtab", "offset table ((0 0) (1 5)); ");
    { const R r = run("offtab");
      check("a non-constant offset is refused by name", r.threw && r.msg.find("offset") != std::string::npos); }

    writeCase("badmap", "mapMethod voronoi; ");
    { const R r = run("badmap");
      check("an unknown mapMethod is refused (OF fatals too)", r.threw && r.msg.find("mapMethod") != std::string::npos); }

    // run time BELOW the table start: OF fatals (MappedFile.C:593-604); brae used to run silently
    writeCase("early", "", /*timeDir*/"10", /*fieldTime*/"0");
    { const R r = run("early", "0");
      check("a run time below the sample time is refused (OF fatals)", r.threw && r.msg.find("below") != std::string::npos); }

    // fieldTable is DEAD on this BC in v2412 -- accepted, not refused
    writeCase("ftable", "fieldTable T; ");
    { const R r = run("ftable");
      check("fieldTable (dead in v2412) is accepted", !r.threw); }

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
