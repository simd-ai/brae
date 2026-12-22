// BRAE_RENUMBER's mesh and maps, without a solver (src/renumber/renumberMesh/case_renumbering.cuh, case_order.cuh).
//
// The case's mesh is read twice: once in the files' order, once renumbered as the drivers renumber it. Then:
//   mesh      every internal face of the run is a face of the file, between the same two cells, upper-triangular, and
//             flipped exactly where its owner is the file's neighbour; every boundary face keeps its number and cell
//   geometry  the run's cell centres and volumes are the file's cells' (to round-off: a cell's faces are summed in
//             another order), its face areas the file's faces', negated on a flipped face
//   write     the cell centres written through writeVolField, the face centres through writeSurfaceVectorField and a
//             flux (Sf & a) through writeSurfaceField, each read back in the FILES' order, are the file-order mesh's own:
//             the written files are laid out as a run without BRAE_RENUMBER lays them out
//   read      the same files read with the renumbering on are the run's own values
//   labels    a cellZone, a faceZone and pRefCell name the same cells and faces after the mapping
// With <OpenFOAM C> (postProcess -func writeCellCentres on the case, 0/C), the written centres are also held to
// OpenFOAM's own, in OpenFOAM's numbering: the cell-centre proof that the files are in the case's order.
//
// CONTROL: BRAE_CONTROL_RENUMBER_WRITE_UNMAPPED=1 writes every list in the run's order. The write checks must then
// fail (tests/renumber_mapping.sh requires it).
//
// Run: test_renumber_mapping <caseDir> <cm|rcm> <workDir> [<OpenFOAM 0/C>]
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "foam_field_reader.cuh"
#include "foam_field_writer.cuh"
#include "read_surface_field.cuh"
#include "case_renumbering.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace brae;

namespace
{

int fails = 0;

void check(
    bool ok,
    const std::string& what)
{
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
    {
        ++fails;
    }
}

vector minus(
    const vector& a,
    const vector& b)
{
    return vector{a.x - b.x, a.y - b.y, a.z - b.z};
}

// the largest |a[i] - b[map(i)]| over the list
template<class F>
scalar maxDiff(
    std::size_t n,
    F diff)
{
    scalar d = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        d = std::max(d, diff(i));
    }
    return d;
}

// a file read in its own order: the renumbering set aside for the read
template<class T>
FieldData<T> readInFileOrder(const std::string& path)
{
    CaseOrder& o = caseOrder();
    const bool was = o.active;
    o.active = false;
    FieldData<T> fd = readField<T>(path);
    o.active = was;
    return fd;
}

} // namespace

int main(
    int argc,
    char** argv)
{
    if (argc < 4)
    {
        std::printf("usage: %s <caseDir> <cm|rcm> <workDir> [<OpenFOAM 0/C>]\n", argv[0]);
        return 2;
    }
    const std::string caseDir = argv[1];
    const std::string method = argv[2];
    const std::string work = argv[3];
    const std::string ofC = argc > 4 ? argv[4] : "";
    const std::string meshDir = caseDir + "/constant/polyMesh";
    std::filesystem::create_directories(work);

    // the files' order
    unsetenv("BRAE_RENUMBER");
    PrimitiveMesh m0;
    m0.read(meshDir);
    FvGeometry g0;
    g0.build(m0);
    const std::vector<FvPatch> p0 = buildPatches(m0, g0);

    // the run's
    setenv("BRAE_RENUMBER", method.c_str(), 1);
    caseRenumberingTaken() = true;
    PrimitiveMesh m1;
    m1.read(meshDir);
    applyCaseRenumbering(m1, meshDir, "test_renumber_mapping");
    FvGeometry g1;
    g1.build(m1);
    const std::vector<FvPatch> p1 = buildPatches(m1, g1);
    const CaseOrder& o = caseOrder();

    const std::size_t nC = static_cast<std::size_t>(m0.nCells());
    const std::size_t nF = m0.owner().size();
    const std::size_t nI = m0.neighbour().size();
    std::size_t moved = 0;
    std::size_t flipped = 0;
    for (std::size_t c = 0; c < nC; ++c)
    {
        moved += o.cellNewToOld[c] != static_cast<label>(c) ? 1 : 0;
    }
    for (std::size_t f = 0; f < nI; ++f)
    {
        flipped += o.flip[f] ? 1 : 0;
    }
    std::printf("%s: %zu cells, %zu internal faces; %zu cells moved, %zu faces flipped (BRAE_RENUMBER=%s)\n",
                caseDir.c_str(), nC, nI, moved, flipped, method.c_str());
    // the fixture must be able to witness a wrong map: most cells moved, and faces flipped
    check(o.active && moved > nC/2 && flipped > 0, "the renumbering moves most cells and flips faces");

    // mesh
    bool sameFaces = m1.owner().size() == nF && m1.neighbour().size() == nI;
    bool upper = true;
    bool flipRule = true;
    for (std::size_t f = 0; sameFaces && f < nI; ++f)
    {
        const std::size_t of = static_cast<std::size_t>(o.faceNewToOld[f]);
        const label a = o.cellOldToNew[static_cast<std::size_t>(m0.owner()[of])];
        const label b = o.cellOldToNew[static_cast<std::size_t>(m0.neighbour()[of])];
        const label own = m1.owner()[f];
        const label nei = m1.neighbour()[f];
        sameFaces = sameFaces && std::min(a, b) == own && std::max(a, b) == nei;
        flipRule = flipRule && (o.flip[f] != 0) == (own == b);
        if (f > 0)
        {
            const label po = m1.owner()[f - 1];
            const label pn = m1.neighbour()[f - 1];
            upper = upper && (po < own || (po == own && pn <= nei));
        }
    }
    bool boundaryKept = true;
    for (std::size_t f = nI; sameFaces && f < nF; ++f)
    {
        boundaryKept = boundaryKept && m1.owner()[f] == o.cellOldToNew[static_cast<std::size_t>(m0.owner()[f])];
    }
    check(sameFaces, "every run face joins the file face's two cells");
    check(upper, "the run's internal faces are in upper-triangular order");
    check(flipRule, "a face is flipped exactly where the run's owner is the file's neighbour");
    check(boundaryKept, "every boundary face keeps its number and its cell");

    // geometry, to round-off over the mesh's extent
    scalar extent = 0;
    for (const vector& c : g0.C())
    {
        extent = std::max(extent, mag(c));
    }
    const scalar tolC = 1e-12*extent;
    const scalar dC = maxDiff(nC, [&](std::size_t i)
                              {
                                  return mag(minus(g1.C()[i], g0.C()[static_cast<std::size_t>(o.cellNewToOld[i])]));
                              });
    const scalar dV = maxDiff(nC, [&](std::size_t i)
                              {
                                  const scalar v = g0.V()[static_cast<std::size_t>(o.cellNewToOld[i])];
                                  return std::abs(g1.V()[i] - v)/std::abs(v);
                              });
    const scalar dS = maxDiff(nI, [&](std::size_t i)
                              {
                                  const vector s = g0.Sf()[static_cast<std::size_t>(o.faceNewToOld[i])];
                                  const vector t = o.flip[i] ? vector{-s.x, -s.y, -s.z} : s;
                                  return mag(minus(g1.Sf()[i], t))/mag(s);
                              });
    std::printf("  geometry: |dC| %.3e (extent %.3e), |dV|/V %.3e, |dSf|/|Sf| %.3e\n", dC, extent, dV, dS);
    check(dC <= tolC, "the run's cell centres are the file cells'");
    check(dV <= 1e-12, "the run's cell volumes are the file cells'");
    check(dS <= 1e-12, "the run's face areas are the file faces', negated where flipped");

    // write: cell centres, face centres, a flux
    const std::string cPath = work + "/C";
    writeVolField<vector>(caseDir + "/0/U", cPath, g1.C(), p1, 17, {}, nullptr, nullptr, "C");
    std::vector<vector> cfRun(g1.Cf().begin(), g1.Cf().begin() + static_cast<std::ptrdiff_t>(nI));
    std::vector<std::vector<vector>> cfBnd;
    for (const FvPatch& pp : p1)
    {
        cfBnd.emplace_back(g1.Cf().begin() + pp.start, g1.Cf().begin() + pp.start + (pp.type == "empty" ? 0 : pp.size));
    }
    const std::string cfPath = work + "/Cf";
    writeSurfaceVectorField(cfPath, cfRun, cfBnd, p1, 17, "[0 1 0 0 0 0 0]", "Cf");
    const vector a{1.0, 2.0, 3.0};
    std::vector<scalar> phiRun(nI);
    for (std::size_t f = 0; f < nI; ++f)
    {
        phiRun[f] = dot(g1.Sf()[f], a);
    }
    std::vector<scalar> phiBnd;
    for (std::size_t f = nI; f < nF; ++f)
    {
        phiBnd.push_back(dot(g1.Sf()[f], a));
    }
    const std::string phiPath = work + "/phi";
    writeSurfaceField(phiPath, phiRun, phiBnd, p1, 17);

    const FieldData<vector> cFile = readInFileOrder<vector>(cPath);
    const FieldData<vector> cfFile = readInFileOrder<vector>(cfPath);
    const FieldData<scalar> phiFile = readInFileOrder<scalar>(phiPath);
    const bool sizes = cFile.internalField.size() == nC && cfFile.internalField.size() == nI && phiFile.internalField.size() == nI;
    check(sizes, "the written lists hold the mesh's cells and internal faces");
    if (sizes)
    {
        const scalar wC = maxDiff(nC, [&](std::size_t i)
                                  {
                                      return mag(minus(cFile.internalField[i], g0.C()[i]));
                                  });
        const scalar wCf = maxDiff(nI, [&](std::size_t i)
                                   {
                                       return mag(minus(cfFile.internalField[i], g0.Cf()[i]));
                                   });
        const scalar wPhi = maxDiff(nI, [&](std::size_t i)
                                    {
                                        const scalar ref = dot(g0.Sf()[i], a);
                                        return std::abs(phiFile.internalField[i] - ref)/(mag(g0.Sf()[i])*mag(a));
                                    });
        std::printf("  written, in the files' order: |dC| %.3e, |dCf| %.3e, |dphi|/(|Sf||a|) %.3e\n", wC, wCf, wPhi);
        check(wC <= tolC, "write: the cell centres land on the file's cells (writeVolField)");
        check(wCf <= tolC, "write: the face centres land on the file's faces (writeSurfaceVectorField)");
        check(wPhi <= 1e-12, "write: the flux lands on the file's faces with the file's sign (writeSurfaceField)");
    }

    // read: files in the case's order -- the file-order mesh's own lists, written with the renumbering set aside, and
    // OpenFOAM's centres -- read with it on are the run's. Independent of the write map, so the control fails only above.
    std::vector<vector> cf0(g0.Cf().begin(), g0.Cf().begin() + static_cast<std::ptrdiff_t>(nI));
    std::vector<std::vector<vector>> cf0Bnd;
    for (const FvPatch& pp : p0)
    {
        cf0Bnd.emplace_back(g0.Cf().begin() + pp.start, g0.Cf().begin() + pp.start + (pp.type == "empty" ? 0 : pp.size));
    }
    std::vector<scalar> phi0(nI);
    for (std::size_t f = 0; f < nI; ++f)
    {
        phi0[f] = dot(g0.Sf()[f], a);
    }
    std::vector<scalar> phi0Bnd;
    for (std::size_t f = nI; f < nF; ++f)
    {
        phi0Bnd.push_back(dot(g0.Sf()[f], a));
    }
    {
        CaseOrder& w = caseOrder();
        w.active = false;
        writeVolField<vector>(caseDir + "/0/U", work + "/C0", g0.C(), p0, 17, {}, nullptr, nullptr, "C");
        writeSurfaceVectorField(work + "/Cf0", cf0, cf0Bnd, p0, 17, "[0 1 0 0 0 0 0]", "Cf");
        writeSurfaceField(work + "/phi0", phi0, phi0Bnd, p0, 17);
        w.active = true;
    }
    const FieldData<vector> cRun = readField<vector>(work + "/C0");
    const SurfaceScalarField phiBack = readSurfaceField(work + "/phi0", p1, static_cast<label>(nI));
    const SurfaceVectorField cfBack = readSurfaceVectorField(work + "/Cf0", p1, static_cast<label>(nI));
    const scalar rC = maxDiff(nC, [&](std::size_t i)
                              {
                                  return mag(minus(cRun.internalField[i], g1.C()[i]));
                              });
    const scalar rPhi = maxDiff(nI, [&](std::size_t i)
                                {
                                    return std::abs(phiBack.internal[i] - phiRun[i])/(mag(g1.Sf()[i])*mag(a));
                                });
    const scalar rCf = maxDiff(nI, [&](std::size_t i)
                               {
                                   return mag(minus(cfBack.internal[i], cfRun[i]));
                               });
    std::printf("  read back, in the run's order: |dC| %.3e, |dphi| %.3e, |dCf| %.3e\n", rC, rPhi, rCf);
    check(rC <= tolC, "read: a vol field's cells come back in the run's order (readField)");
    check(rPhi <= 1e-12, "read: a flux comes back on the run's faces with the run's sign (readSurfaceField)");
    check(rCf <= tolC, "read: a face vector comes back on the run's faces unsigned (readSurfaceVectorField)");

    // labels: every tenth cell and face as a zone, and pRefCell
    std::vector<label> zone;
    std::vector<label> fzone;
    for (std::size_t c = 0; c < nC; c += 10)
    {
        zone.push_back(static_cast<label>(c));
    }
    for (std::size_t f = 0; f < nF; f += 10)
    {
        fzone.push_back(static_cast<label>(f));
    }
    std::vector<label> zoneRun = zone;
    std::vector<label> fzoneRun = fzone;
    cellLabelsToRunOrder(zoneRun, meshDir);
    faceLabelsToRunOrder(fzoneRun, meshDir);
    std::vector<label> zoneBack;
    std::vector<label> fzoneBack;
    for (const label c : zoneRun)
    {
        zoneBack.push_back(o.cellNewToOld[static_cast<std::size_t>(c)]);
    }
    for (const label f : fzoneRun)
    {
        fzoneBack.push_back(f < static_cast<label>(nI) ? o.faceNewToOld[static_cast<std::size_t>(f)] : f);
    }
    std::sort(zoneBack.begin(), zoneBack.end());
    std::sort(fzoneBack.begin(), fzoneBack.end());
    check(zoneBack == zone && std::is_sorted(zoneRun.begin(), zoneRun.end()), "a cellZone names the same cells, sorted");
    check(fzoneBack == fzone && std::is_sorted(fzoneRun.begin(), fzoneRun.end()), "a faceZone names the same faces, sorted");
    const label ref = static_cast<label>(nC/3);
    const label refRun = cellLabelToRunOrder(ref);
    check(mag(minus(g1.C()[static_cast<std::size_t>(refRun)], g0.C()[static_cast<std::size_t>(ref)])) <= tolC,
          "pRefCell names the same cell");

    // OpenFOAM's own centres, in OpenFOAM's numbering
    if (!ofC.empty())
    {
        const FieldData<vector> of = readInFileOrder<vector>(ofC);
        const bool n = of.internalField.size() == nC && cFile.internalField.size() == nC;
        scalar d = 0;
        for (std::size_t i = 0; n && i < nC; ++i)
        {
            d = std::max(d, mag(minus(cFile.internalField[i], of.internalField[i])));
        }
        std::printf("  written centres against OpenFOAM's writeCellCentres: |dC| %.3e\n", d);
        check(n && d <= tolC, "write: the cell centres are OpenFOAM's, cell by cell, in OpenFOAM's numbering");
        const FieldData<vector> ofRun = readField<vector>(ofC);
        const bool nr = ofRun.internalField.size() == nC;
        scalar dr = 0;
        for (std::size_t i = 0; nr && i < nC; ++i)
        {
            dr = std::max(dr, mag(minus(ofRun.internalField[i], g1.C()[i])));
        }
        std::printf("  OpenFOAM's centres read with the renumbering on, against the run's: |dC| %.3e\n", dr);
        check(nr && dr <= tolC, "read: OpenFOAM's cell centres come in on the run's cells (readField)");
    }

    std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
