#include "mrf_read.cuh"
#include <unistd.h>
#include <exception>
#include <fstream>
#include <filesystem>
#include <algorithm>
// fvOptions framework + explicitPorositySource/DarcyForchheimer, _cpp reference.
//
// The dictionary half is asserted against what the CASE says, and the numerics half against an exact
// identity from OpenFOAM's source. Both matter and they fail differently: a mis-parsed cellZone applies a
// correct resistance to the wrong cells, and a mis-signed resistance applies the wrong one to the right
// cells. Neither shows up as a crash.
//
// Run: test_fvoptions_cpp <caseDir> <timeDir>
#include "fvOptions_cpp.cuh"
#include "primitive_mesh.cuh"
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "geometric_field.cuh"
#include "foam_field_reader.cuh"
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

using namespace brae;
using namespace brae::cpu;

static int g_fails = 0;
static void check(bool ok, const char* what)
{
    std::printf("  %-62s %s\n", what, ok ? "OK" : "FAIL");
    if (!ok) ++g_fails;
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::printf("usage: %s <caseDir> <timeDir>\n", argv[0]); return 2; }
    const std::string caseDir = argv[1], t = argv[2];

    PrimitiveMesh m; m.read(caseDir + "/constant/polyMesh");
    FvGeometry g;    g.build(m);
    const std::vector<FvPatch> fvp = buildPatches(m, g);
    const label nC = m.nCells();

    GeometricField<vector> U = buildField<vector>(readField<vector>(caseDir + "/" + t + "/U"), fvp, nC);
    U.evaluateBoundary();

    const fvOptions::OptionList opts = fvOptions::read(caseDir, m);
    std::printf("test_fvoptions_cpp: nC=%d, %d option(s)\n", (int)nC, (int)opts.options.size());

    check(!opts.empty(), "the fvOptions dictionary was found and parsed");
    check(opts.firstUnsupported().empty(), "every active option's type is implemented");

    const fvOptions::Option* po = nullptr;
    for (const auto& o : opts.options) if (o.active && o.unsupported.empty()) { po = &o; break; }
    if (!po) { std::printf("  no usable option -- nothing to test\nFAIL\n"); return 1; }

    std::printf("  option '%s' type '%s' on %d cells (allCells=%d)\n",
                po->name.c_str(), po->type.c_str(), (int)po->cells.size(), (int)po->allCells);
    std::printf("  D diag (%.4g %.4g %.4g)   F diag (%.4g %.4g %.4g)\n",
                po->D.xx, po->D.yy, po->D.zz, po->F.xx, po->F.yy, po->F.zz);

    // ---- the SELECTION must be a real subset, not everything and not nothing ------------------
    check(!po->allCells, "selectionMode cellZone resolved to a zone, not to all cells");
    check(po->cells.size() > 0 && (label)po->cells.size() < nC,
          "the porous zone is a strict subset of the mesh (control)");

    // ---- the COEFFICIENTS, against the dictionary --------------------------------------------
    // simpleCar: d (5e7 -1000 -1000), f (0 0 0), identity coordinate system. The 0.5 lives in F.
    //
    // THIS ASSERTION WAS WRONG, and it is corrected here rather than relaxed. It used to require that
    // `d.y = -1000 survives with its sign`, which contradicts OpenFOAM: porosityModel.C's
    // adjustNegativeResistance -- called from DarcyForchheimer.C:67-68 and fixedCoeff.C:122-123 -- turns
    // a NEGATIVE component into `val*(-maxCmpt)`, i.e. POSITIVE and scaled by the largest component.
    // Here maxCmpt = 5e7, so d.y = -1000*(-5e7) = 5e10. That is the physical intent of a porous baffle:
    // flow passes along x and is blocked across it, and a literal negative resistance would ACCELERATE
    // the flow. All-negative is a fatal error in OpenFOAM, not a clamp.
    //
    // Found by porting fixedCoeff for angledDuctExplicitFixedCoeff, whose `alpha (500 -1000 -1000)` is
    // really (500, 500000, 500000): brae's momentum diagonal read 2.05e-04 against OpenFOAM's 3.15e-02
    // inside the porous zone and was exact everywhere else.
    check(std::fabs(po->D.xx - 5e7) < 1e-6*5e7, "d.x parsed and transformed to D.xx = 5e7");
    check(std::fabs(po->D.yy - 5e10) < 1e-9*5e10,
          "d.y = -1000 becomes +5e10 (adjustNegativeResistance)");
    check(std::fabs(po->D.xy) + std::fabs(po->D.xz) + std::fabs(po->D.yz) < 1e-6*5e7,
          "an identity coordinate system leaves D diagonal");

    // ---- the RESISTANCE, against OpenFOAM's own expression -----------------------------------
    // diag += V*tr(Cd);  source -= V*((Cd - I*tr(Cd)) & U),  Cd = nu*D + magU*F.
    // With f = 0 the whole thing is nu*D, so the identity is exact and checkable by hand.
    {
        FvVectorMatrix M;
        M.diag.assign(nC, 0.0);
        M.source.assign(nC, vector{0,0,0});
        const scalar nu = 1e-5;
        fvOptions::addSup(opts, M, U, nu, g);

        label touched = 0, untouched = 0;
        scalar worstDiag = 0, worstSrc = 0;
        for (label c = 0; c < nC; ++c)
        {
            const bool inZone = std::find(po->cells.begin(), po->cells.end(), c) != po->cells.end();
            if (!inZone) { if (M.diag[c] == 0.0) ++untouched; continue; }
            ++touched;
            const vector& u = U.internal[c];
            const scalar magU = std::sqrt(u.x*u.x + u.y*u.y + u.z*u.z);
            const scalar cdxx = nu*po->D.xx + magU*po->F.xx;
            const scalar cdyy = nu*po->D.yy + magU*po->F.yy;
            const scalar cdzz = nu*po->D.zz + magU*po->F.zz;
            const scalar iso = cdxx + cdyy + cdzz;
            worstDiag = std::fmax(worstDiag, std::fabs(M.diag[c] - g.V()[c]*iso));
            const scalar wantX = -g.V()[c]*((cdxx - iso)*u.x);
            worstSrc = std::fmax(worstSrc, std::fabs(M.source[c].x - wantX));
        }
        std::printf("  %d cells in the zone, %d outside left untouched; max|d| diag %.3e source %.3e\n",
                    (int)touched, (int)untouched, worstDiag, worstSrc);
        check(worstDiag < 1e-9, "diag += V*tr(Cd) matches DarcyForchheimerTemplates.C exactly");
        check(worstSrc  < 1e-9, "source -= V*((Cd - I*tr(Cd)) & U) matches exactly");
        check(untouched == nC - touched, "cells outside the zone get NO resistance (control)");

        // THE SIGN. The porosity must RESIST: a positive diagonal contribution. This is the check that
        // catches the double-negation trap (`eqn -= porosityEqn` inside, `UEqn == fvOptions(U)` outside);
        // getting one of the two wrong gives a porosity that accelerates the flow.
        scalar minDiag = 1e30;
        for (const label c : po->cells) minDiag = std::fmin(minDiag, M.diag[c]);
        std::printf("  %-62s min=%.3e\n", "the resistance is a SINK (positive diagonal)", minDiag);
        check(minDiag > 0.0, "the porosity resists rather than accelerates (sign control)");
    }

    // ---- THE MANGROVES, read from a scratch case on this mesh ----------------------------------
    // The pair waves/mangroveInteraction carries, over this fixture's first cellZone. What is held here
    // is the reading and the refusals; the arithmetic is held against OpenFOAM by
    // tests/interfoam_mangrove_vs_openfoam.sh.
    {
        namespace fs = std::filesystem;
        const std::string polyMeshDir = caseDir + "/constant/polyMesh";
        const auto zones = readCellZones(polyMeshDir);
        check(!zones.empty(), "vacuity guard: the fixture has a cellZone");
        const std::string zone = zones.empty() ? std::string() : zones.begin()->first;
        const std::size_t zoneSize = zones.empty() ? 0 : zones.begin()->second.size();
        const fs::path tmp = fs::temp_directory_path() / ("brae_fvoptions_mangrove_" + std::to_string(::getpid()));
        fs::create_directories(tmp / "constant");
        fs::create_directories(tmp / "system");
        fs::create_directory_symlink(fs::absolute(polyMeshDir), tmp / "constant" / "polyMesh");
        auto writeOptions = [&](const std::string& sourceRegion)
        {
            std::ofstream(tmp / "system" / "fvOptions")
                << "FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }\n"
                << "Mangroves { type multiphaseMangrovesSource; active yes; multiphaseMangrovesSourceCoeffs {\n"
                << "  regions { region1 { cellZone " << zone << "; " << sourceRegion << " } } } }\n"
                << "Turb { type multiphaseMangrovesTurbulenceModel; active yes; multiphaseMangrovesTurbulenceModelCoeffs {\n"
                << "  regions { region1 { cellZone " << zone << "; a 0.01; N 560; Ckp 1; Cep 3.5; Cd 1.52; } } } }\n";
        };
        writeOptions("a 0.01; N 560; Cm 1; Cd 1.52;");
        const fvOptions::OptionList mo = fvOptions::read(tmp.string(), m);
        const fvOptions::Option* src = nullptr;
        const fvOptions::Option* trb = nullptr;
        for (const auto& o : mo.options)
        {
            if (o.mangroves == fvOptions::Option::Mangroves::source) src = &o;
            if (o.mangroves == fvOptions::Option::Mangroves::turbulence) trb = &o;
        }
        check(src && trb, "both mangrove options are read");
        check(src && src->mangroveRegions.size() == 1 && src->mangroveRegions[0].cells.size() == zoneSize
              && std::fabs(src->mangroveRegions[0].Cd - 1.52) < 1e-15 && std::fabs(src->mangroveRegions[0].N - 560) < 1e-12,
              "...the source's region over the zone, with its coefficients");
        check(trb && std::fabs(trb->mangroveRegions[0].Cep - 3.5) < 1e-15, "...the turbulence model's Cep");
        check(mo.firstUnsupported() == "multiphaseMangrovesSource",
              "a driver that does not apply them is told they are not its own");
        check(mo.firstUnsupported({"multiphaseMangrovesSource", "multiphaseMangrovesTurbulenceModel"}).empty(),
              "...and one that names them is not");

        // the momentum source refuses without the old velocity and the step
        bool refusedNoOld = false;
        {
            FvVectorMatrix M;
            M.diag.assign(nC, 0.0);
            M.source.assign(nC, vector{0, 0, 0});
            const std::vector<scalar> rho(static_cast<std::size_t>(nC), 1000.0);
            try { fvOptions::addSup(mo, M, U, 0.0, g, true, &rho, &rho); }
            catch (const std::exception& e)
            {
                refusedNoOld = std::string(e.what()).find("multiphaseMangrovesSource") != std::string::npos;
            }
        }
        check(refusedNoOld, "the drag and added mass refuse without U.oldTime() and the step");

        // the turbulence source: only the zone's cells, and the density-weighted form weighted
        {
            FvScalarMatrix K;
            K.diag.assign(nC, 0.0);
            K.source.assign(nC, 0.0);
            fvOptions::addSup(mo, K, "k", U.internal, g, nullptr);
            label touched = 0;
            for (label c = 0; c < nC; ++c) touched += (K.diag[c] != 0.0) ? 1 : 0;
            check(touched > 0 && touched <= (label)zoneSize, "k's source reaches the zone's cells and no others");

            // `fvOptions(alpha, rho, k_)` with alpha one dispatches to addSup(rho, eqn), which is
            // -Sp(rho*kCoeff(U), k) rather than -Sp(kCoeff(U), k) (multiphaseMangrovesTurbulenceModel.C:
            // 185-210). With rho UNIFORM at 1000 the diagonal it adds is the uniform one times 1000 on
            // every cell the zone reaches -- to round-off, because V*(rho*coeff) and rho*(V*coeff)
            // associate the same three doubles differently. Dropping rho leaves the ratio at 1.
            FvScalarMatrix Kr;
            Kr.diag.assign(nC, 0.0);
            Kr.source.assign(nC, 0.0);
            const std::vector<scalar> rho(static_cast<std::size_t>(nC), 1000.0);
            fvOptions::addSup(mo, Kr, "k", U.internal, g, &rho);
            scalar worst = 0;
            label weighted = 0;
            for (label c = 0; c < nC; ++c)
            {
                if (K.diag[c] == 0.0)
                {
                    worst = std::fmax(worst, std::fabs(Kr.diag[c]));   // zero outside the zone stays zero
                    continue;
                }
                ++weighted;
                worst = std::fmax(worst, std::fabs(Kr.diag[c] - scalar(1000)*K.diag[c])
                                       / std::fabs(scalar(1000)*K.diag[c]));
            }
            std::printf("  density-weighted k source: %ld cells, worst relative %.3e\n",
                        (long)weighted, (double)worst);
            check(weighted == touched && worst < scalar(1e-15),
                  "the density-weighted form carries rho into the coefficient");
        }

        // a region without a coefficient OpenFOAM reads with readEntry is refused by name
        writeOptions("a 0.01; N 560; Cm 1;");
        const fvOptions::OptionList bad = fvOptions::read(tmp.string(), m);
        check(bad.firstUnsupported({"multiphaseMangrovesSource", "multiphaseMangrovesTurbulenceModel"}).find("has no `Cd`")
              != std::string::npos, "a region without Cd is refused, naming it");
        fs::remove_all(tmp);
    }

    // ---- the porous zone, the disks and `active`, read from a scratch case on this mesh ----------
    // porosity acts on porosityModel's cellZone (explicitPorositySource.C:62, porosityModel.C:102-120); `active` is
    // Switch(token), so an integer is on unless 0 (bool.C:53-57, Switch.C:223-242)
    {
        namespace fs = std::filesystem;
        const std::string polyMeshDir = caseDir + "/constant/polyMesh";
        const auto zones = readCellZones(polyMeshDir);
        const std::string zone = zones.empty() ? std::string() : zones.begin()->first;
        const std::size_t zoneSize = zones.empty() ? 0 : zones.begin()->second.size();
        check(zoneSize > 2, "vacuity guard: the fixture's zone has more than two cells");
        const fs::path tmp = fs::temp_directory_path() / ("brae_fvoptions_zone_" + std::to_string(::getpid()));
        fs::create_directories(tmp / "constant" / "polyMesh" / "sets");
        fs::create_directories(tmp / "system");
        for (const auto& e : fs::directory_iterator(polyMeshDir))
            if (e.path().filename() != "sets")
                fs::create_symlink(fs::absolute(e.path()), tmp / "constant" / "polyMesh" / e.path().filename());
        // a set of two of the zone's cells, under the zone's name and under another
        for (const std::string& name : {zone, std::string("other")})
        {
            const std::vector<label>& zc = zones.begin()->second;
            std::ofstream(tmp / "constant" / "polyMesh" / "sets" / name)
                << "FoamFile { version 2.0; format ascii; class cellSet; object " << name << "; }\n2\n(\n"
                << zc[0] << "\n" << zc[1] << "\n)\n";
        }
        auto porous = [&](const std::string& selection)
        {
            std::ofstream(tmp / "system" / "fvOptions")
                << "FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }\n"
                << "p { type explicitPorositySource; explicitPorositySourceCoeffs { type DarcyForchheimer; " << selection
                << " d (1e5 1e5 1e5); f (0 0 0); coordinateSystem { origin (0 0 0); e1 (1 0 0); e2 (0 1 0); } } }\n";
            return fvOptions::read(tmp.string(), m);
        };
        auto first = [](const fvOptions::OptionList& l) { return l.options.empty() ? fvOptions::Option{} : l.options[0]; };
        fvOptions::Option o = first(porous("selectionMode all; cellZone " + zone + ";"));
        check(o.unsupported.empty() && !o.allCells && o.cells.size() == zoneSize,
              "porosity under `all` acts on the coefficients' cellZone, not every cell");
        o = first(porous("selectionMode all;"));
        check(o.unsupported.find("Entry 'cellZone' not found") != std::string::npos,
              "...and with no cellZone there is refused, as OpenFOAM stops");
        o = first(porous("selectionMode cellSet; cellSet " + zone + ";"));
        check(o.unsupported.empty() && o.cells.size() == zoneSize,
              "porosity under cellSet acts on the zone of the set's name, not the set's two cells");
        o = first(porous("selectionMode cellSet; cellSet other;"));
        check(o.unsupported.find("Cannot find porous cellZone other") != std::string::npos,
              "...and a set with no zone of its name is refused, as OpenFOAM stops");
        o = first(porous("selectionMode cellZone; cellZone " + zone + ";"));
        check(o.unsupported.empty() && o.cells.size() == zoneSize, "...a cellZone selection as before");

        std::ofstream(tmp / "system" / "fvOptions")
            << "FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }\n"
            << "r { type rotorDisk; selectionMode cellZone; cellZone " << zone << "; }\n"
            << "a { type actuationDiskSource; selectionMode cellZone; cellZone " << zone << "; }\n";
        const fvOptions::OptionList disks = fvOptions::read(tmp.string(), m);
        check(disks.firstUnsupported() == "rotorDisk", "a driver that builds no rotorDisk is told it is not its own");
        check(disks.firstUnsupported({"rotorDisk"}) == "actuationDiskSource", "...nor an actuationDiskSource");
        check(disks.firstUnsupported({"rotorDisk", "actuationDiskSource"}).empty(), "...and one that names both is not");

        for (const auto& [word, on] : std::vector<std::pair<std::string, bool>>{{"2", true}, {"0", false}, {"y", true}})
        {
            std::ofstream(tmp / "system" / "fvOptions")
                << "FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }\n"
                << "p { type explicitPorositySource; active " << word << "; explicitPorositySourceCoeffs { type "
                << "DarcyForchheimer; selectionMode cellZone; cellZone " << zone << "; d (1e5 1e5 1e5); f (0 0 0); "
                << "coordinateSystem { origin (0 0 0); e1 (1 0 0); e2 (0 1 0); } } }\n";
            const fvOptions::OptionList l = fvOptions::read(tmp.string(), m);
            check(!l.options.empty() && l.options[0].active == on, ("`active " + word + "` read as OpenFOAM reads it").c_str());
        }
        fs::remove_all(tmp);
    }

    std::printf("%s\n", g_fails == 0 ? "PASS" : "FAIL");
    return g_fails == 0 ? 0 : 1;
}
