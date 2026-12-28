// meanVelocityForce's entries as OpenFOAM's constructor reads them: a source it would stop on is refused by name.
//
// OpenFOAM v2412 reads Ubar with get<vector> and `fields` with readEntry, neither with a default, and stops unless
// `fields` names one field (meanVelocityForce.C:87, 94-100). cellSetOption reads selectionMode with Enum::get, no
// default (cellSetOption.C:362), the zones from `cellZones (...)` or else `cellZone` (:115-126), and stops with
// "No matching cellZones" when they match none in the mesh (:284-299). brae dropped the source without a word when
// Ubar was not three numbers, and took EVERY cell for a cellZone it did not find, for a cellSet and for a missing
// selectionMode: the force then drove the mean over the whole domain, a plausible run of another case.
//
// OpenFOAM's own behaviour, MEASURED with pimpleFoam on the cavity with an inZone cellZone (2026-12-18): `cellZone
// nowhere` -> "No matching cellZones: (nowhere)"; `Ubar (1 0)` -> "Wrong token type - expected scalar value"; no Ubar,
// no selectionMode, no fields -> "Entry '...' not found", each a FATAL ERROR before the first step. selectionMode all
// and `cellZone inZone` construct the source, and so does `cellZones (inZone nowhere)`: a name that matches nothing
// is passed over when another matches. brae matches zone names exactly (OpenFOAM's are words, patterns or groups), so
// it refuses that last form by name rather than guess.
//
// Each refusal leg is RED on the reader before this change: it returned no unsupported entry (and, for the zone
// and selection legs, an active source over every cell).
#include "fv_options.cuh"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace brae;

namespace
{
int failures = 0;

void check(
    bool ok,
    const std::string& what)
{
    std::printf("  %-96s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok)
    {
        ++failures;
    }
}

FvOptionsData readOne(
    const std::string& root,
    const std::string& name,
    const std::string& entries,
    const std::map<std::string, std::vector<label>>& zones,
    const std::vector<scalar>& V,
    label nC,
    const std::string& setName = "",
    const std::string& setCells = "")
{
    const std::string c = root + "/" + name;
    std::system(("rm -rf " + c + " && mkdir -p " + c + "/constant/polyMesh/sets").c_str());
    if (!setName.empty())
    {
        // a cellSet as topoSet writes it: OpenFOAM's cellSetOption reads the set's own file (cellSetOption.C:275)
        std::ofstream st(c + "/constant/polyMesh/sets/" + setName);
        st << "FoamFile { version 2.0; format ascii; class cellSet; object " << setName << "; }\n" << setCells << "\n";
    }
    std::ofstream o(c + "/constant/fvOptions");
    o << "FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }\n"
      << "momentumSource\n{\n    type meanVelocityForce;\n" << entries << "\n}\n";
    o.close();
    return readFvOptions(c, zones, V, nC);
}

// the source is refused, its message naming `needle`
void refused(
    const FvOptionsData& fo,
    const std::string& leg,
    const std::string& needle)
{
    const bool named = !fo.unsupported.empty() && fo.unsupported.front().find(needle) != std::string::npos;
    std::printf("    %s\n", fo.unsupported.empty() ? "(no unsupported entry)" : fo.unsupported.front().c_str());
    check(named && !fo.mvfActive, leg + ": refused, naming '" + needle + "'");
}

// the source is taken, on exactly `cells` (empty: every cell)
void taken(
    const FvOptionsData& fo,
    const std::string& leg,
    const std::vector<label>& cells)
{
    check(fo.unsupported.empty() && fo.mvfActive && fo.mvfCells == cells && fo.mvfUbar.x == scalar(1)
          && fo.mvfUbar.y == scalar(0) && fo.mvfUbar.z == scalar(0),
          leg + ": taken, Ubar (1 0 0), on " + std::to_string(cells.size()) + " cells (0: every cell)");
}
}   // namespace

int main()
{
    const char* tmp = std::getenv("TMPDIR");
    const std::string root = std::string(tmp ? tmp : "/tmp") + "/brae_mvf_selection";
    const label nC = 8;
    const std::vector<scalar> V(nC, 0.5);
    std::map<std::string, std::vector<label>> zones;
    zones["inZone"] = {1, 2, 3};
    zones["other"] = {6};
    zones["inSet"] = {6};      // a cellZone named as the cellSet below: the set's file, not the zone, is the selection
    zones["emptyZone"] = {};

    taken(readOne(root, "all", "selectionMode all; fields (U); Ubar (1 0 0);", zones, V, nC), "selectionMode all", {});
    taken(readOne(root, "zone", "selectionMode cellZone; cellZone inZone; fields (U); Ubar (1 0 0);", zones, V, nC),
          "cellZone inZone", {1, 2, 3});
    taken(readOne(root, "zones", "selectionMode cellZone; cellZones (other inZone); fields (U); Ubar (1 0 0);", zones, V, nC),
          "cellZones (other inZone): their union", {1, 2, 3, 6});
    taken(readOne(root, "set", "selectionMode cellSet; cellSet inSet; fields (U); Ubar (1 0 0);", zones, V, nC, "inSet",
                  "2 ( 4 5 )"),
          "cellSet inSet", {4, 5});

    refused(readOne(root, "nozone", "selectionMode cellZone; cellZone nowhere; fields (U); Ubar (1 0 0);", zones, V, nC),
            "cellZone nowhere", "No matching cellZones");
    refused(readOne(root, "somezones", "selectionMode cellZone; cellZones (inZone nowhere); fields (U); Ubar (1 0 0);", zones,
                    V, nC),
            "cellZones (inZone nowhere)", "patterns");
    refused(readOne(root, "emptyzone", "selectionMode cellZone; cellZone emptyZone; fields (U); Ubar (1 0 0);", zones, V, nC),
            "cellZone emptyZone (no cells)", "selects no cells");
    refused(readOne(root, "shortubar", "selectionMode all; fields (U); Ubar (1 0);", zones, V, nC), "Ubar (1 0)", "Ubar");
    refused(readOne(root, "noubar", "selectionMode all; fields (U);", zones, V, nC), "no Ubar", "Ubar");
    refused(readOne(root, "nosel", "fields (U); Ubar (1 0 0);", zones, V, nC), "no selectionMode", "selectionMode");
    refused(readOne(root, "points", "selectionMode points; points ((0 0 0)); fields (U); Ubar (1 0 0);", zones, V, nC),
            "selectionMode points", "selectionMode points");
    refused(readOne(root, "nofields", "selectionMode all; Ubar (1 0 0);", zones, V, nC), "no fields", "fields");
    refused(readOne(root, "twofields", "selectionMode all; fields (U U2); Ubar (1 0 0);", zones, V, nC), "fields (U U2)",
            "fields");

    std::system(("rm -rf " + root).c_str());
    std::printf("%s (%d failure%s)\n", failures ? "FAIL" : "PASS", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
