#include "primitive_mesh.cuh"
#include "foam_dict.cuh"   // isCyclicAliasType
#include "case_order.cuh"   // BRAE_RENUMBER: a mesh read where no driver renumbers it is refused
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <cctype>

namespace brae {

// A cyclicSlip or a nonuniformTransformCyclic is a cyclic under another name (isCyclicAliasType, foam_dict.cuh): it is
// run as a cyclic, and keeps the file's name in meshType for what is written and refused by name. Every patch passes
// here, so meshType is always set.
static void readCyclicAlias(PatchInfo& pi)
{
    pi.meshType = pi.type;
    if (isCyclicAliasType(pi.type))
    {
        pi.type = "cyclic";
    }
}

// A mappedWall with a thickness per face, a thermalBaffle region model's wall (mappedVariableThicknessWallFvPatch.C:56-60),
// which brae does not port; run as a plain patch it is no wall to the wall distance and wall functions.
// CONTROL BRAE_CONTROL_VARIABLE_THICKNESS_WALL_RUN=1: run as a plain patch, as before
static void refuseVariableThicknessWall(const PatchInfo& pi)
{
    if (pi.meshType != "mappedWallVariableThickness")
    {
        return;
    }
    static const bool run = [] {
        const char* v = std::getenv("BRAE_CONTROL_VARIABLE_THICKNESS_WALL_RUN");
        const bool c = v && *v && std::string(v) != "0";
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_VARIABLE_THICKNESS_WALL_RUN INJECTED: a mappedWallVariableThickness runs "
                        "as a plain patch; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    if (run)
    {
        return;
    }
    throw std::runtime_error("brae: patch '" + pi.name + "' is type mappedWallVariableThickness, which brae does not "
                             "run: a mappedWall with a thickness per face (mappedVariableThicknessWallPolyPatch.H:53-67), "
                             "the wall of a thermalBaffle region model, which brae does not port. OpenFOAM's solver stops "
                             "on it too: \"Unknown fvPatch type mappedWallVariableThickness\" (fvPatchNew.C:42-52), or "
                             "with libregionModels loaded and no such model, \"failed lookup of thermalBaffleProperties\" "
                             "(mappedVariableThicknessWallFvPatch.C:56-60).");
}

// The AMI keys of a patch entry, as the file gives them (key, its value; `surface` with its dictionary's `type`)
// whether the value was a quoted string, which no Switch reads (Switch.C:227-246), and a sign written apart from it
struct AmiKey
{
    std::string first;
    std::string second;
    bool quoted = false;
    char sign = 0;
    AmiKey(std::string k, std::string v, bool q = false, char s = 0)
        : first(std::move(k)), second(std::move(v)), quoted(q), sign(s) {}
};
using AmiKeys = std::vector<AmiKey>;

// A bool entry as OpenFOAM reads one, through Switch (bool.C:53-57; the boundary file carries 0 and 1, as
// AMIInterpolation::write gives them)
static bool amiSwitch(
    const PatchInfo& pi,
    const std::string& key,
    const std::string& word,
    bool quoted,
    char sign = 0)
{
    if (!FoamDict::switchWordsByHand())
    {
        return FoamDict::switchAt(word, key, quoted, sign);
    }
    if (word == "true" || word == "yes" || word == "on" || word == "y" || word == "t" || word == "1")
    {
        return true;
    }
    if (word == "false" || word == "no" || word == "off" || word == "n" || word == "f" || word == "none" || word == "0")
    {
        return false;
    }
    throw std::runtime_error("brae: AMI patch '" + pi.name + "' (" + pi.type + "): `" + key + " " + word
                             + "` is not a switch.");
}

static double amiScalar(
    const PatchInfo& pi,
    const std::string& key,
    const std::string& word)
{
    char* end = nullptr;
    const double v = std::strtod(word.c_str(), &end);
    if (word.empty() || end == nullptr || *end != '\0')
    {
        throw std::runtime_error("brae: AMI patch '" + pi.name + "' (" + pi.type + "): `" + key + " " + word
                                 + "` is not a number.");
    }
    return v;
}

// THE AMI'S OWN KEYS on a cyclicAMI, cyclicACMI or cyclicPeriodicAMI patch. brae's AMI is OpenFOAM's faceAreaWeightAMI
// with every one of them at its default; the reader skipped them all, so a case that set one ran on that default AMI and
// said nothing. On the release build the shifted cut of tests/bc_rows/rows_ami.py ran on unchanged where OpenFOAM moved
// (premise, OpenFOAM with the key against without, simpleFoam: AMIMethod nearestFaceAMI 3.5e-01, requireMatch false
// 9.9e-01, lowWeightCorrection 0.7 3.3e-01). Each key is refused by name at a value other than its default; at its
// default, as OpenFOAM writes the boundary back (AMIMethod always, restartUncoveredSourceFace at its default true,
// faceAreaWeightAMI.C:826-833; the others only when they differ, AMIInterpolation.C:1321-1339, advancingFrontAMI.C:640-657),
// it passes. CONTROL BRAE_CONTROL_AMI_KEYS_SKIPPED=1: every key skipped, as before.
static void refuseUnhonouredAmiKeys(
    const PatchInfo& pi,
    const AmiKeys& keys,
    bool staticMesh)
{
    static const bool skipped = std::getenv("BRAE_CONTROL_AMI_KEYS_SKIPPED") != nullptr;
    if (skipped) return;
    const auto refuse = [&](const AmiKey& kv, const std::string& why)
    {
        throw std::runtime_error("brae: AMI patch '" + pi.name + "' (" + pi.type + ") sets `" + kv.first + " "
                                 + kv.second + "`: " + why + " Not ported: refused rather than run on brae's AMI, "
                                 "faceAreaWeightAMI with every AMI key at its default.");
    };
    // flipNormals is reverseTarget's default, and reverseTarget is read over it (cyclicAMIPolyPatch.C:675,
    // AMIInterpolation.C:563): the target is reversed when the one that decides says so
    const AmiKey* flipNormals = nullptr;
    const AmiKey* reverseTarget = nullptr;
    for (const auto& kv : keys)
    {
        const std::string& key = kv.first;
        const std::string& v = kv.second;
        if (key == "AMIMethod")
        {
            // partialFaceAreaWeightAMI is faceAreaWeightAMI under its pre-v2106 name (faceAreaWeightAMI.C:42-50)
            if (v != "faceAreaWeightAMI" && v != "partialFaceAreaWeightAMI")
            {
                refuse(kv, "OpenFOAM selects the AMI method by it (cyclicAMIPolyPatch.C:673, AMIInterpolationNew.C); "
                           "brae's is faceAreaWeightAMI.");
            }
        }
        else if (key == "requireMatch")
        {
            // a cyclicACMI and a cyclicPeriodicAMI set it false whatever the entry says (cyclicACMIPolyPatch.C:641,
            // cyclicPeriodicAMIPolyPatch.C:587), which brae's do too (ami_interface.cuh); on a cyclicAMI false divides
            // each face's weights by its area instead of by their sum (AMIInterpolation.C:178-206). TRIED 2026-12-18:
            // carried into brae's port of the walk with the rows left overlap/|Sf|, brae was 1.2e-02 (simpleFoam) and
            // 2.1e-04 (rhoCentralFoam) off OpenFOAM with the key on tests/bc_rows/rows_ami.py's shifted cut (Arrhenius
            // 6898114), so it stays refused
            if (pi.type == "cyclicAMI" && !amiSwitch(pi, key, v, kv.quoted, kv.sign))
            {
                refuse(kv, "a cyclicAMI then divides each face's weights by the face's area, not by their sum "
                           "(AMIInterpolation::normaliseWeights, AMIInterpolation.C:178-206), so a face covered in "
                           "part reads that part of its neighbour.");
            }
        }
        else if (key == "flipNormals")
        {
            flipNormals = &kv;
        }
        else if (key == "reverseTarget")
        {
            reverseTarget = &kv;
        }
        else if (key == "lowWeightCorrection")
        {
            if (amiScalar(pi, key, v) > 0)
            {
                refuse(kv, "a face whose weights sum below it takes its own cell's value "
                           "(AMIInterpolation.C:564, applyLowWeightCorrection).");
            }
        }
        else if (key == "maxDistance2")
        {
            if (amiScalar(pi, key, v) > 0)
            {
                refuse(kv, "it drops a target face farther from the source face's plane (advancingFrontAMI.C:138-150).");
            }
        }
        else if (key == "minCosAngle")
        {
            if (amiScalar(pi, key, v) > -1)
            {
                refuse(kv, "it drops a target face whose normal turns further from the source face's "
                           "(advancingFrontAMI.C:152-165).");
            }
        }
        else if (key == "triMode")
        {
            if (v != "mesh")
            {
                refuse(kv, "it triangulates the faces another way for the intersection (advancingFrontAMI.C:506-513, "
                           "faceAreaIntersect.C:419-440).");
            }
        }
        else if (key == "areaNormalisationMode")
        {
            if (v != "project")
            {
                refuse(kv, "it normalises the overlaps by another face area (advancingFrontAMI.C:515-523).");
            }
        }
        else if (key == "restartUncoveredSourceFace")
        {
            // carried (PatchInfo::amiRestartUncovered) where brae's weights are OpenFOAM's own walk (ami_interface.cuh, an
            // untransformed or translational cyclicAMI): false leaves a face the front covered under 95% as it is
            // (faceAreaWeightAMI.C:687)
            if (!amiSwitch(pi, key, v, kv.quoted, kv.sign) && (pi.type != "cyclicAMI" || pi.transform == "rotational"))
            {
                refuse(kv, "OpenFOAM then leaves a face its advancing front covered in part as it is "
                           "(faceAreaWeightAMI.C:687); this pair's weights are not built by brae's port of that walk.");
            }
        }
        else if (key == "surface")
        {
            if (v != "none")
            {
                refuse(kv, "OpenFOAM projects the pair's points onto that surface before it intersects them "
                           "(cyclicAMIPolyPatch.C:338-365, 443).");
            }
        }
        else if (key == "rotationAngle")
        {
            // read on a rotational pair only (cyclicAMIPolyPatch.C:704-714) and honoured there: readBoundary keeps it and
            // the pair's rotation is built from it (ami_interface.cuh, openfoamRotationalAmiForwardT)
            if (pi.transform == "rotational") amiScalar(pi, key, v);
        }
        else if (key == "createAMIFaces")
        {
            // the faces are made by a topology change (cyclicAMIPolyPatch::setTopology, called only by
            // dynamicMotionSolverFvMeshAMI.C:202; setAMIFaces only when the mesh is topoChanging,
            // cyclicAMIPolyPatch.C:577). On a static mesh none is made and the AMI is the patch's own (srcFaceIDs_ empty,
            // cyclicAMIPolyPatch.C:401-411): OpenFOAM with it against without, 0 on every solver (Arrhenius 6892223)
            if (amiSwitch(pi, key, v, kv.quoted, kv.sign) && !staticMesh)
            {
                refuse(kv, "on a moving mesh the pair's faces are made by a topology change of the mesh "
                           "(cyclicAMIPolyPatchTopologyChange.C, dynamicMotionSolverFvMeshAMI), which brae does not make.");
            }
        }
    }
    const AmiKey* decides = reverseTarget ? reverseTarget : flipNormals;
    if (decides && amiSwitch(pi, decides->first, decides->second, decides->quoted, decides->sign))
    {
        // OpenFOAM itself does not run it on a pair whose sides face each other, as a cyclicAMI's do: with it, every
        // solver's run failed or went to a non-finite field on tests/bc_rows/rows_ami.py's shifted cut (Arrhenius 6892223)
        refuse(*decides, "the AMI then reverses its target patch (AMIInterpolation.C:563), so the two sides face the "
                         "same way; OpenFOAM's own run of such a pair fails.");
    }
}

// THE CASE'S MESH DOES NOT MOVE: no dynamicMeshDict beside the mesh's constant directory (constant/, or constant/<region>/
// for a region's mesh), or one whose dynamicFvMesh is staticFvMesh (dynamicFvMeshNew.C reads that entry; staticFvMesh is
// the type whose update() does nothing). A mesh read from a time directory looks in the case's constant/.
static bool staticMeshCase(
    const std::string& polyMeshDir)
{
    namespace fs = std::filesystem;
    const fs::path meshParent = fs::path(polyMeshDir).lexically_normal().parent_path();
    fs::path dict = meshParent / "dynamicMeshDict";
    const bool underConstant = meshParent.filename() == "constant" || meshParent.parent_path().filename() == "constant";
    if (!underConstant)
    {
        dict = meshParent.parent_path() / "constant" / "dynamicMeshDict";
    }
    std::ifstream in(dict);
    if (!in)
    {
        return true;
    }
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    static const std::regex entry("(^|\\n)\\s*dynamicFvMesh\\s+([A-Za-z0-9_]+)\\s*;");
    std::smatch m;
    return std::regex_search(text, m, entry) && m[2].str() == "staticFvMesh";
}

namespace {

// FAST polyMesh ASCII scan. The general TokenStream tokenises the whole file into a std::vector<std::string> --
// one heap-allocated string PER NUMBER -- so a 1M-cell mesh (owner/neighbour 3M ints each, points 3M floats,
// faces ~15M ints) does ~24M string allocations and took ~8.3s (measured, the dominant startup cost). The
// polyMesh numeric lists have a rigid shape (count, '(', values, ')'), so parse them straight off the file
// buffer with strtol/strtod and treat ( ) as delimiters -- no per-token allocation. Header + comments are
// skipped structurally. Cuts the 1M-cell read from ~8.3s to well under 1s.
struct FastScan
{
    std::string buf;   // whole file (null-terminated via std::string)
    const char* p = nullptr;
    const char* end = nullptr;
    explicit FastScan(const std::string& path)
    {
        const std::vector<char> b = gzSlurp(path);   // gz-transparent: reads <path> or <path>.gz (OF writeCompression on)
        buf.assign(b.begin(), b.end());
        p = buf.data();
        end = p + buf.size();
        skipHeader();
    }
    // Advance past the leading FoamFile{...} dictionary so the first value read is the payload count.
    void skipHeader()
    {
        static const char kw[] = "FoamFile";
        const char* f = std::search(p, end, kw, kw + 8);
        if (f == end) return;                       // no header -> payload at the top
        const char* b = std::find(f, end, '{');
        if (b == end) return;
        int depth = 0;
        for (const char* q = b; q < end; ++q)
        {
            if (*q == '{') ++depth;
            else if (*q == '}' && --depth == 0) { p = q + 1; return; }
        }
    }
    // Next integer, skipping any delimiters (whitespace, parens, comment punctuation) before it.
    long nextLong()
    {
        while (p < end && !(std::isdigit((unsigned char)*p) || *p == '-' || *p == '+')) ++p;
        char* q = nullptr;
        const long v = std::strtol(p, &q, 10);
        p = q;
        return v;
    }
    // Next float, skipping delimiters. '.' also starts a number (e.g. ".5"). Rounded as OpenFOAM's readScalar rounds a
    // point coordinate within 1e-300 of zero (foamRoundUnderflow).
    double nextDouble()
    {
        while (p < end && !(std::isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.')) ++p;
        char* q = nullptr;
        const double v = std::strtod(p, &q);
        p = q;
        return foamRoundUnderflow(v);
    }
};

constexpr unsigned BRAE_MESH_CACHE_MAGIC = 0x43464D39;   // "CFM9"
// Bumped CFM8 -> CFM9 when the record gained a rotational AMI pair's rotationAngle, which its transform is now built from.
// Bumped CFM7 -> CFM8 when the boundary reader began refusing an AMI pair's keys at values brae does not honour
// (refuseUnhonouredAmiKeys): a cache written before holds such a mesh, read past the refusal.
// Bumped CFM6 -> CFM7 when the boundary reader took a mapped patch's `offsets` and `distance` (offsetMode nonuniform and
// normal) and its AMI's keys (requireMatch, the first other at a non-default value), which the record now carries.
// Bumped CFM5 -> CFM6 when the record gained what readBoundary keeps and the record dropped: the mapped patches' sampling
// (sampleMode, sampleRegion, samplePatch, offsetMode, offset, the unread key) and coupleGroup, and a translational
// cyclicAMI's separationVector. A warm run read a different boundary than the cold one that wrote the cache.
// Bumped CFM4 -> CFM5 when PatchInfo gained nTransforms/nSectors for cyclicPeriodicAMI.
// Bumped again (CFM3 -> CFM4) when PatchInfo gained periodicPatch/maxIter/matchTolerance for
// cyclicPeriodicAMI -- same reason.
// Bumped CFM2 -> CFM3 when PatchInfo gained nonOverlapPatch: the record layout changed, so a cache
// written by the previous build must be REJECTED rather than read as garbage (loadBinary returns
// false on a magic mismatch and the caller re-reads the polyMesh).
template<class T>
void wvec(std::FILE* f, const std::vector<T>& v)
{
    std::size_t n = v.size();
    std::fwrite(&n, sizeof(n), 1, f);
    if (n) std::fwrite(v.data(), sizeof(T), n, f);
}
template<class T>
bool rvec(std::FILE* f, std::vector<T>& v)
{
    std::size_t n;
    if (std::fread(&n, sizeof(n), 1, f) != 1) return false;
    v.resize(n);
    return n == 0 || std::fread(v.data(), sizeof(T), n, f) == n;
}
void wstr(std::FILE* f, const std::string& s)
{
    std::size_t n = s.size();
    std::fwrite(&n, sizeof(n), 1, f);
    if (n) std::fwrite(s.data(), 1, n, f);
}
bool rstr(std::FILE* f, std::string& s)
{
    std::size_t n;
    if (std::fread(&n, sizeof(n), 1, f) != 1) return false;
    s.resize(n);
    return n == 0 || std::fread(&s[0], 1, n, f) == n;
}
} // namespace

void PrimitiveMesh::writeBinary(const std::string& path) const
{
    // A cyclicACMI's `scale` is a Function1 or a coded PatchFunction1, which the record does not hold: no cache for such
    // a mesh, so every run parses its boundary (a warm one ran the interface at its geometric overlap alone)
    for (const PatchInfo& p : patches_)
    {
        if (!p.acmiScale.empty() || p.acmiScaleCoded)
        {
            return;
        }
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    unsigned magic = BRAE_MESH_CACHE_MAGIC;
    std::fwrite(&magic, sizeof(magic), 1, f);
    std::fwrite(&nCells_, sizeof(nCells_), 1, f);
    wvec(f, points_);
    wvec(f, faceVerts_);
    wvec(f, faceOffsets_);
    wvec(f, owner_);
    wvec(f, neighbour_);
    std::size_t np = patches_.size();
    std::fwrite(&np, sizeof(np), 1, f);
    for (const auto& p : patches_)
    {
        wstr(f, p.name);
        // the file's own type, read back through readCyclicAlias like a boundary file
        wstr(f, p.meshType.empty() ? p.type : p.meshType);
        std::fwrite(&p.start, sizeof(p.start), 1, f);
        std::fwrite(&p.size, sizeof(p.size), 1, f);
        wstr(f, p.neighbourPatch);
        wstr(f, p.nonOverlapPatch);
        wstr(f, p.periodicPatch);
        std::fwrite(&p.maxIter, sizeof(p.maxIter), 1, f);
        std::fwrite(&p.matchTolerance, sizeof(p.matchTolerance), 1, f);
        std::fwrite(&p.nTransforms, sizeof(p.nTransforms), 1, f);
        std::fwrite(&p.nSectors, sizeof(p.nSectors), 1, f);
        std::size_t ng = p.inGroups.size();
        std::fwrite(&ng, sizeof(ng), 1, f);
        for (const auto& g : p.inGroups) wstr(f, g);
        wstr(f, p.transform);
        std::fwrite(&p.rotationAxis, sizeof(p.rotationAxis), 1, f);
        std::fwrite(&p.rotationCentre, sizeof(p.rotationCentre), 1, f);
        std::fwrite(&p.rotationAngle, sizeof(p.rotationAngle), 1, f);
        std::fwrite(&p.rotationAngleDefined, sizeof(p.rotationAngleDefined), 1, f);
        // CONTROL BRAE_CONTROL_MESH_CACHE_DROP_MAPPED=1: these written as a default PatchInfo's, the layout kept, so a warm
        // read loses them as the CFM5 record did
        static const bool dropMapped = std::getenv("BRAE_CONTROL_MESH_CACHE_DROP_MAPPED") != nullptr;
        const PatchInfo none;
        const PatchInfo& q = dropMapped ? none : p;
        std::fwrite(&q.separationVector, sizeof(q.separationVector), 1, f);
        std::fwrite(&q.hasSeparationVector, sizeof(q.hasSeparationVector), 1, f);
        wstr(f, q.mappedSampleMode);
        wstr(f, q.mappedSampleRegion);
        wstr(f, q.mappedSamplePatch);
        wstr(f, q.mappedOffsetMode);
        wstr(f, q.mappedCoupleGroup);
        std::fwrite(&q.mappedOffset, sizeof(q.mappedOffset), 1, f);
        std::fwrite(&q.hasMappedOffset, sizeof(q.hasMappedOffset), 1, f);
        wvec(f, q.mappedOffsets);
        std::fwrite(&q.hasMappedOffsets, sizeof(q.hasMappedOffsets), 1, f);
        std::fwrite(&q.mappedDistance, sizeof(q.mappedDistance), 1, f);
        std::fwrite(&q.hasMappedDistance, sizeof(q.hasMappedDistance), 1, f);
        wstr(f, q.mappedOther);
        std::fwrite(&q.mappedRequireMatch, sizeof(q.mappedRequireMatch), 1, f);
        wstr(f, q.mappedAmiOther);
    }
    std::fclose(f);
}

bool PrimitiveMesh::loadBinary(const std::string& path)
{
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    unsigned magic = 0;
    bool ok = std::fread(&magic, sizeof(magic), 1, f) == 1 && magic == BRAE_MESH_CACHE_MAGIC;
    ok = ok && std::fread(&nCells_, sizeof(nCells_), 1, f) == 1;
    ok = ok && rvec(f, points_) && rvec(f, faceVerts_) && rvec(f, faceOffsets_) && rvec(f, owner_) && rvec(f, neighbour_);
    std::size_t np = 0;
    ok = ok && std::fread(&np, sizeof(np), 1, f) == 1;
    if (ok)
    {
        patches_.resize(np);
        for (auto& p : patches_)
        {
            ok = ok && rstr(f, p.name) && rstr(f, p.type)
                 && std::fread(&p.start, sizeof(p.start), 1, f) == 1 && std::fread(&p.size, sizeof(p.size), 1, f) == 1
                 && rstr(f, p.neighbourPatch) && rstr(f, p.nonOverlapPatch)
                 && rstr(f, p.periodicPatch)
                 && std::fread(&p.maxIter, sizeof(p.maxIter), 1, f) == 1
                 && std::fread(&p.matchTolerance, sizeof(p.matchTolerance), 1, f) == 1
                 && std::fread(&p.nTransforms, sizeof(p.nTransforms), 1, f) == 1
                 && std::fread(&p.nSectors, sizeof(p.nSectors), 1, f) == 1;
            std::size_t ng = 0;
            ok = ok && std::fread(&ng, sizeof(ng), 1, f) == 1;
            if (ok)
            {
                p.inGroups.resize(ng);
                for (auto& g : p.inGroups) ok = ok && rstr(f, g);
            }
            ok = ok && rstr(f, p.transform)
                 && std::fread(&p.rotationAxis, sizeof(p.rotationAxis), 1, f) == 1
                 && std::fread(&p.rotationCentre, sizeof(p.rotationCentre), 1, f) == 1
                 && std::fread(&p.rotationAngle, sizeof(p.rotationAngle), 1, f) == 1
                 && std::fread(&p.rotationAngleDefined, sizeof(p.rotationAngleDefined), 1, f) == 1
                 && std::fread(&p.separationVector, sizeof(p.separationVector), 1, f) == 1
                 && std::fread(&p.hasSeparationVector, sizeof(p.hasSeparationVector), 1, f) == 1
                 && rstr(f, p.mappedSampleMode)
                 && rstr(f, p.mappedSampleRegion)
                 && rstr(f, p.mappedSamplePatch)
                 && rstr(f, p.mappedOffsetMode)
                 && rstr(f, p.mappedCoupleGroup)
                 && std::fread(&p.mappedOffset, sizeof(p.mappedOffset), 1, f) == 1
                 && std::fread(&p.hasMappedOffset, sizeof(p.hasMappedOffset), 1, f) == 1
                 && rvec(f, p.mappedOffsets)
                 && std::fread(&p.hasMappedOffsets, sizeof(p.hasMappedOffsets), 1, f) == 1
                 && std::fread(&p.mappedDistance, sizeof(p.mappedDistance), 1, f) == 1
                 && std::fread(&p.hasMappedDistance, sizeof(p.hasMappedDistance), 1, f) == 1
                 && rstr(f, p.mappedOther)
                 && std::fread(&p.mappedRequireMatch, sizeof(p.mappedRequireMatch), 1, f) == 1
                 && rstr(f, p.mappedAmiOther);
            if (!ok) break;
            readCyclicAlias(p);
        }
    }
    std::fclose(f);
    for (std::size_t i = 0; ok && i < patches_.size(); ++i)
    {
        refuseVariableThicknessWall(patches_[i]);
    }
    return ok;
}

void PrimitiveMesh::readPoints(const std::string& dir)
{
    const std::string path = dir + "/points";
    if (foamFormat(path) == "binary")
    {
        points_ = readBinaryPoints(path);
        return;
    }

    FastScan s(path);
    const label n = static_cast<label>(s.nextLong());   // ( and per-point ( ) are delimiters -> just read 3n floats
    points_.resize(n);
    for (label i = 0; i < n; ++i)
    {
        points_[i].x = s.nextDouble();
        points_[i].y = s.nextDouble();
        points_[i].z = s.nextDouble();
    }
}

void PrimitiveMesh::readFaces(const std::string& dir)
{
    const std::string path = dir + "/faces";
    if (foamFormat(path) == "binary")
    {
        readBinaryCompactFaces(path, faceOffsets_, faceVerts_);
        return;
    }

    FastScan s(path);
    const label n = static_cast<label>(s.nextLong());   // face count
    faceOffsets_.resize(n + 1);
    faceOffsets_[0] = 0;
    faceVerts_.clear();
    for (label f = 0; f < n; ++f)
    {
        const label k = static_cast<label>(s.nextLong());   // verts in this face; its ( ) are delimiters
        for (label j = 0; j < k; ++j) faceVerts_.push_back(static_cast<label>(s.nextLong()));
        faceOffsets_[f + 1] = faceOffsets_[f] + k;
    }
}

static std::vector<label> readLabelColumn(const std::string& path)
{
    FastScan s(path);
    const label n = static_cast<label>(s.nextLong());   // count; '(' then the n ints ')' are parsed as delimiters
    std::vector<label> v(n);
    // UListIO.C:119-123 writes a list of more than one entry, all equal, as `N{v}` -- a cellLevel before
    // any refinement is `1000{0}` -- and ListIO.C reads the one value into every entry. Scanned as a
    // column it read the value once and then ran off the end: strtol there returns 0 without moving, so
    // `8{2}` came back as one 2 and seven zeros, with nothing said.
    while (s.p < s.end && std::isspace(static_cast<unsigned char>(*s.p)))
    {
        ++s.p;
    }
    if (s.p < s.end && *s.p == '{')
    {
        const label uniformValue = static_cast<label>(s.nextLong());
        std::fill(v.begin(), v.end(), uniformValue);
        return v;
    }
    for (label i = 0; i < n; ++i)
    {
        v[i] = static_cast<label>(s.nextLong());
    }
    return v;
}

// ...and the same two branches, EXPORTED, because cellLevel and pointLevel need them too and a second copy
// of a format switch is how the cellZones reader came to be ASCII-only on a binary mesh.
std::vector<label> readLabelListFile(const std::string& path)
{
    return (foamFormat(path) == "binary") ? readBinaryLabelList(path) : readLabelColumn(path);
}

static std::vector<label> readLabelFile(const std::string& path)
{
    return readLabelListFile(path);
}

void PrimitiveMesh::readOwner(const std::string& dir)     { owner_     = readLabelFile(dir + "/owner"); }
void PrimitiveMesh::readNeighbour(const std::string& dir) { neighbour_ = readLabelFile(dir + "/neighbour"); }

// A Function1 `table` payload as blockMesh writes it: an optional leading count, then a list of
// (t value) pairs -- `3((0 1)(0.2 1)(0.3 0))`, with the count and the newlines both optional.
static std::vector<std::pair<scalar, scalar>> readAcmiScaleTable(TokenStream& ts)
{
    std::vector<std::pair<scalar, scalar>> pts;
    if (ts.peek() != "(") ts.next();                       // optional element count
    ts.expect("(");
    while (ts.peek() != ")")
    {
        ts.expect("(");
        const scalar t = ts.nextScalar();
        const scalar v = ts.nextScalar();
        ts.expect(")");
        pts.emplace_back(t, v);
    }
    ts.expect(")");
    return pts;
}

void PrimitiveMesh::readBoundary(const std::string& dir)
{
    TokenStream ts(dir + "/boundary");
    const label np = ts.nextLabel();
    ts.expect("(");
    patches_.clear();
    patches_.reserve(np);
    for (label p = 0; p < np; ++p)
    {
        PatchInfo pi;
        // cyclicACMI `scale`: blockMesh writes the Function1 in its expanded form,
        //     scale table;  scaleCoeffs { values 3((0 1)(0.2 1)(0.3 0)); }
        // so the selector word and the data arrive as two separate entries and have to be joined up
        // after the loop.
        std::string acmiScaleType;
        std::vector<std::pair<scalar, scalar>> acmiScaleTable;
        scalar acmiScaleConst = 1;
        // `type coded;`: the keys CodedField.C reads -- `name` (default the entry name, :158) and `code`;
        // codeInclude, localCode, codeOptions and codeLibs are collected so the coded object refuses them
        CodedPatchFunction1Spec acmiCoded;
        acmiCoded.name = "scale";
        // `offsets uniform (x y z)`: one value, one per face once nFaces is read
        bool offsetsUniform = false;
        // an AMI pair's own keys, judged once the entry and its type are read (refuseUnhonouredAmiKeys)
        AmiKeys amiKeys;
        pi.name = ts.next();
        ts.expect("{");
        while (ts.peek() != "}")
        {
            const std::string key = ts.next();
            if      (key == "scale" && ts.peek() == "{")
            {
                // THE DICTIONARY FORM, `scale { type coded; code #{ ... #}; }`. OpenFOAM reads `scale` as a
                // PatchFunction1 (cyclicACMIPolyPatch.C:625), so the selector may sit inside a block, and
                // RAS/damBreakLeakage writes a per-face coded one there. This branch took `{` for the
                // selector word and the parse died on "expected ';' got 'type'", naming nothing. `constant`
                // and `table` are read as their inline forms are; any other type reaches the refusal below
                // under its own name.
                ts.expect("{");
                while (ts.peek() != "}")
                {
                    const std::string k2 = ts.next();
                    if (k2 == "type")
                    {
                        acmiScaleType = ts.next();
                        ts.expect(";");
                    }
                    else if (k2 == "value" && ts.peek() != "{")
                    {
                        acmiScaleConst = ts.nextScalar();
                        ts.expect(";");
                    }
                    else if (k2 == "values")
                    {
                        acmiScaleTable = readAcmiScaleTable(ts);
                        ts.expect(";");
                    }
                    else if (k2 == "code")
                    {
                        // the verbatim #{ ... #} token; a quoted string is a legal `code` too
                        const std::string tok = ts.next();
                        if (!ts.verbatim(tok, acmiCoded.code))
                        {
                            acmiCoded.code = tok;
                        }
                        ts.expect(";");
                    }
                    else if (k2 == "name")
                    {
                        acmiCoded.name = ts.next();
                        ts.expect(";");
                    }
                    else if (k2 == "codeInclude" || k2 == "localCode" || k2 == "codeOptions" || k2 == "codeLibs")
                    {
                        acmiCoded.unsupportedKeys += (acmiCoded.unsupportedKeys.empty() ? "`" : ", `") + k2 + "`";
                        if (ts.peek() == "{")
                        {
                            ts.expect("{");
                            for (int depth = 1; depth > 0; )
                            {
                                const std::string t = ts.next();
                                if (t == "{")
                                {
                                    ++depth;
                                }
                                else if (t == "}")
                                {
                                    --depth;
                                }
                            }
                        }
                        else
                        {
                            while (ts.peek() != ";")
                            {
                                ts.next();
                            }
                            ts.expect(";");
                        }
                    }
                    else if (ts.peek() == "{")
                    {
                        ts.expect("{");
                        for (int depth = 1; depth > 0; )
                        {
                            const std::string t = ts.next();
                            if (t == "{")
                            {
                                ++depth;
                            }
                            else if (t == "}")
                            {
                                --depth;
                            }
                        }
                    }
                    else
                    {
                        while (ts.peek() != ";")
                        {
                            ts.next();
                        }
                        ts.expect(";");
                    }
                }
                ts.expect("}");
                continue;
            }
            else if (key == "scale")
            {
                acmiScaleType = ts.next();
                // `scale constant 0.5;` carries its value inline; `scale table;` defers to scaleCoeffs.
                if (acmiScaleType == "constant") acmiScaleConst = ts.nextScalar();
                else if (acmiScaleType == "table" && ts.peek() == "(")   // inline table, no scaleCoeffs
                    acmiScaleTable = readAcmiScaleTable(ts);
                ts.expect(";");
                continue;
            }
            else if (key == "scaleCoeffs")
            {
                ts.expect("{");
                while (ts.peek() != "}")
                {
                    const std::string k2 = ts.next();
                    if (k2 == "values") { acmiScaleTable = readAcmiScaleTable(ts); ts.expect(";"); }
                    else if (ts.peek() == "{")   // nested sub-dict: skip balanced
                    {
                        ts.expect("{");
                        for (int depth = 1; depth > 0; )
                        {
                            const std::string t = ts.next();
                            if      (t == "{") ++depth;
                            else if (t == "}") --depth;
                        }
                    }
                    else { while (ts.peek() != ";") ts.next(); ts.expect(";"); }
                }
                ts.expect("}");
                continue;
            }
            if      (key == "type")           { pi.type  = ts.next();      ts.expect(";"); }
            else if (key == "nFaces")         { pi.size  = ts.nextLabel(); ts.expect(";"); }
            else if (key == "startFace")      { pi.start = ts.nextLabel(); ts.expect(";"); }
            else if (key == "neighbourPatch") { pi.neighbourPatch = ts.next(); ts.expect(";"); }
            else if (key == "nonOverlapPatch") { pi.nonOverlapPatch = ts.next(); ts.expect(";"); }
            else if (key == "periodicPatch")  { pi.periodicPatch = ts.next(); ts.expect(";"); }
            else if (key == "maxIter")        { pi.maxIter = (label)ts.nextScalar(); ts.expect(";"); }
            else if (key == "matchTolerance") { pi.matchTolerance = ts.nextScalar(); ts.expect(";"); }
            else if (key == "nTransforms")    { pi.nTransforms = (label)ts.nextScalar(); ts.expect(";"); }
            else if (key == "nSectors")       { pi.nSectors = (label)ts.nextScalar(); ts.expect(";"); }
            else if (key == "transform")      { pi.transform = ts.next();      ts.expect(";"); }
            else if (key == "rotationAxis")   { ts.expect("("); pi.rotationAxis   = {ts.nextScalar(), ts.nextScalar(), ts.nextScalar()}; ts.expect(")"); ts.expect(";"); }
            else if (key == "rotationCentre") { ts.expect("("); pi.rotationCentre = {ts.nextScalar(), ts.nextScalar(), ts.nextScalar()}; ts.expect(")"); ts.expect(";"); }
            else if (key == "separationVector")
            {
                ts.expect("(");
                pi.separationVector = {ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
                ts.expect(")");
                ts.expect(";");
                pi.hasSeparationVector = true;
            }
            else if (key == "sampleMode")   { pi.mappedSampleMode = ts.next();   ts.expect(";"); }
            else if (key == "sampleRegion") { pi.mappedSampleRegion = ts.next(); ts.expect(";"); }
            else if (key == "samplePatch")  { pi.mappedSamplePatch = ts.next();  ts.expect(";"); }
            else if (key == "coupleGroup")  { pi.mappedCoupleGroup = ts.next();  ts.expect(";"); }
            else if (key == "offsetMode")   { pi.mappedOffsetMode = ts.next();   ts.expect(";"); }
            else if (key == "offset")
            {
                ts.expect("(");
                pi.mappedOffset = {ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
                ts.expect(")");
                ts.expect(";");
                pi.hasMappedOffset = true;
            }
            // offsetMode normal's `distance` and nonuniform's `offsets` (mappedPatchBase.C:1382-1411): a scalar, and a
            // pointField entry -- `uniform (x y z)` or `nonuniform List<vector> N((x y z) ...)` (pointField("offsets",
            // dict, size), Field.C's dictionary constructor), what blockMesh writes back (mappedPatchBase::write)
            else if (key == "distance" && ts.peek() != "{")
            {
                pi.mappedDistance = ts.nextScalar();
                ts.expect(";");
                pi.hasMappedDistance = true;
            }
            else if (key == "offsets" && ts.peek() != "{")
            {
                const std::string form = ts.next();
                auto readVector = [&]()
                {
                    ts.expect("(");
                    const scalar x = ts.nextScalar();
                    const scalar y = ts.nextScalar();
                    const scalar z = ts.nextScalar();
                    ts.expect(")");
                    return vector{x, y, z};
                };
                if (form == "uniform")
                {
                    offsetsUniform = true;
                    pi.mappedOffsets.assign(1, readVector());
                }
                else if (form == "nonuniform" && ts.peek() != "(")
                {
                    const std::string kind = ts.next();
                    if (kind != "List<vector>")
                    {
                        throw std::runtime_error("brae: mapped patch '" + pi.name + "': `offsets nonuniform " + kind
                                                 + "` is not a List<vector> (mappedPatchBase.C:1395, a pointField).");
                    }
                    if (ts.peek() != "(")
                    {
                        ts.next();
                    }
                    ts.expect("(");
                    pi.mappedOffsets.clear();
                    while (ts.peek() != ")")
                    {
                        pi.mappedOffsets.push_back(readVector());
                    }
                    ts.expect(")");
                }
                else
                {
                    throw std::runtime_error("brae: mapped patch '" + pi.name + "': `offsets " + form + " ...` is "
                                             "neither `uniform` nor `nonuniform List<vector>`, the forms of a pointField "
                                             "entry this reader takes (mappedPatchBase.C:1395). Refused.");
                }
                ts.expect(";");
                pi.hasMappedOffsets = true;
            }
            // the AMI's (nearestPatchFaceAMI; mappedPatchBase.C:1344-1366, AMIInterpolation.C:562-564,
            // advancingFrontAMI.C:496-523, faceAreaWeightAMI.C:599), as AMIInterpolation::write and its methods' write
            // them back (AMIInterpolation.C:1321-1339, advancingFrontAMI.C:640-657, faceAreaWeightAMI.C:822-834): the
            // method and the switches at their defaults pass, any other value is named
            else if ((key == "requireMatch" || key == "AMIMethod" || key == "reverseTarget" || key == "flipNormals"
                      || key == "lowWeightCorrection" || key == "maxDistance2" || key == "minCosAngle"
                      || key == "triMode" || key == "areaNormalisationMode" || key == "restartUncoveredSourceFace")
                     && (pi.type == "mappedPatch" || pi.type == "mappedWall") && ts.peek() != "{")
            {
                const bool quoted = ts.quotedAt(ts.position());
                const char sign = ts.signAt(ts.position());
                const std::string v = ts.next();
                ts.expect(";");
                auto isTrue = [&](const std::string& w)
                {
                    if (!FoamDict::switchWordsByHand())
                    {
                        return FoamDict::switchAt(w, key, quoted && w == v, w == v ? sign : 0);
                    }
                    if (w == "true" || w == "yes" || w == "on" || w == "y" || w == "t" || w == "1")
                    {
                        return true;
                    }
                    if (w == "false" || w == "no" || w == "off" || w == "n" || w == "f" || w == "none" || w == "0")
                    {
                        return false;
                    }
                    throw std::runtime_error("brae: mapped patch '" + pi.name + "': `" + key + " " + w + "` is not a "
                                             "switch.");
                };
                bool atDefault = true;
                if (key == "requireMatch")
                {
                    pi.mappedRequireMatch = isTrue(v);
                }
                else if (key == "AMIMethod")
                {
                    atDefault = v == "faceAreaWeightAMI";
                }
                else if (key == "reverseTarget" || key == "flipNormals")
                {
                    atDefault = !isTrue(v);
                }
                else if (key == "restartUncoveredSourceFace")
                {
                    atDefault = isTrue(v);
                }
                else if (key == "lowWeightCorrection")
                {
                    atDefault = std::strtod(v.c_str(), nullptr) <= 0;
                }
                else if (key == "maxDistance2" || key == "minCosAngle")
                {
                    atDefault = std::strtod(v.c_str(), nullptr) == -1;
                }
                else if (key == "triMode")
                {
                    atDefault = v == "mesh";
                }
                else if (key == "areaNormalisationMode")
                {
                    atDefault = v == "project";
                }
                if (!atDefault && pi.mappedAmiOther.empty())
                {
                    pi.mappedAmiOther = key;
                }
            }
            else if (key == "surface" && (pi.type == "mappedPatch" || pi.type == "mappedWall") && ts.peek() == "{")
            {
                // the AMI's projection surface (mappedPatchBase.C:1368, used by nearestPatchFaceAMI only): an empty
                // dictionary is none
                ts.expect("{");
                bool empty = ts.peek() == "}";
                for (int depth = 1; depth > 0; )
                {
                    const std::string t = ts.next();
                    if (t == "{") ++depth;
                    else if (t == "}") --depth;
                }
                if (!empty && pi.mappedAmiOther.empty())
                {
                    pi.mappedAmiOther = "surface";
                }
            }
            // ...and an AMI pair's (cyclicAMIPolyPatch.C:658-754, AMIInterpolation.C:562-564, advancingFrontAMI.C:496-523,
            // faceAreaWeightAMI.C:599), kept as written: the patch's type may come after them
            else if ((key == "AMIMethod" || key == "requireMatch" || key == "reverseTarget" || key == "flipNormals"
                      || key == "lowWeightCorrection" || key == "maxDistance2" || key == "minCosAngle"
                      || key == "triMode" || key == "areaNormalisationMode" || key == "restartUncoveredSourceFace"
                      || key == "rotationAngle" || key == "createAMIFaces")
                     && ts.peek() != "{")
            {
                const bool quoted = ts.quotedAt(ts.position());
                const char sign = ts.signAt(ts.position());
                std::string v = ts.next();
                while (ts.peek() != ";")
                {
                    v += " " + ts.next();
                }
                ts.expect(";");
                amiKeys.emplace_back(key, v, quoted, sign);
            }
            else if (key == "surface" && ts.peek() == "{")
            {
                // the projection surface, by its `type` (cyclicAMIPolyPatch.C:340, none when the dictionary gives none)
                ts.expect("{");
                std::string surfaceType = "none";
                for (int depth = 1; depth > 0; )
                {
                    const std::string t = ts.next();
                    if (t == "{")
                    {
                        ++depth;
                    }
                    else if (t == "}")
                    {
                        --depth;
                    }
                    else if (depth == 1 && t == "type" && ts.peek() != ";")
                    {
                        surfaceType = ts.next();
                    }
                }
                // a `;` after the brace, as a hand-written entry may have, is not the next key
                if (ts.peek() == ";")
                {
                    ts.expect(";");
                }
                amiKeys.emplace_back("surface", surfaceType);
            }
            else if ((key == "sampleDatabase" || key == "sampleWorld") && ts.peek() != "{")
            {
                pi.mappedOther = key;
                for (int depth = 0; !(depth == 0 && ts.peek() == ";"); )
                {
                    const std::string t = ts.next();
                    if (t == "(") ++depth;
                    else if (t == ")") --depth;
                }
                ts.expect(";");
            }
            else if (key == "inGroups")   // wordList: "N(g1 g2 ...)" or "(g1 ...)"
            {
                if (ts.peek() != "(") ts.next();                          // optional leading count token
                ts.expect("(");
                while (ts.peek() != ")") pi.inGroups.push_back(ts.next());
                ts.expect(")");
                ts.expect(";");
            }
            // An unsupported key whose value is a sub-DICTIONARY, e.g. cyclicACMI's
            //     scale table; scaleCoeffs { values 3((0 1)(0.2 1)(0.3 0)); }
            // Skipping to the next ';' lands INSIDE the block (on the list's terminator), after which the
            // block's own '}' is mistaken for the patch's and every later patch is off by one -- the real
            // error being reported miles away as "expected '{' got <the next patch's name>", which is how
            // pimpleFoam/RAS/TJunctionSwitching failed to load at all. Skip balanced braces instead.
            else if (ts.peek() == "{")
            {
                ts.expect("{");
                for (int depth = 1; depth > 0; )
                {
                    const std::string t = ts.next();
                    if      (t == "{") ++depth;
                    else if (t == "}") --depth;
                }
            }
            else { while (ts.peek() != ";") ts.next(); ts.expect(";"); }  // skip remaining unsupported keys
        }
        ts.expect("}");
        if (offsetsUniform)
        {
            pi.mappedOffsets.assign(static_cast<std::size_t>(pi.size), pi.mappedOffsets.front());
        }
        if (pi.type == "cyclicAMI" || pi.type == "cyclicACMI" || pi.type == "cyclicPeriodicAMI")
        {
            // a rotational pair's own angle, in degrees as written (cyclicAMIPolyPatch.C:704-714 reads it there only)
            for (const auto& kv : amiKeys)
            {
                if (kv.first == "rotationAngle" && pi.transform == "rotational")
                {
                    pi.rotationAngle = amiScalar(pi, kv.first, kv.second);
                    pi.rotationAngleDefined = true;
                }
                if (kv.first == "restartUncoveredSourceFace")
                {
                    pi.amiRestartUncovered = amiSwitch(pi, kv.first, kv.second, kv.quoted, kv.sign);
                }
            }
            refuseUnhonouredAmiKeys(pi, amiKeys, staticMeshCase(dir));
        }
        // `scale` makes the interface's open area a prescribed function of time (TJunctionSwitching
        // closes a branch with it). Only the forms brae evaluates are accepted; anything else is
        // refused rather than run as a fixed-overlap interface, which would be a different case.
        // OF constructs the scale Function1 in cyclicACMIPolyPatch's constructor and nowhere else, so on
        // any other patch type the entry is simply never looked up. Match that: read it on cyclicACMI,
        // ignore it elsewhere (refusing would reject a dictionary OpenFOAM accepts).
        if (!acmiScaleType.empty() && pi.type == "cyclicACMI")
        {
            if (acmiScaleType == "constant")        pi.acmiScale = Function1::constant(acmiScaleConst);
            else if (acmiScaleType == "table" && !acmiScaleTable.empty())
                                                    pi.acmiScale = Function1::table(acmiScaleTable);
            else if (acmiScaleType == "coded")
            {
                acmiCoded.origin = dir + "/boundary: patch '" + pi.name + "', scale";
                // <case>/dynamicCode, where OpenFOAM builds its own (a brae/ subdirectory keeps the two apart)
                acmiCoded.codeDir =
                    (std::filesystem::path(dir).parent_path().parent_path() / "dynamicCode" / "brae").string();
                pi.acmiScaleCoded = true;
                pi.acmiScaleCodedSpec = acmiCoded;
            }
            else
                throw std::runtime_error(
                    "brae: cyclicACMI '" + pi.name + "' has `scale " + acmiScaleType + "`, which brae "
                    "does not evaluate (it reads `constant`, `table` and `coded`). The scale sets how far the "
                    "interface is open at each time, so substituting another function solves a "
                    "different case.");
        }
        readCyclicAlias(pi);
        refuseVariableThicknessWall(pi);
        patches_.push_back(std::move(pi));
    }
    ts.expect(")");

    // The scale belongs to the interface PAIR, not to one patch -- see propagateACMIScale.
    propagateACMIScale(patches_);
}

void PrimitiveMesh::read(
    const std::string& pointsDir,
    const std::string& facesDir,
    const std::string& boundaryDir)
{
    // BRAE_RENUMBER is taken by the drivers that renumber the mesh they read (applyCaseRenumbering), once: anywhere else,
    // and a second mesh read after the renumbering, would solve or map in the case's order what the user asked to be
    // renumbered
    if (caseRenumberingRequested() && (!caseRenumberingTaken() || caseOrder().active))
    {
        throw std::runtime_error("brae: BRAE_RENUMBER=" + std::string(std::getenv("BRAE_RENUMBER")) + " is taken by brae's "
                                 "simpleFoam and pimpleFoam (single GPU) on a static mesh only, and this run reads "
                                 + facesDir + " elsewhere: unset BRAE_RENUMBER");
    }
    // THE INSTANCES CAN DIFFER, and when they do neither half of the mesh cache applies: the cache holds one
    // mesh keyed on ONE directory, so a warm load would hand back the faces directory's points instead of
    // the points instance's, and a write would leave that for the next run.
    const bool splitInstances = (pointsDir != facesDir) || (boundaryDir != facesDir);

    // BRAE_MESH_CACHE: skip the (slow) ASCII parse on a warm run by reloading a binary blob, provided it is
    // newer than the polyMesh/owner file (so an edited/regenerated mesh auto-invalidates the cache). Same
    // idea as OF reusing decomposePar's processor* dirs, one cold parse, then fast warm starts. It is keyed
    // on the FACES directory, which is where `owner` lives.
    const std::string cachePath = facesDir + "/.brae_meshcache";
    if (!splitInstances)
    {   // AUTO warm-load if a valid cache is present (newer than owner), no env needed, so a `-partition`
        // run makes the subsequent solve warm automatically. Stale/foreign caches are rejected (mtime +
        // magic) -> cold parse.
        std::error_code ec;
        namespace fs = std::filesystem;
        const std::string ownerPath = facesDir + "/owner";
        // ...and newer than the boundary file, which a patch edit rewrites alone (changeDictionary, a hand edit of a
        // patch's type or sampling): a cache older than it holds the patches as they were. CONTROL
        // BRAE_CONTROL_MESH_CACHE_OWNER_ONLY=1: owner alone decides, as before
        static const bool ownerOnly = std::getenv("BRAE_CONTROL_MESH_CACHE_OWNER_ONLY") != nullptr;
        const std::string boundaryPath = boundaryDir + "/boundary";
        const bool boundaryOlder = ownerOnly || !fs::exists(boundaryPath, ec)
                                || fs::last_write_time(cachePath, ec) >= fs::last_write_time(boundaryPath, ec);
        if (fs::exists(cachePath, ec) && fs::exists(ownerPath, ec)
            && fs::last_write_time(cachePath, ec) >= fs::last_write_time(ownerPath, ec)
            && boundaryOlder
            && loadBinary(cachePath))
        {
            // said once a process: the patches a warm run holds are the cache's, not the boundary file's
            // (tests/bc_rows/defx_mesh_cache.py reads this line to know the warm run took this branch)
            static bool said = false;
            if (!said)
            {
                said = true;
                std::printf("brae: mesh read from its binary cache %s\n", cachePath.c_str());
            }
            return;
        }
    }
    const bool writeCache = std::getenv("BRAE_MESH_CACHE") != nullptr;   // write only when asked
    readPoints(pointsDir);
    readFaces(facesDir);
    readOwner(facesDir);
    readNeighbour(facesDir);
    readBoundary(boundaryDir);

    // nCells = max cell index referenced by owner/neighbour, + 1.
    label maxCell = -1;
    for (const label c : owner_)     maxCell = std::max(maxCell, c);
    for (const label c : neighbour_) maxCell = std::max(maxCell, c);
    nCells_ = maxCell + 1;

    if (writeCache && !splitInstances) writeBinary(cachePath);   // cold: write the cache for next time
}

} // namespace brae
