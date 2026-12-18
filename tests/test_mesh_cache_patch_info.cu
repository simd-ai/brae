// The binary mesh cache (.brae_meshcache) must hand back the boundary the cold parse read, every key of it.
//
// WHAT WENT WRONG. PrimitiveMesh::writeBinary serialised a patch's name, type, size, neighbour, the periodic AMI's keys,
// inGroups and the rotation, and nothing else readBoundary keeps: a mapped patch's sampleMode, sampleRegion, samplePatch,
// offsetMode, offset and coupleGroup, and a translational cyclicAMI's separationVector. A run that wrote the cache
// (BRAE_MESH_CACHE, -partition) sampled its mapped and coupled thermal conditions through the boundary file; the next run,
// warm, read them empty -- a different boundary from the same case. The cache was also checked against `owner` alone, so
// a boundary file edited after it (a patch type changed, its sampling moved) was served as it had been.
//
// THE LEGS.
//   1. parse: the fixture's keys are read off the ASCII boundary, each one set somewhere (so no leg compares "" to "").
//      Since CFM7 they include a mapped patch's `offsets` and `distance` and its AMI keys (requireMatch, a method other
//      than faceAreaWeightAMI), every one in a form OpenFOAM reads (pointField("offsets", ...) takes `uniform` or
//      `nonuniform` only, Field.C:213-265)
//   2. warm: the cache written, the ASCII boundary then rewritten with other values and the cache made the newest file:
//      the warm read must equal leg 1's on every field, and must not be the rewritten file's (so the blob served it).
//      Fail-proof: BRAE_CONTROL_MESH_CACHE_DROP_MAPPED=1 writes those keys as a default patch's, and this leg fails.
//   3. stale: the boundary made newer than the cache: the read must be the rewritten file's. Fail-proof:
//      BRAE_CONTROL_MESH_CACHE_OWNER_ONLY=1 (owner alone decides), and this leg fails.
//   4. scale: a mesh whose cyclicACMI carries a `scale` writes no cache (the record does not hold a Function1).
//   5. old: a CFM5 cache (the record before these keys) is rejected for a cold parse.
#include "primitive_mesh.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace brae;

namespace
{

int failures = 0;

void hdr(
    std::ofstream& f,
    const char* cls,
    const char* obj)
{
    f << "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class " << cls
      << ";\n    location \"constant/polyMesh\";\n    object " << obj << ";\n}\n";
}

// One hex cell, six boundary faces, one patch each. The boundary's keys are what is under test; `alt` gives every key
// another value (leg 2's rewrite)
void writeBoundary(
    const std::filesystem::path& d,
    bool alt)
{
    std::ofstream f(d / "boundary");
    hdr(f, "polyBoundaryMesh", "boundary");
    f << "6\n(\n"
      << "    plate_master\n    {\n        type mappedWall;\n        inGroups 2(wall " << (alt ? "other" : "plate") << ");\n"
      << "        nFaces 1;\n        startFace 0;\n"
      << "        sampleMode " << (alt ? "nearestPatchFaceAMI" : "nearestPatchFace") << ";\n"
      << "        sampleRegion " << (alt ? "elsewhere" : "region0") << ";\n"
      << "        coupleGroup " << (alt ? "other" : "plate") << ";\n"
      << "        offsetMode uniform;\n        offset " << (alt ? "(0 0 9)" : "(0 0 0.5)") << ";\n    }\n"
      << "    plate_slave\n    {\n        type mappedWall;\n        nFaces 1;\n        startFace 1;\n"
      << "        sampleMode nearestPatchFace;\n        samplePatch " << (alt ? "outer" : "plate_master") << ";\n"
      << "        offsetMode nonuniform;\n"
      << "        offsets nonuniform List<vector> 1(" << (alt ? "(0 0 2)" : "(0 0 1)") << ");\n"
      << "        sampleDatabase " << (alt ? "false" : "true") << ";\n    }\n"
      << "    sampler\n    {\n        type mappedPatch;\n        nFaces 1;\n        startFace 2;\n"
      << "        sampleMode " << (alt ? "nearestFace" : "nearestCell") << ";\n"
      << "        offsetMode " << (alt ? "uniform" : "normal") << ";\n"
      << (alt ? "" : "        distance 0.1;\n")
      << "        requireMatch " << (alt ? "true" : "false") << ";\n"
      << "        AMIMethod " << (alt ? "faceAreaWeightAMI" : "nearestFaceAMI") << ";\n    }\n"
      << "    ami1\n    {\n        type cyclicAMI;\n        nFaces 1;\n        startFace 3;\n        neighbourPatch ami2;\n"
      << "        transform translational;\n        separationVector " << (alt ? "(7 0 0)" : "(1 0 0)") << ";\n    }\n"
      << "    ami2\n    {\n        type cyclicAMI;\n        nFaces 1;\n        startFace 4;\n        neighbourPatch ami1;\n"
      << "        transform translational;\n        separationVector " << (alt ? "(-7 0 0)" : "(-1 0 0)") << ";\n    }\n"
      << "    outer\n    {\n        type wall;\n        nFaces 1;\n        startFace 5;\n    }\n"
      << ")\n";
}

void writeMesh(
    const std::filesystem::path& d,
    bool alt)
{
    std::filesystem::create_directories(d);
    {
        std::ofstream f(d / "points");
        hdr(f, "vectorField", "points");
        f << "8\n(\n(0 0 0)\n(1 0 0)\n(1 1 0)\n(0 1 0)\n(0 0 1)\n(1 0 1)\n(1 1 1)\n(0 1 1)\n)\n";
    }
    {
        std::ofstream f(d / "faces");
        hdr(f, "faceList", "faces");
        f << "6\n(\n4(0 3 2 1)\n4(4 5 6 7)\n4(0 1 5 4)\n4(2 3 7 6)\n4(0 4 7 3)\n4(1 2 6 5)\n)\n";
    }
    {
        std::ofstream f(d / "owner");
        hdr(f, "labelList", "owner");
        f << "6\n(\n0\n0\n0\n0\n0\n0\n)\n";
    }
    {
        std::ofstream f(d / "neighbour");
        hdr(f, "labelList", "neighbour");
        f << "0\n(\n)\n";
    }
    writeBoundary(d, alt);
}

bool sameVector(
    const vector& a,
    const vector& b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

// every field readBoundary sets on these patches, by name: the first that differs, "" when none does
std::string firstDifference(
    const PatchInfo& a,
    const PatchInfo& b)
{
    if (a.name != b.name) return "name";
    if (a.type != b.type) return "type";
    if (a.meshType != b.meshType) return "meshType";
    if (a.start != b.start || a.size != b.size) return "start/size";
    if (a.neighbourPatch != b.neighbourPatch) return "neighbourPatch";
    if (a.nonOverlapPatch != b.nonOverlapPatch) return "nonOverlapPatch";
    if (a.periodicPatch != b.periodicPatch) return "periodicPatch";
    if (a.maxIter != b.maxIter || a.matchTolerance != b.matchTolerance) return "maxIter/matchTolerance";
    if (a.nTransforms != b.nTransforms || a.nSectors != b.nSectors) return "nTransforms/nSectors";
    if (a.inGroups != b.inGroups) return "inGroups";
    if (a.transform != b.transform) return "transform";
    if (!sameVector(a.rotationAxis, b.rotationAxis) || !sameVector(a.rotationCentre, b.rotationCentre)) return "rotation";
    if (!sameVector(a.separationVector, b.separationVector)) return "separationVector";
    if (a.hasSeparationVector != b.hasSeparationVector) return "hasSeparationVector";
    if (a.mappedSampleMode != b.mappedSampleMode) return "sampleMode";
    if (a.mappedSampleRegion != b.mappedSampleRegion) return "sampleRegion";
    if (a.mappedSamplePatch != b.mappedSamplePatch) return "samplePatch";
    if (a.mappedOffsetMode != b.mappedOffsetMode) return "offsetMode";
    if (a.mappedCoupleGroup != b.mappedCoupleGroup) return "coupleGroup";
    if (!sameVector(a.mappedOffset, b.mappedOffset)) return "offset";
    if (a.hasMappedOffset != b.hasMappedOffset) return "hasMappedOffset";
    if (a.mappedOther != b.mappedOther) return "mappedOther";
    if (a.mappedOffsets.size() != b.mappedOffsets.size()) return "offsets";
    for (std::size_t i = 0; i < a.mappedOffsets.size(); ++i)
    {
        if (!sameVector(a.mappedOffsets[i], b.mappedOffsets[i])) return "offsets";
    }
    if (a.hasMappedOffsets != b.hasMappedOffsets) return "hasMappedOffsets";
    if (a.mappedDistance != b.mappedDistance || a.hasMappedDistance != b.hasMappedDistance) return "distance";
    if (a.mappedRequireMatch != b.mappedRequireMatch) return "requireMatch";
    if (a.mappedAmiOther != b.mappedAmiOther) return "amiOther";
    return "";
}

// the patches of two reads: "" when every field of every patch agrees, else the first patch and field that do not
std::string compareMeshes(
    const PrimitiveMesh& a,
    const PrimitiveMesh& b)
{
    if (a.patches().size() != b.patches().size())
    {
        return "the patch count";
    }
    for (std::size_t i = 0; i < a.patches().size(); ++i)
    {
        const std::string d = firstDifference(a.patches()[i], b.patches()[i]);
        if (!d.empty())
        {
            return a.patches()[i].name + " " + d;
        }
    }
    return "";
}

void check(
    bool ok,
    const std::string& what)
{
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok)
    {
        ++failures;
    }
}

// set a file's mtime `seconds` after another's
void after(
    const std::filesystem::path& file,
    const std::filesystem::path& than,
    int seconds)
{
    std::filesystem::last_write_time(file, std::filesystem::last_write_time(than) + std::chrono::seconds(seconds));
}

} // namespace

int main()
{
    const std::filesystem::path root = std::filesystem::path("test_mesh_cache_patch_info.tmp");
    const std::filesystem::path dir = root / "constant" / "polyMesh";
    const std::filesystem::path cache = dir / ".brae_meshcache";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    unsetenv("BRAE_MESH_CACHE");
    writeMesh(dir, false);

    // 1. parse
    PrimitiveMesh cold;
    cold.read(dir.string());
    {
        int set = 0;
        bool sep = false, mode = false, region = false, patch = false, offMode = false, group = false, off = false;
        bool other = false, offs = false, dist = false, match = false, amiOther = false;
        for (const PatchInfo& p : cold.patches())
        {
            sep = sep || p.hasSeparationVector;
            mode = mode || !p.mappedSampleMode.empty();
            region = region || !p.mappedSampleRegion.empty();
            patch = patch || !p.mappedSamplePatch.empty();
            offMode = offMode || !p.mappedOffsetMode.empty();
            group = group || !p.mappedCoupleGroup.empty();
            off = off || p.hasMappedOffset;
            other = other || !p.mappedOther.empty();
            offs = offs || (p.hasMappedOffsets && p.mappedOffsets.size() == 1 && p.mappedOffsets[0].z == 1);
            dist = dist || (p.hasMappedDistance && p.mappedDistance == scalar(0.1));
            match = match || !p.mappedRequireMatch;
            amiOther = amiOther || p.mappedAmiOther == "AMIMethod";
        }
        for (const bool b : {sep, mode, region, patch, offMode, group, off, other, offs, dist, match, amiOther})
        {
            set += b ? 1 : 0;
        }
        check(set == 12, "parse: separationVector and the eleven mapped keys each set on some patch (" + std::to_string(set)
                         + " of 12)");
    }

    // 2. warm
    setenv("BRAE_MESH_CACHE", "1", 1);
    {
        PrimitiveMesh m;
        m.read(dir.string());
    }
    unsetenv("BRAE_MESH_CACHE");
    check(std::filesystem::exists(cache), "warm: the cold read wrote .brae_meshcache");
    if (std::filesystem::exists(cache))
    {
        writeMesh(dir, true);
        after(cache, dir / "boundary", 2);
        PrimitiveMesh rewritten;
        {
            // the rewritten file, parsed: what a read that skipped the cache would give
            const std::filesystem::path plain = root / "plain";
            std::filesystem::create_directories(plain);
            for (const char* f : {"points", "faces", "owner", "neighbour", "boundary"})
            {
                std::filesystem::copy_file(dir / f, plain / f, std::filesystem::copy_options::overwrite_existing);
            }
            rewritten.read(plain.string());
        }
        check(!compareMeshes(cold, rewritten).empty(), "warm: the rewritten boundary differs from the first (control on the "
                                                       "fixture)");
        PrimitiveMesh warm;
        warm.read(dir.string());
        const std::string d = compareMeshes(warm, cold);
        check(d.empty(), "warm: the warm read equals the cold read on every field" + (d.empty() ? "" : " (differs: " + d + ")"));
        check(!compareMeshes(warm, rewritten).empty(), "warm: and is not the rewritten file's (the cache served it)");

        // 3. stale
        after(dir / "boundary", cache, 2);
        PrimitiveMesh stale;
        stale.read(dir.string());
        const std::string ds = compareMeshes(stale, rewritten);
        check(ds.empty(), "stale: a boundary newer than the cache is read from the file" + (ds.empty() ? "" : " (differs: "
                                                                                         + ds + ")"));

        // 5. old
        writeMesh(dir, false);
        setenv("BRAE_MESH_CACHE", "1", 1);
        {
            PrimitiveMesh m;
            m.read(dir.string());
        }
        unsetenv("BRAE_MESH_CACHE");
        writeMesh(dir, true);
        after(cache, dir / "boundary", 2);
        {
            std::FILE* f = std::fopen(cache.string().c_str(), "r+b");
            if (f)
            {
                const unsigned cfm5 = 0x43464D35;
                std::fwrite(&cfm5, sizeof(cfm5), 1, f);
                std::fclose(f);
            }
        }
        after(cache, dir / "boundary", 2);
        PrimitiveMesh old;
        old.read(dir.string());
        const std::string dold = compareMeshes(old, rewritten);
        check(dold.empty(), "old: a CFM5 cache is rejected for the file" + (dold.empty() ? "" : " (differs: " + dold + ")"));
    }

    // 4. scale
    {
        std::filesystem::remove_all(root, ec);
        writeMesh(dir, false);
        // ami1/ami2 made a cyclicACMI pair with a scale
        std::ifstream in(dir / "boundary");
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        for (const char* p : {"ami1", "ami2"})
        {
            const std::size_t at = text.find(std::string("    ") + p + "\n    {\n        type cyclicAMI;");
            if (at != std::string::npos)
            {
                const std::size_t t = text.find("cyclicAMI;", at);
                text.replace(t, 10, std::string("cyclicACMI;\n        nonOverlapPatch outer;\n        scale constant 0.5;"));
            }
        }
        std::ofstream(dir / "boundary") << text;
        PrimitiveMesh parsed;
        parsed.read(dir.string());
        int scaled = 0;
        for (const PatchInfo& p : parsed.patches())
        {
            scaled += p.acmiScale.empty() ? 0 : 1;
        }
        check(scaled == 2, "scale: the fixture's cyclicACMI pair carries its scale (" + std::to_string(scaled) + " of 2)");
        setenv("BRAE_MESH_CACHE", "1", 1);
        {
            PrimitiveMesh m;
            m.read(dir.string());
        }
        unsetenv("BRAE_MESH_CACHE");
        check(!std::filesystem::exists(cache), "scale: no .brae_meshcache written for a mesh whose cyclicACMI has a scale");
    }

    std::filesystem::remove_all(root, ec);
    std::printf("test_mesh_cache_patch_info: %d failures\n", failures);
    return failures ? 1 : 0;
}
