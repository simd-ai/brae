#pragma once
// PatchFunction1 `mappedFile` on a patch's face centres, host only: what a stochastic inlet's `mean`, `R`, `U` and `L`
// entries read (turbulentDigitalFilterInlet, turbulentDFSEMInlet).
//
// provenance:
//   openfoam: src/meshTools/PatchFunction1/MappedFile/MappedFile.C (the dictionary constructor :34-150, the sample
//             times and the mapper :180-380, value :730-790)
//             src/meshTools/interpolation/interpolationWeights/pointToPointPlanarInterpolation/
//                 pointToPointPlanarInterpolation.C (nearestOnly: matchPoints with matchDistance GREAT, :141-170)
//             src/OpenFOAM/meshes/meshTools/matchPoints.C (the search order: both sets sorted by their squared
//                 distance from the source points' mean, stably, the strict minimum kept)
//   brae:     planar_interpolation.cuh (the planar mapping, timeVaryingMappedFixedValue's)
//
// Ported: one boundaryData time directory, at or before the run's time; mapMethod nearest or planar, the planar one
// with the entry's perturb; points and fieldTable names. Refused by name: more than one time directory (the value
// interpolates in time), offset, setAverage, a median filter, a surfaceReader (sampleFormat), a run time before the
// sample time (OpenFOAM stops there).
#include "cf_types.cuh"
#include "foam_dict.cuh"
#include "foam_field_reader.cuh"
#include "planar_interpolation.cuh"
#include <algorithm>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {
namespace cpu {
namespace mappedFile {

// A boundaryData list as rawIOField reads it: `( v ... )` or `N ( v ... )`
template <typename V>
std::vector<V> readList(const std::string& file)
{
    if (!std::filesystem::exists(file) && !std::filesystem::exists(file + ".gz"))
    {
        throw std::runtime_error("brae: mappedFile: cannot find " + file);
    }
    TokenStream ts(file);
    std::vector<V> vals;
    if (ts.peek() == "(")
    {
        ts.expect("(");
        while (ts.peek() != ")")
        {
            vals.push_back(readFoamValue<V>(ts));
        }
        ts.expect(")");
        return vals;
    }
    const label n = ts.nextLabel();
    ts.expect("(");
    vals.resize(static_cast<std::size_t>(n));
    for (label i = 0; i < n; ++i)
    {
        vals[static_cast<std::size_t>(i)] = readFoamValue<V>(ts);
    }
    return vals;
}

// matchPoints(dest, source, matchDistance GREAT): for each destination point the nearest source point, searched in the
// order of the source points' squared distance from their mean (a stable sort), the strict minimum kept -- so of two
// equally near sources the one nearer that mean wins, as OpenFOAM's does
inline std::vector<label> nearestSources(
    const std::vector<vector>& dest,
    const std::vector<vector>& source)
{
    if (source.empty())
    {
        throw std::runtime_error("brae: mappedFile: no source points");
    }
    vector origin{0, 0, 0};
    for (const vector& p : source)
    {
        origin = vector{origin.x + p.x, origin.y + p.y, origin.z + p.z};
    }
    const scalar n = static_cast<scalar>(source.size());
    origin = vector{origin.x/n, origin.y/n, origin.z/n};
    auto magSqrFrom = [&origin](const vector& p)
    {
        const vector d{p.x - origin.x, p.y - origin.y, p.z - origin.z};
        return d.x*d.x + d.y*d.y + d.z*d.z;
    };
    std::vector<scalar> key(source.size());
    for (std::size_t j = 0; j < source.size(); ++j)
    {
        key[j] = magSqrFrom(source[j]);
    }
    std::vector<label> order(source.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&key](label a, label b) { return key[a] < key[b]; });
    std::vector<label> to(dest.size(), -1);
    for (std::size_t i = 0; i < dest.size(); ++i)
    {
        scalar best = 1.0e300;
        label bestJ = -1;
        for (const label j : order)
        {
            const vector d{dest[i].x - source[j].x, dest[i].y - source[j].y, dest[i].z - source[j].z};
            const scalar d2 = d.x*d.x + d.y*d.y + d.z*d.z;
            if (d2 < best)
            {
                best = d2;
                bestJ = j;
            }
        }
        to[i] = bestJ;
    }
    return to;
}

// PatchFunction1::New's three forms of entry `name` in dictionary `dict` (PatchFunction1New.C:44-161): a sub-dictionary
// holding `type`, or a primitive `name <type>;` whose coefficients are `<name>Coeffs` -- or, without one, `dict` itself.
// Returns the coefficients of a mappedFile entry; any other type is refused by name.
inline const FoamDict& mappedFileCoeffs(
    const FoamDict& dict,
    const std::string& name,
    const std::string& who)
{
    if (const FoamDict* sd = dict.subDict(name))
    {
        const std::string type = sd->wordOr("type", "");
        if (type != "mappedFile")
        {
            throw std::runtime_error(who + "`" + name + "` is of type `" + type + "`. brae ports the mappedFile "
                                     "PatchFunction1 here and refuses any other rather than read it as one.");
        }
        return *sd;
    }
    const std::vector<std::string>* v = dict.find(name);
    if (!v || v->empty() || v->front() != "mappedFile")
    {
        throw std::runtime_error(who + "`" + name + "` is not a mappedFile PatchFunction1 (" +
                                 (v && !v->empty() ? v->front() : std::string("absent")) + "). brae ports that type here "
                                 "and refuses any other rather than read it as one.");
    }
    if (const FoamDict* c = dict.subDict(name + "Coeffs"))
    {
        return *c;
    }
    return dict;
}

// The face values of entry `entryName` of patch `patchName` at time `runTime`, from the mappedFile coefficients `entry`
// (mappedFileCoeffs); caseDir holds constant/boundaryData.
template <typename T>
std::vector<T> faceValues(
    const std::string& caseDir,
    const std::string& patchName,
    const std::string& entryName,
    const FoamDict& entry,
    const std::vector<vector>& faceCentres,
    scalar runTime)
{
    namespace fs = std::filesystem;
    const std::string who = "brae: mappedFile `" + entryName + "` of patch '" + patchName + "': ";
    for (const char* k : {"offset", "setAverage", "filterRadius", "filterSweeps", "sampleFormat", "sampleFile",
                          "readOptions"})
    {
        if (entry.found(k))
        {
            throw std::runtime_error(who + "`" + k + "` is not ported (MappedFile.C); refusing rather than ignoring it.");
        }
    }
    const std::string mapMethod = entry.wordOr("mapMethod", "planar");
    const bool nearest = mapMethod == "nearest";
    if (!nearest && mapMethod.rfind("planar", 0) != 0)
    {
        throw std::runtime_error(who + "Unknown mapMethod type " + mapMethod + " (MappedFile.C:126-140).");
    }
    const std::string fieldTable = entry.wordOr("fieldTable", entryName);
    const std::string pointsName = entry.wordOr("points", "points");
    const std::string bd = caseDir + "/constant/boundaryData/" + patchName;
    if (!fs::is_directory(bd))
    {
        throw std::runtime_error(who + "no directory " + bd);
    }
    std::string sample;
    scalar sampleT = 0;
    int nTimes = 0;
    for (const auto& e : fs::directory_iterator(bd))
    {
        if (!e.is_directory())
        {
            continue;
        }
        try
        {
            std::size_t used = 0;
            const std::string name = e.path().filename().string();
            const double t = std::stod(name, &used);
            if (used != name.size())
            {
                continue;
            }
            ++nTimes;
            sample = name;
            sampleT = t;
        }
        catch (...)
        {
        }
    }
    if (nTimes == 0)
    {
        throw std::runtime_error(who + "no sample time directory under " + bd);
    }
    if (nTimes > 1)
    {
        throw std::runtime_error(who + std::to_string(nTimes) + " sample time directories under " + bd + ". OpenFOAM "
                                 "interpolates the value in time between them (MappedFile.C); brae holds one and refuses "
                                 "a table.");
    }
    if (runTime < sampleT - 1e-12)
    {
        throw std::runtime_error(who + "the run time is before the sample time " + sample + ", which OpenFOAM stops on "
                                 "(MappedFile.C, findRange).");
    }
    const std::vector<vector> points = readList<vector>(bd + "/" + pointsName);
    const std::vector<T> vals = readList<T>(bd + "/" + sample + "/" + fieldTable);
    if (points.size() != vals.size())
    {
        throw std::runtime_error(who + "the points and " + fieldTable + " hold different counts ("
                                 + std::to_string(points.size()) + ", " + std::to_string(vals.size()) + ")");
    }
    // MappedFile.C:48, getOrDefault("perturb", 1e-5), read by the constructor whatever the mapMethod: the fraction of
    // the bounding box the planar mapping perturbs the points by before it triangulates them
    // (pointToPointPlanarInterpolation.C:215-221)
    const scalar perturb = entry.scalarOr("perturb", planarInterp::defaultPerturb);
    std::vector<T> out(faceCentres.size());
    if (nearest)
    {
        const std::vector<label> to = nearestSources(faceCentres, points);
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            out[i] = vals[static_cast<std::size_t>(to[i])];
        }
        return out;
    }
    // MappedFile.C:537-549 on the face centres, then pointToPointPlanarInterpolationTemplates.C:51-80
    const std::vector<planarInterp::Weights> W = planarInterp::planarWeights(points, faceCentres, perturb);
    return planarInterp::interpolate(W, vals);
}

} // namespace mappedFile
} // namespace cpu
} // namespace brae
