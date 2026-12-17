// interFoam's wave boundary conditions. See inter_waves_cpp.cuh.
#include "inter_waves_cpp.cuh"
#include "foam_token_reader.cuh"
#include <algorithm>
#include <cctype>
#include <memory>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace brae {
namespace cpu {
namespace interFoam {

namespace {

const char* const WHO = "brae interFoam: ";

// Whether the file holds a double-quoted string outside its comments, read from the raw bytes (the
// tokenizer drops the quotes). The FoamFile header is not looked at: the reader strips it and the writer
// writes its own, so its quotes are never echoed. Every <time>/uniform/waveProperties.<patch> OpenFOAM and
// brae write carries `arch "LSB;label=32;scalar=64";` and `location "<time>/uniform";` there
// (IOobjectWriteHeader.C:168, :185), and counting them stopped every restart of a wave case at its first write
// (MEASURED: bc_rows interFoam/waveAlpha and waveVelocity, Arrhenius 6831725)
bool holdsQuotedString(const std::string& path)
{
    const std::vector<char> raw = gzSlurp(path);
    const std::string header = "FoamFile";
    for (std::size_t i = 0; i < raw.size(); ++i)
    {
        const bool startsWord = i == 0 || std::isspace(static_cast<unsigned char>(raw[i - 1]));
        if (startsWord && raw.size() - i > header.size()
            && std::equal(header.begin(), header.end(), raw.begin() + static_cast<std::ptrdiff_t>(i))
            && !std::isalnum(static_cast<unsigned char>(raw[i + header.size()])))
        {
            // the header is one flat sub-dictionary: skip to its closing brace
            while (i < raw.size() && raw[i] != '{')
            {
                ++i;
            }
            while (i < raw.size() && raw[i] != '}')
            {
                ++i;
            }
            continue;
        }
        if (raw[i] == '/' && i + 1 < raw.size() && raw[i + 1] == '/')
        {
            while (i < raw.size() && raw[i] != '\n')
            {
                ++i;
            }
            continue;
        }
        if (raw[i] == '/' && i + 1 < raw.size() && raw[i + 1] == '*')
        {
            i += 2;
            while (i + 1 < raw.size() && !(raw[i] == '*' && raw[i + 1] == '/'))
            {
                ++i;
            }
            ++i;
            continue;
        }
        if (raw[i] == '"')
        {
            return true;
        }
    }
    return false;
}

// The boundary condition reads `waveDict` (default waveProperties) and brae's field reader does not
// keep the key, so the file is searched for it. OpenFOAM WRITES the name back as `waveDictName`, which
// it never reads; only the first spelling selects a dictionary.
void refuseOtherWaveDict(const std::string& fieldPath)
{
    std::ifstream in(fieldPath);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    for (std::size_t p = text.find("waveDict"); p != std::string::npos; p = text.find("waveDict", p + 1))
    {
        const std::size_t e = p + 8;
        if (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_')) continue;
        std::size_t b = text.find_first_not_of(" \t", e);
        const std::size_t semi = text.find(';', e);
        if (b == std::string::npos || semi == std::string::npos) continue;
        const std::string name = text.substr(b, semi - b);
        if (name == "waveProperties") continue;
        throw std::runtime_error(
            std::string(WHO) + fieldPath + " names `waveDict " + name + "`. brae reads "
            "constant/waveProperties only.");
    }
}

template <class T>
void claimWavePatches(
    FieldData<T>& fd,
    const std::string& typeName,
    const std::vector<FvPatch>& patches,
    std::vector<char>& mark)
{
    for (auto& b : fd.boundary)
    {
        if (b.type != typeName) continue;
        bool found = false;
        for (std::size_t pi = 0; pi < patches.size(); ++pi)
        {
            if (patches[pi].name != b.name) continue;
            mark[pi] = 1;
            found = true;
        }
        if (!found)
            throw std::runtime_error(
                std::string(WHO) + "the `" + typeName + "` entry `" + b.name + "` names no patch. "
                "A wave condition is per patch -- its model is looked up by the patch's own name -- "
                "so a group or regex key is not resolved here.");
        if (!b.hasValue)
            throw std::runtime_error(
                std::string(WHO) + "the `" + typeName + "` entry `" + b.name + "` has no `value`. "
                "It is a fixedValue patch and OpenFOAM reads one.");
        // the factory builds the patch; this file is the only thing that ever assigns to it
        b.type = "fixedValue";
    }
}

std::shared_ptr<waveModels::WaveModel> lookupOrCreate(
    InterWaves& w,
    std::size_t pi,
    const std::vector<scalar>& alphaInternal,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    if (!w.model[pi])
    {
        w.model[pi] = waveModels::WaveModel::New(w.waveProperties, patches[pi], m, g, w.gravity,
                                                 w.alphaName, alphaInternal, w.stored[pi].get());
    }
    return w.model[pi];
}

} // namespace


InterWaves readInterWaves(
    const std::string& caseDir,
    const std::string& startDir,
    FieldData<scalar>& alphaData,
    FieldData<vector>& UData,
    const std::vector<FvPatch>& patches,
    const vector& gravity,
    const std::string& alphaName)
{
    InterWaves w;
    w.alphaPatch.assign(patches.size(), 0);
    w.UPatch.assign(patches.size(), 0);
    w.model.resize(patches.size());
    w.gravity = gravity;
    w.alphaName = alphaName;
    claimWavePatches(alphaData, "waveAlpha", patches, w.alphaPatch);
    claimWavePatches(UData, "waveVelocity", patches, w.UPatch);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (w.alphaPatch[pi] || w.UPatch[pi])
        {
            w.any = true;
        }
    }
    if (!w.any) return w;

    refuseOtherWaveDict(startDir + "/" + alphaName);
    refuseOtherWaveDict(startDir + "/U");
    const std::string path = caseDir + "/constant/waveProperties";
    if (!std::filesystem::exists(path))
        throw std::runtime_error(
            std::string(WHO) + "the case has wave boundary conditions and no constant/waveProperties. "
            "OpenFOAM reads it MUST_READ when the first of them updates.");
    w.waveProperties = readDict(path);
    w.quotedString = holdsQuotedString(path);
    w.stored.assign(patches.size(), nullptr);
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (!w.alphaPatch[pi] && !w.UPatch[pi]) continue;
        // A RESTART IS READ NOW. The model IS an IOdictionary at
        // <startTime>/uniform/waveProperties.<patch> (waveModel.C:250-261), and readDict reads it before
        // merging the case's own sub-dictionary over it (:294-302) -- so the one key the stored file
        // contributes is the one OpenFOAM adds to itself to make a restart possible, `waterDepthRef`
        // (:342). Recomputing it instead takes the reference depth against the water level the wave has
        // already moved: MEASURED on laminar/waves/stokesI restarted at t = 0.2, OpenFOAM's own stored
        // 0.600000000000001 against a recomputed 0.592198129937198 at the inlet, which is alpha 2.8676e-01
        // and U 6.5751e-01 of the answer over 7489 of 7500 cells.
        // A case written with `writeCompression on` holds it as waveProperties.<patch>.gz (OpenFOAM's and
        // brae's writer alike); readDict's reader opens either.
        const std::string storedPath = startDir + "/uniform/waveProperties." + patches[pi].name;
        if (std::filesystem::exists(storedPath) || std::filesystem::exists(storedPath + ".gz"))
        {
            w.stored[pi] = std::make_shared<FoamDict>(readDict(storedPath));
            w.quotedString = w.quotedString || holdsQuotedString(storedPath);
        }
        if (!w.waveProperties.subDict(patches[pi].name))
            throw std::runtime_error(
                std::string(WHO) + "constant/waveProperties has no entry for patch `"
                + patches[pi].name + "`, which carries a wave boundary condition.");
    }
    return w;
}


void updateWaveAlpha(
    InterWaves& w,
    GeometricField<scalar>& alpha1,
    const GeometricField<vector>& U,
    scalar t,
    label timeIndex,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    if (!w.any) return;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (!w.alphaPatch[pi]) continue;
        const std::shared_ptr<waveModels::WaveModel> model =
            lookupOrCreate(w, pi, alpha1.internal, m, g, patches);
        if (model->correct(t, timeIndex, alpha1.internal, U.internal))
        {
            w.updateLog.push_back(patches[pi].name + "@" + std::to_string(timeIndex));
        }
        // operator==(model.alpha())
        alpha1.boundary[pi]->setStoredValues(model->alpha());
    }
}


void updateWaveVelocity(
    InterWaves& w,
    const GeometricField<scalar>& alpha1,
    GeometricField<vector>& U,
    scalar t,
    label timeIndex,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    if (!w.any) return;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (!w.UPatch[pi]) continue;
        const std::shared_ptr<waveModels::WaveModel> model =
            lookupOrCreate(w, pi, alpha1.internal, m, g, patches);
        if (model->correct(t, timeIndex, alpha1.internal, U.internal))
        {
            w.updateLog.push_back(patches[pi].name + "@" + std::to_string(timeIndex));
        }
        // operator==(model.U())
        U.boundary[pi]->setStoredValues(model->U());
    }
}


SubCycleClock subCycleClock(
    scalar tNew,
    scalar deltaT,
    label stepIndex,
    label nSubCycles,
    label k)
{
    SubCycleClock c;
    if (nSubCycles <= 1)
    {
        c.t = tNew;
        c.timeIndex = stepIndex;
        return c;
    }
    // Time::subCycle: setTime(*this - deltaT(), (timeIndex() - 1)*nSubCycles); deltaT_ /= nSubCycles
    scalar t = tNew - deltaT;
    const scalar sub = deltaT/static_cast<scalar>(nSubCycles);
    for (label i = 0; i < k; ++i)
    {
        t = t + sub;
    }
    c.t = t;
    c.timeIndex = (stepIndex - 1)*nSubCycles + k;
    return c;
}

} // namespace interFoam
} // namespace cpu
} // namespace brae
