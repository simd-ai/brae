#pragma once
// Shared coded-BC (codedFixedValue / codedMixed) driver-side setup for the steady (gpuSimpleFoam) and transient
// (gpuPimpleFoam) solvers. Both parse a case's field files for coded patches, map each to its flat-boundary face range,
// and register an NVRTC device kernel on the shared DeviceSimpleSolver. The solver machinery (addCodedBC + the
// momentum-predictor apply) lives in device_simple_foam; this header is only the parse + registration glue.

#include "fv_patch.cuh"                // FvPatch
#include "device_simple_foam.cuh"      // DeviceSimpleSolver + DeviceSimpleControls
#include "coded_patch_entries.cuh"     // readPatchDicts: a coded patch's entries as text
#include "foam_field_writer.cuh"       // writeFieldValue, formatFoamValue: the codedMixed state entries

#include <cctype>
#include <cstdio>
#include <fstream>
#include <algorithm>
#include <iomanip>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <vector>

namespace brae {

// A coded (codedFixedValue / codedMixed) patch parsed from a field file: the patch name, the `code #{ ... #}` body, the
// kernel `name`, and whether it is a mixed (Robin) BC (the snippet also sets valueFraction `vf`).
struct CodedBCSpec { std::string patch, code, name; bool mixed = false; };

// Scan a field file's boundaryField for codedFixedValue / codedMixed patches, extracting each patch's code snippet +
// name, from the patch's own top-level entries (coded_patch_entries.cuh). This took the FIRST `#{` in the patch for
// its code and the first "name" anywhere in it for its name: a `codeInclude #{ ... #}` written before `code` became
// the snippet, and a snippet mentioning a name gave the kernel a piece of it. Refused by name: a condition without an
// inline `code`, whose code OpenFOAM reads from system/codeDict (codedFixedValueFvPatchField.C:72-83,
// codedMixedFvPatchField.C:72-83), which brae does not read -- it compiled an empty body before; and `localCode`, which
// OpenFOAM compiles into the library beside the snippet (fixedValueFvPatchFieldTemplate.C and
// mixedFvPatchFieldTemplate.C, `${localCode}`) and NVRTC never sees. Empty if none.
inline std::vector<CodedBCSpec> parseCodedBCs(const std::string& fieldPath)
{
    std::vector<CodedBCSpec> out;
    for (const CodedPatchDict& d : readPatchDicts(fieldPath))
    {
        const std::string* type = d.find("type");
        if (!type || (*type != "codedFixedValue" && *type != "codedMixed"))
        {
            continue;
        }
        CodedBCSpec s;
        s.patch = d.key;
        s.mixed = (*type == "codedMixed");
        s.name = codedName(d);
        const std::string* code = d.find("code");
        if (!code || !verbatimBody(*code, s.code))
        {
            throw std::runtime_error("brae: " + *type + " patch '" + d.key + "' in " + fieldPath + " has no inline `code`; "
                                     "OpenFOAM then reads it from system/codeDict (" + *type + "FvPatchField.C:72-83, "
                                     "codeDict()), which brae does not read. Refusing rather than compiling an empty "
                                     "snippet.");
        }
        if (d.find("localCode"))
        {
            throw std::runtime_error("brae: " + *type + " patch '" + d.key + "' in " + fieldPath + " has `localCode`, which "
                                     "OpenFOAM compiles into the condition's library beside the snippet; brae compiles the "
                                     "snippet alone on the device (NVRTC). Refusing rather than dropping it.");
        }
        if (s.name.empty())
        {
            s.name = "coded_" + s.patch;
        }
        out.push_back(std::move(s));
    }
    return out;
}

// The codedMixed patches' state on one field, as the writer's `extra` entries: refValue, refGradient, valueFraction and
// source, which mixedFvPatchField::write emits before the value (mixedFvPatchField.C:314-323; codedMixedFvPatchField.C:
// 315-321 writes the parent's entries). A restart's mixed constructor builds the patch from the first three and
// evaluates (mixedFvPatchField.C:113-137), so they must be the solver's, not the file's: the template's refValue would
// restart OpenFOAM and brae alike from the start's refValue blended with the cells. T is the field's type (scalar or
// vector); source is zero, as mixed's constructor sets it and nothing in v2412 changes it (mixedFvPatchField.C:93).
template <typename T>
inline std::map<std::string, std::string> codedMixedWriteEntries(
    const DeviceSimpleSolver& solver,
    int target,
    int precision)
{
    std::map<std::string, std::string> out;
    for (const DeviceSimpleSolver::CodedMixedState& st : solver.codedMixedState(target))
    {
        auto field = [&](const std::vector<scalar>& flat, int comps)
        {
            std::vector<T> v(flat.size() / static_cast<std::size_t>(comps));
            for (std::size_t i = 0; i < v.size(); ++i)
            {
                if constexpr (std::is_same_v<T, vector>)
                {
                    v[i] = vector{flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]};
                }
                else
                {
                    v[i] = flat[i];
                }
            }
            return v;
        };
        // Field::writeEntry's choice: `uniform` when every element is equal
        auto equal = [](const auto& a, const auto& b)
        {
            if constexpr (std::is_same_v<std::decay_t<decltype(a)>, vector>)
            {
                return a.x == b.x && a.y == b.y && a.z == b.z;
            }
            else
            {
                return a == b;
            }
        };
        auto entry = [&](std::ostream& os, const char* key, const auto& v)
        {
            bool uniform = !v.empty();
            for (const auto& x : v)
            {
                uniform = uniform && equal(x, v.front());
            }
            os << "        " << key << std::string(16 - std::string(key).size(), ' ');
            using E = typename std::decay_t<decltype(v)>::value_type;
            writeFieldValue(os, uniform, uniform ? v.front() : E{}, v);
        };
        std::ostringstream os;
        os << std::setprecision(precision);
        entry(os, "refValue", field(st.refValue, st.comps));
        entry(os, "refGradient", field(st.refGrad, st.comps));
        entry(os, "valueFraction", st.valueFraction);
        os << "        source          uniform ";
        formatFoamValue(os, T{});
        os << ";\n";
        out[st.patch] = os.str();
    }
    return out;
}

// Register every coded (codedFixedValue / codedMixed) patch found in U / p / the turbulence scalar(s) as an NVRTC device
// kernel on `solver` (compiled once here; applied each step in the momentum predictor). Each patch's flat-boundary face
// range (offset,count) uses the same patch order (cyclic/cyclicAMI excluded) as the device boundary. `logPrefix` names the
// solver in the banner. Shared by gpuSimpleFoam, gpuPimpleFoam and gpuRhoSimpleFoam; each advances the solver's time
// (setTime) and time step (setPressureFamilyClock) before every iteration, which the snippet reads as
// this->db().time(): OpenFOAM's runTime++ comes before the assembly that runs updateCoeffs (simpleFoam.C,
// pimpleFoam.C, rhoSimpleFoam.C: `while (simple.loop())` / `++runTime`), so the steady solvers' snippets see the
// iteration's time too, not 0 as this said.
inline void setupCodedBCs(DeviceSimpleSolver& solver,
                          const std::string& fieldDir,
                          const std::vector<FvPatch>& fvp,
                          const DeviceSimpleControls& ctl,
                          const std::string& secondName,
                          const char* logPrefix)
{
    auto registerCoded = [&](const std::string& field, int target)
    {
        for (const CodedBCSpec& s : parseCodedBCs(fieldDir + "/" + field))
        {
            int off = 0, cnt = -1;
            for (const FvPatch& q : fvp)
            {
                if (isCoupledInterfaceType(q.type)) continue;
                if (q.name == s.patch) { cnt = (int)q.size; break; }
                off += (int)q.size;
            }
            if (cnt < 0) throw std::runtime_error("coded BC: patch '" + s.patch + "' not in the mesh boundary");
            // p.relax() blends the patch VALUE each update moved with its previous iteration's (GeometricField::relax,
            // operator==): a fixedValue p face is blended in correctPressureVelocity, a mixed one, rebuilt from refValue,
            // refGrad and valueFraction, is not stored to blend
            if (s.mixed && target == 1 && std::min(ctl.relaxP, ctl.relaxPFinal) < 1)
            {
                throw std::runtime_error("brae: codedMixed '" + s.name + "' on p patch '" + s.patch + "' under a p "
                                         "relaxation factor below 1: p.relax() blends the patch value the snippet moved "
                                         "(GeometricField::relax), which brae's mixed p patch does not store. Refusing "
                                         "rather than run the unrelaxed blend.");
            }
            solver.addCodedBC(s.name, s.code, off, cnt, target, s.mixed);
            solver.setLastCodedPatch(s.patch);
            std::printf("%s: %s '%s' on '%s' (field %s) -> NVRTC device kernel (%d faces)\n",
                        logPrefix, s.mixed ? "codedMixed" : "codedFixedValue", s.name.c_str(), s.patch.c_str(), field.c_str(), cnt);
        }
    };
    // nut is not one of the fields this registers: a coded patch there would hold its file `value`
    for (const CodedBCSpec& s : parseCodedBCs(fieldDir + "/nut"))
    {
        throw std::runtime_error(std::string("brae: ") + logPrefix + ": " + (s.mixed ? "codedMixed" : "codedFixedValue")
                                 + " '" + s.name + "' on nut patch '" + s.patch + "': the coded conditions run on U, p, "
                                 "k|nuTilda and epsilon|omega here. Refusing rather than hold the patch at its file value.");
    }
    registerCoded("U", 0);                        // U (vector)
    registerCoded("p", 1);                        // p (scalar)
    if (ctl.turbulent && !ctl.les)                // turbulence scalars (none for pure-LES Smagorinsky)
    {
        registerCoded(ctl.sa ? "nuTilda" : "k", 2);
        if (!ctl.sa) registerCoded(secondName, 3);
    }
}

}  // namespace brae
