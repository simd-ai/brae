#pragma once
// Shared coded-BC (codedFixedValue / codedMixed) driver-side setup for the steady (gpuSimpleFoam) and transient
// (gpuPimpleFoam) solvers. Both parse a case's field files for coded patches, map each to its flat-boundary face range,
// and register an NVRTC device kernel on the shared DeviceSimpleSolver. The solver machinery (addCodedBC + the
// momentum-predictor apply) lives in device_simple_foam; this header is only the parse + registration glue.

#include "fv_patch.cuh"                // FvPatch
#include "device_simple_foam.cuh"      // DeviceSimpleSolver + DeviceSimpleControls
#include "coded_bc_specs.cuh"         // CodedBCSpec, parseCodedBCs, mixedStateWriteEntry (shared with interFoam and rhoCentralFoam)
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
        out[st.patch] = mixedStateWriteEntry<T>(st.refValue, st.refGrad, st.valueFraction, st.comps, precision);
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
            solver.addCodedBC(s.name, s.code, off, cnt, target, s.mixed, s.extras);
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

// What the solver's buffer lifetimes are decided on, told before it is built (simpleSolverCase): a transient run, a
// moving mesh, and a coded or expression condition, whose kernels read the boundary face centres. The fields setupCodedBCs
// reads
inline void tellSimpleSolverCase(
    bool transient,
    bool moving,
    const std::string& fieldDir,
    const DeviceSimpleControls& ctl,
    const std::string& secondName)
{
    std::vector<std::string> fields = {"U", "p", "nut"};
    if (ctl.turbulent && !ctl.les)
    {
        fields.push_back(ctl.sa ? "nuTilda" : "k");
        if (!ctl.sa)
        {
            fields.push_back(secondName);
        }
    }
    bool coded = !builtExprPatches().empty();
    for (const std::string& f : fields)
    {
        for (const CodedPatchDict& d : readPatchDicts(fieldDir + "/" + f))
        {
            const std::string* type = d.find("type");
            if (type != nullptr && (*type == "codedFixedValue" || *type == "codedMixed"))
            {
                coded = true;
            }
        }
    }
    SimpleSolverCase& c = simpleSolverCase();
    c.told = true;
    c.transient = transient;
    c.moving = moving;
    c.coded = coded;
}

}  // namespace brae
