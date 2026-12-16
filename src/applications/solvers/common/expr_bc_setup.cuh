#pragma once
// exprFixedValue and exprMixed (OpenFOAM's patch-expression conditions, deprecated in 2212 for uniformFixedValue and
// uniformMixed with expression Function1s) on the scalar fields DeviceSimpleSolver carries: p, k|nuTilda and
// epsilon|omega. Each expression is evaluated by brae's patch-expression evaluator (patchExprFunction1.cuh, the same
// patchExpr grammar), on the host, at the update point of the coded conditions (DeviceSimpleSolver::evaluateExprBCs).
//
// provenance:
//   openfoam:
//     src/finiteVolume/expressions/fields/fvPatchFields/exprFixedValueFvPatchField.C
//       :80-149   dictionary constructor: valueExpr required (:118-123), `value` read, else the patch internal field
//                 (:130-139), evaluated at construction only under evalOnConstruct (:141-145)
//       :187-223  updateCoeffs: clearVariables, then (*this) == the valueExpr, or Zero when it is "0"
//       :227-233  write: fixedValue's, patchExprFieldBase's, the driver's writeCommon
//     src/finiteVolume/expressions/fields/fvPatchFields/exprMixedFvPatchField.C
//       :83-247   dictionary constructor: refValue, else `value`, else the patch internal field (:172-206); refGradient,
//                 else Zero (:209-219); valueFraction, else 1 (:221-228); then mixed's evaluate (:231-246)
//       :285-383  updateCoeffs: which of the three are evaluated (fractionExpr absent, "0" or "1" a constant), and
//                 a valueExpr or gradientExpr of "0" Zero
//     src/finiteVolume/expressions/fields/base/patchExprFieldBase.C
//       :38-110   readExpressions: exprFixedValue requires valueExpr; exprMixed requires BOTH valueExpr and
//                 gradientExpr (:92-98, FatalIOError), and reads fractionExpr only then
//       :124-141  evalOnConstruct, debug
//     src/OpenFOAM/expressions/exprString/exprString.C:73-90 readEntry expands `$` variables (inplaceExpand)
//     src/OpenFOAM/expressions/exprDriver/exprDriver.C:296-312 readDict: `variables`, functions<scalar|vector>
//     src/OpenFOAM/expressions/exprTools/exprTools.C:46-112, 121-196 getList: one string or a list, each split at `;`,
//       trimmed, empty ones dropped; `#name` expands another entry
//     src/finiteVolume/expressions/base/fvExprDriver.C:160-230 globalScopes, storedVariables, delayedVariables
//
// WHAT IS CARRIED: the expressions brae's evaluator carries (patchExprFunction1.cuh: numbers, + - * /, unary minus,
// parentheses, variables, mag, max, min, time(), deltaT(), pi()), on p, k|nuTilda and epsilon|omega, reading time and
// deltaT and nothing else. A field named in an expression is refused by name at the first evaluation: its value at
// brae's update point is not the one OpenFOAM's updateCoeffs reads at every assembly of the field. REFUSED BY NAME: a
// vector field (the evaluator returns scalars), nut, evalOnConstruct true, a `$` or `#` expansion, globalScopes,
// storedVariables, delayedVariables, any other key, no `value` (OpenFOAM's patch-internal-field fallback is not
// carried), and an exprMixed on p where p is relaxed (GeometricField::relax blends the patch VALUE the update moved,
// which brae's mixed p patch does not store).
#include "coded_patch_entries.cuh"
#include "device_simple_foam.cuh"
#include "expr_bc_specs.cuh"   // ExprBCSpec, parseExprBCs, exprPatchPlan (shared with interFoam and rhoCentralFoam)
#include "fv_patch.cuh"
#include "patchExprFunction1.cuh"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace brae {

// Register the expression conditions of the fields the solver carries, and refuse those on the fields it does not
inline void setupExprBCs(DeviceSimpleSolver& solver,
                         const std::string& fieldDir,
                         const std::vector<FvPatch>& fvp,
                         const DeviceSimpleControls& ctl,
                         const std::string& secondName,
                         const char* logPrefix)
{
    const scalar relaxP = std::min(ctl.relaxP, ctl.relaxPFinal);
    auto refuseField = [&](const std::string& field, const std::string& why)
    {
        for (const ExprBCSpec& s : parseExprBCs(fieldDir + "/" + field))
        {
            throw std::runtime_error("brae: " + s.origin + ": " + logPrefix + " does not evaluate it on " + field + ": "
                                     + why + ". Refusing rather than hold the patch at its file value.");
        }
    };
    refuseField("U", "brae's patch-expression evaluator returns scalars (patchExprFunction1.cuh), and a velocity "
                     "expression is a vector");
    refuseField("nut", "nut is not one of the fields whose expression conditions this solver evaluates (p, k|nuTilda, "
                       "epsilon|omega)");
    std::vector<std::pair<std::string, std::string>> registered;
    auto registerExpr = [&](const std::string& field, int target)
    {
        for (const ExprBCSpec& s : parseExprBCs(fieldDir + "/" + field))
        {
            registered.emplace_back(fieldDir + "/" + field, s.patch);
            int off = 0;
            int cnt = -1;
            for (const FvPatch& q : fvp)
            {
                if (isCoupledInterfaceType(q.type))
                {
                    continue;
                }
                if (q.name == s.patch)
                {
                    cnt = static_cast<int>(q.size);
                    break;
                }
                off += static_cast<int>(q.size);
            }
            if (cnt < 0)
            {
                throw std::runtime_error("brae: " + s.origin + ": the patch is not in the mesh boundary");
            }
            if (s.mixed && target == 1 && relaxP < 1)
            {
                throw std::runtime_error("brae: " + s.origin + " under a p relaxation factor of " + std::to_string(relaxP)
                                         + ": p.relax() blends the patch VALUE each update moved with its previous "
                                         "iteration's (GeometricField::relax, operator==), which brae's mixed p patch, "
                                         "rebuilt from refValue, refGrad and valueFraction, does not store. Refusing "
                                         "rather than run the unrelaxed blend.");
            }
            DeviceSimpleSolver::ExprPatchBC bc;
            bc.patch = s.patch;
            bc.offset = off;
            bc.count = cnt;
            bc.target = target;
            bc.mixed = s.mixed;
            const ExprPatchPlan plan = exprPatchPlan(s, logPrefix);
            bc.value = plan.value;
            bc.gradient = plan.gradient;
            bc.fraction = plan.fraction;
            bc.fractionConstant = plan.fractionConstant;
            solver.addExprBC(std::move(bc));
            std::printf("%s: %s on '%s' (field %s) -> brae's patch-expression evaluator at each update (%d faces)\n",
                        logPrefix, s.mixed ? "exprMixed" : "exprFixedValue", s.patch.c_str(), field.c_str(), cnt);
        }
    };
    registerExpr("p", 1);
    if (ctl.turbulent && !ctl.les)
    {
        registerExpr(ctl.sa ? "nuTilda" : "k", 2);
        if (!ctl.sa)
        {
            registerExpr(secondName, 3);
        }
    }
    else
    {
        refuseField("k", "this case solves no k equation here");
        refuseField("nuTilda", "this case solves no nuTilda equation here");
    }
    // every expression patch the factory built must be one registered above (an old-time level, k_0, beside its field):
    // one on another field, or in a file the expressions could not be read from, would hold its file value
    auto normal = [](const std::string& path)
    {
        std::string n = std::filesystem::path(path).lexically_normal().string();
        if (n.size() > 2 && n.compare(n.size() - 2, 2, "_0") == 0)
        {
            n.resize(n.size() - 2);
        }
        return n;
    };
    for (const auto& b : builtExprPatches())
    {
        bool carried = false;
        for (const auto& r : registered)
        {
            carried = carried || (r.second == b.second && normal(r.first) == normal(b.first));
        }
        if (!carried)
        {
            throw std::runtime_error("brae: " + b.first + ": patch '" + b.second + "' is an exprFixedValue or exprMixed "
                                     "that " + logPrefix + " does not evaluate: it evaluates them on p, k|nuTilda and "
                                     "epsilon|omega, read from the field file as text. Refusing rather than hold the patch "
                                     "at its file value.");
        }
    }
}

} // namespace brae
