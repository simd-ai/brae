#pragma once
// interFoam's coded and expression conditions on its device loop: codedFixedValue and codedMixed on U and p_rgh,
// exprFixedValue and exprMixed on p_rgh (InterFields::codedU, codedPrgh, exprPrgh, read by buildInterFields).
//
// They run where OpenFOAM's interFoam updates the two fields' patches:
//   U      the momentum assembly's updateCoeffs (UEqn.H:3-10, fvMatrix.C:396), and every U.correctBoundaryConditions()
//          (pEqn.H:59, the predictor solve's): the coded patches' updateCoeffs, then their evaluate
//          (codedFixedValueFvPatchField.C:277-313, codedMixedFvPatchField.C:272-311);
//   p_rgh  the laplacian's assembly (pEqn.H:43-46, fvMatrix.C:396): the coded patches' updateCoeffs and the expressions'
//          (exprFixedValueFvPatchField.C:187-223, exprMixedFvPatchField.C:285-383); the solve's
//          p_rgh.correctBoundaryConditions() (fvMatrix::solve): the coded patches' evaluate, where the expressions,
//          updated() since the assembly, only evaluate (fvPatchField.C:336-345).
// The redirect's two updated() flags are carried (coded_bc_device.cuh): U is assembled once a step and evaluated at
// every pressure corrector, so the assembly and the first corrector of a step take the snippet the previous step's last
// evaluate ran, at that step's time, and the second corrector on the snippet at this step's.
//
// The snippet runs on the device (the NVRTC kernel, device_coded_bc.cu) on the patch's own faces, and its state is set
// on the HOST patch object, which the loop's device boundary is refreshed from at every call (the U hook's
// refreshDeviceVectorBoundaryState, the pressure hooks' coefficients and stored values): a fixedValue's value as
// operator== assigns it (FixedValuePatchField::setStoredValues), a mixed's refValue, refGrad and valueFraction, its value
// left to its evaluate.

#include "coded_bc_device.cuh"     // DeviceCodedPatch
#include "expr_bc_specs.cuh"       // ExprPatchPlan, evaluateExprPatch
#include "inter_case_cpp.cuh"      // InterFields
#include "fv_geometry.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field.cuh"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace brae {
namespace cpu {
namespace interFoam {

class InterCodedConditions
{
public:
    InterCodedConditions(
        InterFields& f,
        const std::vector<FvPatch>& fvp,
        const FvGeometry& g)
        : f_(f),
          fvp_(fvp)
    {
        for (const auto& c : f.codedU)
        {
            u_.push_back(makePatch<vector>(c.first, c.second, f.U, g));
        }
        for (const auto& c : f.codedPrgh)
        {
            p_.push_back(makePatch<scalar>(c.first, c.second, f.p_rgh, g));
        }
        if (!u_.empty() || !p_.empty() || !f.exprPrgh.empty())
        {
            std::printf("  coded and expression conditions: %zu coded on U, %zu coded and %zu expression on p_rgh, "
                        "updated at the momentum and pressure assemblies and evaluated at every "
                        "correctBoundaryConditions\n",
                        u_.size(),
                        p_.size(),
                        f.exprPrgh.size());
        }
    }

    // U's momentum assembly, and a U.correctBoundaryConditions(), on the cells f.U.internal holds
    void uAssembly(
        scalar time,
        scalar deltaT)
    {
        for (Patch& c : u_)
        {
            run<vector>(c, f_.U, time, deltaT, true);
        }
    }
    void uEvaluate(
        scalar time,
        scalar deltaT)
    {
        for (Patch& c : u_)
        {
            run<vector>(c, f_.U, time, deltaT, false);
        }
    }

    // p_rgh's laplacian assembly, and its solve's p_rgh.correctBoundaryConditions(), on the cells f.p_rgh.internal holds
    void prghAssembly(
        scalar time,
        scalar deltaT)
    {
        for (Patch& c : p_)
        {
            run<scalar>(c, f_.p_rgh, time, deltaT, true);
        }
        // CONTROL BRAE_CONTROL_INTER_EXPR_FROZEN=1: the expressions never evaluated, the patches held at the field
        // file's state -- what the shared factory would build without this port
        static const bool exprFrozen = std::getenv("BRAE_CONTROL_INTER_EXPR_FROZEN") != nullptr;
        if (exprFrozen)
        {
            return;
        }
        for (const auto& e : f_.exprPrgh)
        {
            const std::size_t pi = e.first;
            const ExprPatchState st = evaluateExprPatch(e.second.plan,
                                                        time,
                                                        deltaT,
                                                        fvp_[pi].size);
            fvPatchField<scalar>& b = *f_.p_rgh.boundary[pi];
            if (e.second.spec.mixed)
            {
                setMixed<scalar>(b, st.refValue, st.refGrad, st.valueFraction, fvp_[pi].name);
            }
            else
            {
                // exprFixedValue's `(*this) == evaluate(valueExpr)`: the value at once
                b.setStoredValues(st.refValue);
            }
        }
    }
    void prghEvaluate(
        scalar time,
        scalar deltaT)
    {
        for (Patch& c : p_)
        {
            run<scalar>(c, f_.p_rgh, time, deltaT, false);
        }
    }

private:
    // One coded patch: its snippet and redirect, on the patch's own faces (offset 0, faceCell the identity, the cells
    // gathered at each call), and the coded patch's coefficients as the redirect's copy leaves them
    struct Patch
    {
        std::size_t pi = 0;
        bool isVector = false;
        bool mixed = false;
        std::unique_ptr<DeviceCodedPatch> coded;
        DeviceBuffer<scalar> Cf[3];
        DeviceBuffer<scalar> cells[3];
        DeviceBuffer<label> faceCell;
        DeviceBuffer<scalar> ref[3];
        DeviceBuffer<scalar> grad[3];
        DeviceBuffer<scalar> frac[3];
    };

    static int comps(bool isVector)
    {
        return isVector ? 3 : 1;
    }

    template <typename T>
    static scalar component(
        const T& v,
        int k)
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            return k == 0 ? v.x : (k == 1 ? v.y : v.z);
        }
        else
        {
            (void)k;
            return v;
        }
    }

    // the patch object's state, a component a buffer
    template <typename T>
    static void upload(
        const std::vector<T>& v,
        DeviceBuffer<scalar>* to)
    {
        const int nc = std::is_same_v<T, vector> ? 3 : 1;
        for (int k = 0; k < nc; ++k)
        {
            std::vector<scalar> c(v.size());
            for (std::size_t i = 0; i < v.size(); ++i)
            {
                c[i] = component(v[i], k);
            }
            to[k].copyFrom(c);
        }
    }

    // the patch's valueFraction, one per face, into a buffer per component: the vector kernel reads the first and
    // writes all three (device_coded_bc.cu, launchCodedMixedVectorBc), as rhoCentralFoam's boundary keeps one a component
    static void uploadFraction(
        const std::vector<scalar>& v,
        Patch& c)
    {
        for (int k = 0; k < comps(c.isVector); ++k)
        {
            c.frac[k].copyFrom(v);
        }
    }

    template <typename T>
    static std::vector<T> download(DeviceBuffer<scalar>* from)
    {
        std::vector<scalar> c[3];
        const int nc = std::is_same_v<T, vector> ? 3 : 1;
        for (int k = 0; k < nc; ++k)
        {
            from[k].copyTo(c[k]);
        }
        std::vector<T> v(c[0].size());
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            if constexpr (std::is_same_v<T, vector>)
            {
                v[i] = vector{c[0][i], c[1][i], c[2][i]};
            }
            else
            {
                v[i] = c[0][i];
            }
        }
        return v;
    }

    template <typename T>
    static void setMixed(
        fvPatchField<T>& b,
        const std::vector<T>& refValue,
        const std::vector<T>& refGrad,
        const std::vector<scalar>& valueFraction,
        const std::string& patch)
    {
        auto* mp = dynamic_cast<MixedPatchField<T>*>(&b);
        if (!mp)
        {
            throw std::runtime_error("brae interFoam: the coded or expression patch `" + patch + "` is mixed and its "
                                     "patch object is not a mixed one.");
        }
        mp->setRefValues(refValue);
        mp->setRefGrad(refGrad);
        mp->setValueFraction(valueFraction);
    }

    template <typename T>
    Patch makePatch(
        std::size_t pi,
        const CodedBCSpec& spec,
        GeometricField<T>& field,
        const FvGeometry& g)
    {
        Patch c;
        c.pi = pi;
        c.isVector = std::is_same_v<T, vector>;
        c.mixed = spec.mixed;
        const FvPatch& p = fvp_[pi];
        const std::size_t n = static_cast<std::size_t>(p.size);
        std::vector<scalar> cf[3];
        for (std::size_t i = 0; i < n; ++i)
        {
            const vector& x = g.Cf()[static_cast<std::size_t>(p.start) + i];
            cf[0].push_back(x.x);
            cf[1].push_back(x.y);
            cf[2].push_back(x.z);
        }
        std::vector<label> identity(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            identity[i] = static_cast<label>(i);
        }
        for (int k = 0; k < 3; ++k)
        {
            c.Cf[k].copyFrom(cf[k]);
        }
        c.faceCell.copyFrom(identity);
        fvPatchField<T>& b = *field.boundary[pi];
        if (spec.mixed)
        {
            const std::vector<T>* grad = b.refGradPtr();
            const std::vector<scalar>* frac = b.valueFractionPtr();
            if (!grad || !frac || dynamic_cast<MixedPatchField<T>*>(&b) == nullptr)
            {
                throw std::runtime_error("brae interFoam: the codedMixed patch `" + p.name + "` was not built as a mixed "
                                         "patch with a refGradient and a valueFraction.");
            }
            upload<T>(b.refValues(), c.ref);
            upload<T>(*grad, c.grad);
            uploadFraction(*frac, c);
        }
        else
        {
            upload<T>(b.value(), c.ref);
        }
        c.coded = std::make_unique<DeviceCodedPatch>(spec, c.isVector, 0, static_cast<int>(n), coeffs(c));
        return c;
    }

    static CodedCoeffs coeffs(Patch& c)
    {
        CodedCoeffs o;
        for (int k = 0; k < comps(c.isVector); ++k)
        {
            o.ref[k] = &c.ref[k];
            if (c.mixed)
            {
                o.grad[k] = &c.grad[k];
                o.frac[k] = &c.frac[k];
            }
        }
        return o;
    }

    // the coded patch's updateCoeffs (`assembly`) or evaluate; where the redirect's state was copied, it is set on the
    // host patch object. CONTROLS BRAE_CONTROL_INTER_CODED_FROZEN=1: never run, the patches held at the field file's
    // state; BRAE_CONTROL_INTER_CODED_NO_REDIRECT=1: the snippet run at once at each update and not at an evaluate, as
    // a port without the redirect's flags would
    template <typename T>
    void run(
        Patch& c,
        GeometricField<T>& field,
        scalar time,
        scalar deltaT,
        bool assembly)
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_INTER_CODED_FROZEN") != nullptr;
        static const bool noRedirect = std::getenv("BRAE_CONTROL_INTER_CODED_NO_REDIRECT") != nullptr;
        if (frozen)
        {
            return;
        }
        const FvPatch& p = fvp_[c.pi];
        const std::vector<T> pif = field.boundary[c.pi]->patchInternalField(field.internal);
        upload<T>(pif, c.cells);
        CodedLaunchInputs in;
        in.time = time;
        in.deltaT = deltaT;
        for (int k = 0; k < 3; ++k)
        {
            in.Cf[k] = &c.Cf[k];
        }
        for (int k = 0; k < comps(c.isVector); ++k)
        {
            in.cells[k] = &c.cells[k];
        }
        in.faceCell = &c.faceCell;
        const bool copied = assembly ? c.coded->update(in, coeffs(c), noRedirect)
                                     : c.coded->evaluate(in, coeffs(c), noRedirect);
        if (!copied)
        {
            return;
        }
        fvPatchField<T>& b = *field.boundary[c.pi];
        if (c.mixed)
        {
            setMixed<T>(b, download<T>(c.ref), download<T>(c.grad), download<scalar>(c.frac), p.name);
        }
        else
        {
            // codedFixedValue's `this->operator==(fvp)`: the value at once (codedFixedValueFvPatchField.C:291-292)
            b.setStoredValues(download<T>(c.ref));
        }
    }

    InterFields& f_;
    const std::vector<FvPatch>& fvp_;
    std::vector<Patch> u_;
    std::vector<Patch> p_;
};

} // namespace interFoam
} // namespace cpu
} // namespace brae
