#pragma once
// A coded condition (codedFixedValue, codedMixed) on the device, for a driver that does not build DeviceSimpleSolver:
// interFoam's device loop (inter_coded_bc_cpp.cuh) and rhoCentralFoam's device arm (rhoCentralStep.cu). The compiled
// snippet (device_coded_bc.cu), the redirected patch's coefficients and the two updated() flags, as OpenFOAM holds them:
//
//   updateCoeffs (codedFixedValueFvPatchField.C:277-296, codedMixedFvPatchField.C:272-291): nothing where the coded
//   patch is updated(); otherwise the redirect's updateCoeffs, which runs the snippet only where the redirect is not
//   updated() (the templates' updateCoeffs), then its state copied onto the coded patch, which is then updated();
//   evaluate (codedFixedValueFvPatchField.C:299-313, codedMixedFvPatchField.C:295-311): the redirect's evaluate
//   (fvPatchField.C:336-345: its updateCoeffs where not updated(), then its flag cleared), then fvPatchField's on the
//   coded patch (updateCoeffs where not updated(), then its flag cleared).
//
// So two evaluates between two updates leave the redirect updated(), and the next update copies the state the snippet
// set at the second evaluate, at that evaluate's time: interFoam's momentum assembly holds the snippet of the previous
// time step (DeviceSimpleSolver's comment, device_simple_foam.cu, measures the same in simpleFoam). DeviceSimpleSolver
// carries this machine on its own boundary arrays (codedUpdate, codedEvaluate); this is the same machine on the arrays
// a caller names.

#include "coded_bc_specs.cuh"     // CodedBCSpec
#include "device_buffer.cuh"      // DeviceBuffer, cudaCheck
#include "device_coded_bc.cuh"    // the NVRTC kernels and their launches

#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace brae {

// What one launch of the snippet reads: the time, the face centres and the cells, the cell of face `offset + i` at
// faceCell[offset + i]. `cells` is U's three components or the scalar field's one.
struct CodedLaunchInputs
{
    scalar time = 0;
    scalar deltaT = 0;
    const DeviceBuffer<scalar>* Cf[3] = {nullptr, nullptr, nullptr};
    const DeviceBuffer<scalar>* cells[3] = {nullptr, nullptr, nullptr};
    const DeviceBuffer<label>* faceCell = nullptr;
};

// A coded patch's coefficients on the device, the patch's faces at `offset` .. `offset + count`: refValue, and for
// codedMixed refGrad and valueFraction, one buffer a component (one on a scalar field). For a codedFixedValue refValue
// is the value.
struct CodedCoeffs
{
    DeviceBuffer<scalar>* ref[3] = {nullptr, nullptr, nullptr};
    DeviceBuffer<scalar>* grad[3] = {nullptr, nullptr, nullptr};
    DeviceBuffer<scalar>* frac[3] = {nullptr, nullptr, nullptr};
};

class DeviceCodedPatch
{
public:
    // `own` is the coded patch's own state as the field file built it: the redirect starts from it, written and read
    // back at the first update (codedFixedValueFvPatchField.C:237-246, codedMixedFvPatchField.C:223-246). The
    // redirect's buffers have the length of `own`'s, the faces at the same offset.
    DeviceCodedPatch(
        const CodedBCSpec& spec,
        bool vector,
        int offset,
        int count,
        const CodedCoeffs& own)
        : spec_(spec),
          vector_(vector),
          offset_(offset),
          count_(count)
    {
        if (spec.mixed)
        {
            kernel_ = vector ? compileCodedMixedVectorBc(spec.name, spec.code, spec.extras)
                             : compileCodedMixedScalarBc(spec.name, spec.code, spec.extras);
        }
        else
        {
            kernel_ = vector ? compileCodedVectorBc(spec.name, spec.code, spec.extras)
                             : compileCodedScalarBc(spec.name, spec.code, spec.extras);
        }
        for (int k = 0; k < comps(); ++k)
        {
            clone(rRef_[k], *own.ref[k]);
            if (spec.mixed)
            {
                clone(rGrad_[k], *own.grad[k]);
                clone(rFrac_[k], *own.frac[k]);
            }
        }
    }

    const CodedBCSpec& spec() const { return spec_; }
    int offset() const { return offset_; }
    int count() const { return count_; }
    bool isVector() const { return vector_; }

    // The coded patch's updateCoeffs, its state copied into `to`; true when it copied (the patch was not updated()).
    // noRedirect: the snippet run at once on the patch's own state, every update (the control of the redirect).
    bool update(
        const CodedLaunchInputs& in,
        const CodedCoeffs& to,
        bool noRedirect)
    {
        if (noRedirect)
        {
            rUpdated_ = false;
            for (int k = 0; k < comps(); ++k)
            {
                copySlice(rRef_[k], *to.ref[k]);
                if (spec_.mixed)
                {
                    copySlice(rGrad_[k], *to.grad[k]);
                    copySlice(rFrac_[k], *to.frac[k]);
                }
            }
        }
        else if (cUpdated_)
        {
            return false;
        }
        redirectUpdate(in);
        for (int k = 0; k < comps(); ++k)
        {
            copySlice(*to.ref[k], rRef_[k]);
            if (spec_.mixed)
            {
                copySlice(*to.grad[k], rGrad_[k]);
                copySlice(*to.frac[k], rFrac_[k]);
            }
        }
        cUpdated_ = !noRedirect;
        return true;
    }

    // The coded patch's evaluate: the redirect's, then fvPatchField's on the coded patch. True when it copied the
    // redirect's state into `to`.
    bool evaluate(
        const CodedLaunchInputs& in,
        const CodedCoeffs& to,
        bool noRedirect)
    {
        if (noRedirect)
        {
            // the control: the snippet run at the update points the case's own order has, and not here
            return false;
        }
        if (!rUpdated_)
        {
            redirectUpdate(in);
        }
        rUpdated_ = false;
        bool copied = false;
        if (!cUpdated_)
        {
            copied = update(in, to, false);
        }
        cUpdated_ = false;
        return copied;
    }

private:
    int comps() const { return vector_ ? 3 : 1; }

    static void clone(
        DeviceBuffer<scalar>& to,
        const DeviceBuffer<scalar>& from)
    {
        to.resize(from.size());
        if (from.size() == 0)
        {
            return;
        }
        cudaCheck(cudaMemcpy(to.data(),
                             from.data(),
                             from.size() * sizeof(scalar),
                             cudaMemcpyDeviceToDevice),
                  "coded redirect start");
    }

    void copySlice(
        DeviceBuffer<scalar>& to,
        const DeviceBuffer<scalar>& from) const
    {
        const std::size_t off = static_cast<std::size_t>(offset_);
        const std::size_t n = static_cast<std::size_t>(count_);
        if (n == 0)
        {
            return;
        }
        if (off + n > to.size() || off + n > from.size())
        {
            throw std::runtime_error("brae: coded patch '" + spec_.patch + "': its faces do not fit the coefficient "
                                     "buffers they are copied between");
        }
        cudaCheck(cudaMemcpy(to.data() + off,
                             from.data() + off,
                             n * sizeof(scalar),
                             cudaMemcpyDeviceToDevice),
                  "coded redirect copy");
    }

    // the redirect's updateCoeffs: the snippet, where it is not updated()
    void redirectUpdate(const CodedLaunchInputs& in)
    {
        if (rUpdated_)
        {
            return;
        }
        if (vector_ && spec_.mixed)
        {
            launchCodedMixedVectorBc(kernel_,
                                     offset_,
                                     count_,
                                     in.time,
                                     in.deltaT,
                                     *in.Cf[0],
                                     *in.Cf[1],
                                     *in.Cf[2],
                                     *in.cells[0],
                                     *in.cells[1],
                                     *in.cells[2],
                                     *in.faceCell,
                                     rRef_[0],
                                     rRef_[1],
                                     rRef_[2],
                                     rGrad_[0],
                                     rGrad_[1],
                                     rGrad_[2],
                                     rFrac_[0],
                                     rFrac_[1],
                                     rFrac_[2]);
        }
        else if (vector_)
        {
            launchCodedVectorBc(kernel_,
                                offset_,
                                count_,
                                in.time,
                                in.deltaT,
                                *in.Cf[0],
                                *in.Cf[1],
                                *in.Cf[2],
                                *in.cells[0],
                                *in.cells[1],
                                *in.cells[2],
                                *in.faceCell,
                                rRef_[0],
                                rRef_[1],
                                rRef_[2]);
        }
        else if (spec_.mixed)
        {
            launchCodedMixedScalarBc(kernel_,
                                     offset_,
                                     count_,
                                     in.time,
                                     in.deltaT,
                                     *in.Cf[0],
                                     *in.Cf[1],
                                     *in.Cf[2],
                                     *in.cells[0],
                                     *in.faceCell,
                                     rRef_[0],
                                     rGrad_[0],
                                     rFrac_[0]);
        }
        else
        {
            launchCodedScalarBc(kernel_,
                                offset_,
                                count_,
                                in.time,
                                in.deltaT,
                                *in.Cf[0],
                                *in.Cf[1],
                                *in.Cf[2],
                                *in.cells[0],
                                *in.faceCell,
                                rRef_[0]);
        }
        rUpdated_ = true;
    }

    CodedBCSpec spec_;
    bool vector_ = false;
    int offset_ = 0;
    int count_ = 0;
    CodedBcKernel kernel_;
    DeviceBuffer<scalar> rRef_[3];
    DeviceBuffer<scalar> rGrad_[3];
    DeviceBuffer<scalar> rFrac_[3];
    bool rUpdated_ = false;   // the redirect's updated()
    bool cUpdated_ = false;   // the coded patch's updated()
};

} // namespace brae
