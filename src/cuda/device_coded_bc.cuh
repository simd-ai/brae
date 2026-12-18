#pragma once
// Runtime-compiled (NVRTC) device boundary conditions -- the GPU-resident analogue of OpenFOAM codedFixedValue. The
// user's per-face snippet is compiled to a CUDA kernel at SETUP (NVRTC -> PTX -> driver-API module load) and LAUNCHED
// over the coded patch's boundary faces each step, writing the boundary refValue directly on the device. The user code
// never runs on the host, so there is no device->host->device round-trip: it stays fully device-resident, matching brae's
// "host orchestrates, device computes" model (every existing per-step BC update is already a per-face kernel too).
//
// The generated kernel exposes, per boundary face f of the patch: fx,fy,fz (face centre), t (time), cx,cy,cz (the
// adjacent internal-cell value of U), and expects the snippet to set `out` (a vec3). See compileCodedVectorBc.
#include "cf_types.cuh"
#include "device_buffer.cuh"
#include <string>
#include <utility>
#include <vector>

namespace brae {

// The keys of a coded condition beside `code` that change what OpenFOAM compiles (dynamicCodeContext.C:166-177 reads
// codeOptions, codeLibs, codeInclude, localCode and code; codedFixedValueFvPatchField.C:64-69 and :257-270 hand the
// patch's codeContext to the compiled class):
//   include  codeInclude's text, which OpenFOAM's template puts at file scope after its own #includes
//            (fixedValueFvPatchFieldTemplate.C:37-39, mixedFvPatchFieldTemplate.C:37-39)
//   defines  codeOptions' -D and -U, which reach the compile through Make/options' EXE_INC
//            (codedFixedValueFvPatchField.C:111-123, codedMixedFvPatchField.C:111-123)
//   context  codeContext's entries, key and value text, which the snippet reads through codeContext()
//            (fixedValueFvPatchFieldTemplate.H:139-143)
struct CodedBcExtras
{
    std::string include;
    std::vector<std::string> defines;
    std::vector<std::pair<std::string, std::string>> context;
};

// A compiled coded-BC kernel handle. module/func are opaque CUmodule/CUfunction (kept void* so cuda.h stays out of
// headers). valid() == false means compilation was skipped/failed.
struct CodedBcKernel
{
    void*       module = nullptr;   // CUmodule
    void*       func   = nullptr;   // CUfunction
    std::string name;
    bool valid() const { return func != nullptr; }
};

// Compile `body` into a VECTOR-field boundary kernel `bc_<name>` (codedFixedValue on U). The body runs, per face f, in a
// context carrying OpenFOAM's API -- this->patch().Cf(), this->db().time().value() / .timeOutputValue() /
// .deltaTValue(), this->patchInternalField(), operator==(v), Zero, vector / vectorField / scalar -- and brae's own
// per-face names: fx,fy,fz (face centre), t (time), cx,cy,cz (the adjacent internal-cell value of U), `out` (the
// value, starting from the stored one). Throws std::runtime_error with the NVRTC compile log on a bad snippet, and
// refuses a field reduction by name. Compiled ONCE; launch each step.
CodedBcKernel compileCodedVectorBc(
    const std::string& name,
    const std::string& body,
    const CodedBcExtras& extras = CodedBcExtras());

// Launch a compiled vector coded BC over `count` faces starting at flat boundary index `offset`, updating refX/refY/refZ
// (the boundary refValue components, each face starting from its stored value) from CfX/Y/Z (flat boundary face
// centres), the adjacent-cell U (Ux/Uy/Uz indexed by faceCell), the time t and the time step deltaT. All buffers are
// device-resident; no host transfer. No-op if !k.valid().
void launchCodedVectorBc(
    const CodedBcKernel& k,
    int offset,
    int count,
    scalar t,
    scalar deltaT,
    const DeviceBuffer<scalar>& CfX,
    const DeviceBuffer<scalar>& CfY,
    const DeviceBuffer<scalar>& CfZ,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<label>& faceCell,
    DeviceBuffer<scalar>& refX,
    DeviceBuffer<scalar>& refY,
    DeviceBuffer<scalar>& refZ);

// Compile `body` into a SCALAR-field boundary kernel `bc_<name>` (for p / k / omega / epsilon / nuTilda), with the same
// context as the vector form; brae's own names are fx,fy,fz, t, cc (the adjacent internal-cell value of THIS field)
// and `out` (a double).
CodedBcKernel compileCodedScalarBc(
    const std::string& name,
    const std::string& body,
    const CodedBcExtras& extras = CodedBcExtras());

// Launch a compiled scalar coded BC over `count` faces from flat boundary index `offset`, updating `ref` (the scalar
// boundary refValue) from CfX/Y/Z, the adjacent-cell own-field value fld[faceCell], t and deltaT. Device-resident.
void launchCodedScalarBc(
    const CodedBcKernel& k,
    int offset,
    int count,
    scalar t,
    scalar deltaT,
    const DeviceBuffer<scalar>& CfX,
    const DeviceBuffer<scalar>& CfY,
    const DeviceBuffer<scalar>& CfZ,
    const DeviceBuffer<scalar>& fld,
    const DeviceBuffer<label>& faceCell,
    DeviceBuffer<scalar>& ref);

// codedMixed (Robin): the context adds this->refValue(), this->refGrad() and this->valueFraction(), references to the
// face's stored state (brae's own names: `out` is refValue, `vf` valueFraction). The kernel updates the boundary
// refValue, refGrad AND valueFraction; the device mixed assembly blends
// value = vf*refValue + (1-vf)*(internal + refGrad/deltaCoeffs).
CodedBcKernel compileCodedMixedVectorBc(
    const std::string& name,
    const std::string& body,
    const CodedBcExtras& extras = CodedBcExtras());
CodedBcKernel compileCodedMixedScalarBc(
    const std::string& name,
    const std::string& body,
    const CodedBcExtras& extras = CodedBcExtras());

void launchCodedMixedVectorBc(
    const CodedBcKernel& k,
    int offset,
    int count,
    scalar t,
    scalar deltaT,
    const DeviceBuffer<scalar>& CfX,
    const DeviceBuffer<scalar>& CfY,
    const DeviceBuffer<scalar>& CfZ,
    const DeviceBuffer<scalar>& Ux,
    const DeviceBuffer<scalar>& Uy,
    const DeviceBuffer<scalar>& Uz,
    const DeviceBuffer<label>& faceCell,
    DeviceBuffer<scalar>& refX,
    DeviceBuffer<scalar>& refY,
    DeviceBuffer<scalar>& refZ,
    DeviceBuffer<scalar>& rgX,
    DeviceBuffer<scalar>& rgY,
    DeviceBuffer<scalar>& rgZ,
    DeviceBuffer<scalar>& vfX,
    DeviceBuffer<scalar>& vfY,
    DeviceBuffer<scalar>& vfZ);

void launchCodedMixedScalarBc(
    const CodedBcKernel& k,
    int offset,
    int count,
    scalar t,
    scalar deltaT,
    const DeviceBuffer<scalar>& CfX,
    const DeviceBuffer<scalar>& CfY,
    const DeviceBuffer<scalar>& CfZ,
    const DeviceBuffer<scalar>& fld,
    const DeviceBuffer<label>& faceCell,
    DeviceBuffer<scalar>& ref,
    DeviceBuffer<scalar>& rg,
    DeviceBuffer<scalar>& vfrac);

} // namespace brae
