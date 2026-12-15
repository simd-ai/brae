// NVRTC device-coded-BC implementation: compile a per-face CUDA snippet to a kernel at runtime (nvrtc -> PTX), load it
// with the CUDA driver API (cuModuleLoadData / cuModuleGetFunction), and launch it over the coded patch's boundary faces
// each step. Vector (U) and scalar (p/k/omega/...) variants share the compile+load path. See device_coded_bc.cuh.
#include "device_coded_bc.cuh"
#include <cuda_runtime.h>
#include <cuda.h>          // driver API: CUmodule/CUfunction, cuModuleLoadData, cuLaunchKernel
#include <nvrtc.h>         // runtime CUDA compiler
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

namespace {
inline void nvrtcCheck(nvrtcResult r, const char* what)
{
    if (r != NVRTC_SUCCESS) throw std::runtime_error(std::string("NVRTC ") + what + ": " + nvrtcGetErrorString(r));
}
inline void cuCheck(CUresult r, const char* what)
{
    if (r != CUDA_SUCCESS)
    {
        const char* msg = nullptr;
        cuGetErrorString(r, &msg);
        throw std::runtime_error(std::string("CUDA driver ") + what + ": " + (msg ? msg : "?"));
    }
}
constexpr int TPB = 256;
inline int nBlocks(int n) { return (n + TPB - 1) / TPB; }

// NVRTC-compile `src` to PTX for the running GPU's virtual arch, load it via the driver API, and fetch kernel `fn`.
// `typeName` is the condition the snippet came from (codedFixedValue or codedMixed), for the compile error: it said
// codedFixedValue for every coded condition before.
CodedBcKernel compileSource(
    const std::string& src,
    const std::string& fn,
    const std::string& name,
    const char* typeName)
{
    nvrtcProgram prog;
    nvrtcCheck(nvrtcCreateProgram(&prog, src.c_str(), "coded_bc.cu", 0, nullptr, nullptr), "createProgram");
    int dev = 0;
    cudaGetDevice(&dev);
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const std::string arch = "--gpu-architecture=compute_" + std::to_string(major) + std::to_string(minor);
    const char* opts[] = { arch.c_str(), "--std=c++17" };
    const nvrtcResult crc = nvrtcCompileProgram(prog, 2, opts);
    if (crc != NVRTC_SUCCESS)
    {
        std::size_t logSize = 0;
        nvrtcGetProgramLogSize(prog, &logSize);
        std::string log(logSize, '\0');
        nvrtcGetProgramLog(prog, log.data());
        nvrtcDestroyProgram(&prog);
        throw std::runtime_error(std::string("brae ") + typeName + " '" + name + "' failed to compile (NVRTC). brae "
                                 "compiles the snippet against a per-face shim of OpenFOAM's API (device_coded_bc.cu); "
                                 "a name the shim does not carry is refused here:\n" + log);
    }
    std::size_t ptxSize = 0;
    nvrtcCheck(nvrtcGetPTXSize(prog, &ptxSize), "getPTXSize");
    std::vector<char> ptx(ptxSize);
    nvrtcCheck(nvrtcGetPTX(prog, ptx.data()), "getPTX");
    nvrtcDestroyProgram(&prog);

    cuCheck(cuInit(0), "cuInit");
    cudaFree(nullptr);                                   // force the runtime primary context to exist
    CUmodule mod = nullptr;
    cuCheck(cuModuleLoadData(&mod, ptx.data()), "moduleLoadData");
    CUfunction func = nullptr;
    cuCheck(cuModuleGetFunction(&func, mod, fn.c_str()), "moduleGetFunction");

    CodedBcKernel k;
    k.module = mod;
    k.func = func;
    k.name = name;
    return k;
}

const char* VEC3_PREAMBLE =
    // ------------------------------------------------------------------------------------------
    // OpenFOAM Field-API compatibility, beside brae's own per-face names (fx, fy, fz, cx, cy, cz, cc,
    // t, out, vf), which several cases already use and which are unchanged.
    //
    // OF snippets are written against whole-field types:
    //     const vector axis(1, 0, 0);
    //     vectorField v(2.0*this->patch().Cf() ^ axis);
    //     v.replace(vector::X, 1.0);
    //     operator==(v);
    // (simpleFoam/pipeCyclic). That is a different programming model from `out.x = ...`, not a
    // missing symbol -- which is why the snippet failed to compile at all.
    //
    // WHY A PER-FACE PROXY IS EXACT HERE, not an approximation: every operator in that expression is
    // ELEMENT-WISE (scale, cross product, component replace, assign). A field expression built only
    // from element-wise operators evaluated face-by-face is identical to evaluating it on the whole
    // field. So `vectorField` is a typedef of the per-face vector.
    //
    // THE LIMIT, and it is a real one: anything with a REDUCTION (gSum, average, max over the patch)
    // is NOT element-wise and would silently give the per-face value instead of the field value.
    // Those are refused by name at parse time rather than compiled -- see rejectFieldReductions().
    "struct ofVec {\n"
    "  double x, y, z;\n"
    "  __device__ ofVec() : x(0), y(0), z(0) {}\n"
    "  __device__ ofVec(double a, double b, double c) : x(a), y(b), z(c) {}\n"
    "  __device__ void replace(int c, double v) { if (c==0) x=v; else if (c==1) y=v; else z=v; }\n"
    "  __device__ double component(int c) const { return c==0?x:(c==1?y:z); }\n"
    "  static const int X = 0, Y = 1, Z = 2;\n"
    "};\n"
    // brae's own name for the per-face vector, and its maker: the same type, so a snippet's `out` and the
    // OpenFOAM accessors below can name one storage
    "typedef ofVec vec3;\n"
    "__device__ inline ofVec make3(double a, double b, double c){ return ofVec(a, b, c); }\n"
    "typedef ofVec vector;\n"
    "typedef ofVec vectorField;\n"      // per-face proxy: exact for element-wise expressions
    "typedef double scalar;\n"
    "typedef double scalarField;\n"
    "__device__ inline ofVec operator^(const ofVec& a, const ofVec& b){\n"
    "  return ofVec(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x); }\n"
    "__device__ inline ofVec operator*(double s, const ofVec& a){ return ofVec(s*a.x, s*a.y, s*a.z); }\n"
    "__device__ inline ofVec operator*(const ofVec& a, double s){ return ofVec(s*a.x, s*a.y, s*a.z); }\n"
    "__device__ inline ofVec operator+(const ofVec& a, const ofVec& b){ return ofVec(a.x+b.x, a.y+b.y, a.z+b.z); }\n"
    "__device__ inline ofVec operator-(const ofVec& a, const ofVec& b){ return ofVec(a.x-b.x, a.y-b.y, a.z-b.z); }\n"
    "__device__ inline double operator&(const ofVec& a, const ofVec& b){ return a.x*b.x + a.y*b.y + a.z*b.z; }\n"
    "__device__ inline double mag(const ofVec& a){ return sqrt(a.x*a.x + a.y*a.y + a.z*a.z); }\n"
    "struct ofPatch {\n"
    "  double cfx, cfy, cfz;\n"
    "  __device__ ofVec Cf() const { return ofVec(cfx, cfy, cfz); }\n"
    "};\n"
    // OpenFOAM's `Zero` (Foam::zero), which a snippet assigns to a refGrad() or a value: a member of every
    // context below, converting to the vector and the scalar alike
    "struct ofZero {\n"
    "  __device__ operator ofVec() const { return ofVec(0, 0, 0); }\n"
    "  __device__ operator double() const { return 0; }\n"
    "};\n"
    // this->db().time(): the run's Time at the update. value() is Time::value(); deltaTValue() is
    // Time::deltaTValue(); timeOutputValue() is Time::timeToUserTime(value()), the value itself under
    // Time's default (TimeState.C, timeToUserTime: `return t` unless a userTime is selected)
    "struct ofTime {\n"
    "  double t_, dt_;\n"
    "  __device__ double value() const { return t_; }\n"
    "  __device__ double timeOutputValue() const { return t_; }\n"
    "  __device__ double deltaTValue() const { return dt_; }\n"
    "};\n"
    "struct ofDb {\n"
    "  ofTime time_;\n"
    "  __device__ const ofTime& time() const { return time_; }\n"
    "};\n";

// The context members every snippet sees, before the type's own: brae's per-face names, and OpenFOAM's
// this->patch(), this->db() and Zero. `T` is the field's per-face type, `pif_` the face cell's value
// (patchInternalField()).
std::string commonContext(const char* T)
{
    return std::string(
        "  double fx, fy, fz, t;\n"
        "  ofPatch p_;\n"
        "  ofDb db_;\n"
        "  ofZero Zero;\n"
        "  __device__ const ofPatch& patch() const { return p_; }\n"
        "  __device__ const ofDb& db() const { return db_; }\n")
        + "  " + T + " pif_;\n"
        + "  __device__ " + T + " patchInternalField() const { return pif_; }\n";
}

// The kernel's per-face set-up of commonContext's members
const char* COMMON_SETUP =
    "    const double fx = CfX[g], fy = CfY[g], fz = CfZ[g];\n"
    "    const int ic = faceCell[g];\n"
    "    Ctx ctx;\n"
    "    ctx.fx = fx;\n"
    "    ctx.fy = fy;\n"
    "    ctx.fz = fz;\n"
    "    ctx.t = t;\n"
    "    ctx.p_.cfx = fx;\n"
    "    ctx.p_.cfy = fy;\n"
    "    ctx.p_.cfz = fz;\n"
    "    ctx.db_.time_.t_ = t;\n"
    "    ctx.db_.time_.dt_ = deltaT;\n";
} // namespace

// A per-face proxy is exact for ELEMENT-WISE field expressions and wrong for REDUCTIONS: gSum over a
// patch is one number for the whole patch, and evaluating it face-by-face silently yields the local
// value instead. That is precisely the "plausible wrong answer" this project keeps refusing, so these
// are rejected by name rather than compiled into something that looks like it worked. Every coded
// kernel below calls it: before, only codedFixedValue's vector form did.
static void rejectFieldReductions(const std::string& name, const std::string& body)
{
    static const char* kReductions[] = {
        "gSum", "gMax", "gMin", "gAverage", "sum(", "average(", "max(", "min(", "returnReduce"
    };
    for (const char* r : kReductions)
        if (body.find(r) != std::string::npos)
            throw std::runtime_error(
                std::string("brae coded BC '") + name + "': '" + r + "' is a field REDUCTION. brae "
                "evaluates coded snippets per face, which is exact for element-wise expressions but "
                "would give the local value instead of the patch value here. Refused rather than run.");
}

// codedFixedValue. OpenFOAM's redirected fixedValue field is built ONCE, from the condition's value
// (codedFixedValueFvPatchField.C:233-274, redirectPatchField: writeValueEntry then New), and every
// updateCoeffs runs the snippet on it and copies its value back (:278-296). A snippet that does not
// assign the value keeps the stored one, so each face starts from its stored value (refX..refZ as the
// last update left them), not from zero. The body runs in its own block inside a member function: OF
// snippets say `this->patch().Cf()` and `operator==(v)`, which need a `this`, and a snippet's own local
// named `out` shadows the per-face name rather than colliding with it.
CodedBcKernel compileCodedVectorBc(const std::string& name, const std::string& body)
{
    rejectFieldReductions(name, body);
    const std::string fn = "bc_" + name;
    const std::string src = std::string(VEC3_PREAMBLE) +
        "struct Ctx {\n"
        + commonContext("ofVec") +
        "  double cx, cy, cz;\n"
        "  ofVec* outp;\n"
        "  __device__ void operator==(const ofVec& v) { *outp = v; }\n"
        "  __device__ void run(ofVec& out);\n"
        "};\n"
        "__device__ void Ctx::run(ofVec& out) {\n"
        "  (void)fx;(void)fy;(void)fz;(void)cx;(void)cy;(void)cz;(void)t;(void)out;\n"
        "  {\n"
        + body + "\n"
        "  }\n"
        "}\n"
        "extern \"C\" __global__ void " + fn + "(\n"
        "    int n,\n"
        "    int offset,\n"
        "    const double* CfX,\n"
        "    const double* CfY,\n"
        "    const double* CfZ,\n"
        "    double t,\n"
        "    double deltaT,\n"
        "    const double* Ux,\n"
        "    const double* Uy,\n"
        "    const double* Uz,\n"
        "    const int* faceCell,\n"
        "    double* refX,\n"
        "    double* refY,\n"
        "    double* refZ)\n"
        "{\n"
        "    int tid = blockIdx.x*blockDim.x + threadIdx.x;\n"
        "    if (tid >= n) return;\n"
        "    int g = offset + tid;\n"
        + COMMON_SETUP +
        "    ctx.cx = Ux[ic];\n"
        "    ctx.cy = Uy[ic];\n"
        "    ctx.cz = Uz[ic];\n"
        "    ctx.pif_ = ofVec(Ux[ic], Uy[ic], Uz[ic]);\n"
        "    ofVec out(refX[g], refY[g], refZ[g]);\n"
        "    ctx.outp = &out;\n"
        "    ctx.run(out);\n"
        "    refX[g] = out.x;\n"
        "    refY[g] = out.y;\n"
        "    refZ[g] = out.z;\n"
        "}\n";
    return compileSource(src, fn, name, "codedFixedValue");
}

CodedBcKernel compileCodedScalarBc(const std::string& name, const std::string& body)
{
    rejectFieldReductions(name, body);
    const std::string fn = "bc_" + name;
    const std::string src = std::string(VEC3_PREAMBLE) +
        "struct Ctx {\n"
        + commonContext("double") +
        "  double cc;\n"
        "  double* outp;\n"
        "  __device__ void operator==(const double& v) { *outp = v; }\n"
        "  __device__ void run(double& out);\n"
        "};\n"
        "__device__ void Ctx::run(double& out) {\n"
        "  (void)fx;(void)fy;(void)fz;(void)cc;(void)t;(void)out;\n"
        "  {\n"
        + body + "\n"
        "  }\n"
        "}\n"
        "extern \"C\" __global__ void " + fn + "(\n"
        "    int n,\n"
        "    int offset,\n"
        "    const double* CfX,\n"
        "    const double* CfY,\n"
        "    const double* CfZ,\n"
        "    double t,\n"
        "    double deltaT,\n"
        "    const double* fld,\n"
        "    const int* faceCell,\n"
        "    double* ref)\n"
        "{\n"
        "    int tid = blockIdx.x*blockDim.x + threadIdx.x;\n"
        "    if (tid >= n) return;\n"
        "    int g = offset + tid;\n"
        + COMMON_SETUP +
        "    ctx.cc = fld[ic];\n"                // adjacent internal-cell value of THIS field
        "    ctx.pif_ = fld[ic];\n"
        "    double out = ref[g];\n"
        "    ctx.outp = &out;\n"
        "    ctx.run(out);\n"
        "    ref[g] = out;\n"
        "}\n";
    return compileSource(src, fn, name, "codedFixedValue");
}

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
    DeviceBuffer<scalar>& refZ)
{
    if (!k.valid() || count <= 0) return;
    int n = count, off = offset;
    scalar tt = t;
    scalar dt = deltaT;
    const scalar* cfx = CfX.data();
    const scalar* cfy = CfY.data();
    const scalar* cfz = CfZ.data();
    const scalar* ux = Ux.data();
    const scalar* uy = Uy.data();
    const scalar* uz = Uz.data();
    const label*  fc = faceCell.data();
    scalar* rx = refX.data();
    scalar* ry = refY.data();
    scalar* rz = refZ.data();
    void* args[] = { &n, &off, &cfx, &cfy, &cfz, &tt, &dt, &ux, &uy, &uz, &fc, &rx, &ry, &rz };
    cuCheck(cuLaunchKernel(static_cast<CUfunction>(k.func),
                           nBlocks(count), 1, 1, TPB, 1, 1, 0, CU_STREAM_PER_THREAD, args, nullptr),
            "launchKernel");
}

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
    DeviceBuffer<scalar>& ref)
{
    if (!k.valid() || count <= 0) return;
    int n = count, off = offset;
    scalar tt = t;
    scalar dt = deltaT;
    const scalar* cfx = CfX.data();
    const scalar* cfy = CfY.data();
    const scalar* cfz = CfZ.data();
    const scalar* f = fld.data();
    const label*  fc = faceCell.data();
    scalar* r = ref.data();
    void* args[] = { &n, &off, &cfx, &cfy, &cfz, &tt, &dt, &f, &fc, &r };
    cuCheck(cuLaunchKernel(static_cast<CUfunction>(k.func),
                           nBlocks(count), 1, 1, TPB, 1, 1, 0, CU_STREAM_PER_THREAD, args, nullptr),
            "launchKernel");
}

// codedMixed. OpenFOAM's redirected mixed field is built ONCE from the condition's refValue, refGradient and
// valueFraction (codedMixedFvPatchField.C:221-268, redirectPatchField: the parent's write() then New), every
// updateCoeffs runs the snippet on it (mixedFvPatchFieldTemplate.C:188-207) and copies the three back
// (codedMixedFvPatchField.C:282-290). So each face starts from the three as the last update left them, and a
// snippet that sets only some keeps the others: refValue(), refGrad() and valueFraction() are references to
// that per-face state, and the kernel writes all three back. refGrad is written too: the device's mixed value
// and coefficients carry it, (1 - vf)(cell + refGrad/deltaCoeffs) + vf refValue (bcValueKernel type 5,
// device_boundary_assembly.cu), as mixedFvPatchField.C:232-311 does.
// brae's own names stay: `out` is refValue's storage and `vf` valueFraction's (they defaulted to 0 and 1 at every
// update before, which no OpenFOAM snippet can see). The body runs in its own block, so a snippet's local `out` or
// `vf` shadows them.
CodedBcKernel compileCodedMixedVectorBc(const std::string& name, const std::string& body)
{
    rejectFieldReductions(name, body);
    const std::string fn = "bc_" + name;
    const std::string src = std::string(VEC3_PREAMBLE) +
        "struct Ctx {\n"
        + commonContext("ofVec") +
        "  double cx, cy, cz;\n"
        "  ofVec rv_, rg_;\n"
        "  double vf_;\n"
        "  __device__ ofVec& refValue() { return rv_; }\n"
        "  __device__ ofVec& refGrad() { return rg_; }\n"
        "  __device__ double& valueFraction() { return vf_; }\n"
        "  __device__ void run(ofVec& out, double& vf);\n"
        "};\n"
        "__device__ void Ctx::run(ofVec& out, double& vf) {\n"
        "  (void)fx;(void)fy;(void)fz;(void)cx;(void)cy;(void)cz;(void)t;(void)out;(void)vf;\n"
        "  {\n"
        + body + "\n"
        "  }\n"
        "}\n"
        "extern \"C\" __global__ void " + fn + "(\n"
        "    int n,\n"
        "    int offset,\n"
        "    const double* CfX,\n"
        "    const double* CfY,\n"
        "    const double* CfZ,\n"
        "    double t,\n"
        "    double deltaT,\n"
        "    const double* Ux,\n"
        "    const double* Uy,\n"
        "    const double* Uz,\n"
        "    const int* faceCell,\n"
        "    double* refX,\n"
        "    double* refY,\n"
        "    double* refZ,\n"
        "    double* rgX,\n"
        "    double* rgY,\n"
        "    double* rgZ,\n"
        "    double* vfX,\n"
        "    double* vfY,\n"
        "    double* vfZ)\n"
        "{\n"
        "    int tid = blockIdx.x*blockDim.x + threadIdx.x;\n"
        "    if (tid >= n) return;\n"
        "    int g = offset + tid;\n"
        + COMMON_SETUP +
        "    ctx.cx = Ux[ic];\n"
        "    ctx.cy = Uy[ic];\n"
        "    ctx.cz = Uz[ic];\n"
        "    ctx.pif_ = ofVec(Ux[ic], Uy[ic], Uz[ic]);\n"
        "    ctx.rv_ = ofVec(refX[g], refY[g], refZ[g]);\n"
        "    ctx.rg_ = ofVec(rgX[g], rgY[g], rgZ[g]);\n"
        "    ctx.vf_ = vfX[g];\n"
        "    ctx.run(ctx.rv_, ctx.vf_);\n"
        "    refX[g] = ctx.rv_.x;\n"
        "    refY[g] = ctx.rv_.y;\n"
        "    refZ[g] = ctx.rv_.z;\n"
        "    rgX[g] = ctx.rg_.x;\n"
        "    rgY[g] = ctx.rg_.y;\n"
        "    rgZ[g] = ctx.rg_.z;\n"
        "    vfX[g] = ctx.vf_;\n"
        "    vfY[g] = ctx.vf_;\n"
        "    vfZ[g] = ctx.vf_;\n"
        "}\n";
    return compileSource(src, fn, name, "codedMixed");
}

CodedBcKernel compileCodedMixedScalarBc(const std::string& name, const std::string& body)
{
    rejectFieldReductions(name, body);
    const std::string fn = "bc_" + name;
    const std::string src = std::string(VEC3_PREAMBLE) +
        "struct Ctx {\n"
        + commonContext("double") +
        "  double cc;\n"
        "  double rv_, rg_, vf_;\n"
        "  __device__ double& refValue() { return rv_; }\n"
        "  __device__ double& refGrad() { return rg_; }\n"
        "  __device__ double& valueFraction() { return vf_; }\n"
        "  __device__ void run(double& out, double& vf);\n"
        "};\n"
        "__device__ void Ctx::run(double& out, double& vf) {\n"
        "  (void)fx;(void)fy;(void)fz;(void)cc;(void)t;(void)out;(void)vf;\n"
        "  {\n"
        + body + "\n"
        "  }\n"
        "}\n"
        "extern \"C\" __global__ void " + fn + "(\n"
        "    int n,\n"
        "    int offset,\n"
        "    const double* CfX,\n"
        "    const double* CfY,\n"
        "    const double* CfZ,\n"
        "    double t,\n"
        "    double deltaT,\n"
        "    const double* fld,\n"
        "    const int* faceCell,\n"
        "    double* ref,\n"
        "    double* rg,\n"
        "    double* vfrac)\n"
        "{\n"
        "    int tid = blockIdx.x*blockDim.x + threadIdx.x;\n"
        "    if (tid >= n) return;\n"
        "    int g = offset + tid;\n"
        + COMMON_SETUP +
        "    ctx.cc = fld[ic];\n"
        "    ctx.pif_ = fld[ic];\n"
        "    ctx.rv_ = ref[g];\n"
        "    ctx.rg_ = rg[g];\n"
        "    ctx.vf_ = vfrac[g];\n"
        "    ctx.run(ctx.rv_, ctx.vf_);\n"
        "    ref[g] = ctx.rv_;\n"
        "    rg[g] = ctx.rg_;\n"
        "    vfrac[g] = ctx.vf_;\n"
        "}\n";
    return compileSource(src, fn, name, "codedMixed");
}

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
    DeviceBuffer<scalar>& vfZ)
{
    if (!k.valid() || count <= 0) return;
    int n = count, off = offset;
    scalar tt = t;
    scalar dt = deltaT;
    const scalar* cfx = CfX.data();
    const scalar* cfy = CfY.data();
    const scalar* cfz = CfZ.data();
    const scalar* ux = Ux.data();
    const scalar* uy = Uy.data();
    const scalar* uz = Uz.data();
    const label* fc = faceCell.data();
    scalar* rx = refX.data();
    scalar* ry = refY.data();
    scalar* rz = refZ.data();
    scalar* gx = rgX.data();
    scalar* gy = rgY.data();
    scalar* gz = rgZ.data();
    scalar* vx = vfX.data();
    scalar* vy = vfY.data();
    scalar* vz = vfZ.data();
    void* args[] = { &n, &off, &cfx, &cfy, &cfz, &tt, &dt, &ux, &uy, &uz, &fc, &rx, &ry, &rz, &gx, &gy, &gz,
                     &vx, &vy, &vz };
    cuCheck(cuLaunchKernel(static_cast<CUfunction>(k.func),
                           nBlocks(count), 1, 1, TPB, 1, 1, 0, CU_STREAM_PER_THREAD, args, nullptr),
            "launchKernel");
}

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
    DeviceBuffer<scalar>& vfrac)
{
    if (!k.valid() || count <= 0) return;
    int n = count, off = offset;
    scalar tt = t;
    scalar dt = deltaT;
    const scalar* cfx = CfX.data();
    const scalar* cfy = CfY.data();
    const scalar* cfz = CfZ.data();
    const scalar* f = fld.data();
    const label* fc = faceCell.data();
    scalar* r = ref.data();
    scalar* gp = rg.data();
    scalar* v = vfrac.data();
    void* args[] = { &n, &off, &cfx, &cfy, &cfz, &tt, &dt, &f, &fc, &r, &gp, &v };
    cuCheck(cuLaunchKernel(static_cast<CUfunction>(k.func),
                           nBlocks(count), 1, 1, TPB, 1, 1, 0, CU_STREAM_PER_THREAD, args, nullptr),
            "launchKernel");
}

} // namespace brae
