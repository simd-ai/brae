// kLowReWallFunction's and nutkRoughWallFunction's per-face kernels
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
// kLowReWallFunction's updateCoeffs on each of its faces (kLowReWallFunctionFvPatchScalarField.C:156-192, kLowReWallValue):
// k's patch value from the face cell's k, y and nu_w, written where the fixedValue's value lives (refValue) and, when the
// closure reads stored patch values for its gradients, there too (kEqn's gradients read the new value)
__global__
void kLowReWallKernel(
    int n,
    const label* __restrict__ face,
    const KLowReWallCase* __restrict__ co,
    const scalar* __restrict__ y,
    const label* __restrict__ faceCell,
    const scalar* __restrict__ k,
    scalar nu,
    const scalar* __restrict__ nuBnd,
    scalar* __restrict__ refValue,
    scalar* __restrict__ stored)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label f = face[i];
    const scalar nuw = nuBnd ? nuBnd[f] : nu;
    const scalar kw = kLowReWallValue(co[i], k[faceCell[f]], y[i], nuw);
    refValue[f] = kw;
    if (stored)
    {
        stored[f] = kw;
    }
}

// nutkRoughWallValue on each nutkRoughWallFunction face (applyNutkRoughWall): k in the face's cell, the face's y and nu_w,
// and the patch's previous nut
__global__
void nutkRoughWallKernel(
    int n,
    const label* __restrict__ face,
    const NutkRoughFaceCase* __restrict__ co,
    const scalar* __restrict__ y,
    const label* __restrict__ faceCell,
    const scalar* __restrict__ k,
    scalar nu,
    const scalar* __restrict__ nuBnd,
    const scalar* __restrict__ prev,
    scalar* __restrict__ nutBnd)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const label f = face[i];
    const NutkRoughFaceCase c = co[i];
    const scalar nuw = nuBnd ? nuBnd[f] : nu;
    nutBnd[f] = nutkRoughWallValue(c.Cmu25, k[faceCell[f]], y[f], nuw, prev[f], c.Ks, c.Cs, c.kappa, c.E);
}
