#include "fvc.cuh"
#include <stdexcept>
#include <string>
#include "cellLimitedGrad_cpp.cuh"   // the field's own cellLimited coefficient on snGrad's correction gradient

namespace brae {
namespace fvc {

std::vector<vector> gaussGrad(
    const std::vector<scalar>& internal,
    const std::vector<std::vector<scalar>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w  = g.weights();
    const std::vector<vector>& Sf = g.Sf();

    std::vector<vector> grad(nC, vector{0, 0, 0});
    for (label f = 0; f < nIf; ++f)
    {
        const label o = own[f], n = nei[f];
        // OpenFOAM's linear interpolation, in ITS arithmetic: lambda*(P - N) + N
        // (surfaceInterpolationScheme.C:270, dotInterpolate). Not w*P + (1 - w)*N: on a face whose two
        // cells hold the same value OpenFOAM's form returns that value exactly and this one can miss by
        // an ulp -- and that ulp is the gradient of a uniform field, whose SIGN decides a TVD limiter at
        // a face where the field does not change (NVDTVD::r's 1000x guard). Measured on LES/nozzleFlow2D:
        // k is uniform 1e-11 across most of the mesh at step one, and limitedLinear chose upwind where
        // OpenFOAM chose central on thousands of faces, 2.3e-03 of k after one step.
        const scalar pf = w[f] * (internal[o] - internal[n]) + internal[n];
        const vector Sfssf = Sf[f] * pf;
        grad[o] += Sfssf;
        grad[n] = grad[n] - Sfssf;
    }
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        // An EMPTY patch contributes nothing: emptyFvPatch::size() is 0 (emptyFvPatch.H:79), so
        // gaussGrad::gradf's boundary loop never visits one. brae keeps those faces in its addressing
        // and skips them here, as div and the boundary gradient below already do. On an extruded mesh
        // their Sf_x and Sf_y are bitwise zero, so only the out-of-plane component ever saw them: as
        // the cancellation of two large opposite terms, which is round-off (item 36c).
        if (fp.type == "empty") continue;
        if (pi >= boundary.size()) continue;
        if (fp.coupled)
        {
            // a coupled face is interpolated from its two cells, whatever the patch array holds
            for (label i = 0; i < fp.size; ++i)
                grad[fp.faceCells[i]] += Sf[fp.start + i] * coupledLinear(fp, i, internal);
            continue;
        }
        for (label i = 0; i < fp.size && i < (label)boundary[pi].size(); ++i)
            grad[fp.faceCells[i]] += Sf[fp.start + i] * boundary[pi][i];
    }
    // Divided, as gaussGrad::gradf does (`gGrad.primitiveFieldRef() /= mesh.V()`) and as the other
    // overloads and the device kernel do. This one multiplied by a reciprocal, which is not the same
    // number in the last bit -- tests/test_empty_face_grad caught the two host overloads disagreeing.
    for (label c = 0; c < nC; ++c)
        grad[c] = grad[c] / g.V()[c];
    return grad;
}

std::vector<vector> gaussGrad(
    const GeometricField<scalar>& p,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w  = g.weights();
    const std::vector<vector>& Sf = g.Sf();

    std::vector<vector> grad(nC, vector{0, 0, 0});

    // Internal faces: linear interpolation to the face, +owner / -neighbour.
    for (label f = 0; f < nIf; ++f)
    {
        const label o = own[f], n = nei[f];
        const scalar pf = w[f] * (p.internal[o] - p.internal[n]) + p.internal[n];   // OpenFOAM's form, see above
        const vector Sfssf = Sf[f] * pf;
        grad[o] += Sfssf;
        grad[n] = grad[n] - Sfssf;
    }

    // Boundary faces: use the evaluated boundary face value.
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        if (fp.type == "empty") continue;   // emptyFvPatch::size() == 0: never in OpenFOAM's sum (item 36c)
        if (fp.coupled)
        {
            // from the two cells, plus whatever the patch field puts between them: a jump cyclic's
            // patchNeighbourField is the neighbour cell's value LESS the jump
            const std::vector<scalar> pnf = p.boundary[pi]->patchNeighbourField(p.internal);
            for (label i = 0; i < fp.size; ++i)
            {
                const scalar wf = fp.weights[i];
                grad[fp.faceCells[i]] += Sf[fp.start + i] * (wf*p.internal[fp.faceCells[i]] + (scalar(1) - wf)*pnf[i]);
            }
            continue;
        }
        const std::vector<scalar>& pv = p.boundary[pi]->value();
        for (label i = 0; i < fp.size; ++i)
            grad[fp.faceCells[i]] += Sf[fp.start + i] * pv[i];
    }

    for (label c = 0; c < nC; ++c)
        grad[c] = grad[c] / g.V()[c];
    return grad;
}

// OpenFOAM leastSquaresGrad.C + leastSquaresVectors.C, transcribed. The fit vectors are geometry only
// and are rebuilt per call: this runs once per limiter per equation per outer iteration, and caching
// them would be a second copy of the mesh to keep coherent. Measure before changing that.
namespace {

// fvPatch::delta() for an UNCOUPLED patch: `nHat*(nHat & (Cf() - Cn()))` (fvPatch.C) -- the component of
// the cell-to-face vector along the face normal, with the tangential part projected out. One helper so
// the dd accumulation and both gradients' boundary fit vectors cannot use different deltas.
inline vector lsBoundaryDelta(const FvPatch& fp, label i, const vector& Cc)
{
    const vector& nH = fp.nf[i];
    const vector raw = fp.Cf[i] - Cc;
    return dot(nH, raw) * nH;
}

// The inverse of the least-squares dd tensor per cell (leastSquaresVectors.C:70-118), built once and
// shared by the scalar and the vector gradient so the two cannot drift. safeInv is what makes a 2-D mesh
// -- an emptyFvPatch of size 0 leaves dd singular in the empty direction -- invertible as OpenFOAM's
// SymmTensor::safeInv does (SymmTensorI.H:368-421).
// OVER THE WHOLE MESH (`at` null) OR OVER A SUBSET'S FACES AND CELLS (GradSubset, fvc.cuh): one body in the
// source, so the subset's tensors are not a second transcription (what holds them to the whole mesh's bits is
// said there). `dd` and `invDd` are the caller's -- fresh for the whole mesh, kept between calls for a subset,
// whose listed entries alone are cleared here.
void leastSquaresInvDdInto(
    std::vector<symmTensor>& dd,
    std::vector<symmTensor>& invDd,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    const GradSubset* at)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>&  own   = m.owner();
    const std::vector<label>&  nei   = m.neighbour();
    const std::vector<scalar>& w     = g.weights();
    const std::vector<scalar>& magSf = g.magSf();
    const std::vector<vector>& C     = g.C();
    const label nCells = at ? static_cast<label>(at->cells.size()) : nC;
    const label nFaces = at ? static_cast<label>(at->faces.size()) : nIf;
    // A COUPLED patch is folded in below, with the coupled weight and the patch's own delta, where it
    // used to be refused outright. A ROTATIONAL pair would need the neighbour value transformed into
    // this side's frame before the fit reads it; attachCyclicCoupling refuses one by name already, so
    // no patch that reaches here carries a transform.
    if (dd.size() != static_cast<std::size_t>(nC) || invDd.size() != static_cast<std::size_t>(nC))
    {
        dd.assign(static_cast<std::size_t>(nC), symmTensor{0, 0, 0, 0, 0, 0});
        invDd.assign(static_cast<std::size_t>(nC), symmTensor{0, 0, 0, 0, 0, 0});
    }
    else
    {
        for (label k = 0; k < nCells; ++k)
        {
            dd[at ? at->cells[static_cast<std::size_t>(k)] : k] = symmTensor{0, 0, 0, 0, 0, 0};
        }
    }
    for (label k = 0; k < nFaces; ++k)
    {
        const label f = at ? at->faces[static_cast<std::size_t>(k)] : k;
        const label o = own[f], n = nei[f];
        const vector d = C[n] - C[o];
        const symmTensor wdd = (magSf[f] / magSqr(d)) * sqr(d);
        dd[o] = dd[o] + (1.0 - w[f]) * wdd;
        dd[n] = dd[n] + w[f] * wdd;
    }
    // An emptyFvPatch has size 0 in OpenFOAM, so it contributes nothing here -- which is exactly what
    // leaves dd singular in the empty direction on a 2-D mesh, and why safeInv below is not optional.
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        if (fp.type == "empty") continue;
        for (label i = 0; i < fp.size; ++i)
        {
            const label c = fp.faceCells[i];
            // fvPatch::delta() on an uncoupled patch is the PATCH-NORMAL PROJECTION of Cf - Cn, not
            // Cf - Cn itself: `nHat*(nHat & (Cf() - Cn()))` (fvPatch.C). The two are the same vector
            // only where Cf - Cn is already normal to the face, which is every orthogonal blockMesh --
            // so validation/rhoSST could not tell them apart and this read Cf - C for both gradients.
            // On gasMixing/injectorPipe's snappyHexMesh mesh the boundary faces are skewed and it is
            // 5.8e-02 of OpenFOAM's own grad(p), with 90% of the squared error in 77 of 74650 cells,
            // every one of them touching a boundary patch.
            // ...and a COUPLED face takes the OWNER WEIGHT and fvPatch::delta() as it stands --
            // `((1 - w)*magSf/magSqr(d))*sqr(d)` (leastSquaresVectors.C:131-140) -- where an uncoupled
            // one takes the whole face. delta() across a pair is the cell-to-cell vector, not a
            // patch-normal projection, so lsBoundaryDelta is not the right d there.
            if (fp.coupled)
            {
                const vector d = fp.delta[static_cast<std::size_t>(i)];
                dd[c] = dd[c] + ((1.0 - fp.weights[static_cast<std::size_t>(i)])
                                 * (fp.magSf[i] / magSqr(d))) * sqr(d);
                continue;
            }
            const vector d = lsBoundaryDelta(fp, i, C[c]);
            dd[c] = dd[c] + (fp.magSf[i] / magSqr(d)) * sqr(d);
        }
    }
    for (label k = 0; k < nCells; ++k)
    {
        const label c = at ? at->cells[static_cast<std::size_t>(k)] : k;
        invDd[c] = safeInv(dd[c]);
    }
}

std::vector<symmTensor> leastSquaresInvDd(
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    std::vector<symmTensor> dd;
    std::vector<symmTensor> invDd;
    leastSquaresInvDdInto(dd, invDd, m, g, patches, nullptr);
    return invDd;
}

// The scalar gradient (leastSquaresGrad.C:60-110), with the fit vectors folded in at the face: over the whole
// mesh or over a subset, one body, as the tensor above. `grad` is the caller's, as `dd` is there.
void leastSquaresScalarInto(
    std::vector<vector>& grad,
    const std::vector<symmTensor>& invDd,
    const std::vector<scalar>& internal,
    const std::vector<std::vector<scalar>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    const GradSubset* at)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>&  own   = m.owner();
    const std::vector<label>&  nei   = m.neighbour();
    const std::vector<scalar>& w     = g.weights();
    const std::vector<scalar>& magSf = g.magSf();
    const std::vector<vector>& C     = g.C();
    const label nCells = at ? static_cast<label>(at->cells.size()) : nC;
    const label nFaces = at ? static_cast<label>(at->faces.size()) : nIf;
    if (grad.size() != static_cast<std::size_t>(nC))
    {
        grad.assign(static_cast<std::size_t>(nC), vector{0, 0, 0});
    }
    else
    {
        for (label k = 0; k < nCells; ++k)
        {
            grad[at ? at->cells[static_cast<std::size_t>(k)] : k] = vector{0, 0, 0};
        }
    }
    for (label k = 0; k < nFaces; ++k)
    {
        const label f = at ? at->faces[static_cast<std::size_t>(k)] : k;
        const label o = own[f], n = nei[f];
        const vector d = C[n] - C[o];
        const scalar magSfByMagSqrd = magSf[f] / magSqr(d);
        const vector pv =  (1.0 - w[f]) * magSfByMagSqrd * (invDd[o] & d);
        const vector nv = -w[f]         * magSfByMagSqrd * (invDd[n] & d);
        const scalar dvf = internal[n] - internal[o];
        grad[o] += pv * dvf;
        grad[n] = grad[n] - nv * dvf;
    }
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        if (fp.type == "empty") continue;
        const std::vector<scalar>& pv = boundary[pi];
        for (label i = 0; i < fp.size; ++i)
        {
            const label c = fp.faceCells[i];
            // the coupled half: the NEIGHBOUR CELL's value, with the coupled fit vector
            // (leastSquaresGrad.C:108-119). A scalar crosses the interface untransformed.
            if (fp.coupled)
            {
                const vector d = fp.delta[static_cast<std::size_t>(i)];
                const vector lsP = ((1.0 - fp.weights[static_cast<std::size_t>(i)])
                                    * (fp.magSf[i] / magSqr(d))) * (invDd[c] & d);
                grad[c] += lsP * (patchNeighbourValue(fp, i, internal) - internal[c]);
                continue;
            }
            const vector d = lsBoundaryDelta(fp, i, C[c]);   // fvPatch::delta(), patch-normal
            const vector lsP = (fp.magSf[i] / magSqr(d)) * (invDd[c] & d);
            grad[c] += lsP * (pv[i] - internal[c]);
        }
    }
    // NOT divided by the cell volume: the fit vectors already carry the normalisation. Dividing here --
    // the reflex from gaussGrad above -- is the easy mistake.
}

} // namespace

std::vector<vector> leastSquaresGrad(
    const std::vector<scalar>& internal,
    const std::vector<std::vector<scalar>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    // dd, the inverse-distance-weighted second-moment tensor (leastSquaresVectors.C:60-120)
    const std::vector<symmTensor> invDd = leastSquaresInvDd(m, g, patches);
    std::vector<vector> grad;
    leastSquaresScalarInto(grad, invDd, internal, boundary, m, g, patches, nullptr);
    return grad;
}

GradSubset gradSubset(
    const PrimitiveMesh& m,
    std::vector<label> cells)
{
    GradSubset at;
    at.cells = std::move(cells);
    const label nC = m.nCells();
    const label nIf = m.nInternalFaces();
    std::vector<char> listed(static_cast<std::size_t>(nC), 0);
    label last = -1;
    for (const label c : at.cells)
    {
        if (c <= last || c >= nC)
        {
            throw std::runtime_error("brae fvc::gradSubset: the cells are not ascending, each once, and the "
                                     "mesh's (cell " + std::to_string(c) + " after " + std::to_string(last)
                                     + ", of " + std::to_string(nC) + ").");
        }
        listed[static_cast<std::size_t>(c)] = 1;
        last = c;
    }
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    for (label f = 0; f < nIf; ++f)
    {
        if (listed[static_cast<std::size_t>(own[f])] || listed[static_cast<std::size_t>(nei[f])])
        {
            at.faces.push_back(f);
        }
    }
    return at;
}

void leastSquaresGradAt(
    const std::vector<scalar>& internal,
    const std::vector<std::vector<scalar>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    const GradSubset& at)
{
    leastSquaresInvDdInto(at.dd, at.invDd, m, g, patches, &at);
    leastSquaresScalarInto(at.grad, at.invDd, internal, boundary, m, g, patches, &at);
}

// The VECTOR form, for grad(U): the same fit vectors, and OpenFOAM's `lsGrad[own] += ownLs[facei]*deltaVsf`
// (leastSquaresGrad.C:94-97) with a vector deltaVsf is the OUTER product -- gradU_ij = d(U_j)/d(x_i), the
// packing gaussGrad's tensor carries. Not divided by the volume, as above.
std::vector<tensor> leastSquaresGrad(
    const std::vector<vector>& internal,
    const std::vector<std::vector<vector>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nC  = m.nCells();
    const label nIf = m.nInternalFaces();
    const std::vector<label>&  own   = m.owner();
    const std::vector<label>&  nei   = m.neighbour();
    const std::vector<scalar>& w     = g.weights();
    const std::vector<scalar>& magSf = g.magSf();
    const std::vector<vector>& C     = g.C();
    const std::vector<symmTensor> invDd = leastSquaresInvDd(m, g, patches);
    std::vector<tensor> grad(nC, tensor{0, 0, 0, 0, 0, 0, 0, 0, 0});
    for (label f = 0; f < nIf; ++f)
    {
        const label o = own[f], n = nei[f];
        const vector d = C[n] - C[o];
        const scalar magSfByMagSqrd = magSf[f] / magSqr(d);
        const vector pv =  (1.0 - w[f]) * magSfByMagSqrd * (invDd[o] & d);
        const vector nv = -w[f]         * magSfByMagSqrd * (invDd[n] & d);
        const vector dvf = internal[n] - internal[o];
        grad[o] += outer(pv, dvf);
        grad[n] = grad[n] - outer(nv, dvf);
    }
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        if (fp.type == "empty") continue;
        const std::vector<vector>& pv = boundary[pi];
        for (label i = 0; i < fp.size; ++i)
        {
            const label c = fp.faceCells[i];
            const vector d = lsBoundaryDelta(fp, i, C[c]);   // fvPatch::delta(), patch-normal
            const vector lsP = (fp.magSf[i] / magSqr(d)) * (invDd[c] & d);
            grad[c] += outer(lsP, pv[i] - internal[c]);
        }
    }
    return grad;
}

// The GeometricField forms, from each field's STORED patch values -- what OpenFOAM's calcGrad reads.
std::vector<tensor> leastSquaresGrad(
    const GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    std::vector<std::vector<vector>> ub(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi) ub[pi] = U.boundary[pi]->value();
    return leastSquaresGrad(U.internal, ub, m, g, patches);
}

std::vector<vector> leastSquaresGrad(
    const GeometricField<scalar>& p,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    std::vector<std::vector<scalar>> pb(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi) pb[pi] = p.boundary[pi]->value();
    return leastSquaresGrad(p.internal, pb, m, g, patches);
}

namespace {

// gaussGrad's body. With `at` the internal-face loop runs over the subset's faces (every internal face with a
// listed cell on either side, ascending) and the division over its cells, so a listed cell takes the terms the
// whole mesh's loop gives it, in the same order. The entries the loops write are cleared first; an unlisted cell
// beside the subset is left with a partial sum, which nothing reads.
void gaussGradInto(
    std::vector<tensor>& grad,
    const std::vector<vector>& internal,
    const std::vector<std::vector<vector>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    const GradSubset* at,
    const std::vector<std::vector<vector>>* coupledNbr = nullptr)
{
    const label nC = m.nCells(), nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w  = g.weights();
    const std::vector<vector>& Sf = g.Sf();
    const tensor zero{0,0,0,0,0,0,0,0,0};
    const label nF = at ? static_cast<label>(at->faces.size()) : nIf;

    if (at)
    {
        grad.resize(static_cast<std::size_t>(nC), zero);
        for (label k = 0; k < nF; ++k)
        {
            const label f = at->faces[k];
            grad[own[f]] = zero;
            grad[nei[f]] = zero;
        }
        for (const FvPatch& fp : patches)
            for (label i = 0; i < fp.size; ++i)
                grad[fp.faceCells[i]] = zero;
        for (const label c : at->cells)
            grad[c] = zero;
    }
    else
        grad.assign(static_cast<std::size_t>(nC), zero);
    for (label k = 0; k < nF; ++k)
    {
        const label f = at ? at->faces[k] : k;
        const vector Uf = w[f] * (internal[own[f]] - internal[nei[f]]) + internal[nei[f]];   // OpenFOAM's form
        const tensor SfUf = outer(Sf[f], Uf);
        grad[own[f]] += SfUf;
        grad[nei[f]] = grad[nei[f]] - SfUf;
    }
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        if (fp.type == "empty") continue;   // emptyFvPatch::size() == 0: never in OpenFOAM's sum (item 36c)
        if (fp.coupled && coupledNbr && !(*coupledNbr)[pi].empty())
        {
            // the field's own neighbour half (a jump cyclic's less its jump), in coupledLinear's form
            const std::vector<vector>& pnf = (*coupledNbr)[pi];
            for (label i = 0; i < fp.size; ++i)
            {
                const std::size_t k = static_cast<std::size_t>(i);
                const vector Uf = fp.weights[k]*internal[fp.faceCells[k]] + (scalar(1) - fp.weights[k])*pnf[k];
                grad[fp.faceCells[i]] += outer(Sf[fp.start + i], Uf);
            }
            continue;
        }
        if (fp.coupled)
        {
            for (label i = 0; i < fp.size; ++i)
                grad[fp.faceCells[i]] += outer(Sf[fp.start + i], coupledLinear(fp, i, internal));
            continue;
        }
        const std::vector<vector>& uv = boundary[pi];
        for (label i = 0; i < fp.size; ++i)
            grad[fp.faceCells[i]] += outer(Sf[fp.start + i], uv[i]);
    }
    if (at)
        for (const label c : at->cells)
            grad[c] = grad[c] / g.V()[c];
    else
        for (label c = 0; c < nC; ++c)
            grad[c] = grad[c] / g.V()[c];
}

} // namespace

std::vector<tensor> gaussGrad(
    const std::vector<vector>& internal,
    const std::vector<std::vector<vector>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    std::vector<tensor> grad;
    gaussGradInto(grad, internal, boundary, m, g, patches, nullptr);
    return grad;
}

void gaussGradAt(
    const std::vector<vector>& internal,
    const std::vector<std::vector<vector>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches,
    const GradSubset& at)
{
    gaussGradInto(at.gradU, internal, boundary, m, g, patches, &at);
}

// ...and the field form, which is the array form over the values the field currently holds.
std::vector<tensor> gaussGrad(
    const GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    std::vector<std::vector<vector>> bnd(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi) bnd[pi] = U.boundary[pi]->value();
    return gaussGrad(U.internal, bnd, m, g, patches);
}

std::vector<tensor> gaussGradCoupledJump(
    const GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    std::vector<std::vector<vector>> bnd(patches.size());
    std::vector<std::vector<vector>> nbr(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        bnd[pi] = U.boundary[pi]->value();
        if (patches[pi].coupled && U.boundary[pi]->coupledJump())
        {
            nbr[pi] = U.boundary[pi]->patchNeighbourField(U.internal);
        }
    }
    std::vector<tensor> grad;
    gaussGradInto(grad, U.internal, bnd, m, g, patches, nullptr, &nbr);
    return grad;
}

// Array form. HbyA in pEqn.H is not a GeometricField in the _cpp reference -- it is an internal field
// plus a boundary field that constrainHbyA has partly overwritten from U -- so the flux operator is
// expressed over plain arrays and the GeometricField overload delegates to it. One implementation, so the
// solver path and the field path cannot drift apart.
SurfaceScalarField flux(
    const std::vector<vector>& internal,
    const std::vector<std::vector<vector>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w  = g.weights();
    const std::vector<vector>& Sf = g.Sf();

    SurfaceScalarField phi;
    phi.internal.resize(nIf);
    for (label f = 0; f < nIf; ++f)
    {
        const vector Uf = w[f] * internal[own[f]] + (1.0 - w[f]) * internal[nei[f]];
        phi.internal[f] = dot(Uf, Sf[f]);
    }
    phi.boundary.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        phi.boundary[pi].resize(fp.size);
        // An empty patch has no faces in OpenFOAM (emptyFvPatch::size() == 0), so its flux does not
        // exist; brae keeps the faces in its addressing and stores ZERO there, so a consumer that does
        // not skip them adds nothing. It used to store U_c . Sf, which on an extruded mesh is U_z*Sf_z
        // -- round-off, but round-off that reached div, adjustPhi and the continuity error (item 36d).
        if (fp.type == "empty") continue;
        if (fp.coupled)
        {
            for (label i = 0; i < fp.size; ++i)
                phi.boundary[pi][i] = dot(coupledLinear(fp, i, internal), Sf[fp.start + i]);
            continue;
        }
        for (label i = 0; i < fp.size; ++i)
            phi.boundary[pi][i] = dot(boundary[pi][i], Sf[fp.start + i]);
    }
    return phi;
}

SurfaceScalarField flux(
    const GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    std::vector<std::vector<vector>> bnd(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi) bnd[pi] = U.boundary[pi]->value();
    return flux(U.internal, bnd, m, g, patches);
}

SurfaceScalarField rhoFlux(
    const std::vector<scalar>& rho,
    const GeometricField<vector>& U,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const SurfaceScalarField phiV = flux(U, m, g, patches);
    const SurfaceScalarField rhoF = interpolate(rho, m, g, patches);

    SurfaceScalarField phi;
    phi.internal.resize(phiV.internal.size());
    for (std::size_t f = 0; f < phiV.internal.size(); ++f)
    {
        phi.internal[f] = rhoF.internal[f] * phiV.internal[f];
    }
    phi.boundary.resize(phiV.boundary.size());
    for (std::size_t pi = 0; pi < phiV.boundary.size(); ++pi)
    {
        phi.boundary[pi].resize(phiV.boundary[pi].size());
        for (std::size_t i = 0; i < phiV.boundary[pi].size(); ++i)
        {
            phi.boundary[pi][i] = rhoF.boundary[pi][i] * phiV.boundary[pi][i];
        }
    }
    return phi;
}

SurfaceScalarField interpolate(
    const std::vector<scalar>& vol,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w  = g.weights();

    SurfaceScalarField sf;
    sf.internal.resize(nIf);
    for (label f = 0; f < nIf; ++f)
        sf.internal[f] = w[f] * vol[own[f]] + (1.0 - w[f]) * vol[nei[f]];
    sf.boundary.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        sf.boundary[pi].resize(patches[pi].size);
        if (patches[pi].coupled)
        {
            for (label i = 0; i < patches[pi].size; ++i)
                sf.boundary[pi][i] = coupledLinear(patches[pi], i, vol);
            continue;
        }
        for (label i = 0; i < patches[pi].size; ++i)
            sf.boundary[pi][i] = vol[patches[pi].faceCells[i]];
    }
    return sf;
}

SurfaceVectorField interpolate(
    const std::vector<vector>& cells,
    const std::vector<std::vector<vector>>& boundary,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w = g.weights();
    SurfaceVectorField out;
    out.internal.resize(static_cast<std::size_t>(nIf));
    for (label f = 0; f < nIf; ++f)
    {
        // surfaceInterpolationScheme::interpolate: w*vf[own] + (1 - w)*vf[nei], per component
        const vector& uo = cells[own[f]];
        const vector& un = cells[nei[f]];
        out.internal[f] = vector{
            w[f]*uo.x + (scalar(1) - w[f])*un.x,
            w[f]*uo.y + (scalar(1) - w[f])*un.y,
            w[f]*uo.z + (scalar(1) - w[f])*un.z};
    }
    out.boundary.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (patches[pi].coupled)
        {
            out.boundary[pi].resize(static_cast<std::size_t>(patches[pi].size));
            for (label i = 0; i < patches[pi].size; ++i)
                out.boundary[pi][static_cast<std::size_t>(i)] = coupledLinear(patches[pi], i, cells);
            continue;
        }
        out.boundary[pi] = pi < boundary.size()
            ? boundary[pi]
            : std::vector<vector>(static_cast<std::size_t>(patches[pi].size), vector{0, 0, 0});
    }
    return out;
}

std::vector<scalar> div(
    const SurfaceScalarField& phi,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    return div(phi, m, patches, g.V());
}

std::vector<scalar> div(
    const SurfaceScalarField& phi,
    const PrimitiveMesh& m,
    const std::vector<FvPatch>& patches,
    const std::vector<scalar>& Vsc)
{
    const label nC = m.nCells(), nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();

    std::vector<scalar> d(nC, 0.0);
    for (label f = 0; f < nIf; ++f)
    {
        d[own[f]] += phi.internal[f];
        d[nei[f]] -= phi.internal[f];
    }
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (patches[pi].type == "empty") continue;   // emptyFvPatch::size() == 0: never in OpenFOAM's sum (item 36d)
        for (label i = 0; i < patches[pi].size; ++i)
            d[patches[pi].faceCells[i]] += phi.boundary[pi][i];
    }
    for (label c = 0; c < nC; ++c)
        d[c] /= Vsc[c];
    return d;
}

namespace {

// OpenFOAM's transform(T, t) for a tensor: T & t & T^T
tensor transformTensor(
    const tensor& T,
    const tensor& t)
{
    tensor Tt{};
    const scalar A[3][3] = {{T.xx, T.xy, T.xz}, {T.yx, T.yy, T.yz}, {T.zx, T.zy, T.zz}};
    const scalar B[3][3] = {{t.xx, t.xy, t.xz}, {t.yx, t.yy, t.yz}, {t.zx, t.zy, t.zz}};
    scalar AB[3][3];
    scalar R[3][3];
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            AB[i][j] = A[i][0]*B[0][j] + A[i][1]*B[1][j] + A[i][2]*B[2][j];
        }
    }
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            R[i][j] = AB[i][0]*A[j][0] + AB[i][1]*A[j][1] + AB[i][2]*A[j][2];
        }
    }
    Tt = tensor{R[0][0], R[0][1], R[0][2], R[1][0], R[1][1], R[1][2], R[2][0], R[2][1], R[2][2]};
    return Tt;
}

// basicSymmetryFvPatchField::evaluate (basicSymmetryFvPatchField.C) and symmetryPlaneFvPatchField::
// evaluate, for a tensor: (iF + transform(I - 2.0*sqr(nHat), iF))/2.0 -- the value and its mirror image
// in the plane, averaged
tensor symmetryValue(
    const tensor& G,
    const vector& n)
{
    const tensor R{1 - 2.0*(n.x*n.x), 0 - 2.0*(n.x*n.y), 0 - 2.0*(n.x*n.z),
                   0 - 2.0*(n.y*n.x), 1 - 2.0*(n.y*n.y), 0 - 2.0*(n.y*n.z),
                   0 - 2.0*(n.z*n.x), 0 - 2.0*(n.z*n.y), 1 - 2.0*(n.z*n.z)};
    const tensor T = transformTensor(R, G);
    return tensor{(G.xx + T.xx)/2.0, (G.xy + T.xy)/2.0, (G.xz + T.xz)/2.0,
                  (G.yx + T.yx)/2.0, (G.yy + T.yy)/2.0, (G.yz + T.yz)/2.0,
                  (G.zx + T.zx)/2.0, (G.zy + T.zy)/2.0, (G.zz + T.zz)/2.0};
}

} // namespace

std::vector<std::vector<tensor>> gradUBoundary(
    const GeometricField<vector>& U,
    const std::vector<tensor>& gradUcell,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const std::vector<vector>& Sf    = g.Sf();
    const std::vector<scalar>& magSf = g.magSf();
    std::vector<std::vector<tensor>> gb(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        gb[pi].assign(fp.size, tensor{0,0,0,0,0,0,0,0,0});
        if (fp.type == "empty") continue;   // empty patches contribute nothing to fvc operations
        if (fp.coupled)
        {
            // gaussGrad::correctBoundaryConditions skips a coupled patch (gaussGrad.C, `if
            // (!vsf.boundaryField()[patchi].coupled())`): the gradient's own cyclic patch field is left
            // at what its evaluate() gives, the two cells' gradients interpolated
            for (label i = 0; i < fp.size; ++i)
            {
                gb[pi][i] = coupledLinear(fp, i, gradUcell);
            }
            continue;
        }
        // THE PATCH'S OWN snGrad(), as OF's gaussGrad::correctBoundaryConditions asks for it
        // (gaussGrad.C: `gGradbf[patchi] += n*(vsf.boundaryField()[patchi].snGrad() - (n & gGradbf))`).
        // This used to inline (U_b - U_c)*deltaCoeffs, which is the BASE class's formula and wrong on
        // every class that overrides it -- zeroGradient (exactly zero), fixedGradient (the prescribed
        // gradient) and the mixed family, whose snGrad uses the CURRENT valueFraction while value() still
        // carries the blend of the previous one. See fv_patch_field.cuh's snGrad for the measurement.
        const std::vector<vector> sn = U.boundary[pi]->snGrad(U.internal);
        // THE GRADIENT FIELD'S OWN PATCH VALUE, before the normal correction. gaussGrad builds grad(U)
        // with extrapolatedCalculated patches, but fvPatchField::New puts a constraint patch's own type
        // in their place (fvPatchFieldNew.C), and calcGrad ends in gGrad.correctBoundaryConditions()
        // (gaussGrad.C:106) -- so on a WEDGE the value is transform(faceT, cell gradient),
        // faceT & G & faceT^T, not the cell gradient itself. Measured on LES/nozzleFlow2D, where every
        // cell touches the two wedge planes: without the rotation HbyA was 2e-06 out in every cell and
        // 5.6e-06 in the axis corner at step two, against OpenFOAM's dumped HbyA.
        // symmetry and symmetryPlane take THEIR constraint type the same way: the value is the cell
        // gradient averaged with its mirror image, (G + R G R^T)/2 with R = I - 2 nn -- per face on a
        // `symmetry` (basicSymmetry, patch().nf()), with the patch's ONE normal on a `symmetryPlane`
        // (symmetryPlanePolyPatch::calcGeometry: the area-weighted sum of the face areas, normalised).
        // The normal correction below then replaces the normal row; what the mirror adds is the
        // tangential rows' NORMAL column, dU_n/dt, zeroed. Measured on RAS/damBreakLeakage, whose
        // cyclicACMI hands its closed area to two symmetry patches: HbyA 3% out beside the baffle on the
        // opening step without it, against OpenFOAM's dumped HbyA.
        const tensor* faceT = U.boundary[pi]->wedgeFaceT();
        const bool symmetry = (fp.type == "symmetry");
        const bool symmetryPlane = (fp.type == "symmetryPlane");
        vector planeN{0, 0, 0};
        if (symmetryPlane)
        {
            vector sumA{0, 0, 0};
            for (label i = 0; i < fp.size; ++i)
            {
                sumA = sumA + Sf[fp.start + i];
            }
            const scalar a = mag(sumA);
            planeN = (a > scalar(1.0e-150)) ? sumA/a : vector{0, 0, 0};
        }
        for (label i = 0; i < fp.size; ++i)
        {
            const label c  = fp.faceCells[i];
            const label gf = fp.start + i;
            const vector n = (1.0 / magSf[gf]) * Sf[gf];                       // unit normal
            tensor gc = gradUcell[c];                                          // the gradient's patch value
            if (faceT)
            {
                gc = transformTensor(*faceT, gradUcell[c]);
            }
            else if (symmetry)
            {
                gc = symmetryValue(gradUcell[c], Sf[gf]/magSf[gf]);
            }
            else if (symmetryPlane)
            {
                gc = symmetryValue(gradUcell[c], planeN);
            }
            gb[pi][i] = gc + outer(n, sn[i] - dot(n, gc));                     // normal comp -> snGrad
        }
    }
    return gb;
}

std::vector<vector> div(
    const std::vector<tensor>& tCell,
    const std::vector<std::vector<tensor>>& tBnd,
    const PrimitiveMesh& m,
    const FvGeometry& g,
    const std::vector<FvPatch>& patches)
{
    const label nC = m.nCells(), nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& w  = g.weights();
    const std::vector<vector>& Sf = g.Sf();

    std::vector<vector> d(nC, vector{0.0, 0.0, 0.0});
    for (label f = 0; f < nIf; ++f)
    {
        const tensor Tf = w[f] * tCell[own[f]] + (1.0 - w[f]) * tCell[nei[f]];  // linear interpolate
        const vector SfTf = dot(Sf[f], Tf);                                     // Sf & T_f
        d[own[f]] += SfTf;
        d[nei[f]] = d[nei[f]] - SfTf;
    }
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        if (patches[pi].type == "empty") continue;   // empty patches excluded (OF fvc semantics)
        if (patches[pi].coupled)
        {
            for (label i = 0; i < patches[pi].size; ++i)
                d[patches[pi].faceCells[i]] += dot(Sf[patches[pi].start + i], coupledLinear(patches[pi], i, tCell));
            continue;
        }
        for (label i = 0; i < patches[pi].size; ++i)
            d[patches[pi].faceCells[i]] += dot(Sf[patches[pi].start + i], tBnd[pi][i]);
    }
    for (label c = 0; c < nC; ++c)
        d[c] = d[c] / g.V()[c];
    return d;
}

SurfaceScalarField snGrad(
    const GeometricField<scalar>& vf,
    const PrimitiveMesh&          m,
    const FvGeometry&             g,
    const std::vector<FvPatch>&   patches,
    bool                          corrected,
    bool                          leastSquares,
    scalar                        cellLimitK,
    scalar                        limitCoeff,
    // `uncorrected` and `limited 0` take nonOrthDeltaCoeffs WITHOUT the correction -- see the note on
    // fvm::laplacian's identical parameter. Defaulted in the declaration, so no caller moves.
    bool                          nonOrthCoeffs)
{
    const label nIf = m.nInternalFaces();
    const std::vector<label>& own = m.owner();
    const std::vector<label>& nei = m.neighbour();
    const std::vector<scalar>& dc = (corrected || nonOrthCoeffs) ? g.nonOrthDeltaCoeffs()
                                                                 : g.deltaCoeffs();

    SurfaceScalarField sf;
    sf.internal.resize(nIf);
    for (label f = 0; f < nIf; ++f)
        sf.internal[f] = dc[f] * (vf.internal[nei[f]] - vf.internal[own[f]]);

    // correctedSnGrad::fullGradCorrection -- linear interpolation of grad(vf) dotted with the correction
    // vectors, which are zero on boundary faces. grad(vf) through the FIELD's own gradSchemes entry
    // (correctedSnGrad.C:52-55), as the header says.
    std::vector<vector> gradVf;
    const bool limited = (limitCoeff > 0.0 && limitCoeff < 1.0);
    if (corrected)
    {
        gradVf = leastSquares ? leastSquaresGrad(vf, m, g, patches)
                              : gaussGrad(vf, m, g, patches);
        if (cellLimitK > 0.0) cpu::cellLimitGrad(gradVf, vf, cellLimitK, m, g, patches);
        const std::vector<vector>& corrVecs = g.nonOrthCorrectionVectors();
        const std::vector<scalar>& w        = g.weights();
        // limitedSnGrad's per-face cap, against the ORTHOGONAL part of this same snGrad -- which is
        // sf.internal[f] as it stands here, before the correction is added. Same arithmetic as
        // fvm::laplacianCorrFlux's, on the same quantity; psi >= 1 or 0 means uncapped.
        for (label f = 0; f < nIf; ++f)
        {
            const vector& go = gradVf[own[f]];
            const vector& gn = gradVf[nei[f]];
            const vector  gf { w[f] * go.x + (1.0 - w[f]) * gn.x,
                               w[f] * go.y + (1.0 - w[f]) * gn.y,
                               w[f] * go.z + (1.0 - w[f]) * gn.z };
            scalar corr = corrVecs[f].x * gf.x + corrVecs[f].y * gf.y + corrVecs[f].z * gf.z;
            if (limited)
                corr *= std::fmin(limitCoeff * std::fabs(sf.internal[f])
                                      / ((1.0 - limitCoeff) * std::fabs(corr) + 1e-15),
                                  1.0);
            sf.internal[f] += corr;
        }
    }

    sf.boundary.resize(patches.size());
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& fp = patches[pi];
        const std::vector<scalar> gIC = vf.boundary[pi]->gradientInternalCoeffs();
        const std::vector<scalar> gBC = vf.boundary[pi]->gradientBoundaryCoeffs();
        sf.boundary[pi].resize(fp.size);
        if (fp.coupled)
        {
            // snGradScheme.C, the pvf.coupled() branch: pvf.snGrad(deltaCoeffs) = dc*(pnf - pif), with
            // the SCHEME's deltaCoeffs -- nonOrthDeltaCoeffs under `corrected` AND under `uncorrected`,
            // which return the same coefficients and differ only in corrected() -- and, there, the
            // correction too: nonOrthCorrectionVectors is not zero on a coupled patch. pnf comes from
            // the patch field, because a jump cyclic's is the neighbour cell LESS the jump.
            const std::vector<scalar> pnf = vf.boundary[pi]->patchNeighbourField(vf.internal);
            for (label i = 0; i < fp.size; ++i)
            {
                const scalar dcb = (corrected || nonOrthCoeffs) ? fp.nonOrthDeltaCoeffs[i]
                                                                : fp.deltaCoeffs[i];
                scalar v = dcb * (pnf[i] - vf.internal[fp.faceCells[i]]);
                if (corrected)
                {
                    scalar corr = dot(fp.nonOrthCorrectionVectors[i], coupledLinear(fp, i, gradVf));
                    if (limited)
                    {
                        corr *= std::fmin(limitCoeff * std::fabs(v)
                                              / ((1.0 - limitCoeff) * std::fabs(corr) + 1e-15),
                                          1.0);
                    }
                    v += corr;
                }
                sf.boundary[pi][i] = v;
            }
            continue;
        }
        for (label i = 0; i < fp.size; ++i)
            sf.boundary[pi][i] = gIC[i] * vf.internal[fp.faceCells[i]] + gBC[i];
    }
    return sf;
}

} // namespace fvc
} // namespace brae
