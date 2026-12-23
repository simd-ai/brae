// fv_patch_field.cuh, family constraint:
//     wedge
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// wedge (OF wedgeFvPatchField) -- the AXISYMMETRIC constraint patch. The mesh is one cell thick in the
// azimuthal direction and the two bounding planes are related by a rotation about the symmetry axis, so
// the patch value is the CELL value ROTATED onto the patch plane:
//
//     value                  = transform(faceT, patchInternalField)
//     snGrad                 = (transform(cellT, pif) - pif)*0.5*deltaCoeffs
//     snGradTransformDiag_k  = 0.5*(1 - cellT_kk)                       [per component]
//     valueInternalCoeffs_k  = 1 - snGradTransformDiag_k
//     gradientInternalCoeffs_k = -deltaCoeffs*snGradTransformDiag_k
//
// FOR A SCALAR IT IS EXACTLY zeroGradient, and that is not an approximation: OF specialises
// wedgeFvPatchField<scalar> to return snGrad 0, value = pif and snGradTransformDiag 0 (a scalar has no
// direction to rotate). Only the VECTOR case carries the rotation -- which is why the coefficients above
// are per-component SCALARS with the cross-component coupling living entirely in the value.
template <typename T>
class WedgePatchField : public fvPatchField<T>
{
public:
    // ...and a WEDGE is assignable in OpenFOAM too -- wedgeFvPatchField derives from
    // transformFvPatchField and does not override assignable() (transformFvPatchField.H:120) -- and
    // false here for the same reason, and with the same measurement: see SymmetryPlanePatchField.
    bool assignable() const override { return false; }
    WedgePatchField(const FvPatch& p, const tensor& faceT, const tensor& cellT)
        : fvPatchField<T>(p), faceT_(faceT), cellT_(cellT) {}
    void evaluate(const std::vector<T>& internal) override
    {
        this->value_ = this->patchInternalField(internal);   // scalar: zeroGradient, exactly as OF
    }
    bool fixesValue() const override { return false; }
    bool evaluateRepeats() const override { return true; }
    int  bcCategory() const override { return 0; }           // scalar: the device's zeroGradient
    const tensor* wedgeFaceT() const override { return &faceT_; }
    const tensor* wedgeCellT() const override { return &cellT_; }

    // declared for every T; specialised for vector below, where the rotation lives
    std::vector<T> snGrad(const std::vector<T>& internal) const override { return fvPatchField<T>::snGrad(internal); }
    std::vector<T> valueInternalCoeffs() const override { return fvPatchField<T>::valueInternalCoeffs(); }
    std::vector<T> valueBoundaryCoeffs() const override { return fvPatchField<T>::valueBoundaryCoeffs(); }
    std::vector<T> gradientInternalCoeffs() const override { return fvPatchField<T>::gradientInternalCoeffs(); }
    std::vector<T> gradientBoundaryCoeffs() const override { return fvPatchField<T>::gradientBoundaryCoeffs(); }

    // OpenFOAM's wedgeFvPatchField overrides no autoMap and holds NO member data at all: it re-fetches
    // the rotations off the polyPatch on every call (wedgeFvPatchField.C:127,144,153), so
    // fvPatchField<Type>::autoMap -- the value plus the zero-gradient fill -- is the whole of it.
    //
    // THE BASE MAP MUST RUN. The vector evaluate() below writes value_[i] for i < patch_.size without
    // resizing, and buildDeviceVectorBoundary reads one value per face; an override that left value_ short
    // would reproduce the empty-patch overrun above. The base map is what keeps it sized.
    //
    // pif_ is recomputed for the same reason as symmetry's, and here the stale-cache failure is LOUD in one
    // direction and silent in the other: the boundary-coefficient guards throw when pif_.size() !=
    // patch_.size (a grown patch), but pass on stale cell values when the size happens to be unchanged.
    //
    // faceT_/cellT_ are NOT re-derived. They are per-PATCH rotations taken from the normalised average of
    // patch_.nf, and hexRef8 splits a boundary face into coplanar children with the identical unit normal,
    // so refinement leaves that average unchanged. A mesh that MOVES its points is a different matter and
    // this snapshot would go stale there -- wedgePolyPatch::calcGeometry recomputes where brae holds a copy.
    // Re-deriving here is not the fix: wedgeGeometry throws on a degenerate patch, which would turn a
    // geometry surprise into an exception inside the mapper.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        pif_ = this->patchInternalField(internal);
    }

protected:
    tensor faceT_, cellT_;
    std::vector<T> pif_;
};

// vector: the rotation is real. value = faceT & U_cell.
template <> inline void WedgePatchField<vector>::evaluate(const std::vector<vector>& internal)
{
    // the patch internal field the boundary coefficients are built from, as of this evaluate
    pif_ = this->patchInternalField(internal);
    for (label i = 0; i < this->patch_.size; ++i)
    {
        const vector& v = internal[this->patch_.faceCells[i]];
        this->value_[i] = vector{faceT_.xx*v.x + faceT_.xy*v.y + faceT_.xz*v.z,
                                 faceT_.yx*v.x + faceT_.yy*v.y + faceT_.yz*v.z,
                                 faceT_.zx*v.x + faceT_.zy*v.y + faceT_.zz*v.z};
    }
}
// ...and a vector wedge is a MIXED (Robin) boundary per component, with valueFraction
// d_k = 0.5*(1 - cellT_kk) -- which reproduces OF's valueInternalCoeffs/gradientInternalCoeffs exactly
// (mixed gives 1 - vf and -deltaCoeffs*vf). Category 5 is the device's mixed slot.
template <> inline int WedgePatchField<vector>::bcCategory() const { return 5; }

// THE HOST'S FOUR COEFFICIENTS AND snGrad, for a vector. These were missing: the class overrode
// evaluate() alone, so the host operators assembled a vector wedge with the BASE class's coefficients
// -- valueInternalCoeffs 1, gradientInternalCoeffs 0, the zeroGradient ones -- while the device built
// the right ones from wedgeCellT() in its own mixed slot. No host gate had run a wedge until
// LES/nozzleFlow2D: every one of its 20603 cells touches the two wedge planes, and UEqn.A() came out
// 2e-05 low everywhere and 1.7e-04 low in the axis corner, against OpenFOAM's own dumped A().
// transformFvPatchField.C:95-136 and wedgeFvPatchField.C (snGrad, snGradTransformDiag):
//     d_k                    = 0.5*(1 - cellT_kk)
//     snGrad                 = (cellT & pif - pif)*0.5*deltaCoeffs
//     valueInternalCoeffs    = 1 - d
//     valueBoundaryCoeffs    = value - cmptMultiply(valueInternalCoeffs, pif)
//     gradientInternalCoeffs = -deltaCoeffs*d
//     gradientBoundaryCoeffs = snGrad - cmptMultiply(gradientInternalCoeffs, pif)
// pif is the CURRENT cell field; a caller evaluates the patch before it asks, as OpenFOAM's does.
namespace wedgeDetail
{
inline vector diagD(const tensor& cT)
{
    return vector{scalar(0.5)*(scalar(1) - cT.xx), scalar(0.5)*(scalar(1) - cT.yy), scalar(0.5)*(scalar(1) - cT.zz)};
}
inline vector rotate(
    const tensor& T,
    const vector& v)
{
    return vector{T.xx*v.x + T.xy*v.y + T.xz*v.z, T.yx*v.x + T.yy*v.y + T.yz*v.z, T.zx*v.x + T.zy*v.y + T.zz*v.z};
}
}   // namespace wedgeDetail

template <> inline std::vector<vector> WedgePatchField<vector>::snGrad(const std::vector<vector>& internal) const
{
    std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
    for (label i = 0; i < this->patch_.size; ++i)
    {
        const vector& pif = internal[this->patch_.faceCells[i]];
        const vector rot = wedgeDetail::rotate(cellT_, pif);
        r[i] = (rot - pif)*(scalar(0.5)*this->patch_.deltaCoeffs[i]);
    }
    return r;
}
template <> inline std::vector<vector> WedgePatchField<vector>::valueInternalCoeffs() const
{
    const vector d = wedgeDetail::diagD(cellT_);
    return std::vector<vector>(static_cast<std::size_t>(this->patch_.size),
                               vector{scalar(1) - d.x, scalar(1) - d.y, scalar(1) - d.z});
}
template <> inline std::vector<vector> WedgePatchField<vector>::gradientInternalCoeffs() const
{
    const vector d = wedgeDetail::diagD(cellT_);
    std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
    for (label i = 0; i < this->patch_.size; ++i)
    {
        r[i] = d*(-this->patch_.deltaCoeffs[i]);
    }
    return r;
}
template <> inline std::vector<vector> WedgePatchField<vector>::valueBoundaryCoeffs() const
{
    if (pif_.size() != static_cast<std::size_t>(this->patch_.size))
        throw std::runtime_error(
            "brae: wedge patch '" + this->patch_.name + "' was asked for valueBoundaryCoeffs before it was ever evaluated.");
    const std::vector<vector> vic = valueInternalCoeffs();
    std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
    for (label i = 0; i < this->patch_.size; ++i)
    {
        const vector& pif = pif_[static_cast<std::size_t>(i)];
        r[i] = vector{this->value_[i].x - vic[i].x*pif.x, this->value_[i].y - vic[i].y*pif.y,
                      this->value_[i].z - vic[i].z*pif.z};
    }
    return r;
}
template <> inline std::vector<vector> WedgePatchField<vector>::gradientBoundaryCoeffs() const
{
    if (pif_.size() != static_cast<std::size_t>(this->patch_.size))
        throw std::runtime_error(
            "brae: wedge patch '" + this->patch_.name + "' was asked for gradientBoundaryCoeffs before it was ever evaluated.");
    const std::vector<vector> gic = gradientInternalCoeffs();
    std::vector<vector> r(static_cast<std::size_t>(this->patch_.size));
    for (label i = 0; i < this->patch_.size; ++i)
    {
        const vector& pif = pif_[static_cast<std::size_t>(i)];
        const vector sn = (wedgeDetail::rotate(cellT_, pif) - pif)*(scalar(0.5)*this->patch_.deltaCoeffs[i]);
        r[i] = vector{sn.x - gic[i].x*pif.x, sn.y - gic[i].y*pif.y, sn.z - gic[i].z*pif.z};
    }
    return r;
}

