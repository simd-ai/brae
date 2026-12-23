// fv_patch_field.cuh, family constraint:
//     processor, cyclic and the coupled cyclic
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// processor: rank<->rank coupled patch. The exchange receives the NEIGHBOUR cells' values (the
// halo, = patchNeighbourField, used by the matrix). If interpolation weights are set, value() is the
// COUPLED FACE value w*ownCell + (1-w)*neighbour (OpenFOAM coupledFvPatchField::evaluate), so the
// serial fvc operators (grad/flux/interpolate) treat a processor face like an internal face. Without
// weights, value() == the halo (the original behaviour). Mirrors OpenFOAM processor/coupled patch.
template <typename T>
class ProcessorFvPatchField : public fvPatchField<T>
{
public:
    ProcessorFvPatchField(
        const FvPatch& p,
        int neighbProcNo,
        int tag = 0)
        : fvPatchField<T>(p), neighbProcNo_(neighbProcNo), tag_(tag) {}

    void setWeights(std::vector<scalar> w) { weights_ = std::move(w); }

    // A processor patch contributes NOTHING to the matrix as a boundary, its coupling is added
    // as an interface (off-diagonal) separately. So all matrix coeffs are zero (overriding the
    // base valueInternalCoeffs default of 1), letting the serial fvm operators run on the local
    // mesh and produce the correct REAL-boundary coeffs while ignoring processor faces.
    std::vector<T> valueInternalCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> valueBoundaryCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientBoundaryCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }

    // FALSE, inherited from the base, and named here so it is not read as an oversight: a processor patch
    // is PARALLEL, which this project does not work on until asked for by name. Nothing on the carried-field
    // path can build one (the factory has no processor branch), so this is a refusal that cannot be reached
    // rather than a gap in the port.
    bool autoMapComplete() const override { return false; }

    void initEvaluate(const std::vector<T>& internal) override
    {
        sendBuf_ = this->patchInternalField(internal);             // own interface cells
        halo_.resize(sendBuf_.size());                             // receive neighbour cells into halo_
        const int ns = static_cast<int>(sendBuf_.size() * (sizeof(T) / sizeof(scalar)));
        Pstream::irecv(reinterpret_cast<scalar*>(halo_.data()), ns, neighbProcNo_, tag_);
        Pstream::isend(reinterpret_cast<const scalar*>(sendBuf_.data()), ns, neighbProcNo_, tag_);
    }
    void evaluate(const std::vector<T>& internal) override
    {
        if (weights_.empty())   // value() = halo
        {
            this->value_ = halo_;
            return;
        }
        const std::vector<T> pif = this->patchInternalField(internal);
        this->value_.resize(halo_.size());
        for (std::size_t i = 0; i < halo_.size(); ++i)
            this->value_[i] = weights_[i] * pif[i] + (1.0 - weights_[i]) * halo_[i];  // coupled face value
    }
    bool fixesValue() const override { return false; }

    const std::vector<T>& patchNeighbourField() const override { return halo_; }

private:
    int                 neighbProcNo_;
    int                 tag_;
    std::vector<T>      sendBuf_;
    std::vector<T>      halo_;
    std::vector<scalar> weights_;
};

// cyclic: a periodic coupled patch. Like the processor patch but the neighbour cells are LOCAL (the
// owner cells of the matched neighbour faces, gathered from `internal`, no MPI). value() is the coupled
// face value w*ownCell + (1-w)*neighbour (with the transform applied to the neighbour for rotational
// cyclic), so the serial fvc operators treat a cyclic face like an internal face. The matrix coupling
// is added as an interface (off-diagonal), so all boundary matrix coeffs are zero. Mirrors OpenFOAM
// cyclicFvPatchField. forwardT = identity for translational periodicity.
template <typename T>
class CyclicFvPatchField : public fvPatchField<T>
{
public:
    CyclicFvPatchField(
        const FvPatch& p,
        std::vector<label> nbrFaceCells,
        std::vector<scalar> weights,
        tensor forwardT = tUniform<tensor>(0))
        : fvPatchField<T>(p), nbrFaceCells_(std::move(nbrFaceCells)), weights_(std::move(weights)),
          forwardT_(forwardT), hasTransform_(false) {}

    // Mark a rotational transform (forwardT applied to vector/tensor neighbour values).
    void setTransform(const tensor& fT)
    {
        forwardT_ = fT;
        hasTransform_ = true;
    }

    // FALSE, and the reason is on the MESH side, not the field's. OpenFOAM's cyclicFvPatchField overrides no
    // autoMap -- everything a cyclic reads (the neighbour addressing, the weights, the transform) lives on
    // the patch, which the mesh rebuilds -- so mapping the value would be the whole of it here too. What
    // brae cannot do is re-attach the coupling: nbrFaceCells_ is CELL addressing, which a per-face patch
    // mapper cannot carry, and weights_ is the geometry as of attachCyclicCoupling, which nothing re-runs
    // after a change. The refinement path refuses any coupled patch before a field is ever mapped
    // (dynamic_refine_fv_mesh_cpp.cu, faceConsistentRefinement: the 2:1 closure swaps cell levels across a
    // coupled patch), so answering true here would be both dead and a lie about the patch side.
    bool autoMapComplete() const override { return false; }

    std::vector<T> valueInternalCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> valueBoundaryCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientBoundaryCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }

    void evaluate(const std::vector<T>& internal) override
    {
        const std::vector<T> pif = this->patchInternalField(internal);     // own cells
        halo_.resize(nbrFaceCells_.size());
        for (std::size_t i = 0; i < nbrFaceCells_.size(); ++i)
            halo_[i] = transformValue(internal[nbrFaceCells_[i]]);
        this->value_.resize(halo_.size());
        for (std::size_t i = 0; i < halo_.size(); ++i)
            this->value_[i] = weights_[i] * pif[i] + (1.0 - weights_[i]) * halo_[i];   // coupled face value
    }
    bool fixesValue() const override { return false; }

    const std::vector<T>& patchNeighbourField() const override { return halo_; }

private:
    // Apply the cyclic transform to a neighbour value (identity unless rotational; scalars never rotate).
    T transformValue(const T& v) const { return v; }

    std::vector<label>  nbrFaceCells_;
    std::vector<scalar> weights_;
    std::vector<T>      halo_;       // transformed neighbour cell values (= patchNeighbourField)
    tensor              forwardT_;
    bool                hasTransform_;
};

// Rotational transform specialisation for vectors (forwardT & v). Scalars/tensors handled inline above
// (scalar: no rotation; tensor: forwardT & v & forwardT^T, added with C4).
template <> inline vector CyclicFvPatchField<vector>::transformValue(const vector& v) const
{
    return hasTransform_ ? dot(v, transpose(forwardT_)) : v;   // transform(forwardT, v) = forwardT & v = v & forwardT^T
}

// cyclic, in the OF-mirror tree (OF cyclicFvPatchField, with jumpCyclicFvPatchField's jump folded in so
// that one class serves both): built only on a patch attachCyclicCoupling() has filled. Its value is
// coupledFvPatchField::evaluate's, w*pif + (1 - w)*pnf, and its four matrix coefficient sets are never
// read -- fvm::laplacian and fvm::div branch on FvPatch::coupled and build the interface coefficients
// from the scheme's weights and deltaCoeffs, as gaussLaplacianScheme and gaussConvectionScheme do.
// Translational only; attachCyclicCoupling refuses the rest.
template <typename T>
class CoupledCyclicPatchField : public fvPatchField<T>
{
public:
    explicit CoupledCyclicPatchField(const FvPatch& p)
        : fvPatchField<T>(p)
    {
        if (!p.coupled)
        {
            throw std::runtime_error(
                "brae: a coupled cyclic patch field was asked for on patch '" + p.name + "', whose "
                "coupling was never attached (attachCyclicCoupling).");
        }
        this->value_.assign(static_cast<std::size_t>(p.size), T{});
    }

    bool coupled() const override { return true; }
    bool fixesValue() const override { return false; }

    // FALSE for the same mesh-side reason as CyclicFvPatchField above. The FIELD half would be one line --
    // OpenFOAM's fixedJumpFvPatchField::autoMap (fixedJumpFvPatchField.C:217-225) is its base's map plus
    // `jump_.autoMap(m)` and brae has the same jump_ -- but everything evaluate() reads (patch_.weights,
    // patch_.deltaCoeffs, patch_.faceCells, patch_.owner) comes from attachCyclicCoupling, and a coupled
    // patch on a refining mesh is refused before any field is mapped.
    bool autoMapComplete() const override { return false; }

    std::vector<T> patchNeighbourField(const std::vector<T>& internal) const override
    {
        const FvPatch& p = this->patch_;
        std::vector<T> pnf(static_cast<std::size_t>(p.size));
        for (std::size_t i = 0; i < pnf.size(); ++i)
        {
            pnf[i] = patchNeighbourValue(p, static_cast<label>(i), internal);
            if (!jump_.empty())
            {
                pnf[i] = pnf[i] - jump_[i];
            }
        }
        return pnf;
    }

    void evaluate(const std::vector<T>& internal) override
    {
        if (internal.empty())
        {
            return;
        }
        const FvPatch& p = this->patch_;
        const std::vector<T> pnf = patchNeighbourField(internal);
        this->value_.resize(pnf.size());
        for (std::size_t i = 0; i < pnf.size(); ++i)
        {
            this->value_[i] = p.weights[i]*internal[p.faceCells[i]] + (scalar(1) - p.weights[i])*pnf[i];
        }
    }

    std::vector<T> valueInternalCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> valueBoundaryCoeffs()    const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }
    std::vector<T> gradientBoundaryCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); }

    // coupledFvPatchField::snGrad(deltaCoeffs) = dc*(pnf - pif), with the patch's own 1/|delta|
    std::vector<T> snGrad(const std::vector<T>& internal) const override
    {
        const FvPatch& p = this->patch_;
        const std::vector<T> pnf = patchNeighbourField(internal);
        std::vector<T> sn(pnf.size());
        for (std::size_t i = 0; i < pnf.size(); ++i)
        {
            sn[i] = p.deltaCoeffs[i]*(pnf[i] - internal[p.faceCells[i]]);
        }
        return sn;
    }

    const std::vector<T>* coupledJump() const override { return jump_.empty() ? nullptr : &jump_; }
    void setOwnerJump(const std::vector<T>& ownerJump) override
    {
        const FvPatch& p = this->patch_;
        // the other side of a cyclicAMI: its jump() is the owner's AMI-interpolated onto it
        // (fixedJumpAMIFvPatchField.C:113-133, interpolate over the owner's faces), negated in patchNeighbourField
        // (jumpCyclicAMIFvPatchField.C:126-130)
        if (!p.owner && !p.amiOffsets.empty())
        {
            for (const label f : p.amiNbrFaces)
            {
                if (f < 0 || static_cast<std::size_t>(f) >= ownerJump.size())
                {
                    throw std::runtime_error("brae: the jump handed to the cyclicAMI patch '" + p.name + "' has "
                                             + std::to_string(ownerJump.size()) + " values, and its AMI reads the "
                                             "owner's face " + std::to_string(f) + ".");
                }
            }
            jump_.assign(static_cast<std::size_t>(p.size), T{});
            for (label i = 0; i < p.size; ++i)
            {
                jump_[static_cast<std::size_t>(i)] = scalar(-1)*patchNeighbourFaceValue(p, i, ownerJump);
            }
            return;
        }
        jump_ = ownerJump;
        if (!p.owner)
        {
            for (T& j : jump_)
            {
                j = scalar(-1)*j;
            }
        }
    }

protected:
    std::vector<T> jump_;
};

