// fv_patch_field.cuh, family basic:
//     noSlip and empty
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// noSlip: a fixedValue velocity wall whose value STARTS at zero -- which is not the same thing as a
// wall whose value IS zero, and the difference is not academic.
//
// OpenFOAM's noSlipFvPatchVectorField derives from fixedValueFvPatchVectorField with no updateCoeffs
// override, and fixedValue's coefficients are built from *this -- the LIVE patch value. MRFZone::
// correctBoundaryVelocity then writes Omega x (Cf - origin) onto exactly such patches with
// `Ubf[patchi] == pfld`, and operator== assigns the underlying Field whatever assignable() says (that
// is why OpenFOAM uses == there and not =). So under MRF the rotor wall genuinely MOVES.
//
// This class used to return a hardcoded zero from the base valueBoundaryCoeffs and re-zero value_ on
// every evaluate(), i.e. it baked in "this wall is stationary". Correct for every case that does not
// rotate, and wrong for every case that does: on mixerVessel2D it put 93.8% of the whole momentum
// residual on the rotor patch. For a wall that never gets assigned, value_ stays zero and every
// coefficient below is identical to what the hardcoded version produced.
template <typename T>
class NoSlipPatchField : public fvPatchField<T>
{
public:
    bool assignable() const override { return false; }   // OF fixedValueFvPatchField.H:169
    // OF noSlip derives fixedValue, whose operator= is EMPTY (fixedValueFvPatchField.H:202-204)
    bool ofAssignmentWritesValue() const override { return false; }
    explicit NoSlipPatchField(const FvPatch& p) : fvPatchField<T>(p) {}
    // fixedValue's evaluate does NOT re-establish the value -- the field IS the value. Zeroing here
    // would discard whatever correctBoundaryVelocity just wrote.
    void evaluate(const std::vector<T>&) override {}
    bool fixesValue() const override { return true; }
    int  bcCategory() const override { return 1; }

    // NEITHER noSlip NOR fixedValue OVERRIDES autoMap in OpenFOAM: noSlipFvPatchVectorField.H and
    // fixedValueFvPatchField.H declare none, so both take fvPatchField<Type>::autoMap
    // (fvPatchField.C:242-297) -- map the faces the mapper addresses, then fill the UNMAPPED ones with
    // the internal value. The value is all zeros here, so a split face's children are zero either way;
    // the fill only differs on a face with no old counterpart at all, which a refinement never makes.
    // The base does exactly that, so this only has to say the class is complete -- it holds no per-face
    // state beyond `value_`.
    //
    // WITHOUT IT EVERY 2-D damBreak-SHAPED ADAPTIVE CASE WAS REFUSED at `leftWall`, which is what a
    // must-run arm for the refinement refusal found.
    bool autoMapComplete() const override { return true; }

    std::vector<T> gradientInternalCoeffs() const override        // -deltaCoeffs
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = tUniform<T>(-this->patch_.deltaCoeffs[i]);
        return r;
    }
    std::vector<T> gradientBoundaryCoeffs() const override        // deltaCoeffs * the LIVE value
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i)
            r[i] = this->value_[i] * this->patch_.deltaCoeffs[i];
        return r;
    }
    std::vector<T> valueInternalCoeffs() const override { return std::vector<T>(this->patch_.size, T{}); } // 0
    std::vector<T> valueBoundaryCoeffs() const override { return this->value_; }
};

// empty: 2D front/back. Value tracks the internal field (the out-of-plane component is zero,
// so it contributes nothing to in-plane fluxes); the discretisation ignores empty patches.
template <typename T>
class EmptyPatchField : public fvPatchField<T>
{
public:
    explicit EmptyPatchField(const FvPatch& p) : fvPatchField<T>(p) {}
    void evaluate(const std::vector<T>& internal) override
    {
        this->value_ = this->patchInternalField(internal);
    }
    bool fixesValue() const override { return false; }
    bool evaluateRepeats() const override { return true; }

    // emptyFvPatchField::autoMap IS AN EMPTY BODY (emptyFvPatchField.H:140-144) because OpenFOAM's empty
    // patch field is constructed ZERO-SIZED on a patch that has faces (emptyFvPatchField.C:41): there is
    // nothing to carry. brae's is not zero-sized -- the base sizes value_ to the patch and evaluate()
    // fills it from the face cells, and both loops index it per face (the device's boundary builder reads
    // refValues()[i] for every face of every non-coupled patch). So what is complete HERE is the base's
    // own map, which keeps value_ at the new patch size.
    //
    // MEASURED, with an override that cleared value_ instead, as OpenFOAM's empty body suggests: the HOST
    // arm ran 2-D damBreak adaptively and agreed with OpenFOAM, because every host site guards on the
    // patch TYPE -- and the device arm SEGFAULTED in buildDeviceVectorBoundary, reading val[i] of a
    // 4,536-face patch whose value list was empty. The invariant is brae's, not OpenFOAM's, and it is the
    // one this class has to keep.
    //
    // WITHOUT COMPLETENESS AT ALL, every 2-D adaptive case was refused: damBreak's `defaultFaces` is an
    // empty patch, so a refining 2-D case stopped at "patch `defaultFaces` of a carried scalar field has
    // no autoMap yet". The 3-D fixture that gated unit 8e has no empty patch, which is why nothing saw it.
    bool autoMapComplete() const override { return true; }
};

