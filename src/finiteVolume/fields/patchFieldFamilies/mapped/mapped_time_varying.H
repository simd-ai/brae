// fv_patch_field.cuh, family mapped:
//     timeVaryingMappedFixedValue
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// timeVaryingMappedFixedValue: a fixedValue whose per-face value is the external boundaryData profile
// MAPPED onto the faces. The DEFAULT mapping is OF's PLANAR Delaunay interpolation
// (pointToPointPlanarInterpolation -- planar_interpolation.cuh transcribes the pipeline: the perturbation
// by the entry's `perturb`, geompack's triangulation, the nearest-feature weights);
// `mapMethod nearest` selects the matchPoints copy this class used to run for EVERYTHING. That
// substitution's old justification ("exact when the data is finer than the mesh") was FALSE on the
// case it named: pitzDailyExptInlet's 70 points are 35 y-stations duplicated at two z, OF
// interpolates linearly in y, nearest staircases to the closest station. A constant `offset` is added
// after mapping (MappedFile.C:743-747). bcCategory()=1. Scalar (k/epsilon) and vector (U).
template <typename T>
class TimeVaryingMappedPatchField : public FixedValuePatchField<T>
{
public:
    // `startValue` is the dictionary's `value`, empty when it has none. OpenFOAM's dictionary constructor takes it when
    // present and maps only at the first updateCoeffs (timeVaryingMappedFixedValueFvPatchField.C:69-76, `if
    // (!this->readValueEntry(dict)) evaluate()`), so until the field's first assembly every reader -- createPhi's flux, a
    // turbulence model's validate(), a `calculated` nut built from it, grad(p) in the first UEqn -- sees the file's
    // value. MEASURED on pimpleFoam/LES/surfaceMountedCube: its nuTilda inlet says `value $internalField`; mapping at
    // construction put the start-up inlet nut and so the first UEqn 2.2e-05 (U) from OpenFOAM, exact with the entry
    // removed (Arrhenius 6020932).
    // The patch is still CONSTRUCTED mapped, as before: a solver that never hands the mapped values over would otherwise
    // hold the file's value for good. A solver that does -- DeviceSimpleSolver, at each field's first update
    // (applyMappedStart) -- calls startFromValue() on the fields it builds, before anything reads them.
    // CONTROL BRAE_CONTROL_MAPPED_AT_CONSTRUCTION=1: startFromValue does nothing, the mapping at construction as before.
    // perturb: the entry's `perturb` (MappedFile.C:48; planarInterp::defaultPerturb when absent), which the planar
    // mapping perturbs the boundaryData points by before triangulating them
    // setAverage/average: the entry's setAverage and the values file's average (MappedFile.C:47, :370-374), the mapped
    // values scaled (or shifted) to it before the offset is added (MappedFile.C:697-747, enforceAverage)
    TimeVaryingMappedPatchField(
        const FvPatch& p,
        const std::vector<vector>& pts,
        const std::vector<T>& vals,
        bool nearest,
        scalar perturb,
        bool hasOffset,
        const T& offset,
        const std::vector<T>& startValue = {},
        bool setAverage = false,
        const T& average = T{})
        : FixedValuePatchField<T>(p, false, T{},
                                  applyOffset(enforceAverage(p,
                                                             nearest ? mapNearest(p, pts, vals)
                                                                     : mapPlanar(p, pts, vals, perturb),
                                                             setAverage,
                                                             average),
                                              hasOffset, offset)),
          pts_(pts),
          vals_(vals),
          nearest_(nearest),
          perturb_(perturb),
          hasOffset_(hasOffset),
          offset_(offset),
          startValue_(startValue.size() == static_cast<std::size_t>(p.size) ? startValue : std::vector<T>()),
          setAverage_(setAverage),
          average_(average)
    {
    }

    // the file's value, standing until the first update, for a solver that hands the mapped values over then
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_MAPPED_AT_CONSTRUCTION") != nullptr;
        if (atConstruction || startValue_.empty() || startPending_)
        {
            return;
        }
        mapped_ = this->value();
        this->setStoredValues(startValue_);
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<T>& mappedValues() const { return startPending_ ? mapped_ : this->value(); }
    const std::vector<T>& firstUpdateValues() const override { return mappedValues(); }
    void takeMapped()
    {
        if (startPending_)
        {
            this->setStoredValues(mapped_);
            startPending_ = false;
        }
    }

    // THE SAMPLE TABLE IS KEPT so the profile can be re-interpolated at the CHILDREN's face centres,
    // which is what OpenFOAM's own autoMap achieves by throwing the interpolator away:
    // MappedFile<Type>::autoMap (MappedFile.C:228-248) maps the sample values and then
    // `filterFieldPtr_.reset(nullptr); mapperPtr_.reset(nullptr); sampleIndex_ = labelPair(-1,-1);`,
    // so the NEXT value() rebuilds pointToPointPlanarInterpolation against the patch as it then is.
    //
    // THIS CLASS USED TO RETAIN NOTHING. It interpolated once in the constructor, kept only the result,
    // and answered TRUE by inheriting FixedValuePatchField's autoMapComplete -- so a refinement gave each
    // child its parent's sampled value, a staircase of the parent's faces instead of the profile read at
    // the child's own centre. On a graded inlet profile (pitzDailyExptInlet is 35 y-stations) that is a
    // first-order error in exactly the direction refinement was asked to remove.
    // The re-interpolation is DEFERRED to the next evaluate, not done in the map, because that is where
    // OpenFOAM does it: autoMap resets the interpolator and the next value() -- reached from updateCoeffs --
    // rebuilds it. Doing it inside the map would make brae's post-map state differ from OpenFOAM's, which is
    // what a mapper gate reads. This flag is brae's mapperPtr_.
    // ...but the time table below is not re-interpolated through a mesh change: refused there
    bool autoMapComplete() const override { return !hasTimeTable(); }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        FixedValuePatchField<T>::autoMap(pm, internal);
        interpDirty_ = true;
    }

    // MORE THAN ONE boundaryData TIME. MappedFile<Type>::value(x) (MappedFile.C:655-757) maps each bracketing time's sample
    // values onto the faces (checkTable, :585-652, with the one interpolator built at :536-562) and interpolates them
    // linearly in x, the run's time (timeVaryingMappedFixedValueFvPatchField.C:171-190), beyond the last time holding the
    // last; then adds the offset (:743-747). setTimeTable maps every time once, on the patch as constructed, and puts the
    // value at the start time in place of the earliest time's (the dictionary constructor's evaluate() when the entry has
    // no `value`, timeVaryingMappedFixedValueFvPatchField.C:69-76; startFromValue still puts the file's `value` back). Only
    // a driver that calls valueAt at every update of the field may build one (the reader refuses the table elsewhere,
    // timeVaryingMappedTableFields).
    // averages: each time's file average under setAverage (MappedFile.C:370-374, sampleAverage_), empty without it
    void setTimeTable(
        const std::vector<scalar>& times,
        const std::vector<std::vector<T>>& sampleValues,
        scalar startTime,
        const std::vector<T>& averages = {})
    {
        if (times.size() != sampleValues.size() || times.size() < 2)
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + this->patch_.name + "': a time table "
                                     "needs two or more times, each with its values.");
        }
        if (setAverage_ && averages.size() != times.size())
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + this->patch_.name + "': setAverage "
                                     "with a time table needs every time's average (MappedFile.C:370-374).");
        }
        times_ = times;
        averages_ = averages;
        faceValues_.clear();
        for (const std::vector<T>& v : sampleValues)
        {
            if (v.size() != pts_.size())
            {
                throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + this->patch_.name + "': a "
                                         "boundaryData time holds " + std::to_string(v.size()) + " values for "
                                         + std::to_string(pts_.size()) + " points (MappedFile.C:321-328 stops there).");
            }
            faceValues_.push_back(nearest_ ? mapNearest(this->patch_, pts_, v) : mapPlanar(this->patch_, pts_, v, perturb_));
        }
        this->setStoredValues(valueAt(startTime));
    }
    bool hasTimeTable() const
    {
        return times_.size() > 1;
    }
    // MappedFile::value(x) on the mapped table: instant::findRange (instant.C:60-94), the last time not above x and the next
    // one; below the first a fatal error (MappedFile.C:593-605); s = (x - beg)/(end - beg), (1 - s)*first + s*second,
    // field by field as OpenFOAM's operators round them; then the offset
    std::vector<T> valueAt(scalar x) const
    {
        label lo = -1;
        for (std::size_t k = 0; k < times_.size(); ++k)
        {
            if (x < times_[k])
            {
                break;
            }
            lo = static_cast<label>(k);
        }
        if (lo < 0)
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + this->patch_.name + "': no sampling "
                                     "values at time " + std::to_string(x) + ", before the first boundaryData time "
                                     "(MappedFile.C:593-605 stops there).");
        }
        std::vector<T> fld;
        // the wanted average, interpolated as the values are (MappedFile.C:671-690)
        T wanted{};
        if (static_cast<std::size_t>(lo) + 1 >= times_.size())
        {
            fld = faceValues_[static_cast<std::size_t>(lo)];
            if (setAverage_)
            {
                wanted = averages_[static_cast<std::size_t>(lo)];
            }
        }
        else
        {
            const scalar beg = times_[static_cast<std::size_t>(lo)];
            const scalar end = times_[static_cast<std::size_t>(lo) + 1];
            const scalar s = (x - beg)/(end - beg);
            const std::vector<T>& a = faceValues_[static_cast<std::size_t>(lo)];
            const std::vector<T>& b = faceValues_[static_cast<std::size_t>(lo) + 1];
            fld.resize(a.size());
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                const T first = (scalar(1) - s)*a[i];
                const T second = s*b[i];
                fld[i] = first + second;
            }
            if (setAverage_)
            {
                const T first = (scalar(1) - s)*averages_[static_cast<std::size_t>(lo)];
                const T second = s*averages_[static_cast<std::size_t>(lo) + 1];
                wanted = first + second;
            }
        }
        return applyOffset(enforceAverage(this->patch_, std::move(fld), setAverage_, wanted), hasOffset_, offset_);
    }
    void evaluate(const std::vector<T>& internal) override
    {
        if (interpDirty_)
        {
            interpDirty_ = false;
            // both helpers read patch_.Cf, which is already the children's: the refine driver assigns the
            // new patch geometry before it maps the carried fields
            this->setStoredValues(
                applyOffset(enforceAverage(this->patch_,
                                           nearest_ ? mapNearest(this->patch_, pts_, vals_)
                                                    : mapPlanar(this->patch_, pts_, vals_, perturb_),
                                           setAverage_,
                                           average_),
                            hasOffset_,
                            offset_));
            return;   // setStoredValues evaluated already
        }
        FixedValuePatchField<T>::evaluate(internal);
    }

private:
    static std::vector<T> applyOffset(std::vector<T> v, bool has, const T& off)
    {
        if (has) for (T& x : v) x = x + off;
        return v;
    }
    static scalar magOf(const T& v)
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            return std::fabs(v);
        }
        else
        {
            return mag(v);
        }
    }
    // MappedFile<Type>::value's setAverage (MappedFile.C:697-740), on face values (faceValues true,
    // timeVaryingMappedFixedValueFvPatchField.C:58-66): averagePsi = gSum(magSf*fld)/gSum(magSf), the sums in face order as
    // gSum's; then fld scaled by mag(wanted)/mag(averagePsi), or, when mag(averagePsi) < VSMALL, shifted by
    // wanted - averagePsi. No half-average switch, unlike mappedPatchFieldBase's. CONTROL
    // BRAE_CONTROL_TVM_SET_AVERAGE_OFF=1: setAverage read and never applied (the fail-proof of
    // tests/bc_rows/rows_map.py's U_inlet_setAverage arm of timeVaryingMappedFixedValue_variants)
    static std::vector<T> enforceAverage(
        const FvPatch& p,
        std::vector<T> fld,
        bool setAverage,
        const T& wanted)
    {
        static const bool off = std::getenv("BRAE_CONTROL_TVM_SET_AVERAGE_OFF") != nullptr;
        if (!setAverage || off)
        {
            return fld;
        }
        if (p.magSf.size() < fld.size())
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + p.name + "': setAverage needs the "
                                     "patch's face areas.");
        }
        T sum{};
        scalar sumA = 0;
        for (std::size_t i = 0; i < fld.size(); ++i)
        {
            const T w = p.magSf[i]*fld[i];
            sum = sum + w;
        }
        for (std::size_t i = 0; i < fld.size(); ++i)
        {
            sumA += p.magSf[i];
        }
        const T averagePsi = sum/sumA;
        // doubleScalarVSMALL (doubleScalar.H)
        if (magOf(averagePsi) < 1.0e-300)
        {
            const T shift = wanted - averagePsi;
            for (T& x : fld)
            {
                x = x + shift;
            }
        }
        else
        {
            const scalar scale = magOf(wanted)/magOf(averagePsi);
            for (T& x : fld)
            {
                x = x*scale;
            }
        }
        return fld;
    }
    // MappedFile.C:537-549 (the boundaryData branch of checkTable, :491-562) builds the interpolator on the
    // patch's face centres; interpolate is pointToPointPlanarInterpolationTemplates.C:51-80, which reads one,
    // two or three stencil entries
    static std::vector<T> mapPlanar(
        const FvPatch& p,
        const std::vector<vector>& pts,
        const std::vector<T>& vals,
        scalar perturb)
    {
        const std::vector<vector> dst(p.Cf.begin(), p.Cf.begin() + p.size);
        const std::vector<planarInterp::Weights> W = planarInterp::planarWeights(pts, dst, perturb);
        return planarInterp::interpolate(W, vals);
    }
    static std::vector<T> mapNearest(
        const FvPatch& p,
        const std::vector<vector>& pts,
        const std::vector<T>& vals)
    {
        std::vector<T> v(p.size);
        for (label i = 0; i < p.size; ++i)
        {
            const vector& c = p.Cf[i];
            scalar best = 1e300;
            label bj = 0;
            for (std::size_t j = 0; j < pts.size(); ++j)
            {
                const scalar dx = c.x - pts[j].x, dy = c.y - pts[j].y, dz = c.z - pts[j].z;
                const scalar d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < best)
                {
                    best = d2;
                    bj = (label)j;
                }
            }
            v[i] = vals.empty() ? T{} : vals[bj];
        }
        return v;
    }

    // the boundaryData sample table, kept for the re-interpolation above
    bool                interpDirty_ = false;
    std::vector<vector> pts_;
    std::vector<T>      vals_;
    bool                nearest_;
    scalar              perturb_;
    bool                hasOffset_;
    T                   offset_;
    std::vector<T>      startValue_;           // the dictionary's `value`, empty when it has none
    std::vector<T>      mapped_;               // the mapped values while the file's value stands (startPending_)
    bool                startPending_ = false;
    // setAverage and the single time's file average (the earliest time's; the table's are in averages_)
    bool                setAverage_ = false;
    T                   average_{};
    // the time table (setTimeTable): the boundaryData times, ascending, and each one's values mapped onto the faces
    std::vector<scalar>         times_;
    std::vector<std::vector<T>> faceValues_;
    std::vector<T>              averages_;
};

