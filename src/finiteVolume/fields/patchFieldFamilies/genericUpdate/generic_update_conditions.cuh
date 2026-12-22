// fv_patch_field.cuh, family genericUpdate:
//     fixedMean(OutletInlet), copiedFixedValue, fixedShearStress, fluxCorrectedVelocity, pressurePIDControl
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// fixedMean's and fixedMeanOutletInlet's update over one patch (fixedMeanFvPatchField.C:106-124,
// fixedMeanOutletInletFvPatchField.C:115-133), in OpenFOAM's order: the area-weighted mean of the cells' values, then
// the values scaled by |meanValue|/|mean| (a scalar formed first) where |meanValue| > SMALL and |mean| > 0.5 |meanValue|,
// shifted by meanValue - mean otherwise. pif and out are the patch's faces; out may be pif.
inline scalar fixedMeanMagnitude(scalar v)
{
    return std::fabs(v);
}

inline scalar fixedMeanMagnitude(const vector& v)
{
    return mag(v);
}

template <typename T>
inline void fixedMeanValues(
    const T& meanValue,
    const scalar* magSf,
    const T* pif,
    label n,
    T* out)
{
    T sumV{};
    scalar sumA = 0;
    for (label i = 0; i < n; ++i)
    {
        sumV = sumV + magSf[i]*pif[i];
        sumA += magSf[i];
    }
    const T meanValuePsi = sumV/sumA;
    // BRAE_CONTROL_FIXED_MEAN_SHIFT_ONLY=1: a gate's CONTROL, deliberately wrong -- the shift branch on every update,
    // the scale never taken
    static const bool shiftOnly = std::getenv("BRAE_CONTROL_FIXED_MEAN_SHIFT_ONLY") != nullptr;
    if (!shiftOnly && fixedMeanMagnitude(meanValue) > scalar(1.0e-15)
        && fixedMeanMagnitude(meanValuePsi) > scalar(0.5)*fixedMeanMagnitude(meanValue))
    {
        const scalar s = fixedMeanMagnitude(meanValue)/fixedMeanMagnitude(meanValuePsi);
        for (label i = 0; i < n; ++i)
        {
            out[i] = pif[i]*s;
        }
    }
    else
    {
        const T shift = meanValue - meanValuePsi;
        for (label i = 0; i < n; ++i)
        {
            out[i] = pif[i] + shift;
        }
    }
}

// fixedMean (fixedMeanFvPatchField): a fixedValue whose updateCoeffs sets the cells' values held to an area-weighted
// mean (.C:98-127). Its dictionary constructor reads `value` as fixedValue's does and the meanValue Function1 (.C:46-56);
// nothing is evaluated at construction. The update is the driver's, at its field's updateCoeffs
// (DeviceSimpleSolver::updateFixedMeanU, and for the pressure updateFixedMean); between them it is the fixedValue it
// derives from.
template <typename T>
class FixedMeanPatchField : public FixedValuePatchField<T>
{
public:
    FixedMeanPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        T meanValue,
        std::string meanUnheld)
        : FixedValuePatchField<T>(p, uniform, uval, std::move(vals)),
          meanValue_(meanValue),
          meanUnheld_(std::move(meanUnheld))
    {
    }
    const T& meanValue() const { return meanValue_; }
    // empty when meanValue is a constant brae holds; else "missing" or the Function1's form, for the driver that makes
    // the update to refuse by name with its field (DeviceSimpleSolver::setGenericUpdates)
    const std::string& meanUnheld() const { return meanUnheld_; }

private:
    T meanValue_;
    std::string meanUnheld_;
};

// fixedMeanOutletInlet (fixedMeanOutletInletFvPatchField): outletInlet with a refValue the cells' values held to an
// area-weighted mean at every updateCoeffs (.C:107-136), before outletInlet's switch valueFraction = pos0(phi)
// (outletInletFvPatchField.C:113-127). Built with outletInlet's (p, iF) constructor, `value` MUST_READ, refValue = value,
// refGrad 0 and valueFraction 0 (.C:47-65): no `outletValue` is read. The update is the driver's, as fixedMean's.
template <typename T>
class FixedMeanOutletInletPatchField : public OutletInletPatchField<T>
{
public:
    FixedMeanOutletInletPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        T meanValue,
        std::string meanUnheld)
        : OutletInletPatchField<T>(p, uniform, uval, vals,
                                   uniform ? std::vector<T>(static_cast<std::size_t>(p.size), uval) : vals),
          meanValue_(meanValue),
          meanUnheld_(std::move(meanUnheld))
    {
    }
    const T& meanValue() const { return meanValue_; }
    // as FixedMeanPatchField's
    const std::string& meanUnheld() const { return meanUnheld_; }

private:
    T meanValue_;
    std::string meanUnheld_;
};

// copiedFixedValue (libreactingMultiphaseSystem, copiedFixedValueFvPatchScalarField): a scalar fixedValue whose
// updateCoeffs copies another field's patch values, operator==(lookupPatchField(sourceFieldName)) (.C:95-108). Its
// dictionary constructor reads `value` and the mandatory `sourceFieldName` (.C:46-55). The copy is the driver's, at the
// field's updateCoeffs (DeviceSimpleSolver::updateCopiedK, from nut).
class CopiedFixedValuePatchField : public FixedValuePatchField<scalar>
{
public:
    CopiedFixedValuePatchField(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        std::vector<scalar> vals,
        std::string sourceFieldName)
        : FixedValuePatchField<scalar>(p, uniform, uval, std::move(vals)),
          sourceFieldName_(std::move(sourceFieldName))
    {
    }
    const std::string& sourceFieldName() const { return sourceFieldName_; }

private:
    std::string sourceFieldName_;
};

// fixedShearStress (fixedShearStressFvPatchVectorField, libturbulenceModels): a fixedValue whose dictionary constructor
// does not read `value` (NO_READ, .C:56) and starts it at the cells' values (extrapolateInternal, .C:59); its updateCoeffs
// sets U_b = tauHat*(tauHat & (tau0*(1/(deltaCoeffs*nuEff_b)) + U_c)), tauHat = tau0/(mag(tau0) + ROOTVSMALL), nuEff_b
// the momentum transport model's nuEff(patchi) (.C:99-126). The update is the driver's, at U's updateCoeffs
// (DeviceSimpleSolver::updateFixedShearStressU); the factory builds the patch only under a GenericUpdateScope naming it.
class FixedShearStressPatchField : public FixedValuePatchField<vector>
{
public:
    FixedShearStressPatchField(
        const FvPatch& p,
        vector tau0)
        : FixedValuePatchField<vector>(p, true, vector{0, 0, 0}, std::vector<vector>()),
          tau0_(tau0)
    {
    }
    // the first evaluate with the cells is the constructor's extrapolateInternal (.C:59); from then on the stored value
    void evaluate(const std::vector<vector>& internal) override
    {
        if (!extrapolated_ && !internal.empty())
        {
            extrapolated_ = true;
            setStoredValues(this->patchInternalField(internal));
            return;
        }
        FixedValuePatchField<vector>::evaluate(internal);
    }
    bool evaluateRepeats() const override { return extrapolated_; }
    const vector& tau0() const { return tau0_; }

private:
    vector tau0_;
    bool extrapolated_ = false;
};

// fluxCorrectedVelocity (fluxCorrectedVelocityFvPatchVectorField): a zeroGradient whose evaluate then replaces the
// normal component with the flux's, U_b = U_c - n*(n & U_c) + n*phi_b/magSf, n*phi_b/(rho_b*magSf) under a mass flux
// (.C:90-121). Its coefficients and snGrad are zeroGradient's, and so is its dictionary constructor: `value` is not
// read, the patch starts at its cells' values (.C:68-78). The flux part of the evaluate is the driver's, at every
// evaluate of U (DeviceSimpleSolver::updateFluxCorrectedU); the factory builds the patch only under a GenericUpdateScope
// naming it.
class FluxCorrectedVelocityPatchField : public ZeroGradientPatchField<vector>
{
public:
    explicit FluxCorrectedVelocityPatchField(const FvPatch& p) : ZeroGradientPatchField<vector>(p) {}
    // the host's evaluate is zeroGradient's alone; the value OpenFOAM's evaluate leaves is the driver's
    bool evaluateRepeats() const override { return false; }
};

// constant/polyMesh/faceZones of the case a field file was read from: zone name -> its face labels, in the file's order
// (faceZone's faceLabels). The flip map is not kept: faceZoneAverage (pressurePIDControlInletVelocityFvPatchVectorField-
// Templates.C:34-75) does not read it. A binary file is refused by name rather than mis-tokenised.
inline std::map<std::string, std::vector<label>> readCaseFaceZones(
    const std::string& sourcePath,
    const std::string& who)
{
    const std::string timeDir = sourcePath.substr(0, sourcePath.rfind('/'));
    const std::string caseDir = timeDir.substr(0, timeDir.rfind('/'));
    const std::string path = caseDir + "/constant/polyMesh/faceZones";
    {
        std::ifstream f(path);
        if (!f.good())
        {
            throw std::runtime_error(who + "the case has no " + path + " (gzip and time-directory meshes are not read).");
        }
    }
    if (foamFormat(path) == "binary")
    {
        throw std::runtime_error(who + path + " is binary; brae reads an ascii faceZones file only.");
    }
    std::map<std::string, std::vector<label>> zones;
    TokenStream ts(path);
    const label nz = ts.nextLabel();
    ts.expect("(");
    for (label z = 0; z < nz; ++z)
    {
        const std::string name = ts.next();
        ts.expect("{");
        std::vector<label> faces;
        while (ts.peek() != "}")
        {
            const std::string key = ts.next();
            if (key == "faceLabels")
            {
                ts.next();   // List<label>
                const label n = ts.nextLabel();
                ts.expect("(");
                faces.resize(static_cast<std::size_t>(n));
                for (label i = 0; i < n; ++i)
                {
                    faces[static_cast<std::size_t>(i)] = ts.nextLabel();
                }
                ts.expect(")");
                ts.expect(";");
            }
            else
            {
                while (ts.peek() != ";")
                {
                    ts.next();
                }
                ts.expect(";");
            }
        }
        ts.expect("}");
        // BRAE_RENUMBER: the zone's faces as the run numbers them
        faceLabelsToRunOrder(faces, caseDir + "/constant/polyMesh");
        zones[name] = std::move(faces);
    }
    return zones;
}

// pressurePIDControlInletVelocity (pressurePIDControlInletVelocityFvPatchVectorField): a fixedValue whose updateCoeffs
// sets the uniform inflow -nf*(QTarget + P*error + I*errorIntegral + D*errorDifferential)/A, QTarget the flow rate a
// venturi between the faceZones `upstream` and `downstream` passes at `deltaP`, QMeasured the one at the drop measured
// between them (.C:211-332). Its dictionary constructor reads `value` and the controller's entries (.C:125-150): upstream,
// downstream, deltaP, P, I, D required; shapeFactor 0, p "p", phi "phi", rho "none", error 0 and errorIntegral 0 by
// default. Q is the flux of the value read. The update is the driver's (DeviceSimpleSolver::updatePIDControlU), which
// keeps the old-time state; the factory builds the patch only under a GenericUpdateScope naming it.
class PressurePIDControlInletVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    struct Controls
    {
        std::string upstream;
        std::string downstream;
        scalar deltaP = 0;
        scalar shapeFactor = 0;
        std::string pName = "p";
        std::string rhoName = "none";
        scalar P = 0;
        scalar I = 0;
        scalar D = 0;
        scalar error = 0;
        scalar errorIntegral = 0;
        std::vector<label> upstreamFaces;
        std::vector<label> downstreamFaces;
    };
    PressurePIDControlInletVelocityPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        Controls c)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          c_(std::move(c))
    {
    }
    const Controls& controls() const { return c_; }
    // The controller's state between updates, for a driver that keeps it on the patch (interFoam's U hook): the
    // dictionary constructor's (.C:146-150: Q the flux of the value read, error and errorIntegral read, the old ones
    // zero, the time index the construction's) until updateCoeffs rolls and sets it (.C:228-318). `set` is false until
    // the driver has formed the constructor's Q, which needs the faces' areas.
    struct State
    {
        scalar Q = 0;
        scalar error = 0;
        scalar errorIntegral = 0;
        scalar oldQ = 0;
        scalar oldError = 0;
        scalar oldErrorIntegral = 0;
        long timeIndex = 0;
        bool set = false;
    };
    State& state() { return s_; }
    const State& state() const { return s_; }

private:
    Controls c_;
    State s_;
};

