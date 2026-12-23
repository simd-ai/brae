// which closures switch k and epsilon|omega at the turbulence correction; the mixing-length inlets' Cmu
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
// The closures whose k and second-field flux switches pimpleStep makes at the turbulence correction, with the stored patch
// values handed to their gradients: kEpsilon (kEpsilon.C:247, 273), the kOmegaSST family, whose DES, DDES and IDDES
// variants run kOmegaSSTBase::correct as it is (kOmegaSSTBase.C:541, 600; kOmegaSSTDES overrides correctNut only), and the
// SpalartAllmaras family, whose nuTilda switches in nuTildaEqn's first fvMatrix (fvMatrix.C:396; SpalartAllmarasBase.C:466;
// its DES, DDES and IDDES variants override dTilda only). See tests/pimple_tjunction_sa_vs_openfoam.sh for the measurement.
// RNGkEpsilon, realizableKE and kOmegaSSTLM keep the momentum assembly's switch, unmeasured with this one.
bool switchesAtTurbulenceCorrection(const DeviceSimpleControls& c)
{
    return c.turbulent && !c.les && (c.modelName == "kEpsilon" || (c.sst && !c.lm) || c.sa);
}

// The Cmu of the mixing-length inlets. turbulentMixingLengthFrequencyInlet takes turbModel.coeffDict().getOrDefault("Cmu",
// 0.09) (turbulentMixingLengthFrequencyInletFvPatchScalarField.C:137-138): kOmegaSST's coeffDict carries a Cmu only when
// the case writes one, and betaStar, which this driver handed the inlet, is a key the inlet never reads. Equal at the
// defaults; see tests/pimple_tjunction_sst_vs_openfoam.sh for the measurement. kEpsilon's coeffDict carries the model's
// own Cmu, which keCoeffs holds. CONTROL BRAE_CONTROL_SST_INLET_CMU_BETASTAR=1: betaStar, as before.
//
// turbulentMixingLengthDissipationRateInlet takes the same lookup with its OWN patch Cmu as the fallback (turbulentMixing
// LengthDissipationRateInletFvPatchScalarField.C:91, :149). kEpsilon's and RNGkEpsilon's coeffDict always carry a Cmu
// (their constructors add it, kEpsilon.C:104-108, RNGkEpsilon.C:104-110); realizableKE's does not (realizableKE.C:151-182
// adds A0 C2 sigmak sigmaEps), so there the inlet runs its patch's own Cmu, unless the case writes one in that dictionary.
// brae ran keCoeffs.Cmu, 0.09, there. mixingLengthInletPatchCmu says when; CONTROL BRAE_CONTROL_WALL_COEFFS_MODEL=1:
// never, the model-wide value, as before -- deliberately wrong
scalar mixingLengthInletCmu(const DeviceSimpleControls& c)
{
    static const bool betaStar = std::getenv("BRAE_CONTROL_SST_INLET_CMU_BETASTAR") != nullptr;
    if (c.sst)
    {
        return betaStar ? c.ksstCoeffs.betaStar : c.ksstCoeffs.Cmu;
    }
    if (c.keCoeffs.realizable && c.realizableDictCmu > 0)
    {
        return c.realizableDictCmu;
    }
    return c.keCoeffs.Cmu;
}

bool mixingLengthInletPatchCmu(const DeviceSimpleControls& c)
{
    return !c.sst && c.keCoeffs.realizable && !(c.realizableDictCmu > 0) && !wallCoeffsModelControl();
}
