// fv_patch_field.cuh, family wallFunctions:
//     WallFunctionCoeffs, the coefficients each wall function reads from its own entry
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// OpenFOAM's wallFunctionCoefficients (wallFunctionCoefficients.C:60-79): Cmu, kappa, E and the yPlusLam
// they imply, read by EVERY wall-function patch field from ITS OWN dictionary entry -- nut's entry for
// the nut wall function, epsilon's entry for epsilonWallFunction, omega's for omegaWallFunction. A
// model-wide value is not what OpenFOAM runs: turbineSiting writes `kappa 0.4` on its terrain patches
// and 0.41 everywhere else. Item 16h-port. Defaults are OpenFOAM's when the entry writes none.
struct WallFunctionCoeffs
{
    scalar Cmu   = 0.09;
    scalar kappa = 0.41;
    scalar E     = 9.8;
    // omegaWallFunction's OWN beta1, read from the PATCH dictionary with its own default
    // (omegaWallFunctionFvPatchScalarField.C:404-409, `beta1_(dict.getOrDefault<scalar>("beta1", 0.075))`)
    // and used in omegaVis at :222. It is NOT the model's beta1: a case writing
    // `kOmegaSSTCoeffs { beta1 0.08; }` changes the EQUATION's blend and leaves the wall at 0.075, and
    // brae used the model's at the wall -- a silent substitution on any case that sets it.
    scalar beta1 = 0.075;
    // epsilonWallFunction's OWN `lowReCorrection`, read from the PATCH dictionary with its own
    // default (epsilonWallFunctionFvPatchScalarField.C:414,
    // `lowReCorrection_(dict.getOrDefault("lowReCorrection", false))`). It gates TWO things per face,
    // both on the patch's own flag: epsilon0 takes the VISCOUS branch where y+ < yPlusLam (:242), and
    // the wall production G0 is dropped ENTIRELY on such a face (:338, `!lowReCorrection_ ||
    // (yPlus > yPlusLam)`) rather than scaled.
    //
    // TRI-STATE, and deliberately: -1 means "this patch's flag was not filled, fall back to the
    // model-wide KEpsilonCoeffs::epsLowRe". Only the drivers that resolve it PER PATCH set 0 or 1;
    // the drivers that still collapse the switch to one flag for every wall leave it -1 and keep
    // exactly the answer they had. One field rather than a value plus a `set` bool, so the two
    // cannot disagree.
    signed char lowRe = -1;
    // the patch's sublayer blender and its binomial exponent (wallFunctionBlenders.C:58-83), resolved by the factory
    // (makePatchField) for the four conditions whose calculation reads it, each with its own default: a WallBlend code
    // (nut_wall_function.cuh). -1 on every other condition, and on a patch built outside the factory
    int    blend = -1;
    scalar blendN = -1;
    // wallFunctionCoefficients.C:40-52: ten fixed-point iterations of ypl = log(max(E ypl, 1))/kappa from 11.
    scalar yPlusLam() const
    {
        scalar ypl = 11.0;
        for (int i = 0; i < 10; ++i)
        {
            ypl = std::log(std::max(E * ypl, scalar(1))) / kappa;
        }
        return ypl;
    }
};

