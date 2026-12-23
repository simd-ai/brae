// fv_patch_field.cuh, family wallFunctions:
//     the sublayer blender of a patch entry
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// THE SUBLAYER BLENDER of one patch dictionary (wallFunctionBlenders.C:58-83). Every class derived from the four that read
// it reads `blending` and `n` in its base constructor: a word that is none of the five is refused there
// (Enum::getOrDefault, FatalIOError) and so is an `n` below zero (getCheckOrDefault with scalarMinMax::ge(0)), whether
// the class then uses them or not. Only nutkWallFunction, nutUWallFunction, epsilonWallFunction and omegaWallFunction use
// them (their calcNut / calculate); the derived atmospheric and rough classes override that and never do, so there the
// entries are checked and dropped, as OpenFOAM drops them. On the four, a blender other than the condition's default is
// run only by a driver whose closures blend per face (WallFunctionScope naming carriesWallBlending) and refused by name
// everywhere else. CONTROL BRAE_CONTROL_WALL_BLENDING_DEFAULT=1: every condition that names a blender other than its
// default runs its default; =<blender> (one of the five words): it runs that blender, with the default n, instead. The
// second form is for nutkWallFunction's and nutUWallFunction's `max`, which IS their stepwise default (yPlusLam is where
// nutVis and nutLog cross), so only another blender can tell a run that dropped it. Deliberately wrong
template <typename T>
WallBlender resolveWallBlender(const PatchFieldData<T>& d)
{
    const bool derived = d.type == "nutkRoughWallFunction" || d.type == "atmNutkWallFunction"
                      || d.type == "atmNutWallFunction" || d.type == "atmNutUWallFunction"
                      || d.type == "atmEpsilonWallFunction" || d.type == "atmOmegaWallFunction";
    const bool reads = readsWallBlender(d.type);
    if (!reads && !derived)
    {
        return WallBlender{};
    }
    const std::string who = "brae: boundaryField/" + d.name + " (" + d.type + ")";
    const int named = d.wfBlending.empty() ? -2 : wallBlendOf(d.wfBlending);
    if (named == -1)
    {
        throw std::runtime_error(who + " sets `blending " + d.wfBlending + "`, which is none of stepwise, max, binomial, "
                                 "exponential and tanh; OpenFOAM refuses it (wallFunctionBlenders.C:35-46, 68-74).");
    }
    if (d.hasWfBlendN && !(d.wfBlendN >= scalar(0)))
    {
        throw std::runtime_error(who + " sets `n " + std::to_string(d.wfBlendN) + "`; OpenFOAM requires n >= 0 "
                                 "(wallFunctionBlenders.C:75-81).");
    }
    if (!reads)
    {
        return WallBlender{};
    }
    const WallBlender def = defaultWallBlender(d.type);
    WallBlender b;
    b.kind = (named >= 0) ? named : def.kind;
    b.n = d.hasWfBlendN ? d.wfBlendN : def.n;
    static const char* const asDefault = std::getenv("BRAE_CONTROL_WALL_BLENDING_DEFAULT");
    const bool other = b.kind != def.kind || (b.kind == static_cast<int>(WallBlend::Binomial) && b.n != def.n);
    if (other && asDefault)
    {
        const int instead = wallBlendOf(asDefault);
        WallBlender c = def;
        if (instead >= 0)
        {
            c.kind = instead;
        }
        static bool said = false;
        if (!said)
        {
            std::printf("  *** CONTROL MODE: every wall function that names a blender runs %s instead. This run is "
                        "deliberately wrong. ***\n",
                        instead >= 0 ? wallBlendName(instead) : "its own default");
            said = true;
        }
        return c;
    }
    if (other && !(wallFunctionCarried() & carriesWallBlending))
    {
        throw std::runtime_error(who + " sets `blending " + std::string(wallBlendName(b.kind))
                                 + (b.kind == static_cast<int>(WallBlend::Binomial) ? "` with n " + std::to_string(b.n)
                                                                                     : std::string("`"))
                                 + "; this driver's closures run the condition's default only ("
                                 + wallBlendName(def.kind) + "), which through the buffer layer is another nut, epsilon "
                                 "or omega (wallFunctionBlenders.H). Refused rather than run the default.");
    }
    return b;
}

