// makePatchFieldImpl (fv_patch_field.cuh), family inletOutlet:
//     atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega}
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega} (OpenFOAM atmBoundaryLayer.C, v2412): Richards-Hoxey log-law
    // profile evaluated per boundary face from the face-centre height z = Cf.zDir - d. Params come from
    // include/ABLConditions (foam_field_reader parses them). Each is an inletOutlet in OpenFOAM (the Velocity, K and
    // Epsilon classes derive from inletOutletFvPatchField): the profile is the refValue, the constructor seeds
    // valueFraction 1 and the patch value from the profile (or the file's `value` under initABL false), and updateCoeffs
    // switches each face on the flux sign, so a face the flow leaves by is zeroGradient. Built as a plain fixedValue, an
    // outflow face held the profile. CONTROL BRAE_CONTROL_ATM_INLET_FIXED_VALUE=1: the fixedValue, as before.
    // u* = kappa|Uref|/ln((Zref+z0)/z0):
    //   U(z)=(u*/kappa)ln((z+z0)/z0)flowDir ; k=u*^2/sqrt(Cmu) ; eps=u*^3/(kappa(z+z0)) ; omega=u*/(sqrt(Cmu)kappa(z+z0)).
    // OF defaults C1=0,C2=1 -> k is height-constant. z clamped >=0 at/below the ground plane (OF max(z-d,0)).
    auto atmInlet = [&](std::vector<T> profile) -> std::unique_ptr<fvPatchField<T>>
    {
        static const bool fixedValueCtl = std::getenv("BRAE_CONTROL_ATM_INLET_FIXED_VALUE") != nullptr;
        if (fixedValueCtl)
        {
            return std::make_unique<FixedValuePatchField<T>>(p, false, T{}, std::move(profile));
        }
        std::vector<T> value = profile;
        if (!d.ablInit)
        {
            value = readValueOf();
            if (value.size() != static_cast<std::size_t>(p.size))
            {
                throw std::runtime_error("brae: " + d.type + " on patch '" + p.name + "' says initABL false but has "
                                         "no `value` to keep; OpenFOAM requires one there (IOobjectOption::MUST_READ).");
            }
        }
        auto pf = std::make_unique<InletOutletPatchField<T>>(p, false, T{}, std::move(profile), std::move(value),
                                                             /*extrapolateIfAbsent=*/false);
        pf->seedValueFraction(1.0);
        return pf;
    };
    // atmBoundaryLayer::flowDir() and zDir() (atmBoundaryLayer.C:129-162): the direction over its magnitude, OpenFOAM
    // stopping on a magnitude below SMALL. zDir was taken as given, so a zDir of (0 0 2) measured heights twice over
    const auto ablUnitDir = [](const vector& v, const char* key, const std::string& patch)
    {
        const scalar m = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
        if (m < scalar(1e-15))
        {
            throw std::runtime_error("brae: patch '" + patch + "': magnitude of " + key + " = " + std::to_string(m)
                                     + " vector must be greater than zero (atmBoundaryLayer.C:129-162, OpenFOAM stops "
                                     "on it).");
        }
        return vector{v.x / m, v.y / m, v.z / m};
    };
    if (d.type == "atmBoundaryLayerInletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            const scalar kap = d.ablKappa, z0 = d.ablZ0;
            // Uref signed, as OpenFOAM takes it (atmBoundaryLayer.C:165-180); this took its magnitude
            const scalar Ustar = kap * d.ablUref / std::log((d.ablZref + z0) / z0);
            const vector fh = ablUnitDir(d.ablFlowDir, "flowDir", p.name);
            const vector zh = ablUnitDir(d.ablZDir, "zDir", p.name);
            // OF measures the profile from the PATCH's own lowest point, not from z = 0:
            //   Un = (Ustar/kappa)*log(((zDir & Cf) - groundMin - d + z0)/z0),  groundMin = zDir & ppMin
            // (atmBoundaryLayer.C:218-224). turbineSiting's terrain sits near z = 1000 m, so leaving
            // groundMin out replaces the boundary layer with the logarithm of the altitude -- a ~40%
            // error in the inlet velocity that still converges to a plausible-looking wind field.
            const scalar groundMin = p.ppMin.x*zh.x + p.ppMin.y*zh.y + p.ppMin.z*zh.z;
            std::vector<vector> vals(p.size);
            for (label i = 0; i < p.size; ++i)
            {
                const vector& c = p.Cf[i];
                scalar zr = c.x*zh.x + c.y*zh.y + c.z*zh.z - groundMin - d.ablD;
                if (zr < 0) zr = 0;
                const scalar Um = (Ustar / kap) * std::log((zr + z0) / z0);
                vals[i] = vector{fh.x*Um, fh.y*Um, fh.z*Um};
            }
            return atmInlet(std::move(vals));
        }
        else throw std::runtime_error("brae: atmBoundaryLayerInletVelocity is a velocity (vector) BC");
    }
    if (d.type == "atmBoundaryLayerInletK" || d.type == "atmBoundaryLayerInletEpsilon" || d.type == "atmBoundaryLayerInletOmega")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            const scalar kap = d.ablKappa, z0 = d.ablZ0, Cmu = d.ablCmu;
            const scalar Ustar = kap * d.ablUref / std::log((d.ablZref + z0) / z0);   // signed (atmBoundaryLayer.C:165-180)
            const vector zh = ablUnitDir(d.ablZDir, "zDir", p.name);
            const bool isK = (d.type == "atmBoundaryLayerInletK"), isEps = (d.type == "atmBoundaryLayerInletEpsilon");
            // Same origin as the velocity above: zDir & boundBox(patch points).min().
            const scalar groundMin = p.ppMin.x*zh.x + p.ppMin.y*zh.y + p.ppMin.z*zh.z;
            std::vector<scalar> vals(p.size);
            for (label i = 0; i < p.size; ++i)
            {
                const vector& c = p.Cf[i];
                scalar zr = c.x*zh.x + c.y*zh.y + c.z*zh.z - groundMin - d.ablD;
                if (zr < 0) zr = 0;
                // The YGCJ factor sqrt(C1*log((z+z0)/z0) + C2) rides on k (atmBoundaryLayer.C:238-240)
                // and epsilon (:252-254) but NOT omega (:258-267). At the defaults C1=0, C2=1 it is
                // IEEE-exactly 1; the ygcj guard skips the multiply entirely there so the five green
                // turbineSiting gates stay bit-identical by construction.
                const bool   ygcj = (d.ablC1 != 0.0 || d.ablC2 != 1.0);
                const scalar fac  = ygcj ? std::sqrt(d.ablC1 * std::log((zr + z0) / z0) + d.ablC2)
                                         : scalar(1);
                vals[i] = isK   ? fac * Ustar*Ustar / std::sqrt(Cmu)
                        : isEps ? fac * Ustar*Ustar*Ustar / (kap * (zr + z0))
                                :       Ustar / (std::sqrt(Cmu) * kap * (zr + z0));
            }
            return atmInlet(std::move(vals));
        }
        else throw std::runtime_error("brae: atmBoundaryLayerInlet{K,Epsilon,Omega} is a scalar BC");
    }
