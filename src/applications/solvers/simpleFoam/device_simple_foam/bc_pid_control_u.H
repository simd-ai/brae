// pressurePIDControlInletVelocity
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // pressurePIDControlInletVelocity on U: each patch's faces, geometry and zones, and the controller's state as the
    // dictionary constructor leaves it (.C:125-150): Q the flux of the value read, error and errorIntegral read, the old
    // ones zero, the time index the construction's. A zone face on a boundary is refused by name: faceZoneAverage takes it
    // from the patch values of a master face (...Templates.C:58-66), which brae does not form here.
    void DeviceSimpleSolver::setPidControlU(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U)
    {
        std::vector<label> faces;
        label offset = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const label n = fvp[pi].size;
            const auto* pid = dynamic_cast<const PressurePIDControlInletVelocityPatchField*>(U.boundary[pi].get());
            for (label i = 0; i < n; ++i)
            {
                faces.push_back(pid ? 1 : 0);
            }
            if (pid && n > 0)
            {
                const std::string who = "brae: U patch '" + fvp[pi].name + "' (pressurePIDControlInletVelocity): ";
                // under a mass flux the controller's rho is the patch's `rho` averaged by area (.C:240-247), formed in
                // updatePIDControlU; the name is checked by setCompressible, where the flux is known to be one
                PidControlU e;
                e.name = fvp[pi].name;
                e.start = offset;
                e.count = n;
                e.c = pid->controls();
                const std::vector<vector>& v = pid->value();
                scalar q = 0;
                for (label i = 0; i < n; ++i)
                {
                    const std::size_t f = static_cast<std::size_t>(fvp[pi].start + i);
                    const vector sf = g.Sf()[f];
                    e.nf.push_back(fvp[pi].nf[static_cast<std::size_t>(i)]);
                    e.Sf.push_back(sf);
                    e.magSf.push_back(g.magSf()[f]);
                    const vector& u = v[static_cast<std::size_t>(i)];
                    q += u.x*sf.x + u.y*sf.y + u.z*sf.z;
                }
                e.Q = -q;
                e.error = e.c.error;
                e.errorIntegral = e.c.errorIntegral;
                e.timeIndex = pfTimeIndex_;
                const auto zone = [&](
                    const std::vector<label>& labels,
                    const std::string& zoneName) -> std::vector<PidZoneFace>
                {
                    std::vector<PidZoneFace> out;
                    for (const label f : labels)
                    {
                        if (f < 0 || f >= m.nFaces())
                        {
                            throw std::runtime_error(who + "faceZone '" + zoneName + "' names face " + std::to_string(f) +
                                                     ", which the mesh does not have.");
                        }
                        if (f >= m.nInternalFaces())
                        {
                            throw std::runtime_error(who + "faceZone '" + zoneName + "' holds boundary face " +
                                                     std::to_string(f) + "; brae averages a zone's internal faces only.");
                        }
                        PidZoneFace z;
                        z.own = m.owner()[static_cast<std::size_t>(f)];
                        z.nei = m.neighbour()[static_cast<std::size_t>(f)];
                        z.w = g.weights()[static_cast<std::size_t>(f)];
                        z.da = g.magSf()[static_cast<std::size_t>(f)];
                        z.cf = g.Cf()[static_cast<std::size_t>(f)];
                        out.push_back(z);
                    }
                    return out;
                };
                e.up = zone(e.c.upstreamFaces, e.c.upstream);
                e.down = zone(e.c.downstreamFaces, e.c.downstream);
                pidU_.push_back(std::move(e));
            }
            offset += n;
        }
        if (!pidU_.empty())
        {
            pidFaceU_.copyFrom(faces);
        }
    }

    // pressurePIDControlInletVelocity's updateCoeffs on U (pressurePIDControlInletVelocityFvPatchVectorField.C:211-348), at
    // every update point of U, with the p cells as they stand there:
    //   a new time index first rolls Q, error and errorIntegral into their old values (.C:228-234);
    //   Q = -gSum(U_b & Sf) of the value before this update (.C:258);
    //   the zones' area and area-weighted centre and linearInterpolate(p) (...Templates.C:34-75, .C:42-63), whence L,
    //   L/A and the measured drop (.C:262-296);
    //   QTarget and QMeasured, transient or steady (.C:299-313), the errors (.C:316-318), and U_b = -nf*(QTarget + P*error
    //   + I*errorIntegral + D*errorDifferential)/A (.C:321-329).
    // CONTROL BRAE_CONTROL_PID_CONTROL_FROZEN=1: the patch held at its file value (the rows' wrong form).
    // CONTROL BRAE_CONTROL_PID_CONTROL_RHO_ONE=1: rho 1 under a mass flux, the volumetric controller's
    void DeviceSimpleSolver::updatePIDControlU()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_PID_CONTROL_FROZEN") != nullptr;
        static const bool pidRhoOne = std::getenv("BRAE_CONTROL_PID_CONTROL_RHO_ONE") != nullptr;
        if (pidU_.empty() || frozen)
        {
            return;
        }
        std::vector<scalar> rhoPid;
        if (compressible_ && !pidRhoOne)
        {
            static const bool rhoThermoBnd = std::getenv("BRAE_CONTROL_RHO_THERMO_BOUNDARY") != nullptr;
            const bool registered = ofUpdatePoints_ && !rhoThermoBnd && rhoBndP_.size() == rhoBnd_.size();
            rhoPid = registered ? rhoBndP_.host() : rhoBnd_.host();
        }
        const std::vector<scalar> pc = dp_.host();
        std::vector<scalar> rv[3];
        for (int k = 0; k < 3; ++k)
        {
            rv[k] = dbU_.comp[k].refValue.host();
        }
        const bool steady = ddtScheme_ == DdtScheme::steadyState;
        const scalar vSmall = 1.0e-300;   // VSMALL, double precision
        for (PidControlU& e : pidU_)
        {
            if (e.timeIndex != pfTimeIndex_)
            {
                e.timeIndex = pfTimeIndex_;
                e.oldQ = e.Q;
                e.oldError = e.error;
                e.oldErrorIntegral = e.errorIntegral;
            }
            // the density: 1 on a volumetric flux; on a mass flux gSum(rhop*magSf)/gSum(magSf) of the registered rho's
            // patch values (.C:236-247) -- pEqn.H:105-109's of the iteration before at both of U's update points (UEqn's
            // matrix and pEqn.H:87), the rho totalPressure's head reads (updateTotalPressure)
            scalar rho = 1;
            if (compressible_ && !pidRhoOne)
            {
                scalar rhoA = 0;
                scalar sumA = 0;
                for (label i = 0; i < e.count; ++i)
                {
                    const std::size_t j = static_cast<std::size_t>(i);
                    const std::size_t f = static_cast<std::size_t>(e.start + i);
                    rhoA += rhoPid[f]*e.magSf[j];
                    sumA += e.magSf[j];
                }
                rho = rhoA/sumA;
            }
            scalar patchA = 0;
            scalar q = 0;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                patchA += e.magSf[j];
                q += rv[0][f]*e.Sf[j].x + rv[1][f]*e.Sf[j].y + rv[2][f]*e.Sf[j].z;
            }
            e.Q = -q;
            // faceZoneAverage of the face centres and of linearInterpolate(p), lambda*(p_P - p_N) + p_N
            // (surfaceInterpolationScheme.C:270)
            const auto average = [&](
                const std::vector<PidZoneFace>& zf,
                scalar& area,
                vector& xAvg,
                scalar& pAvg)
            {
                area = 0;
                xAvg = vector{0, 0, 0};
                pAvg = 0;
                for (const PidZoneFace& z : zf)
                {
                    const scalar pf = z.w*(pc[static_cast<std::size_t>(z.own)] - pc[static_cast<std::size_t>(z.nei)])
                                    + pc[static_cast<std::size_t>(z.nei)];
                    area += z.da;
                    xAvg = vector{xAvg.x + z.da*z.cf.x, xAvg.y + z.da*z.cf.y, xAvg.z + z.da*z.cf.z};
                    pAvg += z.da*pf;
                }
                const scalar div = area + vSmall;
                xAvg = vector{xAvg.x/div, xAvg.y/div, xAvg.z/div};
                pAvg /= div;
            };
            scalar Aa = 0;
            scalar Ab = 0;
            vector xa{0, 0, 0};
            vector xb{0, 0, 0};
            scalar pa = 0;
            scalar pb = 0;
            average(e.up, Aa, xa, pa);
            average(e.down, Ab, xb, pb);
            const vector dx{xa.x - xb.x, xa.y - xb.y, xa.z - xb.z};
            const scalar L = std::sqrt(dx.x*dx.x + dx.y*dx.y + dx.z*dx.z);
            const scalar LbyALinear = L/(Aa - Ab)*std::log(Aa/Ab);
            const scalar LbyAStep = L/2*(1/Aa + 1/Ab);
            const scalar LbyA = (1 - e.c.shapeFactor)*LbyALinear + e.c.shapeFactor*LbyAStep;
            const scalar deltaP = pa - pb;
            const scalar a = (1/(Ab*Ab) - 1/(Aa*Aa))/(2*rho);
            scalar QTarget = 0;
            scalar QMeasured = 0;
            if (!steady)
            {
                const scalar b = LbyA/pfDeltaT_;
                const scalar c = -LbyA/pfDeltaT_*e.oldQ;
                QTarget = (-b + std::sqrt(b*b - 4*a*(c - e.c.deltaP)))/(2*a);
                QMeasured = (-b + std::sqrt(b*b - 4*a*(c - deltaP)))/(2*a);
            }
            else
            {
                QTarget = std::sqrt(e.c.deltaP/a);
                QMeasured = std::sqrt(deltaP/a);
            }
            e.error = QTarget - QMeasured;
            e.errorIntegral = e.oldErrorIntegral + 0.5*(e.error + e.oldError);
            const scalar errorDifferential = e.oldError - e.error;
            const scalar s = QTarget + e.c.P*e.error + e.c.I*e.errorIntegral + e.c.D*errorDifferential;
            for (label i = 0; i < e.count; ++i)
            {
                const std::size_t j = static_cast<std::size_t>(i);
                const std::size_t f = static_cast<std::size_t>(e.start + i);
                rv[0][f] = (-e.nf[j].x*s)/patchA;
                rv[1][f] = (-e.nf[j].y*s)/patchA;
                rv[2][f] = (-e.nf[j].z*s)/patchA;
            }
        }
        for (int k = 0; k < 3; ++k)
        {
            dbU_.comp[k].refValue.copyFrom(rv[k]);
        }
        if (freestreamStored())
        {
            deviceStoreRefValues(dbU_, pidFaceU_, UbStored_);
        }
    }
