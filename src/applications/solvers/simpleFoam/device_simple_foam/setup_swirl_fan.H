// set-up: swirlFanVelocity pairs on U
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // swirlFanVelocity on U (SwirlFanSpec): the pair, its two runs in cyc_'s face order, the geometry calcFanJump reads,
        // and p's patch values on the pair as p was constructed. CONTROL BRAE_CONTROL_SWIRL_JUMP_IGNORED=1: the jump never
        // formed, the file's held throughout (the swirl rows' fail-proof).
        {
            std::vector<label> start(fvp.size(), -1);
            std::vector<const CyclicInterface*> byPatch(fvp.size(), nullptr);
            label off = 0;
            for (const auto& c : cyclics)
            {
                start[static_cast<std::size_t>(c.patch)] = off;
                byPatch[static_cast<std::size_t>(c.patch)] = &c;
                off += static_cast<label>(c.faceCells.size());
            }
            for (const auto& c : cyclics)
            {
                const std::size_t pi = static_cast<std::size_t>(c.patch);
                const std::size_t ni = static_cast<std::size_t>(c.nbrPatch);
                const SwirlFanSpec* here = U.boundary[pi]->swirlFanSpec();
                const SwirlFanSpec* there = U.boundary[ni]->swirlFanSpec();
                if ((here == nullptr) != (there == nullptr))
                {
                    throw std::runtime_error(
                        "brae: patch '" + fvp[here ? pi : ni].name + "' of U is a swirlFanVelocity and its cyclic neighbour '"
                        + fvp[here ? ni : pi].name + "' is not. The other side reads the owner's jump through its own "
                        "class (fixedJumpFvPatchField.C:156-170 refCasts the neighbour); refused rather than apply it to "
                        "one side.");
                }
                // the OWNER side, cyclicPolyPatch::owner(): index() < neighbPatchID()
                if (!here || c.patch > c.nbrPatch)
                {
                    continue;
                }
                const std::string who = "brae: swirlFanVelocity on patch '" + fvp[pi].name + "'";
                const CyclicInterface* nc = byPatch[ni];
                if (!nc || nc->faceCells.size() != c.faceCells.size() || c.ami || !c.amiOffsets.empty())
                {
                    throw std::runtime_error(who + ": its neighbour is not a one-to-one cyclic of the same size, and the "
                                             "device carries a jump on U across a one-to-one pair only.");
                }
                if (!c.translational || cyc_.rotational)
                {
                    throw std::runtime_error(who + " sits on a rotational cyclic, whose neighbour velocity turns "
                                             "(transform(forwardT, ...) in jumpCyclicFvPatchField.C:110-118); the jump "
                                             "on U is carried across a translational pair only. Refused.");
                }
                // the field calcFanJump reads by name (patch().lookupPatchField, swirlFanVelocityFvPatchField.C:43-53):
                // this solver's pressure is `p` and its flux `phi`, a volumetric one (no division by rho, :55-58), or
                // rhoSimpleFoam's mass flux, divided by rho's patch value (setCompressible checks `rho`)
                if (here->pName != "p")
                {
                    throw std::runtime_error(who + " names `p " + here->pName + "`; this solver's pressure is `p`, the "
                                             "only one ported here.");
                }
                if (here->phiName != "phi")
                {
                    throw std::runtime_error(who + " names `phi " + here->phiName + "`; this solver's flux is `phi`, the "
                                             "only one ported here.");
                }
                // p.relax() runs whenever relaxationFactors/fields names p (a factor of 1 included), and its blend is
                // field arithmetic, whose result re-evaluates every coupled patch from the cells (GeometricField.C:1094,
                // GeometricFieldFunctions.C:99, coupledFvPatchField.H:198-204): the operator== then leaves p's two
                // sides of the pair the plain cyclic's interpolation, without the fan's jump, and pEqn.H's
                // U.correctBoundaryConditions() reads a deltaP of zero or an ulp there. MEASURED (local OpenFOAM v2412,
                // the bc_rows swirl baffle): simpleFoam with `fields { p 1; }` writes a jump of exactly 0 (2.0 without
                // the entry) and its premise against a plain cyclic U is 0; rhoSimpleFoam's under SIMPLEC with `p 1` is
                // 2.0e-12 (1.281e-01 without). This path carries the unrelaxed pair only. Refused.
                if (ctl_.pRelax() < 1 || ctl_.relaxFieldPNamed)
                {
                    throw std::runtime_error(who + " reads p's patch values on the pair after p.relax(), which "
                                             "relaxationFactors/fields runs on p here (factor "
                                             + std::to_string(ctl_.pRelax()) + "): the relaxed field's pair is the plain "
                                             "cyclic's interpolation without the fan's jump (GeometricField.C:1094, "
                                             "GeometricFieldFunctions.C:99), which this path does not form. Refused.");
                }
                SwirlPair s;
                s.spec = *here;
                s.ownPatch = static_cast<label>(pi);
                s.nbrPatch = static_cast<label>(ni);
                s.ownStart = start[pi];
                s.nbrStart = start[ni];
                s.n = static_cast<label>(c.faceCells.size());
                s.ownCells = c.faceCells;
                s.nbrCells = c.nbrFaceCells;
                s.ownW = c.weights;
                s.nbrW = nc->weights;
                swirlFanGeometry(s.spec, fvp[pi], s.tanDir, s.rMag);
                // THE JUMP REACHES grad(U) AND U's PATCH VALUE HERE, NOT THE MOMENTUM SOURCES. OpenFOAM's H and the
                // predictor's source take the neighbour less the jump (fvMatrix::addBoundarySource reads
                // patchNeighbourField, fvMatrix.C:176-220); brae's do not. That is exact for a component U is not solved
                // in (fvMatrix::H zeroes it, fvMatrix.C:1363-1378; solveSegregated skips it), so the swirl's direction
                // has to be the mesh's empty one: a 2-D case with the fan's axis and origin in its plane. The bound is
                // round-off on a unit vector (1e-16 in-plane on the bc_rows fixture).
                for (label i = 0; i < s.n; ++i)
                {
                    const vector& t = s.tanDir[static_cast<std::size_t>(i)];
                    const scalar cmpt[3] = {t.x, t.y, t.z};
                    for (int k = 0; k < 3; ++k)
                    {
                        if (sd_.valid(k) && std::abs(cmpt[k]) > scalar(1e-12))
                        {
                            throw std::runtime_error(
                                who + ": its swirl has a component along a direction U is solved in (face " + std::to_string(i)
                                + ", component " + std::to_string(k) + ", " + std::to_string(cmpt[k]) + " of the unit "
                                "direction). That component reaches the momentum predictor's and H's boundary sources "
                                "(fvMatrix::addBoundarySource, fvMatrix.C:176-220), which brae does not carry; only a swirl "
                                "along a 2-D mesh's empty direction is ported. Refused.");
                        }
                    }
                }
                // p as constructed on the two sides: a plain cyclic evaluates from p's cells (cyclicFvPatchField.C:71-74,
                // coupledFvPatchField::evaluate); a jump cyclic that reads a `value` keeps it (setSwirlStartPressure)
                s.pOwn.resize(static_cast<std::size_t>(s.n));
                s.pNbr.resize(static_cast<std::size_t>(s.n));
                for (label i = 0; i < s.n; ++i)
                {
                    const std::size_t k = static_cast<std::size_t>(i);
                    const scalar po = p.internal[static_cast<std::size_t>(s.ownCells[k])];
                    const scalar pn = p.internal[static_cast<std::size_t>(s.nbrCells[k])];
                    s.pOwn[k] = s.ownW[k]*po + (scalar(1) - s.ownW[k])*pn;
                    s.pNbr[k] = s.nbrW[k]*pn + (scalar(1) - s.nbrW[k])*po;
                }
                // fixedJump's jump from the field's construction (fixedJumpFvPatchField.C:83-88): what fvc::grad(U) reads
                // until U's first updateCoeffs, at the first momentum assembly (validate()'s nut included)
                s.jump = s.spec.fileJump;
                swirlPairs_.push_back(std::move(s));
            }
            if (!swirlPairs_.empty())
            {
                if (!amis.empty())
                {
                    throw std::runtime_error(
                        "brae: a swirlFanVelocity on a mesh that also carries a cyclicAMI pair. The jump on U is carried "
                        "on the cyclic interface only; refused rather than leave the AMI's gradient without it.");
                }
                for (int k = 0; k < 3; ++k)
                {
                    cyc_.uJump[k] = DeviceBuffer<scalar>(static_cast<std::size_t>(cyc_.n));
                }
                cyc_.uJumpOn = true;
                uploadSwirlJump();
                if (std::getenv("BRAE_CONTROL_SWIRL_JUMP_IGNORED") != nullptr)
                {
                    std::printf("  *** CONTROL MODE (BRAE_CONTROL_SWIRL_JUMP_IGNORED): swirlFanVelocity's jump is never "
                                "formed, the file's held. This run is deliberately wrong. ***\n");
                }
            }
        }
