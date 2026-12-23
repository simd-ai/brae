// set-up: p's pressure family (hydrostatic, syringe, plenum, outletMachNumber, rotatingTotalPressure) and
// supersonicFreestream
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // p's uniformDensityHydrostaticPressure patches (updateHydrostaticP)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* h = dynamic_cast<const UniformDensityHydrostaticPressurePatchField*>(p.boundary[pi].get()))
                {
                    const std::vector<scalar> v = h->hydrostaticValues();
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        uhFacesP_.push_back(off + i);
                        uhValueP_.push_back(v[static_cast<std::size_t>(i)]);
                        relaxFacesP_.push_back(off + i);
                    }
                }
                off += fvp[pi].size;
            }
        }
        // p's syringePressure and plenumPressure patches (updatePressureFamilyState). plenumPressure's mass flow rate is
        // -gSum(rho*phi) of a volumetric flux, which needs its `rho`, and -gSum(phi) of a mass flux, which must not have one:
        // OpenFOAM stops at the first updateCoeffs otherwise (plenumPressureFvPatchScalarField.C:213-243)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* sp = dynamic_cast<const SyringePressurePatchField*>(p.boundary[pi].get()))
                {
                    syringeP_.push_back(SyringeP{fvp[pi].name, off, fvp[pi].size, sp->state()});
                }
                if (const auto* pp = dynamic_cast<const PlenumPressurePatchField*>(p.boundary[pi].get()))
                {
                    plenumP_.push_back(PlenumP{fvp[pi].name, off, fvp[pi].size, pp->state()});
                }
                if (dynamic_cast<const SyringePressurePatchField*>(p.boundary[pi].get())
                    || dynamic_cast<const PlenumPressurePatchField*>(p.boundary[pi].get()))
                {
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        relaxFacesP_.push_back(off + i);
                    }
                }
                off += fvp[pi].size;
            }
        }
        // p's outletMachNumberPressure patches (updateOutletMachP): a fixedValue whose value pEqn.H's matrix construction
        // sets, which p.relax() then blends with prevIter as it does the hydrostatic and plenum faces (relaxFacesP_)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* om = dynamic_cast<const OutletMachNumberPressurePatchField*>(p.boundary[pi].get()))
                {
                    OutletMachP e;
                    e.name = fvp[pi].name;
                    e.start = off;
                    e.count = fvp[pi].size;
                    e.c = om->coeffs();
                    e.magSf.assign(fvp[pi].magSf.begin(), fvp[pi].magSf.begin() + fvp[pi].size);
                    outletMachP_.push_back(std::move(e));
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        relaxFacesP_.push_back(off + i);
                    }
                }
                off += fvp[pi].size;
            }
        }
        // U's supersonicFreestream patches (updateSupersonicFreestreamU): mixed faces (mixedMask), whose stored values the
        // assembly's fvc::grad(U) reads (UbStored_, as every mixed U face's)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* ss = dynamic_cast<const SupersonicFreestreamPatchField*>(U.boundary[pi].get()))
                {
                    SupersonicU e;
                    e.name = fvp[pi].name;
                    e.start = off;
                    e.count = fvp[pi].size;
                    e.c = ss->coeffs();
                    e.nf.assign(fvp[pi].nf.begin(), fvp[pi].nf.begin() + fvp[pi].size);
                    e.faceCells.assign(fvp[pi].faceCells.begin(), fvp[pi].faceCells.begin() + fvp[pi].size);
                    supersonicU_.push_back(std::move(e));
                }
                off += fvp[pi].size;
            }
        }
        // p's rotatingTotalPressure patches (updateTotalPressure)
        {
            label off = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                if (const auto* r = dynamic_cast<const RotatingTotalPressurePatchField*>(p.boundary[pi].get()))
                {
                    RotatingTotalP e;
                    e.start = off;
                    e.Cf.assign(fvp[pi].Cf.begin(), fvp[pi].Cf.begin() + fvp[pi].size);
                    e.omega = r->omega();
                    rotTotalP_.push_back(std::move(e));
                }
                off += fvp[pi].size;
            }
        }
