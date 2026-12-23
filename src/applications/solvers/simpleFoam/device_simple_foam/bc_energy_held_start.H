// the energy's held start
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // OpenFOAM's thermo is built on T's patch values as read: heThermo::init puts he(p_b, T_b) on he's patches
    // (heThermo.C:58-93, :79) and heRhoThermo::calculate (heRhoThermo.C:34-150, called at :159) inverts it back to T_b and
    // forms psi_b, rho_b, mu_b and alpha_b from it, so createFields' rho and validate()'s alphat_b (rho_b nut_b/Prt) take the
    // file's value on a held patch. The first EEqn assembly evaluates T there (gradientEnergyFvPatchScalarField.C:109,
    // mixedEnergyFvPatchScalarField.C:118) and sets he's coefficients from it; he's value stands until the EEqn solve
    // evaluates he, after which thermo.correct() takes T_b from it. The energy boundary's coefficients are T's, converted,
    // from the start: nothing reads them before that assembly
    void DeviceSimpleSolver::holdEnergyStart(
        const std::vector<label>& idx,
        const std::vector<scalar>& heHeld)
    {
        if (idx.empty())
        {
            return;
        }
        const std::size_t n = static_cast<std::size_t>(dbHe_.n);
        if (!compressible_ || idx.size() != heHeld.size() || dbHe_.ioStored.size() != n || dbHe_.ioFresh.size() != n)
        {
            throw std::runtime_error("brae: holdEnergyStart before setCompressible, or with faces off the energy boundary");
        }
        std::vector<scalar> st = dbHe_.ioStored.host();
        std::vector<label> fr = dbHe_.ioFresh.host();
        for (std::size_t i = 0; i < idx.size(); ++i)
        {
            const std::size_t j = static_cast<std::size_t>(idx[i]);
            if (j >= n)
            {
                throw std::runtime_error("brae: holdEnergyStart was handed a face off the energy boundary");
            }
            st[j] = heHeld[i];
            fr[j] = 1;
        }
        dbHe_.ioStored.copyFrom(st);
        dbHe_.ioFresh.copyFrom(fr);
        heldEnergyIdx_ = idx;
    }

    void DeviceSimpleSolver::setHeldEnergyFresh(label fresh)
    {
        if (heldEnergyIdx_.empty())
        {
            return;
        }
        std::vector<label> fr = dbHe_.ioFresh.host();
        for (const label j : heldEnergyIdx_)
        {
            fr[static_cast<std::size_t>(j)] = fresh;
        }
        dbHe_.ioFresh.copyFrom(fr);
    }
