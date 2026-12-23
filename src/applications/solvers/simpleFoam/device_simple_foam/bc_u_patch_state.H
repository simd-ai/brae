// U's patch state written with the field; advective's updateCoeffs
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    std::map<std::string, std::string> DeviceSimpleSolver::UPatchStateEntries(int precision) const
    {
        std::map<std::string, std::string> out;
        const auto key = [](const std::string& k) -> std::string
        {
            std::string s = "        " + k;
            if (s.size() < 24)
            {
                s.resize(24, ' ');
            }
            else
            {
                s += ' ';
            }
            return s;
        };
        for (const FixedShearStressU& e : fixedShearU_)
        {
            std::ostringstream os;
            os << std::setprecision(precision);
            os << key("tau") << "(" << e.tau0.x << " " << e.tau0.y << " " << e.tau0.z << ");\n";
            out[e.name] += os.str();
        }
        for (const PidControlU& e : pidU_)
        {
            std::ostringstream os;
            os << std::setprecision(precision);
            os << key("deltaP") << e.c.deltaP << ";\n";
            os << key("upstream") << e.c.upstream << ";\n";
            os << key("downstream") << e.c.downstream << ";\n";
            os << key("shapeFactor") << e.c.shapeFactor << ";\n";
            if (e.c.pName != "p")
            {
                os << key("p") << e.c.pName << ";\n";
            }
            if (e.c.rhoName != "none")
            {
                os << key("rho") << e.c.rhoName << ";\n";
            }
            os << key("P") << e.c.P << ";\n";
            os << key("I") << e.c.I << ";\n";
            os << key("D") << e.c.D << ";\n";
            os << key("error") << e.error << ";\n";
            os << key("errorIntegral") << e.errorIntegral << ";\n";
            out[e.name] += os.str();
        }
        for (const activeBaffle::Baffle& b : activeBaffles_)
        {
            out[b.name] += activeBaffle::writeEntries(b, precision, key);
        }
        return out;
    }

    void DeviceSimpleSolver::updateAdvective()
    {
        if (!hasAdvective_)
        {
            return;
        }
        if (advScheme_ < 0)
        {
            throw std::runtime_error("brae: an advective U patch reached its first update with no ddt scheme set "
                                     "(setAdvectiveDdtScheme)");
        }
        if (UbOld_[0].size() != static_cast<std::size_t>(dbU_.comp[0].n))
        {
            throw std::runtime_error("brae: an advective U patch reached its first update before the step's old-time patch "
                                     "values were taken (advanceTime)");
        }
        // CONTROL BRAE_CONTROL_ADVECTIVE_EULER_FORM=1: backward's case takes Euler's form. CONTROL
        // BRAE_CONTROL_ADVECTIVE_LINF_IGNORED=1: no relaxation towards fieldInf. CONTROL BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT=1:
        // valueFraction 0, the patch a zeroGradient one (the update skipped, the construction coefficients kept)
        static const bool eulerForm = std::getenv("BRAE_CONTROL_ADVECTIVE_EULER_FORM") != nullptr;
        static const bool lInfIgnored = std::getenv("BRAE_CONTROL_ADVECTIVE_LINF_IGNORED") != nullptr;
        static const bool zeroGradient = std::getenv("BRAE_CONTROL_ADVECTIVE_ZEROGRADIENT") != nullptr;
        if (zeroGradient)
        {
            return;
        }
        const bool backward = advScheme_ == 1 && !eulerForm;
        const DeviceBuffer<scalar>* o[3] = {&UbOld_[0], &UbOld_[1], &UbOld_[2]};
        const DeviceBuffer<scalar>* oo[3] = {&UbOld2_[0], &UbOld2_[1], &UbOld2_[2]};
        const DeviceBuffer<scalar>* f[3] = {&advFInf_[0], &advFInf_[1], &advFInf_[2]};
        DeviceBuffer<scalar> noLInf;
        if (lInfIgnored)
        {
            noLInf.copyFrom(std::vector<scalar>(advLInf_.size(), scalar(-1.0e+15)));
        }
        deviceUpdateAdvective(dbU_, advMask_, advSpeed_, phiBnd_, o, backward ? oo : nullptr, deltaT_, backward,
                              lInfIgnored ? noLInf : advLInf_, f);
    }
