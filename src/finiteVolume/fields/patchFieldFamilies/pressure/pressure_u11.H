// fv_patch_field.cuh, family pressure:
//     the U11 conditions, outletMachNumberPressure, supersonicFreestream and the family's clock
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// uniformDensityHydrostaticPressure (OF uniformDensityHydrostaticPressureFvPatchScalarField): a fixedValue whose
// updateCoeffs sets pRefValue + rho*((g & Cf) - (g & pRefPoint)) (:126-142), g the case's (caseGravity). The dictionary
// constructor reads rho, pRefValue and pRefPoint, all required, and the `value` entry, or evaluates without one
// (:60-69). The file's value stands until the first update: brae puts it back with startFromValue where a driver hands
// the first update over (DeviceSimpleSolver's drivers at the pressure assembly, rhoCentralFoam at :287's
// p.correctBoundaryConditions()), as rotatingWallVelocity's. On a moving mesh the value follows Cf at every evaluate.
// CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the formula from the start (rotatingWallVelocity's control).
class UniformDensityHydrostaticPressurePatchField : public FixedValuePatchField<scalar>
{
public:
    UniformDensityHydrostaticPressurePatchField(
        const FvPatch& p,
        scalar rho,
        scalar pRefValue,
        const vector& pRefPoint,
        const vector& g,
        std::vector<scalar> fileValues)
        : FixedValuePatchField<scalar>(
              p,
              false,
              scalar(0),
              fileValues.empty() ? hydrostatic(p, rho, pRefValue, pRefPoint, g) : fileValues),
          rho_(rho),
          pRefValue_(pRefValue),
          pRefPoint_(pRefPoint),
          g_(g),
          startValue_(std::move(fileValues))
    {
        FixedValuePatchField<scalar>::evaluate({});
    }
    void evaluate(const std::vector<scalar>& internal) override
    {
        if (storing_)
        {
            FixedValuePatchField<scalar>::evaluate(internal);
            return;
        }
        storing_ = true;
        this->setStoredValues(hydrostaticValues());
        storing_ = false;
        startPending_ = false;
    }
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        firstUpdate_ = hydrostaticValues();
        storing_ = true;
        this->setStoredValues(startValue_);
        storing_ = false;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<scalar>& firstUpdateValues() const override
    {
        return startPending_ ? firstUpdate_ : this->value();
    }
    // what updateCoeffs sets, on the patch's current face centres
    std::vector<scalar> hydrostaticValues() const
    {
        return hydrostatic(this->patch_, rho_, pRefValue_, pRefPoint_, g_);
    }
    scalar rho() const { return rho_; }
    scalar pRefValue() const { return pRefValue_; }
    const vector& pRefPoint() const { return pRefPoint_; }

private:
    // pRefValue_ + rho_*((g.value() & patch().Cf()) - (g.value() & pRefPoint_)), in OpenFOAM's order
    static std::vector<scalar> hydrostatic(
        const FvPatch& p,
        scalar rho,
        scalar pRefValue,
        const vector& pRefPoint,
        const vector& g)
    {
        // CONTROL BRAE_CONTROL_HYDROSTATIC_PREF_ONLY=1: pRefValue alone, the rho*g term dropped. The start hold's control
        // does not move interFoam, which reads p_rgh's patch values first at the assembly that sets the formula (the
        // row's gate stayed at 4.5e-10 under it, Arrhenius 6726371)
        static const bool prefOnly = std::getenv("BRAE_CONTROL_HYDROSTATIC_PREF_ONLY") != nullptr;
        const scalar gRef = g.x*pRefPoint.x + g.y*pRefPoint.y + g.z*pRefPoint.z;
        std::vector<scalar> v(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
        {
            const std::size_t k = static_cast<std::size_t>(i);
            const scalar gCf = g.x*p.Cf[k].x + g.y*p.Cf[k].y + g.z*p.Cf[k].z;
            v[k] = prefOnly ? pRefValue : pRefValue + rho*(gCf - gRef);
        }
        return v;
    }
    scalar rho_;
    scalar pRefValue_;
    vector pRefPoint_;
    vector g_;
    bool storing_ = false;
    std::vector<scalar> startValue_;    // the `value` entry, empty when the file has none
    std::vector<scalar> firstUpdate_;   // the formula, while the file's value stands (startPending_)
    bool startPending_ = false;
};

// A Function1<vector> of time (Function1<vector>::New): `constant (x y z)`, a bare `(x y z)`, or a `table` of (t (x y z))
// points -- inline, as `table;` with `<key>Coeffs { values ...; }` (how OpenFOAM writes it, Table.C:103-124), or as a
// `{ type table; values ...; }` dictionary -- under TableBase's defaults, clamp and linear (TableBase.C:72-86). Any other
// form is refused by name.
class VectorFunction1
{
public:
    static VectorFunction1 read(
        const FoamDict& e,
        const std::string& key,
        const std::string& who)
    {
        VectorFunction1 f;
        std::vector<std::string> toks;
        std::string type;
        const FoamDict* coeffs = nullptr;
        if (const std::vector<std::string>* v = literalEntry(e, key))
        {
            toks = *v;
            if (!toks.empty() && std::isalpha(static_cast<unsigned char>(toks.front()[0])))
            {
                type = toks.front();
                toks.erase(toks.begin());
            }
            if (type == "table" && toks.empty())
            {
                coeffs = e.subDict(key + "Coeffs");
            }
        }
        else if (const FoamDict* d = e.subDict(key))
        {
            type = d->wordOr("type", "");
            coeffs = d;
        }
        else
        {
            throw std::runtime_error(who + "Required entry '" + key + "' missing.");
        }
        // TableBase reads outOfBounds and interpolationScheme from the dictionary the table is built on (TableBase.C:69-86):
        // the `{ type table; ... }` entry itself, else <key>Coeffs, else (an inline table with no <key>Coeffs) the patch
        // dictionary (Function1New.C:121-132)
        const FoamDict* keysFrom = coeffs ? coeffs : e.subDict(key + "Coeffs");
        if (!keysFrom)
        {
            keysFrom = &e;
        }
        const auto word = [&](const char* k)
        {
            const std::vector<std::string>* o = literalEntry(*keysFrom, k);
            return (o && !o->empty()) ? o->front() : std::string();
        };
        // CONTROL BRAE_CONTROL_TABLE_KEYS_IGNORED=1 (applyTableKeys, foam_field_reader.cuh): clamped and linear, as before
        static const bool keysIgnored = std::getenv("BRAE_CONTROL_TABLE_KEYS_IGNORED") != nullptr;
        f.keys_ = keysIgnored ? TableKeys()
                              : readTableKeys(word("outOfBounds"), word("interpolationScheme"), who + "`" + key + "`");
        if (coeffs)
        {
            if (literalEntry(*coeffs, "file"))
            {
                throw std::runtime_error(who + "`" + key + "` sets `file`; brae carries the table's own values.");
            }
            const std::vector<std::string>* v = literalEntry(*coeffs, "values");
            if (!v)
            {
                throw std::runtime_error(who + "`" + key + "` is a table with no `values`.");
            }
            toks = *v;
        }
        std::vector<scalar> num;
        for (const std::string& t : toks)
        {
            std::string w;
            for (char c : t)
            {
                w += (c == '(' || c == ')') ? ' ' : c;
            }
            std::istringstream in(w);
            for (std::string x; in >> x;)
            {
                char* end = nullptr;
                const double d = std::strtod(x.c_str(), &end);
                if (!end || end == x.c_str() || *end != '\0')
                {
                    throw std::runtime_error(who + "`" + key + "` holds `" + x + "`, which brae does not read as a number "
                                             "of a constant vector or a table.");
                }
                num.push_back(static_cast<scalar>(d));
            }
        }
        if (type.empty() || type == "constant")
        {
            if (num.size() != 3)
            {
                throw std::runtime_error(who + "`" + key + "` is not a constant `(x y z)`.");
            }
            f.table_.emplace_back(scalar(0), vector{num[0], num[1], num[2]});
            return f;
        }
        if (type != "table")
        {
            throw std::runtime_error(who + "`" + key + "` is a `" + type + "` Function1; brae carries `constant` and "
                                     "`table` for it.");
        }
        // `N( ... )`: the list's size before its points
        if (num.size() % 4 == 1 && static_cast<std::size_t>(num.front())*4 == num.size() - 1)
        {
            num.erase(num.begin());
        }
        if (num.size() < 4 || num.size() % 4 != 0)
        {
            throw std::runtime_error(who + "`" + key + "` is not a table of (t (x y z)) points.");
        }
        for (std::size_t i = 0; i < num.size(); i += 4)
        {
            f.table_.emplace_back(num[i], vector{num[i + 1], num[i + 2], num[i + 3]});
            if (f.table_.size() > 1 && !(f.table_.back().first > f.table_[f.table_.size() - 2].first))
            {
                throw std::runtime_error(who + "`" + key + "`'s times do not increase; OpenFOAM's table stops on that.");
            }
        }
        return f;
    }

    // TableBase<vector>::value (TableBase.C:270-294) under clamp: the end values outside the table, the point itself on
    // one, else w0*y0 + w1*y1 with w0 = (t1 - t)/(t1 - t0), w1 = 1 - w0 (linearInterpolationWeights.C:136-148). Under
    // another outOfBounds or the spline, the shared table rules (tableBound, tableWeights)
    vector value(scalar t) const
    {
        if (table_.size() > 1 && !keys_.defaults())
        {
            const int side = tableBound(keys_.bounding, table_.front().first, table_.back().first, t, "table");
            if (side != 0)
            {
                return side < 0 ? table_.front().second : table_.back().second;
            }
            std::vector<scalar> smp(table_.size());
            for (std::size_t i = 0; i < smp.size(); ++i)
            {
                smp[i] = table_[i].first;
            }
            int idx[4];
            scalar w[4];
            const int n = tableWeights(smp, t, keys_.spline, idx, w);
            const vector& a = table_[static_cast<std::size_t>(idx[0])].second;
            vector v{w[0]*a.x, w[0]*a.y, w[0]*a.z};
            for (int i = 1; i < n; ++i)
            {
                const vector& b = table_[static_cast<std::size_t>(idx[i])].second;
                v.x += w[i]*b.x;
                v.y += w[i]*b.y;
                v.z += w[i]*b.z;
            }
            return v;
        }
        if (table_.size() == 1 || t <= table_.front().first)
        {
            return table_.front().second;
        }
        if (t >= table_.back().first)
        {
            return table_.back().second;
        }
        for (std::size_t i = 1; i < table_.size(); ++i)
        {
            if (t == table_[i].first)
            {
                return table_[i].second;
            }
            if (t < table_[i].first)
            {
                const scalar w0 = (table_[i].first - t)/(table_[i].first - table_[i - 1].first);
                const scalar w1 = scalar(1) - w0;
                const vector& a = table_[i - 1].second;
                const vector& b = table_[i].second;
                vector v{w0*a.x, w0*a.y, w0*a.z};
                v.x += w1*b.x;
                v.y += w1*b.y;
                v.z += w1*b.z;
                return v;
            }
        }
        return table_.back().second;
    }

    const TableKeys& tableKeys() const { return keys_; }

private:
    std::vector<std::pair<scalar, vector>> table_;
    TableKeys keys_;
};

// uniformTotalPressure (uniformTotalPressureFvPatchScalarField.C): totalPressure whose p0 is a Function1 of time, sampled
// at every updateCoeffs (:151). The drivers on DeviceSimpleSolver refresh their p0 buffer from the field's data
// (collectTimeVaryingP0); a driver that evaluates the patch object sets the time first (setTimeValue).
class UniformTotalPressurePatchField : public TotalPressurePatchField<scalar>
{
public:
    // p0's slot starts as totalPressure's does (the reader's p0), so a driver that samples the Function1 itself and never
    // calls setTimeValue (the rhoSimpleFoam mirror, DeviceSimpleSolver's tvP0_) reads what it read before. MEASURED with a
    // zero there: rho_p0_written_table_vs_openfoam's restart arms p 1.37 from OpenFOAM (Arrhenius 6726377)
    UniformTotalPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        bool p0Uniform,
        scalar p0Uval,
        std::vector<scalar> p0Vals,
        Function1 p0)
        : TotalPressurePatchField<scalar>(p, valueUniform, valueUval, std::move(valueVals), p0Uniform, p0Uval,
                                          std::move(p0Vals)),
          p0F_(std::move(p0))
    {
    }
    void setTimeValue(scalar t)
    {
        // CONTROL BRAE_CONTROL_UNIFORM_TOTAL_PRESSURE_FROZEN=1: p0 as the patch was built with it (rhoCentralFoam's too)
        static const bool frozen = std::getenv("BRAE_CONTROL_UNIFORM_TOTAL_PRESSURE_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        this->setMappedP0(std::vector<scalar>(static_cast<std::size_t>(this->patch_.size), p0F_.value(t)));
    }

private:
    Function1 p0F_;
};

// rotatingTotalPressure (rotatingTotalPressureFvPatchScalarField.C): totalPressure on U_b plus the rotation velocity
// om ^ (Cf - axisHat*(axisHat & Cf)), om = omega(t), axisHat = om/mag(om) (:101-122). p0 is totalPressure's field.
class RotatingTotalPressurePatchField : public TotalPressurePatchField<scalar>
{
public:
    RotatingTotalPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        bool p0Uniform,
        scalar p0Uval,
        std::vector<scalar> p0Vals,
        VectorFunction1 omega)
        : TotalPressurePatchField<scalar>(p, valueUniform, valueUval, std::move(valueVals), p0Uniform, p0Uval,
                                          std::move(p0Vals)),
          omega_(std::move(omega))
    {
    }
    void setTimeValue(scalar t) { time_ = t; }
    std::vector<vector> rotationVelocity() const
    {
        return rotationVelocity(this->patch_.Cf, this->patch_.size, omega_.value(time_));
    }
    // om ^ (patch().Cf() - axisHat*(axisHat & patch().Cf())), in OpenFOAM's order
    static std::vector<vector> rotationVelocity(
        const std::vector<vector>& Cf,
        label n,
        const vector& om)
    {
        const scalar magOm = std::sqrt(om.x*om.x + om.y*om.y + om.z*om.z);
        const vector a{om.x/magOm, om.y/magOm, om.z/magOm};
        std::vector<vector> r(static_cast<std::size_t>(n));
        for (label i = 0; i < n; ++i)
        {
            const vector& c = Cf[static_cast<std::size_t>(i)];
            const scalar ac = a.x*c.x + a.y*c.y + a.z*c.z;
            const vector d{c.x - a.x*ac, c.y - a.y*ac, c.z - a.z*ac};
            r[static_cast<std::size_t>(i)] = vector{om.y*d.z - om.z*d.y, om.z*d.x - om.x*d.z, om.x*d.y - om.y*d.x};
        }
        return r;
    }
    void updateFromPatchVelocity(
        const std::vector<vector>& Ub,
        const std::vector<vector>& Ucell,
        const std::vector<scalar>& rhob) override
    {
        // CONTROL BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION=1: U_b alone (the device solvers' control too)
        static const bool noRotation = std::getenv("BRAE_CONTROL_ROTATING_TOTAL_PRESSURE_NO_ROTATION") != nullptr;
        const std::vector<vector> rot = noRotation ? std::vector<vector>{} : rotationVelocity();
        std::vector<vector> Up(Ub.size());
        for (std::size_t i = 0; i < Ub.size(); ++i)
        {
            const vector& r = i < rot.size() ? rot[i] : vector{0, 0, 0};
            Up[i] = vector{Ub[i].x + r.x, Ub[i].y + r.y, Ub[i].z + r.z};
        }
        TotalPressurePatchField<scalar>::updateFromPatchVelocity(Up, Ucell, rhob);
    }
    const VectorFunction1& omega() const { return omega_; }

private:
    VectorFunction1 omega_;
    scalar time_ = 0;
};

// syringePressure's state and updateCoeffs (syringePressureFvPatchScalarField.C), for every driver that carries it: the
// syringe's volume Vs(t) (:148-184), and the mass it holds, ams, advanced at every updateCoeffs from the value it held at
// the start of the time index (:187-228)
struct SyringeState
{
    scalar Ap = 0, Sp = 0, VsI = 0, tas = 0, tae = 0, tds = 0, tde = 0, psI = 0, psi = 0;
    scalar ams = 0, ams0 = 0;
    long curTimeIndex = -1;

    scalar Vs(scalar t) const
    {
        if (t < tas)
        {
            return VsI;
        }
        else if (t < tae)
        {
            return VsI + 0.5*Ap*Sp*((t - tas)*(t - tas))/(tae - tas);
        }
        else if (t < tds)
        {
            return VsI + 0.5*Ap*Sp*(tae - tas) + Ap*Sp*(t - tae);
        }
        else if (t < tde)
        {
            return VsI + 0.5*Ap*Sp*(tae - tas) + Ap*Sp*(tds - tae) + Ap*Sp*(t - tds)
                 - 0.5*Ap*Sp*((t - tds)*(t - tds))/(tde - tds);
        }
        return VsI + 0.5*Ap*Sp*(tae - tas) + Ap*Sp*(tds - tae) + 0.5*Ap*Sp*(tde - tds);
    }
    // (psI*VsI + ams/psi)/Vs(t): the constructor's value (:70-71) and every update's (:223)
    scalar pressure(scalar t) const
    {
        return (psI*VsI + ams/psi)/Vs(t);
    }
    // :195-219: fluxTerm is sum((p_b*psi)*phi) of a volumetric flux, sum(phi) of a mass flux
    scalar update(
        long timeIndex,
        scalar t,
        scalar deltaT,
        scalar fluxTerm)
    {
        if (curTimeIndex != timeIndex)
        {
            ams0 = ams;
            curTimeIndex = timeIndex;
        }
        ams = ams0 + deltaT*fluxTerm;
        return pressure(t);
    }
};

// syringePressure (syringePressureFvPatchScalarField.C): a fixedValue whose dictionary constructor reads Ap, Sp, VsI,
// tas, tae, tds, tde, psI, psi and ams, all required, and sets the value from them at the start time -- the `value` entry
// is not read (:48-73). The state is advanced by the drivers that carry it (carriesSyringePressure).
class SyringePressurePatchField : public FixedValuePatchField<scalar>
{
public:
    SyringePressurePatchField(
        const FvPatch& p,
        const SyringeState& state,
        scalar startTime)
        : FixedValuePatchField<scalar>(p, true, state.pressure(startTime), {}),
          state_(state)
    {
        FixedValuePatchField<scalar>::evaluate({});
    }
    SyringeState& state() { return state_; }
    const SyringeState& state() const { return state_; }
    // the step's time and deltaT, for a driver that holds the patch itself (interFoam); a new time is a new time index
    void setClock(
        scalar t,
        scalar deltaT)
    {
        if (t != time_)
        {
            ++clockIndex_;
        }
        time_ = t;
        deltaT_ = deltaT;
    }
    // updateCoeffs (:187-228) on phi's patch values as they stand: a volumetric flux weighs them with the face's own
    // value and psi
    void advance(
        const std::vector<scalar>& phi,
        bool massFlux)
    {
        // CONTROL BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN=1: the value the patch starts from, held (every driver's)
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        const std::vector<scalar> pb = this->value();
        scalar fluxTerm = 0;
        for (std::size_t i = 0; i < pb.size() && i < phi.size(); ++i)
        {
            fluxTerm += massFlux ? phi[i] : (pb[i]*state_.psi)*phi[i];
        }
        const scalar ps = state_.update(clockIndex_, time_, deltaT_, fluxTerm);
        this->setStoredValues(std::vector<scalar>(static_cast<std::size_t>(this->patch_.size), ps));
    }

private:
    SyringeState state_;
    scalar time_ = -std::numeric_limits<scalar>::max();
    scalar deltaT_ = 0;
    long clockIndex_ = 0;
};

// plenumPressure's state and updateCoeffs (plenumPressureFvPatchScalarField.C:179-301), for every driver that carries it.
// timeScale 0 only (the factory refuses another): then the value is p_new itself, lerp(p_old, p_new, 1) (:296-300),
// and p's old time is not read.
struct PlenumState
{
    scalar gamma = 0, R = 0, supplyMassFlowRate = 0, supplyTotalTemperature = 0, plenumVolume = 0;
    scalar plenumDensity = 0, plenumDensityOld = 1, plenumTemperature = 0, plenumTemperatureOld = 300;
    scalar rho = 1;
    bool hasRho = false;
    scalar inletAreaRatio = 1, inletDischargeCoefficient = 1;
    long timeIndex = -1;

    // :198-276, the plenum's density, temperature and pressure for this patch's mass flow rate out of it (-gSum(rho*phi)
    // of a volumetric flux, -gSum(phi) of a mass flux), returning the plenum pressure
    scalar advance(
        long index,
        scalar dt,
        scalar massFlowRate)
    {
        if (timeIndex != index)
        {
            timeIndex = index;
            plenumDensityOld = plenumDensity;
            plenumTemperatureOld = plenumTemperature;
        }
        const scalar cv = R/(gamma - 1);
        const scalar cp = R*gamma/(gamma - 1);
        plenumDensity = plenumDensityOld + (dt/plenumVolume)*(supplyMassFlowRate - massFlowRate);
        plenumTemperature = plenumTemperatureOld
                          + (dt/(plenumDensity*cv*plenumVolume))
                          * (supplyMassFlowRate*(cp*supplyTotalTemperature - cv*plenumTemperature)
                             - massFlowRate*R*plenumTemperature);
        return plenumDensity*R*plenumTemperature;
    }
    // :278-294, a face's new value from the plenum pressure, U_b, the face's current value and its flux
    scalar faceValue(
        scalar plenumPressure,
        const vector& U,
        scalar p,
        scalar phi) const
    {
        const vector Ur{U.x/inletAreaRatio, U.y/inletAreaRatio, U.z/inletAreaRatio};
        const scalar Ue = Ur.x*Ur.x + Ur.y*Ur.y + Ur.z*Ur.z;
        const scalar r = 1.0 - (gamma - 1.0)*Ue/(2.0*gamma*R*plenumTemperature);
        const scalar a = (1.0 - r)/(r*r*inletDischargeCoefficient*inletDischargeCoefficient);
        const scalar s = 2.0/(1.0 + std::sqrt(1.0 + 4.0*a));
        const scalar t = std::pow(s, gamma/(gamma - 1.0));
        const scalar w = (phi >= 0) ? scalar(1) : scalar(0);   // pos0(phi)
        // lerp(t*plenumPressure, max(p, plenumPressure), w), (1 - w)*a + w*b (Scalar.H:326-329)
        return (scalar(1) - w)*(t*plenumPressure) + w*std::max(p, plenumPressure);
    }
};

// plenumPressure (plenumPressureFvPatchScalarField.C): a fixedValue whose dictionary constructor reads its `value` and
// gamma, R, supplyMassFlowRate, supplyTotalTemperature, plenumVolume, plenumDensity, plenumTemperature,
// inletAreaRatio, inletDischargeCoefficient (required), rho and timeScale (optional) (:63-91). Advanced by the drivers
// that carry it (carriesPlenumPressure).
class PlenumPressurePatchField : public FixedValuePatchField<scalar>
{
public:
    PlenumPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        const PlenumState& state)
        : FixedValuePatchField<scalar>(p, valueUniform, valueUval, std::move(valueVals)),
          state_(state)
    {
        FixedValuePatchField<scalar>::evaluate({});
    }
    PlenumState& state() { return state_; }
    const PlenumState& state() const { return state_; }
    // the step's time and deltaT, for a driver that holds the patch itself (interFoam); a new time is a new time index
    void setClock(
        scalar t,
        scalar deltaT)
    {
        if (t != time_)
        {
            ++clockIndex_;
        }
        time_ = t;
        deltaT_ = deltaT;
    }
    // updateCoeffs (:179-301) on phi's and U's patch values as they stand; a volumetric flux needs `rho` and a mass flux
    // must not have it, as OpenFOAM stops otherwise (:213-243)
    void advance(
        const std::vector<scalar>& phi,
        const std::vector<vector>& U,
        bool massFlux)
    {
        if (massFlux == state_.hasRho)
        {
            throw std::runtime_error("brae: plenumPressure patch '" + this->patch_.name + "': " + (massFlux
                ? std::string("The density must be not specified when using a mass flux.")
                : std::string("The density must be specified when using a volumetric flux."))
                + " (plenumPressureFvPatchScalarField.C:213-243)");
        }
        static const bool frozen = std::getenv("BRAE_CONTROL_PRESSURE_FAMILY_STATE_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        std::vector<scalar> pb = this->value();
        // CONTROL BRAE_CONTROL_PLENUM_RHO_ONE=1: the volumetric flux weighted by 1, not by `rho` (unit VTP)
        static const bool rhoOne = std::getenv("BRAE_CONTROL_PLENUM_RHO_ONE") != nullptr;
        const scalar rho = rhoOne ? scalar(1) : state_.rho;
        scalar sum = 0;
        for (std::size_t i = 0; i < pb.size() && i < phi.size(); ++i)
        {
            sum += massFlux ? phi[i] : rho*phi[i];
        }
        const scalar plenumPressure = state_.advance(clockIndex_, deltaT_, -sum);
        for (std::size_t i = 0; i < pb.size() && i < phi.size() && i < U.size(); ++i)
        {
            pb[i] = state_.faceValue(plenumPressure, U[i], pb[i], phi[i]);
        }
        this->setStoredValues(pb);
    }

private:
    PlenumState state_;
    scalar time_ = -std::numeric_limits<scalar>::max();
    scalar deltaT_ = 0;
    long clockIndex_ = 0;
};

// outletMachNumberPressure on p: a fixedValue (outletMachNumberPressureFvPatchScalarField.H:118) holding the file's `value`
// until the first update, whose value every update sets from the patch's mean Mach number (.C:142-242). Built only for a
// driver that makes that update (carriesOutletMachNumber), with the dictionary constructor's entries (.C:58-76)
class OutletMachNumberPressurePatchField : public FixedValuePatchField<scalar>
{
public:
    OutletMachNumberPressurePatchField(
        const FvPatch& p,
        bool valueUniform,
        scalar valueUval,
        std::vector<scalar> valueVals,
        const OutletMachNumberPressureCoeffs& coeffs)
        : FixedValuePatchField<scalar>(p, valueUniform, valueUval, std::move(valueVals)),
          coeffs_(coeffs)
    {
        FixedValuePatchField<scalar>::evaluate({});
    }
    const OutletMachNumberPressureCoeffs& coeffs() const { return coeffs_; }

private:
    OutletMachNumberPressureCoeffs coeffs_;
};

// supersonicFreestream on U: a mixed (supersonicFreestreamFvPatchVectorField.H:96) constructed with refValue = the file's
// `value`, refGrad 0 and valueFraction 1 (.C:76-84), not evaluated; every update sets refValue and valueFraction from p's,
// psi's and T's patch values (.C:155-285). Built only for a driver that makes that update (carriesSupersonicFreestream)
class SupersonicFreestreamPatchField : public MixedPatchField<vector>
{
public:
    SupersonicFreestreamPatchField(
        const FvPatch& p,
        bool valueUniform,
        vector valueUval,
        std::vector<vector> valueVals,
        std::vector<vector> readValue,
        const SupersonicFreestreamCoeffs& coeffs)
        : MixedPatchField<vector>(p, valueUniform, valueUval, std::move(valueVals), /*velocitySign*/ true,
                                  /*freestream*/ false, std::move(readValue)),
          coeffs_(coeffs)
    {
        this->seedValueFraction(1);
    }
    const SupersonicFreestreamCoeffs& coeffs() const { return coeffs_; }

private:
    SupersonicFreestreamCoeffs coeffs_;
};

// the time the U11 conditions sample their Function1s at (db().time().timeOutputValue()), on a pressure's patches, for a
// driver that evaluates the patch objects
template <typename PatchList>
inline void setPressureFamilyTime(
    PatchList& boundary,
    scalar t)
{
    for (auto& b : boundary)
    {
        if (auto* u = dynamic_cast<UniformTotalPressurePatchField*>(b.get()))
        {
            u->setTimeValue(t);
        }
        if (auto* r = dynamic_cast<RotatingTotalPressurePatchField*>(b.get()))
        {
            r->setTimeValue(t);
        }
    }
}

// ...and, for syringePressure and plenumPressure, the step's deltaT beside it (their updateCoeffs integrate their state
// over deltaTValue(), syringePressureFvPatchScalarField.C:199, plenumPressureFvPatchScalarField.C:194)
template <typename PatchList>
inline void setPressureFamilyClock(
    PatchList& boundary,
    scalar t,
    scalar deltaT)
{
    setPressureFamilyTime(boundary, t);
    for (auto& b : boundary)
    {
        // ...and uniformJump's table on a host-coupled pair (JumpCyclicPatchField)
        if (auto* jp = dynamic_cast<JumpCyclicPatchField*>(b.get()))
        {
            jp->setJumpTime(t);
        }
        // ...and a fan's rpm and dm in mode nonDimensional on a host-coupled pair (FanPatchField)
        if (auto* fp = dynamic_cast<FanPatchField*>(b.get()))
        {
            fp->setFanTime(t);
        }
        if (auto* sp = dynamic_cast<SyringePressurePatchField*>(b.get()))
        {
            sp->setClock(t, deltaT);
        }
        if (auto* pp = dynamic_cast<PlenumPressurePatchField*>(b.get()))
        {
            pp->setClock(t, deltaT);
        }
    }
}

