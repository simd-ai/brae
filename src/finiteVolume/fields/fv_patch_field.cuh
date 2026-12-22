#pragma once
// brae::fvPatchField<T>, boundary-condition base + the core concrete types, mirroring
// OpenFOAM fvPatchField. evaluate() sets the boundary face VALUES from the internal field;
// snGrad() is the surface-normal gradient. Matrix-coupling coefficients (valueInternalCoeffs
// etc.) come with Phase 3 (assembly). Unsupported types throw, no silent fallback.
#include "cf_types.cuh"
#include "planar_interpolation.cuh"
#include "fv_patch.cuh"
#include "fv_patch_field_mapper.cuh"
#include "wedge_patch.cuh"   // the axisymmetric constraint patch's rotation tensors
#include "foam_field_reader.cuh"
#include "cf_pstream.cuh"
#include "foam_dict.cuh"   // isCoupledInterfaceType
#include "mapped_file_cpp.cuh"   // turbulentDigitalFilterInlet's mean and R
#include "turbulent_digital_filter_inlet_cpp.cuh"
#include "turbulent_dfsem_inlet_cpp.cuh"
#include "turbulent_inlet_cpp.cuh"
#include "mach_number_patch_fields.cuh"   // outletMachNumberPressure's and supersonicFreestream's entries
#include "nut_wall_function.cuh"          // UPlusTableCase: nutTabulatedWallFunction's table on its patch
#include <ctime>
#include <optional>
#include <limits>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

namespace brae {

#include "patchFieldFamilies/wallFunctions/wall_function_coeffs.cuh"
#include "patchFieldFamilies/jump/jump_specs.cuh"
#include "patchFieldFamilies/wallFunctions/wall_function_specs.cuh"
#include "patchFieldFamilies/basic/basic_fv_patch_field.cuh"
#include "patchFieldFamilies/codedExpr/coded_expr_uniform_fixed_value.cuh"
#include "patchFieldFamilies/pressure/pressure_total.cuh"
#include "patchFieldFamilies/velocityInlets/velocity_inlets_normal_flow_rate.cuh"
#include "patchFieldFamilies/mapped/mapped_time_varying.cuh"
#include "patchFieldFamilies/basic/basic_zero_gradient.cuh"
#include "patchFieldFamilies/wallFunctions/wall_function_epsilon_k.cuh"
#include "patchFieldFamilies/basic/basic_fixed_gradient.cuh"
#include "patchFieldFamilies/multiphase/multiphase_contact_angles.cuh"
#include "patchFieldFamilies/pressure/pressure_fixed_flux.cuh"
#include "patchFieldFamilies/basic/basic_no_slip_empty.cuh"
#include "patchFieldFamilies/constraint/constraint_symmetry_slip.cuh"
#include "patchFieldFamilies/wallVelocity/wall_velocity_translating.cuh"
#include "patchFieldFamilies/constraint/constraint_wedge.cuh"
#include "patchFieldFamilies/basic/basic_calculated.cuh"
#include "patchFieldFamilies/wallFunctions/wall_function_nut.cuh"
#include "patchFieldFamilies/basic/basic_mixed.cuh"
#include "patchFieldFamilies/multiphase/multiphase_flow_rate_alpha.cuh"
#include "patchFieldFamilies/pressureVelocity/pressure_velocity_flux.cuh"
#include "patchFieldFamilies/velocityInlets/velocity_inlets_outlets_geometric.cuh"
#include "patchFieldFamilies/pressureVelocity/pressure_velocity_par_slip.cuh"
#include "patchFieldFamilies/multiphase/multiphase_prgh.cuh"
#include "patchFieldFamilies/inletOutlet/inlet_outlet_freestream.cuh"
#include "patchFieldFamilies/inletOutlet/inlet_outlet_advective.cuh"
#include "patchFieldFamilies/turbulentInlets/turbulent_inlets_synthetic.cuh"
#include "patchFieldFamilies/mapped/mapped_family.cuh"
#include "patchFieldFamilies/turbulentInlets/turbulent_inlets_ras.cuh"
#include "patchFieldFamilies/inletOutlet/inlet_outlet_outlet_inlet.cuh"
#include "patchFieldFamilies/pressureVelocity/pressure_velocity_piov.cuh"
#include "patchFieldFamilies/constraint/constraint_coupled.cuh"
#include "patchFieldFamilies/jump/jump_cyclic.cuh"
#include "patchFieldFamilies/common/common_inlet_or_value.cuh"
#include "patchFieldFamilies/wallVelocity/wall_velocity_rotating.cuh"
#include "patchFieldFamilies/pressure/pressure_family_scope.cuh"
#include "patchFieldFamilies/thermal/thermal_scopes.cuh"
#include "patchFieldFamilies/common/common_entry_helpers.cuh"
#include "patchFieldFamilies/pressure/pressure_u11.cuh"
#include "patchFieldFamilies/function1/function1_fixed_profile.cuh"
#include "patchFieldFamilies/basic/basic_direction_mixed.cuh"
#include "patchFieldFamilies/genericUpdate/generic_update_conditions.cuh"
#include "patchFieldFamilies/jump/jump_active_baffle.cuh"
#include "patchFieldFamilies/genericUpdate/generic_update_scope.cuh"
#include "patchFieldFamilies/wallFunctions/wall_function_scope.cuh"
template <typename T>
std::unique_ptr<fvPatchField<T>> makePatchFieldImpl(const FvPatch& p, const PatchFieldData<T>& d);

#include "patchFieldFamilies/common/common_process_flags.cuh"
#include "patchFieldFamilies/velocityInlets/velocity_inlets_flow_rate_density.cuh"
#include "patchFieldFamilies/common/common_type_names.cuh"
#include "patchFieldFamilies/velocityInlets/velocity_inlets_make_scaled_profile.cuh"
#include "patchFieldFamilies/wallFunctions/wall_function_blender.cuh"
#include "patchFieldFamilies/inletOutlet/inlet_outlet_make_freestream_bc.cuh"
template <typename T>
std::unique_ptr<fvPatchField<T>> makePatchField(const FvPatch& p, const PatchFieldData<T>& d)
{
    std::unique_ptr<fvPatchField<T>> f = makePatchFieldImpl<T>(p, d);
    if (f)
    {
        // ...and the patch's own `lowReCorrection`, 0 or 1 rather than -1: the reader HAS the patch
        // dictionary here, so the flag is always known at this point. -1 is for the drivers that
        // never consult it -- see WallFunctionCoeffs::lowRe.
        WallFunctionCoeffs wc{d.wfCmu, d.wfKappa, d.wfE, d.wfBeta1, static_cast<signed char>(d.epsLowRe ? 1 : 0)};
        // CONTROL BRAE_CONTROL_WALL_LOWRE_OFF=1: every patch's lowReCorrection off, the log-layer epsilon and the wall
        // production on every face whatever the case says (epsilonWallFunctionFvPatchScalarField.C:242, :338).
        // Deliberately wrong
        static const bool lowReOff = std::getenv("BRAE_CONTROL_WALL_LOWRE_OFF") != nullptr;
        if (lowReOff && d.epsLowRe)
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: every wall function's lowReCorrection is off. This run is deliberately "
                            "wrong. ***\n");
                said = true;
            }
            wc.lowRe = 0;
        }
        const WallBlender b = resolveWallBlender(d);
        wc.blend = b.kind;
        wc.blendN = b.n;
        f->setWallCoeffs(wc);
        // ...AND THE FLUX NAME ONLY FOR A CLASS THAT READS ONE. `fixedFluxPressure` has NO `phiName_`
        // member at all in v2412: its dictionary constructor reads the gradient and value entries and
        // nothing else (fixedFluxPressureFvPatchScalarField.C -- `readGradientEntry` / `readValueEntry`,
        // and there is no `phiName` anywhere in its .H or .C). So a `phi <name>;` beside it is DEAD TEXT
        // that OpenFOAM silently ignores, and three shipped tutorials write exactly that --
        // laminar/damBreakWithObstacle, laminar/oscillatingBox and RAS/motorBike all carry
        // `phi phiAbs;` on a fixedFluxPressure patch.
        // brae recorded it for EVERY patch field and then resolved it for every patch, so
        // `namedPatchFlux` refused those cases by name over an entry OpenFOAM never reads. That is
        // brae refusing a case OpenFOAM runs, which is the mirror image of a silent substitution and
        // just as wrong.
        // fixedFluxExtrapolatedPressure is the same class with the same entries (its .C reads nothing of its own)
        if (d.type != "fixedFluxPressure" && d.type != "fixedFluxExtrapolatedPressure") f->setFluxName(d.phiName);
    }
    return f;
}

// The factory's refusal of a type outside patchFieldTypeNames. The mapped family's members U04 refused here are in the list
// now (unit MAP2): a driver that does not update them refuses them by name at its read site (refuseFrozenPerStepBC)
inline std::string unsupportedPatchTypeMessage(
    const std::string& patchName,
    const std::string& type)
{
    return "brae: unsupported BC type '" + type + "' on patch " + patchName;
}

template <typename T>
std::unique_ptr<fvPatchField<T>> makePatchFieldImpl(const FvPatch& p, const PatchFieldData<T>& d)
{
    // patchFieldTypeNames is the list of the branches below: a type outside it is refused here, with the message the end of the
    // chain gives (and gave alone before the list existed)
    if (!isPatchFieldTypeName(d.type)) throw std::runtime_error(unsupportedPatchTypeMessage(p.name, d.type));
    // THE ENERGY BOUNDARY FAMILY -- fixedEnergy, gradientEnergy, mixedEnergy -- handled by the three
    // branches they derive from. This is NOT a substitution. OpenFOAM's energy patch fields ARE their
    // base classes as far as the matrix is concerned:
    //     fixedEnergyFvPatchScalarField    : public fixedValueFvPatchScalarField
    //     gradientEnergyFvPatchScalarField : public fixedGradientFvPatchScalarField
    //     mixedEnergyFvPatchScalarField    : public mixedFvPatchScalarField
    // What each adds is an updateCoeffs() that recomputes its value, gradient or refValue from T through
    // the thermo -- so the COEFFICIENTS are the base class's, unchanged, and the numbers those coeffs are
    // built from are written to the file. OpenFOAM writes exactly the entries each base needs: `value`
    // for fixedEnergy, `gradient` for gradientEnergy, and refValue/refGradient/valueFraction for
    // mixedEnergy. Reading them is reading what OpenFOAM used.
    //
    // The solver does not reach this path: it derives he's boundary conditions from T's, which is the
    // same relation from the other side. This exists so a gate can read the `he` OpenFOAM WROTE --
    // test_rho_eeqn_cpp refused angledDuct with `unsupported BC type 'fixedEnergy'` and could not run on
    // any case whose inlet fixes a temperature, which is most of them.
#include "patchFieldFamilies/multiphase/multiphase_factory_contact_angles.cuh"
#include "patchFieldFamilies/basic/basic_factory_fixed_gradient.cuh"
#include "patchFieldFamilies/pressureVelocity/pressure_velocity_factory_tangential.cuh"
#include "patchFieldFamilies/pressure/pressure_factory_p0_forms.cuh"
#include "patchFieldFamilies/inletOutlet/inlet_outlet_factory_abl_function1.cuh"
#include "patchFieldFamilies/codedExpr/coded_expr_factory_uniform_fixed_value.cuh"
#include "patchFieldFamilies/function1/function1_factory_entry_forms.cuh"
#include "patchFieldFamilies/genericUpdate/generic_update_factory_fixed_mean.cuh"
#include "patchFieldFamilies/basic/basic_factory_direction_mixed_fixed_value.cuh"
#include "patchFieldFamilies/codedExpr/coded_expr_factory.cuh"
#include "patchFieldFamilies/basic/basic_factory_no_slip_zero_gradient.cuh"
#include "patchFieldFamilies/pressure/pressure_factory.cuh"
#include "patchFieldFamilies/multiphase/multiphase_factory_permeable_alpha.cuh"
#include "patchFieldFamilies/velocityInlets/velocity_inlets_factory_geometric.cuh"
#include "patchFieldFamilies/pressureVelocity/pressure_velocity_factory_flux.cuh"
#include "patchFieldFamilies/jump/jump_factory.cuh"
#include "patchFieldFamilies/multiphase/multiphase_factory.cuh"
#include "patchFieldFamilies/velocityInlets/velocity_inlets_factory_flow_rate.cuh"
#include "patchFieldFamilies/mapped/mapped_factory_time_varying.cuh"
    // The file's own `value`, expanded per face; empty when the entry is absent. The mixed family's
    // dictionary constructors keep it verbatim (readValueEntry) and it is NOT their refValue.
    auto readValueOf = [&]() -> std::vector<T>
    {
        if (!d.hasValue) return {};
        if (d.valueUniform) return std::vector<T>(p.size, d.uniformValue);
        if (d.values.size() == static_cast<std::size_t>(p.size)) return d.values;
        return {};
    };
    // inletOutlet, outletInlet and the freestream family keep their reference value in one slot here, but OpenFOAM's
    // dictionary constructors each read it under their own key -- Field<Type>("inletValue"), ("outletValue"),
    // freestreamValue (inletOutletFvPatchField.C, outletInletFvPatchField.C, freestreamFvPatchField.C:73-80,
    // freestreamPressure/VelocityFvPatch*Field.C) -- and stop on the others with "Required entry ... missing". The reader
    // put any of the three in the slot, so a patch carrying another type's key ran on it. Refused by name instead
    auto requireInletKey = [&](const char* want)
    {
        if (!d.inletKey.empty() && d.inletKey != want)
            throw std::runtime_error(
                "brae: patch '" + p.name + "' is `" + d.type + "`, whose reference value OpenFOAM reads from `" + want
                + "`, but it gives `" + d.inletKey + "`. OpenFOAM refuses that (Required entry '" + want + "' missing); "
                "refusing rather than reading it as the other key.");
    };
#include "patchFieldFamilies/turbulentInlets/turbulent_inlets_factory_synthetic.cuh"
#include "patchFieldFamilies/mapped/mapped_factory.cuh"
#include "patchFieldFamilies/turbulentInlets/turbulent_inlets_factory_dfsem.cuh"
#include "patchFieldFamilies/inletOutlet/inlet_outlet_factory.cuh"
#include "patchFieldFamilies/turbulentInlets/turbulent_inlets_factory_ras.cuh"
#include "patchFieldFamilies/inletOutlet/inlet_outlet_factory_freestream.cuh"
#include "patchFieldFamilies/basic/basic_factory_mixed.cuh"
#include "patchFieldFamilies/pressureVelocity/pressure_velocity_factory_piov.cuh"
#include "patchFieldFamilies/wallFunctions/wall_function_factory.cuh"
#include "patchFieldFamilies/constraint/constraint_factory.cuh"
#include "patchFieldFamilies/basic/basic_factory_calculated.cuh"
#include "patchFieldFamilies/inletOutlet/inlet_outlet_factory_abl.cuh"
#include "patchFieldFamilies/multiphase/multiphase_factory_free_surface.cuh"
#include "patchFieldFamilies/thermal/thermal_factory_coupling.cuh"
#include "patchFieldFamilies/pressure/pressure_factory_mach_supersonic.cuh"
#include "patchFieldFamilies/thermal/thermal_factory.cuh"
#include "patchFieldFamilies/wallVelocity/wall_velocity_factory.cuh"
#include "patchFieldFamilies/pressureVelocity/pressure_velocity_factory_par_slip_rotating.cuh"
#include "patchFieldFamilies/genericUpdate/generic_update_factory_conditions.cuh"
#include "patchFieldFamilies/constraint/constraint_factory_slip.cuh"
    throw std::runtime_error("brae: unsupported BC type '" + d.type + "' on patch " + p.name);
}

#include "patchFieldFamilies/inletOutlet/inlet_outlet_update_mixed_freestream.cuh"
} // namespace brae
