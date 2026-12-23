"""totalTemperature's gamma (unit TOTALT): T_b = T0/(1 + 0.5 psi_b gM1ByG neg(phi_b) |U_b|^2), gM1ByG = (gamma - 1)/gamma
for every gamma the case gives (totalTemperatureFvPatchScalarField.C:162-166), and gamma a required entry (:80,
dict.get). rhoCentralFoam's device update formed the dynamic head through the total-pressure kernels' helper, which
leaves the factor out for gM1ByG <= 0 (totalPressure's form for gamma <= 1, totalPressureFvPatchScalarField.C:183-200),
so a gamma of 1 or below ran T0/(1 + 0.5 psi neg(phi) |U|^2), and a missing gamma ran as 1.

  totalTemperature-isentropic  rows_thermal's totalTemperature arm (gamma 1.4 on the inlet) on rhoCentralFoam, which
                               rows_thermal does not run. Wrong: fixedValue at T0, the dynamic part left out
  totalTemperature-gammaOne    gamma 1: gM1ByG 0 and T_b = T0 on inflow. Wrong: gamma 1.4. (gamma 1e30, whose gM1ByG is
                               1.0 to the last bit and so the form the helper ran for gamma 1, stops OpenFOAM's
                               rhoCentralFoam on this fixture: MEASURED, exit 134, local OpenFOAM v2412, 2026-12-22)
  totalTemperature-noGamma     no gamma entry: OpenFOAM stops reading the patch (MEASURED with local OpenFOAM v2412,
                               2026-12-22: "Entry 'gamma' not found in dictionary"); brae refuses it by name, as
                               rhoSimpleFoam's reader already did

rows.py reads TYPES here (unit_types).
"""
import rows
import rows_thermal


def b_gamma_one(fx, base):
    """totalTemperature with gamma 1 on the inlet: T0 on inflow. Wrong: gamma 1.4"""
    v = rows_thermal.t0(fx)
    entry = 'type totalTemperature; T0 uniform %r; gamma %s; value uniform %r;'
    return [rows.arm('T_inlet', 'T', 'inlet', [('T', 'inlet', entry % (v, '1', v))],
                     [('T', 'inlet', entry % (v, '1.4', v))])]


def b_no_gamma(fx, base):
    """totalTemperature without gamma: OpenFOAM stops; brae refuses it by name"""
    v = rows_thermal.t0(fx)
    a = rows.arm('T_inlet', 'T', 'inlet', [('T', 'inlet', 'type totalTemperature; T0 uniform %r; value uniform %r;'
                                            % (v, v))], [])
    a['refused'] = r"Required entry 'gamma' missing"
    return [a]


TYPES = {
    'totalTemperature-isentropic': ('any', rows_thermal.b_total_temperature, 'rhoCentralFoam', False),
    'totalTemperature-gammaOne': ('any', b_gamma_one, 'rhoSimpleFoam rhoCentralFoam', False),
    'totalTemperature-noGamma': ('any', b_no_gamma, 'rhoSimpleFoam rhoCentralFoam', False),
}
