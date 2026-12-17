"""Variant rows of the VVEL family (Phase 2, definition of done item (f)): a variant of a velocity condition whose own
row's builder belongs to another unit, or whose solver is not on that row's list, gated as a row of its own. rows.py
reads TYPES here (unit_types).

Each arm sets the variant's key and its wrong form is the condition with the key at its default, so the premise
asserts the variant matters on the fixture (the frozen list of boundary-condition variants).
"""
import rows
import rows_coded2
import rows_jump


def b_swirl_fan_real_radius(fx, base):
    """swirlFanVelocity with `useRealRadius true` (swirlFanVelocityFvPatchField.C:175): each face's tangential velocity
    deltaP/(fanEff r omega) at its own radius r = |Cf - origin| where rInner < r < rOuter, zero elsewhere (:75-93),
    instead of one effective radius rEff (:94-111). The baffle's faces lie 0.016 to 0.234 m from its centre (the
    default origin, :149-156), so rInner 0.05 and rOuter 0.2 leave the two faces at each end and the four about the
    centre with no swirl and the other eight at their own radius. The row is swirlFanVelocity's (rows_jump.b_swirl_fan),
    fan, rpm and solver settings unchanged. Wrong: the key's default, the one radius rEff 0.1. MEASURED on simpleFoam
    (local OpenFOAM v2412): premise 8.447e-02 (nut internal); OpenFOAM against itself with the start's U moved by 1e-12
    (relative) 7.0e-14; rInner 0.04 (nearby: the two faces at 0.047 m take swirl) 8.2e-02 from this arm, rInner 0.06
    (no face between) 0"""
    arms, extra = rows_jump.b_swirl_fan(fx, base)
    a = arms[0]
    text = a['system']['createBafflesDict']
    assert text.count('rEff 0.1;') == 1
    a['wrong_system'] = {'createBafflesDict': text}
    a['system'] = dict(a['system'])
    a['system']['createBafflesDict'] = text.replace('rEff 0.1;', 'rEff 0.1; useRealRadius true; rInner 0.05; '
                                                    'rOuter 0.2;')
    a['name'] = 'U_baffle_useRealRadius'
    return [a], extra


def b_permeable_alpha(fx, base):
    """permeableAlphaPressureInletOutletVelocity with `alpha alpha.water` (pressurePermeableAlphaInletOutletVelocity
    FvPatchVectorField.C:83): on top of the pressure inletOutlet's switch, a face whose alpha passes alphaMin is held at
    zero velocity (valueFraction max(pos(alpha_p - alphaMin), neg(phi)), refValue 0 there, :160-173). On interFoam's
    outlet under the water layer, with prghPermeableAlphaTotalPressure on p_rgh as tutorials/multiphase/interFoam/
    laminar/damBreakPermeable pairs them (the pair of rows.b_total_pressure's interFoam arm): the wet faces a wall, the
    dry ones open. Wrong: the key's default `none`, every face the pressure inletOutlet. MEASURED (local OpenFOAM
    v2412): premise 2.685e+00 (U outlet); OpenFOAM against itself with the start's U moved by 1e-12 (relative) 8.8e-13,
    with alphaMin moved by 1e-12 0 (no face's alpha at the edge); alphaMin 0.02 (nearby) 4.0e-04 from this arm"""
    e = [('p_rgh', 'outlet', 'type prghPermeableAlphaTotalPressure; p uniform 0; alpha alpha.water; alphaMin 0.01; '
                             'value uniform 0;'),
         ('U', 'outlet', 'type permeableAlphaPressureInletOutletVelocity; alpha alpha.water; alphaMin 0.01; '
                         'value uniform (0 0 0);')]
    w = [('U', 'outlet', 'type permeableAlphaPressureInletOutletVelocity; value uniform (0 0 0);')]
    return [rows.arm('U_outlet_alpha', 'U', 'outlet', e, w)]


def b_matched_mass(fx, base):
    """matchedFlowRateOutletVelocity with `volumetric false` on rhoCentralFoam (matchedFlowRateOutletVelocity
    FvPatchVectorField.C:61): the outlet's profile scaled to the inlet's MASS flow, each patch's rate summed with its
    own rho (:213-225). The type's own row (rows_vin.b_matched_flow_rate_outlet) leaves it out on this fixture: the
    supersonic outflow's velocity is fixed as its density falls, and OpenFOAM stops on a negative temperature (T0 -13.5)
    at step 73 of its 200. This row runs the first 30: premise 4.663e-02 (U outlet), OpenFOAM against itself with the
    start's U moved by 1e-12 (relative) 3.6e-12 (local, OpenFOAM v2412). Wrong: the key's default, the volumetric
    match"""
    v = 'value uniform (%r 0 0);' % rows.u_speed(fx)
    e = [('U', 'outlet', 'type matchedFlowRateOutletVelocity; inletPatch inlet; volumetric false; %s' % v)]
    w = [('U', 'outlet', 'type matchedFlowRateOutletVelocity; inletPatch inlet; %s' % v)]
    return [rows.arm('U_outlet_mass', 'U', 'outlet', e, w)], {'steps': 30}


def presence_arms(field, patch, v2, g, ref):
    """exprMixed's arms with one expression empty; the condition's other values are rows_coded2's"""
    def entry(value_expr, grad_expr):
        return ('type exprMixed; valueExpr "%s"; gradientExpr "%s"; fractionExpr "0.5";\n'
                '        refValue uniform %r; refGradient uniform 0; valueFraction uniform 1; value uniform %r;'
                % (value_expr, grad_expr, ref, ref))
    name = field.split('_')[0] + '_' + patch
    return [rows.arm(name + '_gradient_only', field, patch,
                     [(field, patch, entry('', g))], [(field, patch, entry(v2, g))]),
            rows.arm(name + '_value_only', field, patch,
                     [(field, patch, entry(v2, ''))], [(field, patch, entry(v2, g))])]


def b_expr_mixed_empty(fx, base):
    """exprMixed's variant valueExpr/gradientExpr (exprMixedFvPatchField.C:119-127, the branches of :311-323): one of
    the two expressions empty. Both keys must be there (patchExprFieldBase.C:67-68, 91-95 stops on either missing, as
    brae does, expr_bc_specs.cuh), so the form OpenFOAM runs is the key with an empty string. With valueExpr "" the
    patch is a fixed gradient (fraction 0) and with gradientExpr "" a fixed value (fraction 1), whatever fractionExpr
    says: here "0.5", which neither form evaluates. Wrong: both expressions given, so the "0.5" is evaluated. The
    values, patches and fields are rows_coded2.b_expr_mixed's (k at the inlet; the outlet's p or p_rgh where that row runs on pressure).
    MEASURED (local OpenFOAM v2412): premise on simpleFoam's k 1.329e-01 (nut outlet) gradient only, 4.899e-02 (k
    inlet) value only; on interFoam's p_rgh 1.308e+00 and 2.601e-01 (U top); OpenFOAM against itself with the remaining
    expression moved by 1e-12 (relative, simpleFoam) 5.9e-13 and 1.0e-12.
    No restart: OpenFOAM writes an empty expression not at all (patchExprFieldBase.C:150-153, writeEntry with
    writeEmpty false), so its own restart from its write stops on the missing key (:91-95), and brae's the same way
    (MEASURED with exprMixed's row restarting both codes, Arrhenius 6831723)"""
    if rows_coded2.on_pressure(fx):
        lvl, rise = rows_coded2.p_level(fx)
        if fx['fluid'] == 'supersonic':
            v2, g = '%r' % (lvl + rise), '2000'
        else:
            v2, g = '%r' % (2 * rise), '25'
        return presence_arms(rows.pressure(fx), 'outlet', v2, g, lvl)
    k = rows_coded2.k_in(fx)
    return presence_arms('k', 'inlet', '%r' % (2 * k), '%r' % (5 * k), k)


TYPES = {
    # rhoCentralFoam's swirlFanVelocity is the rcfj unit's
    'swirlFanVelocity-useRealRadius': ('ras', b_swirl_fan_real_radius, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam',
                                       False),
    # the type's own row (rows.py) runs the single-phase solvers, where `alpha` names a phase fraction none of them has
    'permeableAlphaPressureInletOutletVelocity-alpha': ('any', b_permeable_alpha, 'interFoam', False),
    # its own row runs the other solvers' mass match; this one the supersonic fixture's, over fewer steps
    'matchedFlowRateOutletVelocity-volumetric': ('any', b_matched_mass, 'rhoCentralFoam', False),
    'exprMixed-emptyExpr': ('any', b_expr_mixed_empty, rows_coded2.SOLVERS, False),
}
