"""Rows of the generic-conditions follow-up (Phase 2, gen2): rows.py reads TYPES here (unit_types). Every behaviour cited is
OpenFOAM v2412's (src/finiteVolume/fields/fvPatchFields/... unless another directory is named).
"""
import fixtures
import rows
import rows_gen


# ---------------------------------------------------------------------------------------------------------------------
# uniformFixedValue with a `table` of time on the incompressible solvers' pressure: rows.py's uniformFixedValue row puts
# its table on T, which the incompressible fixture does not have. updateCoeffs sets the patch to
# refValueFunc_->value(t) at every update (uniformFixedValueFvPatchField.C:171-182), so the outlet's level ramps over the
# run, and the restart at step 10 takes the table up at the written time

def b_uniform_fixed_value_p_table(fx, base):
    """p on the outlet ramped by a table from its level to half the inlet's dynamic pressure at the run's end. Wrong:
    fixedValue at its value at the start, the table evaluated once"""
    p0 = 0.0
    p1 = 0.5 * rows.u_speed(fx) ** 2
    t1 = rows_gen.t_end(fx)
    return [rows.arm('p_outlet', 'p', 'outlet',
                     [('p', 'outlet', 'type uniformFixedValue; uniformValue table ((0 %r) (%r %r)); value uniform %r;'
                       % (p0, t1, p1, p0))],
                     [('p', 'outlet', 'type fixedValue; value uniform %r;' % p0)])]


# The same table under a relaxed p. p.relax() is operator==(prevIter + alpha*(p - prevIter)), which assigns the patches
# too (GeometricField.C:1099-1114), so the outlet leaves the iteration at the relaxed blend of the table's new value and
# the last one, and the next momentum predictor's grad(p) reads that blend before updateCoeffs sets the table's value
# again. The simple fixture leaves p unrelaxed, which cannot see it. MEASURED by this row's gate: brae 3.777e-13 from
# OpenFOAM (restart 3.777e-13), and 4.762e-01 under BRAE_CONTROL_P_TABLE_UNRELAXED=1, the table's value left unrelaxed
# on the patch (Arrhenius 6727641). simpleFoam only: the pimple fixture's single outer corrector is the final one, whose
# factor is pFinal's (pimpleFoam with fields { p 0.3; } is 2.675e-13 from OpenFOAM with or without that control).
# The equations' factors are the fixture's own, restated so the entry is the same whether merged or replaced

def b_uniform_fixed_value_p_table_relaxed(fx, base):
    """The p table of b_uniform_fixed_value_p_table with p relaxed 0.3. Wrong: fixedValue at its value at the start"""
    return (b_uniform_fixed_value_p_table(fx, base),
            {'solution': 'relaxationFactors { fields { p 0.3; } equations { U 0.9; ".*" 0.9; } }\n'})


# outletInlet on rhoCentralFoam: rows.py's arm puts outletValue 0 on p where the fluid is not 'compressible', which on
# the supersonic fixture is rho_b = psi_b*0 at every outflow face. The arm here takes the fixture's own level. The flux
# switch is pos0(phi) (outletInletFvPatchField.C:114-127), so the outlet's outflow faces are fixed at it; the wall-layer
# faces beside the heated walls are subsonic, where the central flux reads p_b (a_neg != 0)

def b_outlet_inlet_supersonic(fx, base):
    """p on the outlet fixed at the far-field level on outflow, extrapolated on inflow. Wrong: zeroGradient, the switch
    inverted"""
    lvl = rows.base_value(base, 'p', 'inlet').split()[-1]
    return [rows.arm('p_outlet', 'p', 'outlet',
                     [('p', 'outlet', 'type outletInlet; outletValue uniform %s; value uniform %s;' % (lvl, lvl))],
                     [('p', 'outlet', 'type zeroGradient;')])]


TYPES = {
    'uniformFixedValuePTable': ('any', b_uniform_fixed_value_p_table, 'simpleFoam pimpleFoam', True),
    'uniformFixedValuePTable-pRelaxed': ('any', b_uniform_fixed_value_p_table_relaxed, 'simpleFoam', True),
    'outletInlet-supersonic': ('any', b_outlet_inlet_supersonic, 'rhoCentralFoam', True),
}
