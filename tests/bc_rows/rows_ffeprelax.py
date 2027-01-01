"""fixedFluxExtrapolatedPressure under a relaxed p (unit FFEPRELAX). p.relax() is operator==(prevIter + alpha*(p - prevIter))
(GeometricField.C:1089-1095, 1408-1421), which assigns the patches too, so a fixed-gradient face leaves the iteration at
prevIter + alpha*(p_c + gradient/deltaCoeffs - prevIter), not at p_c + gradient/deltaCoeffs. simpleFoam evaluates nothing
on p between p.relax() (pEqn.H:44) and the next pEqn.solve(): U = HbyA - rAU*grad(p) (:47), the next momentum predictor's
grad(p), prevIter and the written field all read that blend. The simple fixture leaves p unrelaxed, which cannot see it;
fixedFluxPressure's gradient is zero on the fixture's noSlip walls, where this one carries the extrapolated HbyA's flux.

  fixedFluxExtrapolatedPressure-pRelaxed  rows_prs.py's arm (both walls) with p relaxed 0.3. Wrong: fixedFluxPressure.
                                          pimpleFoam with two outer correctors, the first relaxed (pFinal's factor is 1)
  outletInlet-pRelaxed                    p's outlet outletInlet at the fixture's level (outletValue, value and the cells
                                          all 0), U starting reversed in the cells of the outlet's lower corner, so those
                                          faces start as inflow and turn to outflow as the flow develops; p relaxed 0.3. A
                                          face that turns leaves that iteration at prevIter + 0.3 x (its evaluate -
                                          prevIter), not at its evaluate. The start is the file's on every face, so
                                          outletInlet's kept file value (outletInletFvPatchField.C:66-84) cannot differ
                                          from brae's start. Wrong: fixedValue 0 on every face. No restart arm here: a
                                          start whose `value` is not its evaluate, and its restart, are rows_oistart.py's
                                          outletInlet-pStartRelaxed

rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_prs

RELAXED = 'relaxationFactors { fields { p 0.3; } equations { U 0.9; ".*" 0.9; } }\n'
# pimpleFoam: p.relax() relaxes by p's factor on every outer corrector but the last, which takes pFinal's (1 here). The
# fixture's PIMPLE and factors restated, with two outer correctors, so the entry is the same whether merged or replaced
RELAXED_PIMPLE = ('PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }\n'
                  'relaxationFactors { fields { p 0.3; } equations { ".*" 1; } }\n')


def relaxed(fx):
    return RELAXED_PIMPLE if fx['transient'] else RELAXED


def b_ffep_relaxed(fx, base):
    """rows_prs.py's fixedFluxExtrapolatedPressure arm with p relaxed 0.3. Wrong: fixedFluxPressure. The equations'
    factors are the fixture's own, restated so the entry is the same whether merged or replaced"""
    return rows_prs.b_ffep(fx, base), {'solution': relaxed(fx)}


def reversed_corner(u):
    """U in the cells, u along x but -u in the outlet's lower corner (the last 6 columns, the lowest 4 rows), in
    blockMesh's cell order (fixtures.py's channel, NX x NY, x fastest)"""
    cells = []
    for j in range(fixtures.NY):
        for i in range(fixtures.NX):
            back = i >= fixtures.NX - 6 and j < 4
            cells.append('(%r 0 0)' % (-u if back else u))
    return 'nonuniform List<vector> %d (%s)' % (len(cells), ' '.join(cells))


def b_outlet_inlet_relaxed(fx, base):
    """p's outlet outletInlet at the fixture's level 0, its lower faces starting as inflow and turning, p relaxed 0.3.
    Wrong: fixedValue 0 on every face"""
    a = rows.arm('p_outlet', 'p', 'outlet', [('p', 'outlet', 'type outletInlet; outletValue uniform 0; value uniform 0;')],
                 [('p', 'outlet', 'type fixedValue; value uniform 0;')])
    a['internal'] = {'U': reversed_corner(rows.u_speed(fx))}
    return [a], {'solution': relaxed(fx)}


TYPES = {
    'fixedFluxExtrapolatedPressure-pRelaxed': ('any', b_ffep_relaxed, 'simpleFoam pimpleFoam', True),
    'outletInlet-pRelaxed': ('any', b_outlet_inlet_relaxed, 'simpleFoam pimpleFoam', False),
}
