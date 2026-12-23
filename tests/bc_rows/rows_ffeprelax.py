"""fixedFluxExtrapolatedPressure under a relaxed p (unit FFEPRELAX). p.relax() is operator==(prevIter + alpha*(p - prevIter))
(GeometricField.C:1089-1095, 1408-1421), which assigns the patches too, so a fixed-gradient face leaves the iteration at
prevIter + alpha*(p_c + gradient/deltaCoeffs - prevIter), not at p_c + gradient/deltaCoeffs. simpleFoam evaluates nothing
on p between p.relax() (pEqn.H:44) and the next pEqn.solve(): U = HbyA - rAU*grad(p) (:47), the next momentum predictor's
grad(p), prevIter and the written field all read that blend. The simple fixture leaves p unrelaxed, which cannot see it;
fixedFluxPressure's gradient is zero on the fixture's noSlip walls, where this one carries the extrapolated HbyA's flux.

  fixedFluxExtrapolatedPressure-pRelaxed  rows_prs.py's arm (both walls) with p relaxed 0.3. Wrong: fixedFluxPressure

rows.py reads TYPES here (unit_types).
"""
import rows_prs


def b_ffep_relaxed(fx, base):
    """rows_prs.py's fixedFluxExtrapolatedPressure arm with p relaxed 0.3. Wrong: fixedFluxPressure. The equations'
    factors are the fixture's own, restated so the entry is the same whether merged or replaced"""
    return (rows_prs.b_ffep(fx, base),
            {'solution': 'relaxationFactors { fields { p 0.3; } equations { U 0.9; ".*" 0.9; } }\n'})


TYPES = {
    'fixedFluxExtrapolatedPressure-pRelaxed': ('any', b_ffep_relaxed, 'simpleFoam', True),
}
