"""uniformMixed's held `value` and p's first prevIter, under a relaxed p (unit HELDPREV). A uniformMixed patch with a `value`
keeps that value until p's first evaluate (uniformMixedFvPatchField.C:110-118). simple.loop()'s first storePrevIterFields
copies p into its prevIter (GeometricField.C:995-1013, the copy constructor at :646-669), and the copy of a uniformMixed
patch evaluates (uniformMixedFvPatchField.C:151-168): updateCoeffs first, then the case's blend of the cells as the iteration
starts (mixedFvPatchField.C:232-250; a copy starts with updated_ false, fvPatchFieldBase.C:94-101). So p's own face keeps the
file's value, which the first momentum predictor reads, while prevIter's face is the formula. p.relax() then blends with that
prevIter on the boundary too (GeometricField.C:1089-1095): U = HbyA - rAU*grad(p), the next predictor's grad(p), the next
prevIter and the written p read prevIter + alpha*(evaluate - prevIter) on the face. The fixtures leave p unrelaxed
(rows_gen.py's uniformMixed row), where the blend is the evaluate and the prevIter cannot be seen.

  uniformMixed-pRelaxed  rows_gen.py's two uniformMixed arms with p relaxed 0.3 (rows_ffeprelax.py's relaxation; pimpleFoam
                         with two outer correctors, the first relaxed): on the inlet all three entries, value 30 where the
                         formula from the start's cells is 9; and the gradient alone, value 0 where the formula is 2.5.
                         rhoSimpleFoam, whose fixture relaxes p 0.3 already: the same two arms on p's inlet about the
                         fixture's 100000. Wrong forms the row's own (fixedValue at the reference value; zeroGradient).
                         Restarted at step 10: each code reads its own write, the held value its blend, and the restart's
                         first store evaluates again

rows.py reads TYPES here (unit_types).
"""
import rows
import rows_ffeprelax
import rows_gen


def b_uniform_mixed_relaxed(fx, base):
    """rows_gen.py's uniformMixed arms with p relaxed 0.3; on the compressible fixture, the same arms on p's inlet"""
    if fx['fluid'] != 'compressible':
        return rows_gen.b_uniform_mixed(fx, base), {'solution': rows_ffeprelax.relaxed(fx)}
    # the fixture's own relaxation (fixtures.py: fields p 0.3): the formula from the start's cells 100015 under the value
    # 100050, and 100050 under 100000 with the gradient alone (2000/deltaCoeffs, deltaCoeffs 40 on the inlet's faces)
    three = rows.arm('p_inlet', 'p', 'inlet',
                     [('p', 'inlet', 'type uniformMixed; uniformValue constant 100050; uniformGradient constant 0; '
                                     'uniformValueFraction constant 0.3; value uniform 100050;')],
                     [('p', 'inlet', 'type fixedValue; value uniform 100050;')])
    grad = rows.arm('p_inlet_gradient', 'p', 'inlet',
                    [('p', 'inlet', 'type uniformMixed; uniformGradient constant 2000; value uniform 100000;')],
                    [('p', 'inlet', 'type zeroGradient;')])
    return [three, grad]


TYPES = {
    'uniformMixed-pRelaxed': ('any', b_uniform_mixed_relaxed, 'simpleFoam pimpleFoam rhoSimpleFoam', True),
}
