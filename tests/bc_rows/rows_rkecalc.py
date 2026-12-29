"""realizableKE's nut on its calculated patches under the velocity-law wall functions (unit RKECALC). rows.py reads TYPES
here (unit_types).

correctNut's nut_ = rCmu(gradU, S2, magS)*sqr(k_)/epsilon_ is field arithmetic (realizableKE.C:76-88), so a calculated
patch takes it from its own faces: rCmu from fvc::grad(U)'s patch value, the cell's with its normal part replaced by U's
snGrad (realizableKE.C:43-72, gaussGrad.C:144-172), and the patch's k and epsilon. The wall function sets its own patch
only (nutWallFunctionFvPatchScalarField.C:175-182), whichever law it is. The 'ke' fixture's inlet and outlet nut are
calculated; each row puts one velocity-law wall function on both walls (rows.b_nut_wf: the drivers apply one to every
wall) under realizableKE. Wrong form: the inlet's and outlet's nut fixed at their file value, 0, the form a port runs
that never evaluates the calculated faces under these laws.
"""
import fixtures
import rows
import rows_wf
import rows_wfcoeff

# rows_wf's entries for the laws that need their own keys
Z0 = rows_wf.Z0


def laws(fx):
    """law -> (the walls' nut entry, constant/ files it reads)"""
    table = {'uPlusSpalding': fixtures.header('dictionary', 'uPlusSpalding') + rows_wf.uplus_table(True)}
    return {
        'nutUWallFunction': ('type nutUWallFunction; value uniform 0;', {}),
        'nutUSpaldingWallFunction': ('type nutUSpaldingWallFunction; value uniform 0;', {}),
        'nutUBlendedWallFunction': ('type nutUBlendedWallFunction; value uniform 0;', {}),
        'nutTabulatedWallFunction': ('type nutTabulatedWallFunction; uPlusTable uPlusSpalding; value uniform 0;', table),
        'nutURoughWallFunction': ('type nutURoughWallFunction; roughnessHeight %r; roughnessConstant 0.5; '
                                  'roughnessFactor 1; value uniform 0;' % rows_wf.roughness(fx), {}),
        'atmNutWallFunction': ('type atmNutWallFunction; %s value uniform 0;' % Z0, {}),
        'atmNutUWallFunction': ('type atmNutUWallFunction; %s value uniform 0;' % Z0, {}),
    }


def b_rke_calculated(law):
    def b(fx, base):
        """the law on both walls under realizableKE: the inlet's and outlet's calculated nut rCmu*k^2/epsilon of their
        own faces. Wrong: those faces fixed at the file's 0"""
        entry, files = laws(fx)[law]
        e = [('nut', p, entry) for p in rows.walls(fx)]
        w = [('nut', p, 'type fixedValue; value uniform 0;') for p in ('inlet', 'outlet')]
        constant = {'turbulenceProperties': rows_wfcoeff.turbulence_properties('realizableKE', '')}
        constant.update(files)
        return [rows.arm('nut_calculated', 'nut', 'inlet', e, w)], {'constant': constant}
    return b


RKE = 'simpleFoam pimpleFoam'
TYPES = {
    '%s-realizableKE' % law: ('ke', b_rke_calculated(law), RKE, False)
    for law in ('nutUWallFunction', 'nutUSpaldingWallFunction', 'nutUBlendedWallFunction', 'nutTabulatedWallFunction',
                'nutURoughWallFunction', 'atmNutWallFunction', 'atmNutUWallFunction')
}
