"""The coded conditions of WP1 (SIM-107 batch 3): codedFixedValue and codedMixed on the inlet's velocity, with a snippet
written against OpenFOAM's own API, as a case writes one (tutorials/incompressible/simpleFoam/pipeCyclic's 0.orig/U).
OpenFOAM compiles the snippet at run time (codedFixedValueFvPatchField.C, codedBase: dynamicCode and wmake); a machine
whose OpenFOAM cannot compile it has no oracle for these rows. rows.py reads TYPES here (unit_types).

The snippet is a linear shear on the inlet, u = 2 U y / H (mean U, the fixture's speed), from the face centres:
Cf ^ (0 0 1) = (y, -x, 0), and x = 0 on the inlet. Each row's wrong form is the same mean velocity without the code, in
the condition's own family (the user's decision D5, 2026-12-14).
"""
import fixtures
import rows


def shear(fx):
    return 2.0 * rows.u_speed(fx) / fixtures.H


def b_coded_fixed_value(fx, base):
    """codedFixedValue: updateCoeffs runs the snippet, whose operator== sets the patch value
    (codedFixedValueFvPatchField.C, updateCoeffs). Wrong: fixedValue at the snippet's mean velocity"""
    u = rows.u_speed(fx)
    entry = ('type codedFixedValue; value uniform (%r 0 0); name shearInlet;\n'
             '        code\n'
             '        #{\n'
             '            const vector axis(0, 0, 1);\n'
             '            vectorField v(%r*this->patch().Cf() ^ axis);\n'
             '            operator==(v);\n'
             '        #};' % (u, shear(fx)))
    return [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', entry)],
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)])]


def b_coded_mixed(fx, base):
    """codedMixed: updateCoeffs runs the snippet, which sets refValue, refGrad and valueFraction, then mixed's
    evaluate blends them (codedMixedFvPatchField.C, updateCoeffs; mixedFvPatchField.C, evaluate). A valueFraction of
    0.5, so both halves act. Wrong: mixed with the same valueFraction and the snippet's mean as a uniform refValue"""
    u = rows.u_speed(fx)
    entry = ('type codedMixed; refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform 0.5;\n'
             '        value uniform (%r 0 0); name shearInletMixed;\n'
             '        code\n'
             '        #{\n'
             '            const vector axis(0, 0, 1);\n'
             '            this->refValue() = %r*this->patch().Cf() ^ axis;\n'
             '            this->refGrad() = Zero;\n'
             '            this->valueFraction() = 0.5;\n'
             '        #};' % (u, u, shear(fx)))
    wrong = ('type mixed; refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform 0.5; '
             'value uniform (%r 0 0);' % (u, u))
    return [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', entry)], [('U', 'inlet', wrong)])]


TYPES = {
    'codedFixedValue': ('any', b_coded_fixed_value, 'simpleFoam pimpleFoam', False),
    'codedMixed': ('any', b_coded_mixed, 'simpleFoam pimpleFoam', False),
}
