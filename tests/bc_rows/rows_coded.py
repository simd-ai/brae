"""The coded conditions of WP1 (Phase 2, batch 3): codedFixedValue and codedMixed on the inlet's velocity, with a snippet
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
    return [rows.arm('U_inlet', 'U', 'inlet', [('U', 'inlet', entry)], [('U', 'inlet', wrong)]),
            rows.arm('U_inlet_grad', 'U', 'inlet', [('U', 'inlet', coded_mixed(fx, 'shearInletGrad', grad=True))],
                     [('U', 'inlet', coded_mixed(fx, 'shearInletGrad', grad=False))]),
            rows.arm('U_inlet_dict_fraction', 'U', 'inlet',
                     [('U', 'inlet', coded_mixed(fx, 'shearInletKeep', fraction=0.25))],
                     [('U', 'inlet', coded_mixed(fx, 'shearInletKeep', fraction=0.5))])]


def coded_mixed(fx, name, grad=None, fraction=None):
    """a codedMixed inlet whose snippet sets refValue (the shear) and, with grad given, refGrad: (4 U/H 0 0) when
    True, Zero when False. Without grad the snippet sets refGrad Zero too; with fraction given it leaves valueFraction
    alone, so the dictionary's stays (mixedFvPatchField.C, readMixedEntries: refValue, refGradient and valueFraction
    are read; codedMixedFvPatchField.C, redirectPatchField: the redirected field is built once from them and keeps
    them between updates), else it sets valueFraction 0.5. The two arms' wrong forms: the gradient left out (a port
    that drops refGrad), and a valueFraction of 0.5 where the dictionary says 0.25 (a port that seeds its own)"""
    u = rows.u_speed(fx)
    g = '(%r, 0, 0)' % (4.0 * u / fixtures.H) if grad else 'Zero'
    lines = ['            const vector axis(0, 0, 1);',
             '            this->refValue() = %r*this->patch().Cf() ^ axis;' % shear(fx),
             '            this->refGrad() = %s;' % ('vector' + g if grad else 'Zero')]
    if fraction is None:
        lines.append('            this->valueFraction() = 0.5;')
    return ('type codedMixed; refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform %r;\n'
            '        value uniform (%r 0 0); name %s;\n'
            '        code\n'
            '        #{\n%s\n'
            '        #};' % (u, 0.5 if fraction is None else fraction, u, name, '\n'.join(lines)))


TYPES = {
    'codedFixedValue': ('any', b_coded_fixed_value, 'simpleFoam pimpleFoam', False),
    'codedMixed': ('any', b_coded_mixed, 'simpleFoam pimpleFoam', False),
}
