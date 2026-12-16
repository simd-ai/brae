"""The coded conditions of WP1 (Phase 2, batch 3): codedFixedValue and codedMixed on the inlet's velocity, with a snippet
written against OpenFOAM's own API, as a case writes one (tutorials/incompressible/simpleFoam/pipeCyclic's 0.orig/U).
OpenFOAM compiles the snippet at run time (codedFixedValueFvPatchField.C, codedBase: dynamicCode and wmake); a machine
whose OpenFOAM cannot compile it has no oracle for these rows. rows.py reads TYPES here (unit_types).

The snippet is a linear shear on the inlet, u = 2 U y / H (mean U, the fixture's speed), from the face centres:
Cf ^ (0 0 1) = (y, -x, 0), and x = 0 on the inlet. Each row's wrong form is the same mean velocity without the code, in
the condition's own family (the user's decision D5, 2026-12-14).

Each type also has an arm of TIME: the shear times (1 + t/T), T the fixture's run length (20 iterations; 20 steps of
the transient fixtures), read as OpenFOAM's snippets read it, this->db().time().value(). Its wrong form is the same
snippet at the start's time (the factor 1): a port that hands the snippet no time, or a frozen one. The rows restart half
way (rows.py `restart`), which only a port that writes the condition's `name` and `code` and, for codedMixed, the state
its snippet set, and carries the time, can match.

codedFixedValue has an arm on the outlet's p too (p_rgh in interFoam), the level rising with time: p.relax() blends the face
(GeometricField::relax), and rhoSimpleFoam's pressure limit evaluates p again after it (pEqn.H:90-103), which leaves the
snippet's redirect updated() for the next pEqn constructor (codedFixedValueFvPatchField.C:277-313). Its wrong form is
the level at the start's time.
"""
import fixtures
import rows


def shear(fx):
    return 2.0 * rows.u_speed(fx) / fixtures.H


def run_steps(fx):
    """the fixture's run length in steps, as rows.spec sets it: 200 on the supersonic channel, 20 elsewhere"""
    return 200 if fx['fluid'] == 'supersonic' else 20


def time_rate(fx):
    """1/T, T the fixture's run length: the time arms' factor (1 + t/T) goes from 1 to 2 over the run"""
    dt = fixtures.time_step(fx) if fx['transient'] else 1.0
    return 1.0 / (run_steps(fx) * dt)


def timed(fx, frozen):
    """the time arms' factor on the shear, as the snippet writes it: (1 + t/T) from this->db().time().value(), or 1 at
    the start's time (the wrong form)"""
    if frozen:
        return '            const scalar factor = 1.0;'
    return '            const scalar factor = 1.0 + %r*this->db().time().value();' % time_rate(fx)


def coded_fixed_time(fx, frozen):
    u = rows.u_speed(fx)
    return ('type codedFixedValue; value uniform (%r 0 0); name shearInletTime;\n'
            '        code\n'
            '        #{\n'
            '            const vector axis(0, 0, 1);\n'
            '%s\n'
            '            operator==(factor*%r*this->patch().Cf() ^ axis);\n'
            '        #};' % (u, timed(fx, frozen), shear(fx)))


def coded_mixed_time(fx, frozen):
    u = rows.u_speed(fx)
    return ('type codedMixed; refValue uniform (%r 0 0); refGradient uniform (0 0 0); valueFraction uniform 0.5;\n'
            '        value uniform (%r 0 0); name shearInletMixedTime;\n'
            '        code\n'
            '        #{\n'
            '            const vector axis(0, 0, 1);\n'
            '%s\n'
            '            this->refValue() = factor*%r*this->patch().Cf() ^ axis;\n'
            '            this->refGrad() = Zero;\n'
            '            this->valueFraction() = 0.5;\n'
            '        #};' % (u, u, timed(fx, frozen), shear(fx)))


def p_level(fx):
    """the outlet's p (p_rgh in interFoam) and a rise over the run of the order of the dynamic pressure"""
    if fx['fluid'] in ('compressible', 'supersonic'):
        return 100000.0, 200.0
    return 0.0, 5.0


def coded_p_time(fx, frozen):
    lvl, rise = p_level(fx)
    rate = 0.0 if frozen else rise * time_rate(fx)
    return ('type codedFixedValue; value uniform %r; name outletLevelTime;\n'
            '        code\n'
            '        #{\n'
            '            operator==(%r + %r*this->db().time().value());\n'
            '        #};' % (lvl, lvl, rate))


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
                     [('U', 'inlet', 'type fixedValue; value uniform (%r 0 0);' % u)]),
            rows.arm('U_inlet_time', 'U', 'inlet', [('U', 'inlet', coded_fixed_time(fx, False))],
                     [('U', 'inlet', coded_fixed_time(fx, True))]),
            rows.arm('p_outlet_time', rows.pressure(fx), 'outlet', [(rows.pressure(fx), 'outlet', coded_p_time(fx, False))],
                     [(rows.pressure(fx), 'outlet', coded_p_time(fx, True))])]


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
                     [('U', 'inlet', coded_mixed(fx, 'shearInletKeep', fraction=0.5))]),
            rows.arm('U_inlet_time', 'U', 'inlet', [('U', 'inlet', coded_mixed_time(fx, False))],
                     [('U', 'inlet', coded_mixed_time(fx, True))])]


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


# restart: the time arms carry the run's time, and codedMixed the state its snippet set (codedMixedFvPatchField.C:221-290).
# interFoam and rhoCentralFoam run the same arms on their laminar channels: the inlet's U, and the outlet's p_rgh and p
SOLVERS = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'
TYPES = {
    'codedFixedValue': ('any', b_coded_fixed_value, SOLVERS, True),
    'codedMixed': ('any', b_coded_mixed, SOLVERS, True),
}
