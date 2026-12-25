"""kOmegaSSTBase's F3 and decayControl (unit SSTSW), which no driver's closure carries: refused by name at start-up, by
the shared reader on simpleFoam, pimpleFoam and rhoSimpleFoam (and under BRAE_SIMPLEFOAM_V2 and rhoSimpleFoam's
BRAE_RHOSIMPLEFOAM_MIRROR), by interFoam's and rhoCentralFoam's own (rhoCentralFoam's F3 by its closure). F3 multiplies F23
by 1 - tanh(min(150 nu/(omega y^2), 10)^4) in nut and in omega's production limiter (kOmegaSSTBase.C:89-113, :123, :561);
decayControl adds beta*sqr(omegaInf) to omega's equation and betaStar*omegaInf*kInf to k's (:584, :609), and both vanish
when omegaInf is 0, its default, or when decayControl is off, where OpenFOAM zeroes kInf and omegaInf (:449-468). Both are
read from the model's coeffDict, RAS.optionalSubDict(type() + "Coeffs") (RASModel.C:72): kOmegaSSTCoeffs,
kOmegaSSTLMCoeffs under kOmegaSSTLM, RAS{} itself without the sub-dictionary.

  kOmegaSST-uncarriedSwitches  refused: F3 in kOmegaSSTCoeffs and flat in RAS{}; decayControl (kInf 0.1, omegaInf 100) in
                      kOmegaSSTCoeffs and flat. Run, each against decayControl with omegaInf 100 or F3 applied: decayControl
                      with omegaInf 0 and with no omegaInf; both switches off with kInf and omegaInf written; F3 in
                      kOmegaSSTLMCoeffs, which kOmegaSST never opens, where the fixture tells F3 from none (F3_SEEN)
  kOmegaSSTLM-uncarriedSwitches  the same under kOmegaSSTLM from kOmegaSSTLMCoeffs; run: decayControl with omegaInf 0,
                      and F3 in kOmegaSSTCoeffs, which kOmegaSSTLM never opens

MEASURED, OpenFOAM v2412: decayControl at omegaInf 100 against omegaInf 0, 7.364e-01 (nut outlet) on simpleFoam's
fixture, 6.117e-01 on pimpleFoam's, 5.183e-01 on rhoSimpleFoam's, 5.945e+02 (k bottom) on interFoam's, 8.280e-04 (alphat
outlet) on rhoCentralFoam's; F3 against none, 1.603e-05 (nut inlet) on simpleFoam's and pimpleFoam's, 2.778e-01 (nut
outlet) on interFoam's, and below the arm's 1e-05 on rhoSimpleFoam's (5.829e-06) and rhoCentralFoam's (2.373e-11).

rows.py reads TYPES here (unit_types).
"""
import rows
import rows_lm
import rows_wfcoeff

DECAY = 'decayControl true; kInf 0.1; omegaInf 100;'
# BRAE_SIMPLEFOAM_V2's blocker list (simpleFoamV2.cu runSimpleFoamV2)
V2 = r'outside what it implements:\n  - '


def switch_arm(name, model, body, wrong_body):
    """turbulenceProperties' RAS{} carrying `body`; wrong: carrying `wrong_body`"""
    a = rows.arm(name, 'nut', None, [], [])
    a['constant'] = {'turbulenceProperties': rows_wfcoeff.turbulence_properties(model, body)}
    a['wrong_constant'] = {'turbulenceProperties': rows_wfcoeff.turbulence_properties(model, wrong_body)}
    return a


def refused_arm(fx, name, model, body, said):
    """a switch brae refuses by name: `said`, the shared reader's opening, on the default path and (simpleFoam) in V2's
    blocker list; interFoam's and rhoCentralFoam's own messages in OWN"""
    a = switch_arm(name, model, body, '')
    own = OWN.get(fx['app'])
    a['refused'] = own[name.split('_')[0]] if own else r'brae: %s: %s' % (model, said)
    if fx['app'] == 'simpleFoam':
        a['refused_under'] = ('BRAE_SIMPLEFOAM_V2', V2 + a['refused'])
    return a


F3_SAID = r'%s sets `F3 true`\. OpenFOAM then multiplies F23 by F3'
DECAY_SAID = r'%s sets `decayControl true`\. OpenFOAM then adds beta\*sqr\(omegaInf\)'
FLAT = r"the model's dictionary \(no %sCoeffs\)"
# interFoam's reader (inter_turbulence_cpp.cu), rhoCentralFoam's reader for decayControl and its closure for F3
# (compressibleRAS_cpp.cu, kOmegaSST.cu)
OWN = {
    'interFoam': {'F3': r'sets `F3 yes`\. kOmegaSSTBase multiplies F23 by F3',
                  'decayControl': r'sets `decayControl true`\. It adds beta\*sqr\(omegaInf\)'},
    'rhoCentralFoam': {'F3': r'the F3 near-wall switch is set\. kOmegaSSTBase multiplies F23 by F3',
                       'decayControl': r'kOmegaSSTCoeffs sets `decayControl true`\. OpenFOAM then adds beta\*sqr\(omegaInf\)'},
}


def b_sst(fx, base):
    """F3 and decayControl on under kOmegaSST, refused; decayControl with omegaInf 0, both off, F3 in kOmegaSSTLMCoeffs,
    run"""
    m = 'kOmegaSST'
    arms = [refused_arm(fx, 'F3', m, 'kOmegaSSTCoeffs { F3 true; }', F3_SAID % 'kOmegaSSTCoeffs'),
            refused_arm(fx, 'F3_flat', m, 'F3 true;', F3_SAID % (FLAT % m)),
            refused_arm(fx, 'decayControl', m, 'kOmegaSSTCoeffs { %s }' % DECAY, DECAY_SAID % 'kOmegaSSTCoeffs'),
            refused_arm(fx, 'decayControl_flat', m, DECAY, DECAY_SAID % (FLAT % m)),
            switch_arm('decayControl_omegaInf0', m, 'kOmegaSSTCoeffs { decayControl true; kInf 0.1; omegaInf 0; }',
                       'kOmegaSSTCoeffs { %s }' % DECAY),
            switch_arm('decayControl_noInf', m, 'kOmegaSSTCoeffs { decayControl true; }', 'kOmegaSSTCoeffs { %s }' % DECAY),
            switch_arm('off', m, 'kOmegaSSTCoeffs { F3 false; decayControl false; kInf 0.1; omegaInf 100; }',
                       'kOmegaSSTCoeffs { %s }' % DECAY),
            switch_arm('F3_otherModel', m, 'kOmegaSSTLMCoeffs { F3 true; }', 'kOmegaSSTCoeffs { F3 true; }')]
    return [a for a in arms if a['name'] != 'F3_otherModel' or fx['app'] in F3_SEEN]


# the fixtures on which F3 moves a field past the premise (the module's MEASURED)
F3_SEEN = ('simpleFoam', 'pimpleFoam', 'interFoam')


def b_lm(fx, base):
    """F3 and decayControl on under kOmegaSSTLM, refused; decayControl with omegaInf 0 and F3 in kOmegaSSTCoeffs, run"""
    m = 'kOmegaSSTLM'
    return [refused_arm(fx, 'F3', m, 'kOmegaSSTLMCoeffs { F3 true; }', F3_SAID % 'kOmegaSSTLMCoeffs'),
            refused_arm(fx, 'F3_flat', m, 'F3 true;', F3_SAID % (FLAT % m)),
            refused_arm(fx, 'decayControl', m, 'kOmegaSSTLMCoeffs { %s }' % DECAY, DECAY_SAID % 'kOmegaSSTLMCoeffs'),
            switch_arm('decayControl_omegaInf0', m, 'kOmegaSSTLMCoeffs { decayControl true; kInf 0.1; omegaInf 0; }',
                       'kOmegaSSTLMCoeffs { %s }' % DECAY),
            switch_arm('F3_otherModel', m, 'kOmegaSSTCoeffs { F3 true; }', 'kOmegaSSTLMCoeffs { F3 true; }')]


TYPES = {
    'kOmegaSST-uncarriedSwitches': ('ras', b_sst, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'kOmegaSSTLM-uncarriedSwitches': ('ras', rows_lm.under_lm(b_lm), 'simpleFoam pimpleFoam', False),
}
