"""kOmegaSSTIDDES's coefficients (unit IDDES), pimpleFoam's channel under LES from a sheared start (les_start). OpenFOAM
v2412 reads them from LES.optionalSubDict(type() + "Coeffs") (LESModel.C:72): CDESkom 0.82, CDESkeps 0.60 and the
model's kappa 0.41, which only r() reads (kOmegaSSTDES.C:59-74, :202-228); Cdt1 20, Cdt2 3, Cl 5, Ct 1.87 and fe on
(kOmegaSSTIDDES.C:160-204). IDDESDelta reads Cw 0.15 and hmax from LES.optionalSubDict("IDDESDeltaCoeffs")
(IDDESDelta.C:142-176). The wall functions take their own patch's kappa and E, never the model's
(omegaWallFunctionFvPatchScalarField.C:191-193).

  turbulenceProperties-kOmegaSSTIDDESCoeffs
      defaults    no coefficients. Wrong: CDESkom 0.78 and CDESkeps 0.61, the values brae ran under keys CDES1/CDES2
      coeffs      every model coefficient in kOmegaSSTIDDESCoeffs, Cw and hmax's deltaCoeff in IDDESDeltaCoeffs. Wrong:
                  the defaults
      flat        the coefficients written in LES{} with no kOmegaSSTIDDESCoeffs. Wrong: the defaults
      feOff       fe false, the length scale without fe (kOmegaSSTIDDES.C:124-129). Wrong: fe on
      cdt2        Cdt2 5 alone, fdt's power (kOmegaSSTIDDES.C:81-87). Wrong: the default 3
      fePattern   `"f." false;`: fe is looked up literally (kOmegaSSTIDDES.C:196-203, Switch.C:174-182), so it stays on.
                  Wrong: fe false, written literally
      wallCoeffs  kappa 0.40 and E 9.0 on the top wall's omega and nut, kappa 0.38 and E 8.0 in the model's dictionary.
                  Wrong: the model's kappa and E on both walls
      deltaCubeRootVol  `delta cubeRootVol`, on which OpenFOAM stops (kOmegaSSTIDDES.C:43-47); brae stops with its message

  turbulenceProperties-kOmegaSSTDESGbyNu
      DES, DDES   kOmegaSSTDES and kOmegaSSTDDES on cubeRootVol (deltaCoeff 0.5) from the same start, where GbyNu0 is above
                  kOmegaSSTBase's limit (kOmegaSSTBase.C:183-196), which the DES family does not apply (kOmegaSSTDES.C:154-163,
                  kOmegaSSTDDES.C:124-133). Wrong: CDESkom 0.78 and CDESkeps 0.61, so the premise shows the DES length acts

  turbulenceProperties-SpalartAllmarasIDDESDelta
      deltaCubeRootVol, deltaMaxDeltaxyz  SpalartAllmarasIDDES under `delta cubeRootVol` and `delta maxDeltaxyz`, on which
                  OpenFOAM stops (SpalartAllmarasIDDES.C:43-47, from its constructor at :211); brae stops with its message.
                  nuTilda, Spalding walls and nuTilda's scheme and solver, so that brae without the refusal runs the case

CONTROL BRAE_CONTROL_SST_IDDES_OLD_COEFFS=1: CDES1/CDES2, Cdt1/Cl/Ct from kOmegaSSTIDDESCoeffs alone and the length scale
from the omega before its solve; it restores kOmegaSSTBase's GbyNu limit too. CONTROL BRAE_CONTROL_DES_GBYNU_LIMITED=1: the
limit under the DES family too. CONTROL BRAE_CONTROL_SWITCH_PATTERN_KEYS=1: a pattern answers fe. rows.py reads TYPES here
(unit_types).
"""
import fixtures
import rows

COEFFS = 'CDESkom 0.9; CDESkeps 0.5; kappa 0.38; Cdt1 15; Cdt2 2.5; Cl 4; Ct 2.2;'
FLAT = 'CDESkom 0.9; CDESkeps 0.5; Cdt1 15; Cdt2 2.5; Cl 4; Ct 2.2;'
DELTA = 'Cw 0.2; hmax maxDeltaxyz; maxDeltaxyzCoeffs { deltaCoeff 1.8; }'
WALL = 'kappa 0.40; E 9.0;'
MODEL = 'kappa 0.38; E 8.0;'


def iddes(coeffs='', flat='', delta='IDDESDelta', delta_coeffs=''):
    """turbulenceProperties: kOmegaSSTIDDES under LES, its coefficients, IDDESDelta's, and entries flat in LES{}"""
    body = 'LESModel kOmegaSSTIDDES; turbulence on; printCoeffs off; delta %s;' % delta
    if delta_coeffs:
        body += ' IDDESDeltaCoeffs { %s }' % delta_coeffs
    if coeffs:
        body += ' kOmegaSSTIDDESCoeffs { %s }' % coeffs
    if flat:
        body += ' ' + flat
    return fixtures.header('dictionary', 'turbulenceProperties') + 'simulationType LES;\nLES { %s }\n' % body


def les_start(fx):
    """a sheared start, U from 0.6 to 1.4 times the inlet's across the channel, k 1e-4 and omega 5: r (kOmegaSSTDES.C:59-74)
    is small away from the walls, so dTilda is IDDES's LES length and GbyNu0 is above kOmegaSSTBase's limit (:183-196)"""
    u = rows.u_speed(fx)
    cells = []
    for j in range(fixtures.NY):
        y = (j + 0.5) * fixtures.H / fixtures.NY
        cells += ['(%r 0 0)' % (u * (0.6 + 0.8 * y / fixtures.H))] * fixtures.NX
    return {'U': 'nonuniform List<vector> %d(%s)' % (len(cells), ' '.join(cells)), 'k': 'uniform 1e-4', 'omega': 'uniform 5'}


def model_arm(fx, name, right, wrong):
    a = rows.arm(name, 'k', None, [], [])
    a['constant'] = {'turbulenceProperties': right}
    a['wrong_constant'] = {'turbulenceProperties': wrong}
    a['internal'] = les_start(fx)
    return a


def b_iddes(fx, base):
    """kOmegaSSTIDDES's coefficients from kOmegaSSTIDDESCoeffs, from LES{} itself and at their defaults, fe off,
    Cdt2 alone, fe answered by a pattern, the walls' own kappa and E, and a delta OpenFOAM stops on"""
    arms = [model_arm(fx, 'defaults', iddes(), iddes('CDESkom 0.78; CDESkeps 0.61;')),
            model_arm(fx, 'coeffs', iddes(COEFFS, delta_coeffs=DELTA), iddes()),
            model_arm(fx, 'flat', iddes(flat=FLAT), iddes()),
            model_arm(fx, 'feOff', iddes('fe false;'), iddes()),
            model_arm(fx, 'cdt2', iddes('Cdt2 5;'), iddes()),
            model_arm(fx, 'fePattern', iddes('"f." false;'), iddes('fe false;'))]
    om = rows.base_value(base, 'omega', 'top')
    entry = lambda f, keys: ('type omegaWallFunction; %s value %s;' % (keys, om) if f == 'omega'
                             else 'type nutkWallFunction; %s value uniform 0;' % keys)
    w = rows.arm('wallCoeffs', 'omega', 'top', [(f, 'top', entry(f, WALL)) for f in ('omega', 'nut')],
                 [(f, p, entry(f, MODEL)) for f in ('omega', 'nut') for p in rows.walls(fx)])
    w['constant'] = {'turbulenceProperties': iddes(MODEL)}
    w['internal'] = les_start(fx)
    arms.append(w)
    s = rows.arm('deltaCubeRootVol', 'k', None, [], [])
    s['constant'] = {'turbulenceProperties': iddes(delta='cubeRootVol')}
    s['stop'] = (r'The delta function must be set to a IDDESDelta -based model', 'kOmegaSSTIDDES under delta cubeRootVol')
    arms.append(s)
    return arms


def des(model, coeffs=''):
    body = ('LESModel %s; turbulence on; printCoeffs off; delta cubeRootVol; cubeRootVolCoeffs { deltaCoeff 0.5; }'
            % model)
    if coeffs:
        body += ' %sCoeffs { %s }' % (model, coeffs)
    return fixtures.header('dictionary', 'turbulenceProperties') + 'simulationType LES;\nLES { %s }\n' % body


def b_des_gbynu(fx, base):
    """kOmegaSSTDES and kOmegaSSTDDES from the sheared start, their GbyNu unlimited"""
    return [model_arm(fx, name, des(m), des(m, 'CDESkom 0.78; CDESkeps 0.61;'))
            for name, m in (('DES', 'kOmegaSSTDES'), ('DDES', 'kOmegaSSTDDES'))]


def sa_iddes(delta):
    """turbulenceProperties: SpalartAllmarasIDDES under LES on the given delta"""
    body = 'LESModel SpalartAllmarasIDDES; turbulence on; printCoeffs off; delta %s;' % delta
    return fixtures.header('dictionary', 'turbulenceProperties') + 'simulationType LES;\nLES { %s }\n' % body


def nu_tilda():
    """nuTilda, which SpalartAllmarasDES reads MUST_READ before the delta is checked"""
    return dict(cls='volScalarField', dims='[0 2 -1 0 0 0 0]', internal='uniform 1e-4', patches={
        'inlet': 'type fixedValue; value uniform 1e-4;', 'outlet': 'type zeroGradient;',
        'top': 'type fixedValue; value uniform 0;', 'bottom': 'type fixedValue; value uniform 0;',
        'frontAndBack': 'type empty;'})


def b_sa_iddes_delta(fx, base):
    """SpalartAllmarasIDDES on a delta that is not IDDESDelta, where OpenFOAM stops"""
    arms = []
    for name, delta in (('deltaCubeRootVol', 'cubeRootVol'), ('deltaMaxDeltaxyz', 'maxDeltaxyz')):
        s = rows.arm(name, 'nuTilda', None, [], [])
        s['constant'] = {'turbulenceProperties': sa_iddes(delta)}
        s['stop'] = (r'The delta function must be set to a IDDESDelta -based model',
                     'SpalartAllmarasIDDES under delta %s' % delta)
        arms.append(s)
    # an SA case brae ran before the refusal: Spalding walls, nuTilda's scheme and solver
    nut = dict(base['nut'], patches=dict(base['nut']['patches']))
    for w in rows.walls(fx):
        nut['patches'][w] = 'type nutUSpaldingWallFunction; value uniform 0;'
    system = {'fvSchemes': fixtures.schemes(fx, None).replace('div(phi,omega)', 'div(phi,nuTilda)'),
              'fvSolution': fixtures.solution(fx, None).replace('(U|k|omega|epsilon)', '(U|k|omega|epsilon|nuTilda)')}
    return arms, {'fields': {'nuTilda': nu_tilda(), 'nut': nut}, 'system': system}


TYPES = {
    'turbulenceProperties-kOmegaSSTIDDESCoeffs': ('ras', b_iddes, 'pimpleFoam', False),
    'turbulenceProperties-kOmegaSSTDESGbyNu': ('ras', b_des_gbynu, 'pimpleFoam', False),
    'turbulenceProperties-SpalartAllmarasIDDESDelta': ('ras', b_sa_iddes_delta, 'pimpleFoam', False),
}
