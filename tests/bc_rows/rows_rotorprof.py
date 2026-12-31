"""rotorDisk's blade sections, their profiles and its required entries (unit ROTORPROF). A rotor on the zone `disk`
across the channel's middle, its axis the flow's (1 0 0) through the channel's centre line, refDirection (0 1 0), 3
blades at 1000 rpm, fixedTrim theta0 5, flat (flapCoeffs 0), local inflow, tipEffect 0.96, rhoRef 1. frontAndBack is a
symmetry patch: on an empty one OpenFOAM's setFaceArea reads the patch's face areas, which it does not hold, past their
end (rotorDiskSource.C:195-225) and crashes. The profiles have no drag (Cd 0), which would act along the rotor's tangent,
the channel's one-cell depth.

  fvOptions-rotorDiskProfiles  two blade sections, at radius 0 on profileA and at the channel's half-height on profileB,
                            a lift four times A's. Each section takes the profile its name finds in the list
                            (profileModelList.C:72-114) and a cell between them the two by its radius (bladeModel.C:
                            43-87, :176-190, rotorDiskSourceTemplates.C:93, :117-129). Wrong: both sections on profileA. A section on
                            profileC, which the list does not hold: OpenFOAM stops, "Profile profileC could not be found
                            in profile list" (profileModelList.C:100-107), and brae stops with that message
  fvOptions-rotorDiskRequired  the blade's data empty ("No blade data specified", bladeModel.C:130-134), profileB's data
                            empty ("No profile data specified", lookupProfile.C:131-135), and each of nBlades, rpm,
                            tipEffect, origin, axis, refDirection and rhoRef left out ("Entry '...' not found in
                            dictionary", rotorDiskSource.C:543-549, :342-344, :489): OpenFOAM stops on each, and brae
                            stops with its message

  fvOptions-rotorDiskForms  forms OpenFOAM runs and brae does not, refused by name: trimModel targetCoeffTrim, a
                            cyclic pitch (theta1c), a series profile, a profile table read from a file, fields without
                            U, a flapping blade (flapCoeffs beta0) and geometryMode auto. Without U: `(k)`, and
                            `("(U)")`, a word OpenFOAM reads with its parentheses (wordIO.C:51-66, wordI.H:59-69), so no
                            field U (rotorDiskSource.C:539): it runs, 1.3e+01 (p) off its run on `(U)`, where brae read U
                            and applied the rotor
  fvOptions-rotorDiskRho    the rotor on rhoSimpleFoam, whose driver does not apply its force where OpenFOAM's
                            compressible addSup does (rotorDiskSource.C:505-532): refused by name

The controls: BRAE_CONTROL_ROTORDISK_FIRST_PROFILE=1 runs every section on the first profile, as before (the profiles
row goes red); BRAE_CONTROL_ROTORDISK_DEFAULTS=1 defaults the required entries and drops an empty blade or profile
without a word, as before (the required row goes red; rotorDiskRho runs without the rotor);
BRAE_CONTROL_WORDLIST_PARENS_STRIPPED=1 reads `("(U)")` as U, as before (fieldsQuotedParens runs).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictorder
import rows_dictfix

L = fixtures.L
H = fixtures.H
D = fixtures.D

PROFILES = ('profileA { type lookup; data ((-90 0 -0.5) (90 0 0.5)); } '
            'profileB { type lookup; data ((-90 0 -2) (90 0 2)); }')


def entries(blade=None, profiles=None):
    """the rotor's entries in the order written, (key, value)"""
    return [('type', 'rotorDisk'), ('selectionMode', 'cellZone'), ('cellZone', 'disk'), ('fields', '(U)'),
            ('nBlades', '3'), ('inletFlowType', 'local'), ('tipEffect', '0.96'), ('rhoRef', '1'), ('rpm', '1000'),
            ('geometryMode', 'specified'), ('origin', '(%r %r %r)' % (L / 2, H / 2, D / 2)), ('axis', '(1 0 0)'),
            ('refDirection', '(0 1 0)'), ('trimModel', 'fixedTrim'),
            ('fixedTrimCoeffs', '{ theta0 5; theta1c 0; theta1s 0; }'),
            ('flapCoeffs', '{ beta0 0; beta1c 0; beta2s 0; }'),
            ('blade', blade or '{ data ((profileA (0 0 0.05)) (profileB (%r 0 0.05))); }' % (H / 2)),
            ('profiles', profiles or '{ %s }' % PROFILES)]


def rotor(blade=None, profiles=None, without=None, edit=None):
    body = []
    for k, v in entries(blade, profiles):
        if k == without:
            continue
        v = (edit or {}).get(k, v)
        body.append('    %s %s%s' % (k, v, '' if v.endswith('}') else ';'))
    return rows_dictorder.options('rotor\n{\n%s\n}' % '\n'.join(body))


def extra():
    return {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': rows_dictorder.disk_topo_set()},
            'patch_types': {'frontAndBack': 'symmetry'}}


def symmetric(arms, base):
    """frontAndBack a symmetry patch on every field, the condition and its wrong form"""
    for a in arms:
        a['edits'] = [(f, 'frontAndBack', 'type symmetry;') for f in sorted(base)]
    return arms


def b_profiles(fx, base):
    """each blade section on the profile its name finds, a cell between two sections on both by its radius. Wrong: both
    sections on profileA. A section on a profile the list does not hold: OpenFOAM stops"""
    a = rows.arm('sectionProfiles', 'U', None, [], [])
    a['system'] = rotor()
    a['wrong_system'] = rotor(blade='{ data ((profileA (0 0 0.05)) (profileA (%r 0 0.05))); }' % (H / 2))
    unknown = rows_dictfix.stop_arm(
        'profileUnknown', 'U', r'Profile profileC could not be found in profile list',
        'a section names a profile the list does not hold (profileModelList.C:100-107)',
        system=rotor(blade='{ data ((profileA (0 0 0.05)) (profileC (%r 0 0.05))); }' % (H / 2)))
    return symmetric([a, unknown], base), extra()


def b_required(fx, base):
    """an empty blade, an empty profile and each required entry left out: OpenFOAM stops on each, brae with its
    message"""
    arms = [rows_dictfix.stop_arm('bladeDataEmpty', 'U', r'No blade data specified',
                                  'the blade has no section (bladeModel.C:130-134)',
                                  system=rotor(blade='{ data (); }')),
            rows_dictfix.stop_arm('profileDataEmpty', 'U', r'No profile data specified',
                                  'a lookup profile has no row (lookupProfile.C:131-135)',
                                  system=rotor(profiles='{ profileA { type lookup; data ((-90 0 -0.5) (90 0 0.5)); } '
                                                        'profileB { type lookup; data (); } }'))]
    for key in ('nBlades', 'rpm', 'tipEffect', 'origin', 'axis', 'refDirection', 'rhoRef'):
        arms.append(rows_dictfix.stop_arm('no_' + key, 'U', r"Entry '%s' not found in dictionary" % key,
                                          '%s is read with no default' % key, system=rotor(without=key)))
    return symmetric(arms, base), extra()


def refusal(name, refused, **kw):
    a = rows.arm(name, 'U', None, [], [])
    a['system'] = rotor(**kw)
    a['refused'] = refused
    return a


def b_forms(fx, base):
    """rotorDisk forms OpenFOAM runs and brae does not apply: refused by name"""
    series = ('{ profileA { type lookup; data ((-90 0 -0.5) (90 0 0.5)); } '
              'profileB { type series; CdCoeffs (0); ClCoeffs (0.1); } }')
    tabled = '{ profileA { type lookup; data ((-90 0 -0.5) (90 0 0.5)); } profileB { type lookup; file "profileB"; } }'
    arms = [refusal('targetCoeffTrim', r'trimModel targetCoeffTrim: brae runs fixedTrim only',
                    edit={'trimModel': 'targetCoeffTrim; targetCoeffTrimCoeffs { target { thrustCoeff 0.0005; '
                                       'pitchAxisMomentCoeff 0; rollAxisMomentCoeff 0; } }'}),
            refusal('cyclicPitch', r'fixedTrim theta1c and theta1s, a cyclic pitch',
                    edit={'fixedTrimCoeffs': '{ theta0 5; theta1c 1; theta1s 0; }'}),
            refusal('seriesProfile', r'profile profileB: a series profile', profiles=series),
            refusal('profileFile', r'profile profileB reads its table from a file', profiles=tabled),
            refusal('fieldsWithoutU', r'fields does not name U', edit={'fields': '(k)'}),
            refusal('fieldsQuotedParens', r'fields does not name U', edit={'fields': '("(U)")'}),
            refusal('flapping', r'flapCoeffs beta0 is not 0, a coning or flapping blade',
                    edit={'flapCoeffs': '{ beta0 2; beta1c 0; beta2s 0; }'}),
            refusal('geometryAuto', r'geometryMode auto: brae takes the origin, axis and refDirection as specified',
                    edit={'geometryMode': 'auto'})]
    return symmetric(arms, base), extra()


def b_rho(fx, base):
    """the rotor on rhoSimpleFoam: refused by name"""
    arm = refusal('rotorOnRho', r"fvOptions rotorDisk on rhoSimpleFoam: this driver does not apply the rotor's force")
    return symmetric([arm], base), extra()


TYPES = {
    'fvOptions-rotorDiskProfiles': ('any', b_profiles, 'simpleFoam', False),
    'fvOptions-rotorDiskRequired': ('any', b_required, 'simpleFoam', False),
    'fvOptions-rotorDiskForms': ('any', b_forms, 'simpleFoam', False),
    'fvOptions-rotorDiskRho': ('any', b_rho, 'rhoSimpleFoam', False),
}
