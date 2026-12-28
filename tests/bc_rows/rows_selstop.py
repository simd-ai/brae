"""fvOptions entries and dictionary selections brae does not read, refused by name; OpenFOAM v2412's own response to each
on record here. rows.py reads TYPES and UNDER here.

  fvOptions-semiImplicitRead  vectorSemiImplicitSource
      dictForm    `sources { U { explicit (Su 0 0); implicit Sp; } }`, the Function1 form (SemiImplicitSource.C:91-166):
                  OpenFOAM applies it; brae read no numbers and applied a zero source. Refused by name
      cellZones   `selectionMode cellZone; cellZones (half);`, which OpenFOAM reads before `cellZone`
                  (cellSetOption.C:115-126) and applies; brae found no cells and dropped the source. Refused by name
      cellSet, points  OpenFOAM applies the source on the set or the points' cells; brae dropped it. Refused by name
      noSelectionMode  OpenFOAM stops: Entry 'selectionMode' not found in dictionary (cellSetOption.C:362); brae took
                  every cell. brae stops with its message
      zoneMissing `cellZone nowhere`: OpenFOAM stops: No matching cellZones (cellSetOption.C:288-297); brae dropped the
                  source. brae stops with its message
  fvOptions-activeSwitch  the source's `active` in Switch's other words (fvOption.C:72, Switch.C:87-137): `y` and `any`
                  are on, and OpenFOAM applies the source; brae read them as off. Wrong: the source inactive
  fvOptions-limitSelection  limitVelocity on a cellSet (refused by name; brae limited every cell), with no selectionMode
                  and on a zone the mesh does not have (OpenFOAM stops; brae limited every cell): brae stops with its message
  fvOptions-temperatureSelection  limitTemperature and fixedTemperatureConstraint with no selectionMode or on a zone the
                  mesh does not have: OpenFOAM stops; brae limited every cell or dropped the constraint. brae stops with
                  its message
  fvSchemes-select, fvSolution-select  a top-level `select alt;`: OpenFOAM reads the `alt` sub-dictionary in place of
                  the top level (schemesLookup.C:105-112, solution.C:149-158); brae read the top level. Refused by name
  fvSchemes-v2Entries  (simpleFoam, also under BRAE_SIMPLEFOAM_V2) an unused `laplacian(DT,T) { ... }` sub-dictionary,
                  which OpenFOAM ignores (the default path refuses its `a 1` as a laplacian scheme), and a named
                  `laplacian(nuEff,U)` beside `default`, which the default path runs as OpenFOAM does (skew mesh; wrong:
                  uncorrected): the opt-in driver searched the block's text, and refuses both by name

The refused arms' wrong forms are what brae ran before: the source dropped, the limit on every cell, the top level's
settings. OpenFOAM's runs of them against the arm's input are on record in green.txt's line for the row.
"""
import re

import fixtures
import rows
import rows_semisp

L = fixtures.L
H = fixtures.H
D = fixtures.D

SEMI = 'momentum { type vectorSemiImplicitSource; %s volumeMode %s; sources { %s } }'
ZONES = {'mesh_utils': ['topoSet'], 'system': {'topoSetDict': rows_semisp.half_zone()}}


def options(body):
    return rows_semisp.options(body)


def refused_arm(name, field, system, wrong_system, pattern):
    a = rows.arm(name, field, None, [], [])
    a['system'] = system
    a['wrong_system'] = wrong_system
    a['refused'] = pattern
    return a


def stop_arm(name, field, system, pattern, what):
    a = rows.arm(name, field, None, [], [])
    a['system'] = system
    a['stop'] = (pattern, what)
    return a


def b_semi_read(fx, base):
    """vectorSemiImplicitSource's Function1 entry, its cellZones, cellSet and points selections (refused by name), no
    selectionMode and a zone the mesh does not have (OpenFOAM stops)"""
    u = rows.u_speed(fx)
    rate = 0.5 * u * u / L
    neg = -0.1 * u / L
    vz = (L / 2) * H * D
    tup = 'U ((%r 0 0) %r);' % (rate, neg)
    dropped = options('')
    arms = [refused_arm('dictForm', 'U',
                        options(SEMI % ('selectionMode all;', 'specific',
                                        'U { explicit (%r 0 0); implicit %r; }' % (rate, neg))), dropped,
                        r"writes its entry for U as a dictionary .*brae reads the `U \(Su Sp\)` tuple form only"),
            refused_arm('cellZones', 'U',
                        options(SEMI % ('selectionMode cellZone; cellZones (half);', 'absolute',
                                        'U ((%r 0 0) %r);' % (rate * vz, neg * vz))), dropped,
                        r"names its zones in a `cellZones` list"),
            refused_arm('cellSet', 'U', options(SEMI % ('selectionMode cellSet; cellSet half;', 'specific', tup)),
                        dropped, r"selects its cells by `selectionMode cellSet`"),
            refused_arm('points', 'U',
                        options(SEMI % ('selectionMode points; points ((%r %r %r));' % (L / 4, H / 2, D / 2),
                                        'specific', tup)), dropped,
                        r"selects its cells by `selectionMode points`"),
            stop_arm('noSelectionMode', 'U', options(SEMI % ('', 'specific', tup)),
                     r"Entry 'selectionMode' not found in dictionary", 'vectorSemiImplicitSource with no selectionMode'),
            stop_arm('zoneMissing', 'U', options(SEMI % ('selectionMode cellZone; cellZone nowhere;', 'specific', tup)),
                     r"No matching cellZones", 'vectorSemiImplicitSource on a zone the mesh does not have')]
    return arms, dict(ZONES)


def b_active_switch(fx, base):
    """the source's `active y` and `active any`, which Switch reads as on. Wrong: the source off"""
    u = rows.u_speed(fx)
    rate = 0.5 * u * u / L
    src = 'momentum { type vectorSemiImplicitSource; active %s; selectionMode all; volumeMode specific; ' \
          'sources { U ((%r 0 0) 0); } }'
    arms = []
    for name, word in (('activeY', 'y'), ('activeAny', 'any')):
        a = rows.arm(name, 'U', None, [], [])
        a['system'] = options(src % (word, rate))
        a['wrong_system'] = options(src % ('no', rate))
        arms.append(a)
    return arms


def b_limit_selection(fx, base):
    """limitVelocity on a cellSet (refused by name), with no selectionMode and on a zone the mesh does not have (OpenFOAM
    stops)"""
    u = rows.u_speed(fx)
    lim = 'limitU { type limitVelocity; %s max %r; }'
    every = options(lim % ('selectionMode all;', 0.9 * u))
    arms = [refused_arm('cellSet', 'U', options(lim % ('selectionMode cellSet; cellSet half;', 0.9 * u)), every,
                        r"limitVelocity\) selects its cells by `selectionMode cellSet`"),
            stop_arm('noSelectionMode', 'U', options(lim % ('', 0.9 * u)),
                     r"Entry 'selectionMode' not found in dictionary", 'limitVelocity with no selectionMode'),
            stop_arm('zoneMissing', 'U', options(lim % ('selectionMode cellZone; cellZone nowhere;', 0.9 * u)),
                     r"No matching cellZones", 'limitVelocity on a zone the mesh does not have')]
    return arms, dict(ZONES)


def b_temperature_selection(fx, base):
    """limitTemperature and fixedTemperatureConstraint with no selectionMode and on a zone the mesh does not have
    (OpenFOAM stops)"""
    limt = 'limitT { type limitTemperature; %s min 200; max 400; }'
    fixt = 'fixT { type fixedTemperatureConstraint; %s mode uniform; temperature 310; }'
    nozone = 'selectionMode cellZone; cellZone nowhere;'
    arms = []
    for tag, body in (('limitTemperature', limt), ('fixedTemperatureConstraint', fixt)):
        arms.append(stop_arm(tag + 'NoSelectionMode', 'T', options(body % ''),
                             r"Entry 'selectionMode' not found in dictionary", tag + ' with no selectionMode'))
        arms.append(stop_arm(tag + 'ZoneMissing', 'T', options(body % nozone), r"No matching cellZones",
                             tag + ' on a zone the mesh does not have'))
    return arms, dict(ZONES)


def body_of(text, obj):
    """a dictionary file's entries, its FoamFile header taken off"""
    return text[len(fixtures.header('dictionary', obj)):]


def b_schemes_select(fx, base):
    """fvSchemes' `select alt;`, alt holding the schemes with div(phi,U) (rhoCentralFoam: reconstruct(U)) upwind. Wrong:
    the top level, as brae read it"""
    s = fixtures.schemes(fx, None)
    alt = body_of(s, 'fvSchemes').replace('linearUpwind grad(U)', 'upwind').replace('vanLeerV', 'upwind')
    return [refused_arm('select', 'U', {'fvSchemes': s + 'select alt;\nalt\n{\n%s}\n' % alt}, {'fvSchemes': s},
                        r"system/fvSchemes has `select alt`: OpenFOAM then reads fvSchemes from its `alt` sub-dictionary")]


def b_solution_select(fx, base):
    """fvSolution's `select alt;`, alt holding the solution with every equation relaxed by 0.5 (rhoCentralFoam, which
    relaxes none: U and e in one sweep). Wrong: the top level, as brae read it"""
    s = fixtures.solution(fx, None)
    alt = re.sub(r'equations \{[^}]*\}', lambda m: re.sub(r'(\s)[0-9.]+;', r'\g<1>0.5;', m.group(0)),
                 body_of(s, 'fvSolution'))
    if fx['app'] == 'rhoCentralFoam':
        alt = alt.replace('maxIter 5000;', 'maxIter 1;')
    return [refused_arm('select', 'U', {'fvSolution': s + 'select alt;\nalt\n{\n%s}\n' % alt}, {'fvSolution': s},
                        r"system/fvSolution has `select alt`: OpenFOAM then reads fvSolution from its `alt` "
                        r"sub-dictionary")]


V2 = 'BRAE_SIMPLEFOAM_V2'


def b_v2_entries(fx, base):
    """(skew mesh) an unused `laplacian(DT,T) { ... }` sub-dictionary, and `laplacian(nuEff,U)` named beside `default`,
    refused by name under BRAE_SIMPLEFOAM_V2. Wrong: uncorrected"""
    s = fixtures.schemes(fx, None)
    lap = 'laplacianSchemes { default Gauss linear corrected; }'
    assert lap in s
    wrong = {'fvSchemes': s.replace(lap, 'laplacianSchemes { default Gauss linear uncorrected; }')}
    arms = []
    for name, inner, pattern in (
            ('subDictionary', 'laplacian(DT,T) { a 1; default Gauss linear uncorrected; }',
             r"fvSchemes laplacianSchemes `laplacian\(DT,T\) \{ \.\.\. \}` is a sub-dictionary"),
            ('named', 'laplacian(nuEff,U) Gauss linear corrected;',
             r"laplacianSchemes names `laplacian\(nuEff,U\)`")):
        a = rows.arm(name, 'U', None, [], [])
        a['system'] = {'fvSchemes': s.replace(lap, 'laplacianSchemes { default Gauss linear corrected; %s }' % inner)}
        a['wrong_system'] = wrong
        a['refused_under'] = (V2, pattern)
        arms.append(a)
    # the default path reads the sub-dictionary's `a 1` as a laplacian scheme and refuses its snGrad by name
    arms[0]['refused'] = r"fvSchemes ` a 1`: its snGrad scheme is none of corrected, uncorrected, orthogonal and limited"
    return arms, {'geometry': 'skew'}


ALL = 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam'

TYPES = {
    'fvOptions-semiImplicitRead': ('any', b_semi_read, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'fvOptions-activeSwitch': ('any', b_active_switch, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'fvOptions-limitSelection': ('any', b_limit_selection, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'fvOptions-temperatureSelection': ('any', b_temperature_selection, 'rhoSimpleFoam', False),
    'fvSchemes-select': ('any', b_schemes_select, ALL, False),
    'fvSolution-select': ('any', b_solution_select, ALL, False),
    'fvSchemes-v2Entries': ('any', b_v2_entries, 'simpleFoam', False),
}

UNDER = {
    'simpleFoam/fvSchemes-v2Entries': (V2, 'simpleFoamV2.cu reads fvSchemes in its own envelope'),
}
