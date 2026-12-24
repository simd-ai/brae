"""Repeated keywords, #inputMode and #include in system/fvSchemes and system/fvSolution (unit DICTDUP). OpenFOAM v2412 reads
each file as one dictionary and resolves a keyword read twice as it reads: under the default mode (merge, entry.C:42) a
repeated sub-dictionary merges into the first, entry by entry and recursively (entryIO.C:345-372, dictionary.C:806-848),
and any other repeat replaces the first where it stood (dictionary.C:641-670). `#inputMode overwrite` replaces a
sub-dictionary whole, `protect` keeps the first, `warn` keeps the first and reads no further, `error` stops OpenFOAM with
`duplicate entry: <keyword>` (entryIO.C:317-344); #default, #merge, #overwrite, #warn and #error do the same for the one
entry after them (inputMode.C); #remove drops an entry (removeEntry.C); an #include is read where it stands, and an
#inputMode it sets holds after it. foamDictionary -expand of each form is in tests/test_dict_entries.cu.

  fvSchemes-repeatedBlock   a second divSchemes at the end of the file, div(phi,U) (interFoam div(rhoPhi,U)) upwind where
                            the first says linearUpwind; pimpleFoam also a second ddtSchemes, backward; rhoCentralFoam a
                            second interpolationSchemes, its three reconstruct entries upwind. Wrong: the first block alone
  fvSchemes-repeatedKeyword div(phi,U) (div(rhoPhi,U)) written again at the end of divSchemes, upwind. Wrong: the first alone
  fvSchemes-inputMode       overwrite: a second divSchemes without div(phi,U), its `default` upwind, under `#inputMode
                            overwrite` (and the one-entry #overwrite), so div(phi,U) takes the default; remove: the same
                            after `#remove divSchemes`. Wrong: the second merged into the first (linearUpwind). protect: the
                            first block's div(phi,U) upwind, a second linearUpwind under `#inputMode protect` (and the
                            one-entry #default, and `#inputMode warn`). Wrong: the second merged. error: `#inputMode error`
                            before the second block, where OpenFOAM stops
  fvSchemes-include         the repeatedBlock arms' second block in system/fvSchemesExtra, #included at the end of the
                            file. Wrong: the first alone. inputMode: `#inputMode protect` in the included file, the
                            protect arm's second block after the #include. Wrong: the included file empty
  fvSolution-repeatedBlock  a second relaxationFactors { equations { U 0.5; } } (pimpleFoam U 0.9, its first `".*" 0.8`),
                            merged into the first's equations: k and omega (rhoSimpleFoam e) keep ".*". Wrong: the second
                            alone
  fvSolution-inputMode      overwrite: the same second block under `#inputMode overwrite`. Wrong: merged. protect: under
                            `#inputMode protect`, the first kept. Wrong: merged. error: OpenFOAM stops
  fvSolution-directiveRefused  `#ifeq 1 1 ... #endif` around a second relaxationFactors in fvSolution, and `#if 1 ... #endif`
                            around a second divSchemes in fvSchemes: directives OpenFOAM runs while it reads, which brae
                            does not, refused by name. OpenFOAM's foamDictionary -expand reads each as its true branch

Fail-proof: BRAE_CONTROL_DICT_ENTRIES_AS_WRITTEN=1 hands every reader the two files as written, and each row goes red;
BRAE_CONTROL_DICT_DIRECTIVE_UNREFUSED=1 lets the directives through, and brae runs on.
rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows


def div_u(fx):
    """the momentum convection entry: its key, the fixture's scheme, and its upwind form"""
    if fx['fluid'] == 'twoPhase':
        return 'div(rhoPhi,U)', 'Gauss linearUpwind grad(U)', 'Gauss upwind'
    if fx['transient']:
        return 'div(phi,U)', 'Gauss linearUpwind grad(U)', 'Gauss upwind'
    return 'div(phi,U)', 'bounded Gauss linearUpwind grad(U)', 'bounded Gauss upwind'


def schemes(fx):
    return fixtures.schemes(fx, None)


def solution(fx):
    return fixtures.solution(fx, None)


def one(text, old, new):
    if text.count(old) != 1:
        raise SystemExit('rows_dictdup: the fixture has %d `%s`, not 1' % (text.count(old), old.strip()))
    return text.replace(old, new)


def div_entries(fx):
    """the fixture's divSchemes entries other than default and the momentum one, as written"""
    m = re.search(r'divSchemes\n\{\n(.*?)\n\}', schemes(fx), re.S)
    key = div_u(fx)[0]
    return [l.strip().rstrip(';') for l in m.group(1).splitlines()
            if l.strip() and not l.strip().startswith((key, 'default'))]


def upwind_first(fx):
    """the fixture's fvSchemes with its momentum entry upwind"""
    key, lu, up = div_u(fx)
    return one(schemes(fx), '    %s %s;\n' % (key, lu), '    %s %s;\n' % (key, up))


def second_block(fx):
    """the repeatedBlock arm's second block"""
    key, lu, up = div_u(fx)
    if fx['fluid'] == 'supersonic':
        return 'interpolationSchemes { reconstruct(rho) upwind; reconstruct(U) upwind; reconstruct(T) upwind; }\n'
    return 'divSchemes { %s %s; }\n' % (key, up)


def system_arm(name, field, right, wrong):
    a = rows.arm(name, field, None, [], [])
    a['system'] = right
    a['wrong_system'] = wrong
    return a


def b_repeated_block(fx, base):
    """a second block at the end of fvSchemes. Wrong: the first block alone"""
    s = schemes(fx)
    field = 'U'
    arms = [system_arm('reconstruct' if fx['fluid'] == 'supersonic' else 'divU', field,
                       {'fvSchemes': s + second_block(fx)}, {'fvSchemes': s})]
    if fx['app'] == 'pimpleFoam':
        arms.append(system_arm('ddt', field, {'fvSchemes': s + 'ddtSchemes { default backward; }\n'}, {'fvSchemes': s}))
    return arms


def b_repeated_keyword(fx, base):
    """the momentum entry written again in divSchemes, upwind. Wrong: the first alone"""
    key, lu, up = div_u(fx)
    s = schemes(fx)
    last = '    %s;\n' % div_entries(fx)[-1]
    return [system_arm('divU', 'U', {'fvSchemes': one(s, last, last + '    %s %s;\n' % (key, up))}, {'fvSchemes': s})]


def b_input_mode(fx, base):
    """#inputMode overwrite, protect, warn and error, #overwrite, #default and #remove on a second divSchemes"""
    key, lu, up = div_u(fx)
    s = schemes(fx)
    rest = ''.join(' %s;' % e for e in div_entries(fx))
    # the second block has no momentum entry: replaced, the momentum entry is its default; merged, the first's
    without = 'divSchemes { default %s;%s }\n' % (up, rest)
    arms = []
    for name, directive in (('overwrite', '#inputMode overwrite\n'), ('overwriteEntry', '#overwrite '),
                            ('remove', '#remove divSchemes\n')):
        arms.append(system_arm(name, 'U', {'fvSchemes': s + directive + without}, {'fvSchemes': s + without}))
    first = upwind_first(fx)
    again = 'divSchemes { %s %s; }\n' % (key, lu)
    for name, directive in (('protect', '#inputMode protect\n'), ('defaultEntry', '#default '),
                            ('warn', '#inputMode warn\n')):
        arms.append(system_arm(name, 'U', {'fvSchemes': first + directive + again}, {'fvSchemes': first + again}))
    a = rows.arm('error', 'U', None, [], [])
    a['system'] = {'fvSchemes': s + '#inputMode error\n' + second_block(fx)}
    a['stop'] = (r'duplicate entry: divSchemes', 'entry::New stops on the repeat under #inputMode error')
    arms.append(a)
    return arms


def b_include(fx, base):
    """the second block in an #included file. Wrong: the first alone"""
    s = schemes(fx)
    inc = '#include "fvSchemesExtra"\n'
    arms = [system_arm('extra', 'U', {'fvSchemes': s + inc, 'fvSchemesExtra': second_block(fx)}, {'fvSchemes': s})]
    if fx['fluid'] != 'supersonic':
        key, lu, up = div_u(fx)
        first = upwind_first(fx) + inc + 'divSchemes { %s %s; }\n' % (key, lu)
        arms.append(system_arm('inputMode', 'U', {'fvSchemes': first, 'fvSchemesExtra': '#inputMode protect\n'},
                               {'fvSchemes': first, 'fvSchemesExtra': '\n'}))
    return arms


def relaxation(fx):
    """the fixture's fvSolution, its relaxation line, and the second block's equations"""
    v = solution(fx)
    line = [l for l in v.splitlines() if l.startswith('relaxationFactors')]
    if len(line) != 1:
        raise SystemExit('rows_dictdup: the fixture\'s fvSolution has %d relaxationFactors lines, not 1' % len(line))
    if fx['app'] == 'pimpleFoam':
        first = 'relaxationFactors { equations { ".*" 0.8; } }'
        return v.replace(line[0], first), first, 'U 0.9;'
    return v, line[0], 'U 0.5;'


def b_solution_block(fx, base):
    """a second relaxationFactors, merged into the first. Wrong: the second alone"""
    v, first, eq = relaxation(fx)
    second = 'relaxationFactors { equations { %s } }\n' % eq
    alone = re.sub(r'equations \{[^}]*\}', 'equations { %s }' % eq, first)
    return [system_arm('relaxation', 'k' if fx['fluid'] == 'incompressible' else 'e',
                       {'fvSolution': v + second}, {'fvSolution': v.replace(first, alone)})]


def b_solution_mode(fx, base):
    """#inputMode overwrite, protect and error on a second relaxationFactors"""
    v, first, eq = relaxation(fx)
    second = 'relaxationFactors { equations { %s } }\n' % eq
    arms = [system_arm('overwrite', 'k', {'fvSolution': v + '#inputMode overwrite\n' + second}, {'fvSolution': v + second}),
            system_arm('protect', 'k', {'fvSolution': v + '#inputMode protect\n' + second}, {'fvSolution': v + second})]
    a = rows.arm('error', 'k', None, [], [])
    a['system'] = {'fvSolution': v + '#inputMode error\n' + second}
    a['stop'] = (r'duplicate entry: relaxationFactors', 'entry::New stops on the repeat under #inputMode error')
    arms.append(a)
    return arms


def b_directive_refused(fx, base):
    """#ifeq in fvSolution and #if in fvSchemes: refused by name"""
    key, lu, up = div_u(fx)
    a = rows.arm('ifeq', 'k', None, [], [])
    a['system'] = {'fvSolution': solution(fx) + '#ifeq 1 1\nrelaxationFactors { equations { U 0.5; } }\n#endif\n'}
    a['refused'] = r'`#ifeq` is a directive OpenFOAM runs while it reads'
    b = rows.arm('if', 'U', None, [], [])
    b['system'] = {'fvSchemes': schemes(fx) + '#if 1\ndivSchemes { %s %s; }\n#endif\n' % (key, up)}
    b['refused'] = r'`#if` is a directive OpenFOAM runs while it reads'
    return [a, b]


TYPES = {
    'fvSchemes-repeatedBlock': ('any', b_repeated_block, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam',
                                False),
    'fvSchemes-repeatedKeyword': ('any', b_repeated_keyword, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam', False),
    'fvSchemes-inputMode': ('any', b_input_mode, 'simpleFoam pimpleFoam', False),
    'fvSchemes-include': ('any', b_include, 'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
    'fvSolution-repeatedBlock': ('any', b_solution_block, 'simpleFoam pimpleFoam rhoSimpleFoam', False),
    'fvSolution-inputMode': ('any', b_solution_mode, 'simpleFoam', False),
    'fvSolution-directiveRefused': ('any', b_directive_refused, 'simpleFoam', False),
}
