"""A dictionary's patterns: a quoted #remove name read as OpenFOAM's wordRe, a quoted keyword's pattern compiled where it
is added, both in the POSIX extended grammar, and a switch's sign quoted as written (unit DICTRE).

  transportProperties-removePattern  `nu 2e-05;` then `#remove "nu\\b"`: a quoted name that holds no meta character
                            not escaped and no character a word cannot hold is a literal (wordRe.C:64-81, wordReI.H:127-129),
                            which names no entry: nu 2e-05. Wrong: nu 1e-05. ereEscape: `#remove "n\\d+"`, a pattern the
                            extended grammar refuses (regExpCxxI.H:30-38): OpenFOAM stops, "Failed to compile regular
                            expression 'n\\d+'" (regExpCxx.C:170-176), and brae stops with that message. nonCapturing:
                            `#remove "(?:nu)+"`, whose `(?` ... `)` OpenFOAM reads as its prefix and compiles `+`
                            (regExpCxx.C:124-154): it stops alike
  transportProperties-keyPattern  `"n[\\u]" 2e-05;`, no literal nu: in the extended grammar a backslash in a bracket is a
                            character of the set, so the pattern matches nu (dictionary.C:663-666, regExpCxx.C:156-168): nu
                            2e-05. Wrong: nu 1e-05. escapeRefused: `"n\\d" 2e-05;`, a pattern the grammar refuses where the
                            entry is added: OpenFOAM stops, "Failed to compile regular expression 'n\\d'", and brae stops
                            with that message
  fvSchemes-removeLiteral   divSchemes' momentum entry again as upwind, then `#remove "div\\(phi,U\\)"`: the name escapes
                            its parentheses, holds no meta character and is a literal that names no entry (wordReI.H:127-129,
                            removeEntry.C:74-86): upwind. Wrong: the first entry, linearUpwind
  fvSolution-switchSignQuoted  the algorithm's `momentumPredictor - 1;`, which Switch stops on (Switch.C:74-77): brae's
                            message quotes the input as written, `- 1`

An arm's `env` is set for both codes' runs (row_gate.py). The control: BRAE_CONTROL_DICT_REGEX_ECMASCRIPT=1 compiles a
pattern as ECMAScript after a `(?i)` prefix only and takes every quoted #remove name as a pattern, as before (the
removePattern, keyPattern and removeLiteral rows go red); BRAE_CONTROL_DICT_SWITCH_SIGN_QUOTED=1 quotes the number the
tokenizer holds signed, as before (switchSignQuoted).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictdup
import rows_dictfix
import rows_dictscope


def nu_arm(name, text):
    """nu 2e-05 as `text` gives it (brae's own default, 1e-05, is the wrong form). Wrong: nu 1e-05"""
    return rows_dictscope.constant_arm(name, 'U', {'transportProperties': rows_dictscope.transport(text)},
                                       {'transportProperties': rows_dictscope.transport('nu 1e-05;\n')})


def nu_stop(name, text, found, what):
    a = rows_dictfix.stop_arm(name, 'U', found, what)
    a['constant'] = {'transportProperties': rows_dictscope.transport(text)}
    return a


def b_remove_pattern(fx, base):
    """`#remove "nu\\b"`, a literal: nu 2e-05. Wrong: 1e-05. `"n\\d+"` and `"(?:nu)+"`: OpenFOAM stops"""
    return [nu_arm('literal', 'nu 2e-05;\n#remove "nu\\b"\n'),
            nu_stop('ereEscape', 'nu 2e-05;\n#remove "n\\d+"\n', r"Failed to compile regular expression 'n\\d\+'",
                    'the extended grammar refuses `\\d` (regExpCxx.C:170-176)'),
            nu_stop('nonCapturing', 'nu 2e-05;\n#remove "(?:nu)+"\n',
                    r"Failed to compile regular expression '\(\?:nu\)\+'",
                    'the prefix `(?:nu)` read, `+` compiled (regExpCxx.C:124-176)')]


def b_key_pattern(fx, base):
    """`"n[\\u]" 2e-05;`, a pattern matching nu: nu 2e-05. Wrong: 1e-05. `"n\\d"`: OpenFOAM stops where it is added"""
    return [nu_arm('bracketEscape', '"n[\\u]" 2e-05;\n'),
            nu_stop('escapeRefused', '"n\\d" 2e-05;\nnu 2e-05;\n', r"Failed to compile regular expression 'n\\d'",
                    'the keyword compiled where the entry is added (dictionary.C:663-666, regExpCxx.C:170-176)')]


def b_remove_literal(fx, base):
    """divSchemes' momentum entry again as upwind, then `#remove "div\\(phi,U\\)"`, a literal: upwind. Wrong: linearUpwind"""
    key, lu, up = rows_dictdup.div_u(fx)
    s = rows_dictdup.schemes(fx)
    last = '    %s;\n' % rows_dictdup.div_entries(fx)[-1]
    escaped = key.replace('(', '\\(').replace(')', '\\)')
    right = rows_dictfix.one(s, last, last + '    %s %s;\n    #remove "%s"\n' % (key, up, escaped))
    return [rows_dictdup.system_arm('escapedName', 'U', {'fvSchemes': right}, {'fvSchemes': s})]


def b_switch_sign_quoted(fx, base):
    """momentumPredictor `- 1`: brae's message quotes `- 1` as written"""
    v = fixtures.solution(fx, None)
    algo = 'PIMPLE { ' if fx['transient'] else 'SIMPLE { '
    a = rows.arm('minus', 'U', None, [], [])
    a['system'] = {'fvSolution': rows_dictfix.one(v, algo, algo + 'momentumPredictor - 1; ')}
    a['refused'] = r"Unknown switch `- 1` for entry `[^`]*momentumPredictor`"
    return [a]


TYPES = {
    'transportProperties-removePattern': ('any', b_remove_pattern, 'simpleFoam pimpleFoam', False),
    'transportProperties-keyPattern': ('any', b_key_pattern, 'simpleFoam pimpleFoam', False),
    'fvSchemes-removeLiteral': ('any', b_remove_literal, 'simpleFoam pimpleFoam', False),
    'fvSolution-switchSignQuoted': ('any', b_switch_sign_quoted, 'simpleFoam pimpleFoam', False),
}
