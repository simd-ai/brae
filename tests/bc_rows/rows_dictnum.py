"""A number token that is not one number whole, and a label written as a scalar (unit DICTNUM).

  transportProperties-numberMalformed  a token that starts as a number takes every digit, `+`, `-`, `.`, `e` and `E`
                            after it and must read whole as a label or a scalar (ISstream.C:712-791, Scalar.C:100-118):
                            `nu 1-3;`, `nu 1--3;` and `nu 1e-05.5;` stop OpenFOAM, "ill defined primitiveEntry"
                            (primitiveEntryIO.C:235-243), and brae stops with that message. Wrong: brae read each
                            through strtod's prefix, nu 1, 1 and 1e-05, and ran. gluedWord: `nu 1e-05x;`, the number then
                            the word x to OpenFOAM's tokenizer (ISstream.C:797-819), which stops simpleFoam, "Entry 'nu'
                            has 1 excess tokens in stream" (MEASURED, simpleFoam v2412 on pitzDaily): refused by name.
                            Wrong: brae read nu 1e-05 and ran
  fvSolution-labelScalar    a label read takes a scalar token when it is integral within 1e-4 (int32IO.C:116-140):
                            integralScalar `nOuterCorrectors 10e-1;`, one outer corrector. Wrong: 10, std::stoi's prefix
                            read. nonIntegral: `nCorrectors 2.5;` stops OpenFOAM, "Expected integral (int32), found
                            non-integral value" (int32IO.C:132-140), and brae stops with that message. Wrong: brae read 2
                            and ran

The control: BRAE_CONTROL_DICT_NUMBER_PREFIX=1 reads a number token through its longest number prefix, as strtod and
std::stoi read it, and refuses no token for what follows its number (both rows go red).
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_dictdup
import rows_dictfix
import rows_dictscope
import rows_dictsign

ILL_DEFINED = r'ill defined primitiveEntry'


def b_transport_number_malformed(fx, base):
    """nu `1-3`, `1--3` and `1e-05.5`: OpenFOAM stops, "ill defined primitiveEntry". `1e-05x`: refused by name"""
    out = [rows_dictsign.nu_stop(name, text, ILL_DEFINED, what)
           for name, text, what in (('minusDigits', 'nu 1-3;\n', 'the tokenizer reads `1-3` as one number it cannot '
                                                                 'read (ISstream.C:712-791)'),
                                    ('doubleMinus', 'nu 1--3;\n', 'the tokenizer reads `1--3` as one number it cannot '
                                                                  'read (ISstream.C:712-791)'),
                                    ('twoPoints', 'nu 1e-05.5;\n', 'the tokenizer reads `1e-05.5` as one number it '
                                                                   'cannot read (ISstream.C:712-791)'))]
    g = rows.arm('gluedWord', 'U', None, [], [])
    g['constant'] = {'transportProperties': rows_dictscope.transport('nu 1e-05x;\n')}
    g['refused'] = r"`1e-05x` in \S+: OpenFOAM's tokenizer reads a number and the word glued after it as two tokens"
    return out + [g]


def b_solution_label_scalar(fx, base):
    """nOuterCorrectors `10e-1`: one outer corrector. Wrong: 10. nCorrectors `2.5`: OpenFOAM stops (int32IO.C:132-140)"""
    v = fixtures.solution(fx, None)
    a = rows_dictdup.system_arm('integralScalar', 'U',
                                {'fvSolution': rows_dictfix.one(v, 'nOuterCorrectors 1;', 'nOuterCorrectors 10e-1;')},
                                {'fvSolution': rows_dictfix.one(v, 'nOuterCorrectors 1;', 'nOuterCorrectors 10;')})
    b = rows_dictfix.stop_arm('nonIntegral', 'p', r'Expected integral \(int32\), found non-integral value',
                              'a label read stops on a scalar that is not integral (int32IO.C:132-140)',
                              system={'fvSolution': rows_dictfix.one(v, 'nCorrectors 2;', 'nCorrectors 2.5;')})
    return [a, b]


TYPES = {
    'transportProperties-numberMalformed': ('any', b_transport_number_malformed, 'simpleFoam pimpleFoam', False),
    'fvSolution-labelScalar': ('lam', b_solution_label_scalar, 'pimpleFoam', False),
}
