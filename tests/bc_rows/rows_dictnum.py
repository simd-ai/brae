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

  transportProperties-excessTokens  a typed read takes its value and stops on any token after it, "Entry 'nu' has N
                            excess tokens in stream" (dictionary::checkITstream, dictionary.C:257-298, from the
                            dimensioned read, dimensionedType.C:73-111), and brae stops with that message: plain
                            `nu 1e-05 2e-05;`, dimensioned `nu [0 2 -1 0 0 0 0] 1e-05 2e-05;` and dimensionsAfter
                            `nu 1e-05 [0 2 -1 0 0 0 0];`, 9 tokens after the value to OpenFOAM's tokenizer. Wrong: brae
                            read nu from the last token and ran (the third read `0]` as 0, and its run ended in NaN)
  fvSolution-excessTokens   the same for a label and a switch (getOrDefault, dictionaryTemplates.C:147-170;
                            solutionControl.C:46-49): `nNonOrthogonalCorrectors 0 1;` and `momentumPredictor yes no;`
                            in SIMPLE (PIMPLE). Wrong: brae read one corrector and the first word, and ran
  controlDict-excessTokens  the same for `writeInterval 20 2;` (readIfPresent, TimeIO.C:286), written after meshing,
                            which stops on it too. Wrong: brae read writeInterval 2, its last token, and ran
  dictionaries-wordExcessTokens  the same for a word: `solver GAMG junk;` (get<word>, lduMatrixSolver.C:148),
                            `writeControl runTime junk;` written after meshing (an Enum's read, entry.C:110-165),
                            `transportModel Newtonian junk;` (viscosityModelNew.C:43), `simulationType <type> junk;`
                            (TurbulenceModel.C:104) and the inlet's `type fixedValue junk;` (fvPatchFieldNew.C:103).
                            Wrong: brae read the first word and ran (a patch's type stopped on the tokenizer's own
                            message). A smoother or a preconditioner
                            written as a word is read from the stream with no check (lduMatrixSmoother.C:51-59,
                            lduMatrixPreconditioner.C:77-86), and brae reads it so too

The controls: BRAE_CONTROL_DICT_NUMBER_PREFIX=1 reads a number token through its longest number prefix, as strtod and
std::stoi read it, and refuses no token for what follows its number (numberMalformed and labelScalar go red);
BRAE_CONTROL_DICT_EXCESS_TOKENS_READ=1 reads a number from an entry's last token and a switch from its first, the rest
unchecked (the three excessTokens rows go red); BRAE_CONTROL_DICT_WORD_EXCESS_TOKENS_READ=1 reads a word from an entry's
first token and a list from every token (wordExcessTokens goes red).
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


EXCESS = r"Entry '%s' has %d excess tokens in stream"


def excess_stop(name, key, n, what, constant=None, system=None):
    """an arm whose `key` holds `n` tokens after its value: OpenFOAM stops (dictionary.C:257-298), brae with its message"""
    a = rows_dictfix.stop_arm(name, 'U', EXCESS % (key, n), what, system=system)
    if constant:
        a['constant'] = constant
    return a


def b_transport_excess(fx, base):
    """nu with tokens after its value, plain, dimensioned and before its dimensions: OpenFOAM stops"""
    what = 'the dimensioned read of nu stops on the tokens after its value (dimensionedType.C:73-111)'
    return [excess_stop(name, 'nu', n, what, constant={'transportProperties': rows_dictscope.transport(text)})
            for name, n, text in (('plain', 1, 'nu 1e-05 2e-05;\n'),
                                  ('dimensioned', 1, 'nu [0 2 -1 0 0 0 0] 1e-05 2e-05;\n'),
                                  ('dimensionsAfter', 9, 'nu 1e-05 [0 2 -1 0 0 0 0];\n'))]


def b_solution_excess(fx, base):
    """nNonOrthogonalCorrectors and momentumPredictor with a token after the value: OpenFOAM stops"""
    v = fixtures.solution(fx, None)
    old = 'nNonOrthogonalCorrectors 0;'
    return [excess_stop('label', 'nNonOrthogonalCorrectors', 1,
                        'getOrDefault<label> stops on the token after the value (solutionControl.C:46-47)',
                        system={'fvSolution': rows_dictfix.one(v, old, 'nNonOrthogonalCorrectors 0 1;')}),
            excess_stop('switch', 'momentumPredictor', 1,
                        'getOrDefault<bool> stops on the token after the value (solutionControl.C:48-49)',
                        system={'fvSolution': rows_dictfix.one(v, old, old + ' momentumPredictor yes no;')})]


def b_control_excess(fx, base):
    """writeInterval with a token after the value, written after meshing (blockMesh reads it too): OpenFOAM stops"""
    c, _ = rows_dictdup.control_base(fx)
    a = rows_dictfix.stop_arm('scalar', 'U', EXCESS % ('writeInterval', 1),
                              'readIfPresent stops on the token after the value (TimeIO.C:286)',
                              late={'controlDict': rows_dictfix.one(c, 'writeInterval 20;\n', 'writeInterval 20 2;\n')})
    return [a]


def b_word_excess(fx, base):
    """solver, writeControl, transportModel and simulationType with a token after the word: OpenFOAM stops"""
    v = fixtures.solution(fx, None)
    c, _ = rows_dictdup.control_base(fx)
    turb = fixtures.constant_files(fx)['turbulenceProperties']
    sim = 'simulationType laminar;' if fx['closure'] == 'laminar' else 'simulationType RAS;'
    transport = rows_dictscope.transport('nu 1e-05;\n')
    inlet = base['U']['patches']['inlet']
    patch_type = rows.arm('type', 'U', None, [('U', 'inlet', rows_dictfix.one(inlet, 'type fixedValue;',
                                                                            'type fixedValue junk;'))], [])
    patch_type['stop'] = (EXCESS % ('type', 1), 'fvPatchField::New reads get<word> (fvPatchFieldNew.C:103)')
    return [excess_stop('solver', 'solver', 1, 'lduMatrix::solver::New reads get<word> (lduMatrixSolver.C:148)',
                        system={'fvSolution': rows_dictfix.one(v, 'solver GAMG;', 'solver GAMG junk;')}),
            rows_dictfix.stop_arm('writeControl', 'U', EXCESS % ('writeControl', 1),
                                  "the Enum's read takes the word and checks the stream (Enum.C:224-236, entry.C:"
                                  "110-165)",
                                  late={'controlDict': rows_dictfix.one(c, 'writeControl runTime;',
                                                                        'writeControl runTime junk;')}),
            excess_stop('transportModel', 'transportModel', 1, 'viscosityModel::New reads get<word>',
                        constant={'transportProperties': rows_dictfix.one(transport, 'transportModel Newtonian;',
                                                                          'transportModel Newtonian junk;')}),
            excess_stop('simulationType', 'simulationType', 1, 'turbulenceModel::New reads get<word>',
                        constant={'turbulenceProperties': rows_dictfix.one(turb, sim, sim[:-1] + ' junk;')}),
            patch_type]


TYPES = {
    'transportProperties-numberMalformed': ('any', b_transport_number_malformed, 'simpleFoam pimpleFoam', False),
    'fvSolution-labelScalar': ('lam', b_solution_label_scalar, 'pimpleFoam', False),
    'transportProperties-excessTokens': ('any', b_transport_excess, 'simpleFoam pimpleFoam', False),
    'fvSolution-excessTokens': ('any', b_solution_excess, 'simpleFoam pimpleFoam', False),
    'controlDict-excessTokens': ('any', b_control_excess, 'simpleFoam pimpleFoam', False),
    'dictionaries-wordExcessTokens': ('any', b_word_excess, 'simpleFoam pimpleFoam', False),
}
