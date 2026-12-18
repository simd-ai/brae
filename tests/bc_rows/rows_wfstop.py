"""nutTabulatedWallFunction where its table stops OpenFOAM (unit WFSTOP): a uniformInterpolationTable without `bound true`
stops OpenFOAM with a FatalError when it is asked for a value outside it -- "Supplied value is less than minimum table
value", "... greater than maximum table value" (uniformInterpolationTable.C:150-170), or, in log10 mode, "Supplied value
must be greater than 0 when in log10 mode" (:201-210) -- and nutUTabulatedWallFunction asks it at every calcNut
(nutUTabulatedWallFunctionFvPatchScalarField.C:82), the first at the model's construction. brae must stop there too, with
OpenFOAM's message, rather than clamp or extrapolate and run on. Each row is one stop arm (row_gate.stop_arm): the PREMISE
that OpenFOAM stops on the case with one of those messages, the GATE that brae stops with the same one; the arm fails where
brae runs on. Fail-proof: BRAE_CONTROL_UPLUS_TABLE_BOUND=1 clamps the table inside its range, and brae runs on (the
GATE reads "brae ran to the end" on all five rows, Arrhenius 6892297). On the release build (f89a1ac1, Arrhenius
6891926) the five rows already passed: brae stopped with OpenFOAM's "Supplied value is greater than maximum table
value"; these rows keep it so.
rows.py reads TYPES here (unit_types).
"""
import fixtures
import rows
import rows_wf


STOP = (r'Supplied value (is less than minimum table value|is greater than maximum table value'
        r'|must be greater than 0 when in log10 mode)',
        'the u+ table is asked for a value outside it')


def short_table():
    """Spalding's u+ against log10(Re) for Re from 1 to 100 only, log10, no bound: the channel's wall faces sit at Re of
    hundreds and more"""
    body = rows_wf.uplus_table(True)
    lines = body.splitlines()
    data = [l for l in lines if l.startswith('data ')][0]
    values = data.split('(', 1)[1].rsplit(')', 1)[0].split()[:41]
    return 'x0 0.0;\ndx 0.05;\nlog10 true;\nbound false;\ndata %d (%s);\n' % (len(values), ' '.join(values))


def b_out_of_table(fx, base):
    """nutTabulatedWallFunction on every wall with a table that ends at Re 100: OpenFOAM stops at the first calcNut"""
    e = [('nut', p, 'type nutTabulatedWallFunction; uPlusTable uPlusShort; value uniform 0;') for p in rows.walls(fx)]
    a = rows.arm('nut_out_of_table', 'nut', rows.walls(fx)[0], e, [])
    a['stop'] = STOP
    return [a], {'constant': {'uPlusShort': fixtures.header('dictionary', 'uPlusShort') + short_table()}}


TYPES = {
    'nutTabulatedWallFunction-outOfTable': ('ras', b_out_of_table,
                                            'simpleFoam pimpleFoam rhoSimpleFoam interFoam rhoCentralFoam', False),
}
