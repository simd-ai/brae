"""boundaryField keywords: a word is literal, a quoted keyword a pattern, and every patch takes the entry OpenFOAM's
passes give it, read and written alike (unit PATCHKEY).

  U-patchKeyWord            `".*" { noSlip }` then `to.* { fixedValue (0.5 0 0) }`, no `top`: the word is a literal that
                            names no patch, so top takes ".*" (keyTypeI.H:198-209, GeometricBoundaryField.C:206-308).
                            Wrong: top fixedValue (0.5 0 0), which brae read for the word taken as a pattern
  U-patchKeyQuoted          `"top" { fixedValue (0.5 0 0) }` then `wall { noSlip }`: the quoted name is a pattern, so the
                            literal group entry names top first (GeometricBoundaryField.C:206-268). Wrong: top fixedValue
                            (0.5 0 0), which brae read for the quoted name taken as a literal
  U-patchKeyGroupWrite      `wall { fixedValue (0.2 0 0) }` then `"t.*" { zeroGradient }`: top takes the group entry, and
                            the restart's write carries it (GeometricBoundaryField.C:206-268). Wrong: top zeroGradient,
                            which brae's writer took, the last group or pattern entry
  U-patchKeyRepeatQuoting   `"top" { fixedValue (0.5 0 0) }`, `top { fixedValue (0.5 0 0) }` then `wall { noSlip }`: the
                            second write merges into the first and keeps its quoted keyword (entryIO.C:313-315), so no
                            literal names top and the group entry does. Wrong: top fixedValue (0.5 0 0), which brae read
                            for the second write's own literal keyword
  U-patchGroupClash         bottom in groups wall and top, a patch's name: OpenFOAM drops the group, "Removed group 'top'
                            which clashes with patch" (polyBoundaryMesh.C:93-103), and `top { fixedValue (0.5 0 0) }`
                            names the patch top alone (:796-800), so bottom takes `"b.*" { noSlip }`. Wrong: bottom
                            fixedValue (0.5 0 0), which brae read for the group
  p-patchKeyGroupReread     the outlet in group outletGroup, p's `"outlet"` and `outletGroup` both fanPressure on different
                            curves: the outlet takes the literal group entry (GeometricBoundaryField.C:206-268), and its
                            curve with it. Wrong: the quoted entry's curve, which brae's fanPressure read took by the
                            patch's name while the type came from the group
  U-patchEntryReread        top's fixedShearStress under `"top"` and the group `wall` on different stresses: top takes the
                            group entry (GeometricBoundaryField.C:206-268), and the condition's own read of its entry
                            (patchEntryDict) its stress with it. Wrong: the quoted entry's stress
  pointMotionUy-patchKeyGroup  the moving top's pointMotionUy under `"top"` and `wall` at different speeds: the point field
                            takes the group entry as a field does (GeometricBoundaryField.C:206-268). Wrong: the quoted
                            entry's speed, which the point-field readers took by the patch's name
  U-maxwellSlipGroup        rhoCentralFoam's maxwellSlipU under `"top"` and `wall` with accommodationCoeff 0.5 and 1: the
                            group's coefficient (GeometricBoundaryField.C:240-268); and the group entry alone, which brae
                            refused. Wrong: the quoted entry's coefficient; noSlip
  p-totalPressureRhoPattern rhoSimpleFoam's totalPressure with `rho thermo:rho` under `"inl.*"`: the condition reads
                            thermo:rho (totalPressureFvPatchScalarField.C:172). Wrong: the registered rho, which brae took
                            where the entry is not written under the patch's own name
  p-patchPatternReplaced    p's `"out.*" 0;` then `".*"` and `"out.*"` both fanPressure on different curves: the block
                            that replaces the value is the pattern the field's dictionary tries first (dictionary.C:653-666),
                            so the outlet takes its curve. Wrong: `".*"`'s curve, the pattern listed last
  U-patchGroupTypeClash     patches symmetry and bottom, both type symmetry, U with `symmetry { type symmetry; }` alone:
                            the keyword names the patch symmetry, which it finds alone (polyBoundaryMesh.C:796-800),
                            and the group symmetry bottom's type gives it clashes with that patch and is dropped (:93-103),
                            so OpenFOAM stops, "Cannot find patchField entry for bottom" (GeometricBoundaryField.C:333),
                            and brae stops with it
  T-coupleGroupClash        the baffle's coupleGroup top, a patch's name, in both plate patches' inGroups: the group is
                            dropped, so OpenFOAM stops, "Patch plate_master should be in patchGroup top"
                            (coupleGroupIdentifier.C:52-66), and brae stops with it
  U-patchValueThenBlock     a keyword written as a value and then as a block: the block takes the value's keyword, quoted
                            or not (entryIO.C:300-315), and its place in the list (dictionary.C:653-666). `top 0;` then
                            `"top"` and `wall`: the literal top. `lid 0;`, `wall` then `lid`, top in both groups: wall's,
                            listed last (GeometricBoundaryField.C:240-268). `"top" 0;` then `top` and `wall`: the pattern,
                            so the group entry. `top 0;` then `top`: top's. Wrong: the other entry each time, which brae
                            read for the block's own quoting and place, or refused
  U-patchBlockThenValue     `top` written as a block and then as a value, with `wall`: the value replaces the block
                            (dictionary.C:653-666), so OpenFOAM gives top wall's entry, and brae refuses it by name
  U-patchRepeatMode         `top` written twice under an `#inputMode` after internalField, which entry::New resolves
                            under that mode (entryIO.C:309-372). protectBlockBlock: `top { noSlip }` then
                            `top { fixedValue (0.5 0 0) }`: protect keeps the first (:317-336). Wrong: the second, which
                            merge takes. protectBlockValue: `top { fixedValue (0.5 0 0) }` then `top 0;` and `wall`:
                            the block kept. Wrong: wall's noSlip, the value having replaced it under merge. Both were
                            refused by brae. protectValueBlock: `top 0;` then `top { fixedValue (0.5 0 0) }` and `wall`:
                            protect keeps the value, from which OpenFOAM reads no patch field, so top takes the group
                            entry. Wrong: the block, which merge takes (brae ran it, then refused it). errorValueBlock: the same under error: OpenFOAM stops, "duplicate
                            entry: top" (:339-344), and brae stops with it. warnValueBlock: the same under warn: the
                            repeat's add fails (dictionary.C:700-707) and ends boundaryField's read, and its `}` stops
                            OpenFOAM, "Unexpected '}' while reading dictionary entry" (entryIO.C:152-158), and brae stops
                            with it (both ran the block). overwriteValueBlock: the same under overwrite: the block
                            replaces the value as under merge (:348-372). Wrong: wall's noSlip (a guard: develop reads it
                            so)
  U-patchValueHidesPattern  a keyword written as a value names no patch field, but the third pass's findDict finds it:
                            written as the patch's name, quoted or not, before any pattern, and a pattern where it
                            stands among the patterns (dictionarySearch.C:264-299), so findDict returns null, top is
                            left unset and OpenFOAM stops, "Cannot find patchField entry for top"
                            (GeometricBoundaryField.C:270-337), and brae stops with it: valuePattern `top 0;` then
                            `".*" { fixedValue (0.5 0 0) }`, quotedValuePattern `"top" 0;` (a pattern, in the hashed
                            lookup all the same, dictionary.C:101-106), patternValueAfter `".*"` then `"t.*" 0;`,
                            protectValueBlockPattern `top 0;`, `top { noSlip }` and `".*"` under protect, which keeps
                            the value (entryIO.C:317-336), and valuePattern under protect, warn, error and overwrite,
                            where nothing is written twice. Wrong: brae took `".*"`'s fixedValue and ran. The first two
                            passes still win: valueGroupPattern `top 0;`, `wall { noSlip }` and `".*"` (the group pass,
                            :240-268), valueBlockPattern `top 0;`, `top { noSlip }` and `".*"` (the block replaces the
                            value, dictionary.C:653-666), and patternValueBefore `"t.*" 0;` then `".*"`, the later
                            pattern tried first. Wrong: `".*"`'s fixedValue for the first two, noSlip for the third
  U-mappedPatchGroup        the inlet a mappedPatch whose boundary entry lists no inGroups, U with `mappedPatch` and then
                            `".*"` at half the inflow: the constructor puts the patch in the group of its type
                            (mappedPolyPatch.C:59), so it takes the group entry before any pattern
                            (GeometricBoundaryField.C:240-268). Wrong: `".*"`'s half inflow, which brae read with the
                            patch in no group
  U-mappedWallGroup         the top a mappedWall whose boundary entry lists no inGroups, U with `wall { noSlip }` and then
                            `mappedPatch` moving: the patch is in both groups (wallPolyPatch.C:57, mappedWallPolyPatch.C:65)
                            and takes the entry listed last (GeometricBoundaryField.C:240-268). Wrong: noSlip, which brae
                            read with the patch in `wall` alone
  U-mappedWallVariableThickness  the top a mappedWallVariableThickness (meshed as a mappedWall and retyped, since its
                            write leaves out the type, mappedVariableThicknessWallPolyPatch.C:163-166, which blockMesh
                            reads back): its fvPatch is in libregionModels, which the solver does not link, so OpenFOAM
                            stops, "Unknown fvPatch type mappedWallVariableThickness" (fvPatchNew.C:42-52), and brae
                            stops with it
  U-mappedWallVariableThicknessLib  the same top, the case loading libregionModels: the fvPatch's deltaCoeffs need a
                            thermalBaffle region model (mappedVariableThicknessWallFvPatch.C:56-60), which the case has not,
                            so OpenFOAM stops, "failed lookup of thermalBaffleProperties", and brae stops with it
  U-cyclicSlipGroup         the walls a cyclicSlip pair (and a nonuniformTransformCyclic pair), every field with
                            `cyclic { type cyclic; }` alone: the patch's group is its own type (polyPatch.C:100-103), not
                            cyclic, so OpenFOAM stops, "Cannot find patchField entry for top" (GeometricBoundaryField.C:333),
                            and brae stops with it, where it took the cyclic entry and stopped on another message
  U-cyclicSlipGroupEntry    the walls a cyclicSlip pair whose boundary entries list no inGroups, every field with
                            `cyclicSlip { type cyclicSlip; }` alone: the constructor puts each in the group cyclicSlip
                            (polyPatch.C:100-103), so OpenFOAM runs the pair (rows.py's cyclicSlip arm). Wrong: the pair
                            cut, each side a slip; brae stopped on the missing entry with the patches in group cyclic

The controls: BRAE_CONTROL_PATCH_KEY_CHARS=1 (a keyword with a regular-expression character is a pattern, quoted or not:
patchKeyWord and patchKeyQuoted go red), BRAE_CONTROL_PATCH_WRITER_OWN_MATCH=1 (the writer's own match, the last group or
pattern entry: patchKeyGroupWrite's restart goes red), BRAE_CONTROL_FIELD_REPEAT_QUOTING_OWN=1 (each write's own quoting:
patchKeyRepeatQuoting), BRAE_CONTROL_PATCH_GROUP_CLASH_KEPT=1 (a group named as a patch kept: patchGroupClash),
BRAE_CONTROL_PATCH_REREAD_BY_NAME=1 (an entry read again by the patch's name: patchKeyGroupReread, patchEntryReread,
maxwellSlipGroup), BRAE_CONTROL_POINT_PATCH_BY_NAME=1 (a point field's entry by the patch's name: pointMotionUy's
patchKeyGroup), BRAE_CONTROL_TOTAL_PRESSURE_RHO_BY_NAME=1 (totalPressureRhoPattern), BRAE_CONTROL_PATCH_PATTERN_LISTED=1
(patterns tried in the list's order: patchPatternReplaced), BRAE_CONTROL_PATCH_GROUP_CLASH_KEPT=1 for the two clash
stops, where brae then runs, BRAE_CONTROL_FIELD_VALUE_BLOCK_OWN=1 (the block's own quoting and place: patchValueThenBlock),
BRAE_CONTROL_FIELD_ENTRIES_UNREFUSED=1 (patchBlockThenValue, where brae then runs),
BRAE_CONTROL_FIELD_REPEAT_MODE_MERGE=1 (every repeat read as under merge: patchRepeatMode goes red),
BRAE_CONTROL_PATCH_VALUE_UNHIDDEN=1 (a value passed over by the patch lookup: patchValueHidesPattern goes red),
BRAE_CONTROL_PATCH_TYPE_GROUPS_RUN_TYPE=1 (the group of the type a patch runs as: mappedPatchGroup, mappedWallGroup,
cyclicSlipGroup and cyclicSlipGroupEntry go red) and BRAE_CONTROL_VARIABLE_THICKNESS_WALL_RUN=1 (the two
mappedWallVariableThickness rows: brae reads it as a plain patch and stops on another message, its wall function on a
patch not of type wall).
rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows
import rows_map
import rows_point
import rows_smisc
import rows_tbaf


def keys_arm(name, entries, wrong_top):
    """U's top replaced by `entries` (keyword, entry) in order. Wrong: top with `wrong_top` alone"""
    edits = [('U', 'top', None)] + [('U', k, e) for k, e in entries]
    wrong = [('U', k, None) for k, _ in entries] + [('U', 'top', wrong_top)]
    return rows.arm(name, 'U', 'top', edits, wrong)


MOVING = 'type fixedValue; value uniform (0.5 0 0);'


def b_word_key(fx, base):
    """an unquoted `to.*`: top takes `".*"`. Wrong: the word's entry"""
    return [keys_arm('wordKey', [('".*"', 'type noSlip;'), ('to.*', MOVING)], MOVING)]


def b_quoted_key(fx, base):
    """a quoted `"top"`: top takes the group entry. Wrong: the quoted entry"""
    return [keys_arm('quotedName', [('"top"', MOVING), ('wall', 'type noSlip;')], MOVING)]


def b_group_write(fx, base):
    """a group entry and a later pattern: top takes the group's, read and written. Wrong: the pattern's"""
    return [keys_arm('groupFirst', [('wall', 'type fixedValue; value uniform (0.2 0 0);'),
                                    ('"t.*"', 'type zeroGradient;')], 'type zeroGradient;')]


def b_repeat_quoting(fx, base):
    """`"top"` then `top`, the same entry: top takes the group entry. Wrong: the literal's"""
    return [keys_arm('firstQuoted', [('"top"', MOVING), ('top', MOVING), ('wall', 'type noSlip;')], MOVING)]


def add_group(patch, group):
    """the boundary file with `group` added to `patch`'s inGroups (written as blockMesh writes them, `N(a b)`)"""
    def edit(text):
        m = re.search(r'\n(\s*)%s\s*\n\s*\{(.*?)\}' % re.escape(patch), text, re.S)
        if not m:
            raise SystemExit('rows_patchkey: no patch %s in the boundary file' % patch)
        body = m.group(2)
        g = re.search(r'inGroups\s+\d*\s*\(([^)]*)\);', body)
        if g:
            names = g.group(1).split() + [group]
            body = body[:g.start()] + 'inGroups        %d(%s);' % (len(names), ' '.join(names)) + body[g.end():]
        else:
            t = re.search(r'type\s+\w+;\n', body)
            body = body[:t.end()] + m.group(1) + '    inGroups        1(%s);\n' % group + body[t.end():]
        return text[:m.start(2)] + body + text[m.end(2):]
    return edit


def b_group_clash(fx, base):
    """bottom in group top, a patch's name: the group is dropped, bottom takes `"b.*"`. Wrong: top's entry"""
    a = rows.arm('groupDropped', 'U', 'bottom', [('U', 'top', MOVING), ('U', 'bottom', None), ('U', '"b.*"', 'type noSlip;')],
                 [('U', '"b.*"', None), ('U', 'bottom', MOVING)])
    a['boundary_edit'] = add_group('bottom', 'top')
    return [a]


def b_group_reread(fx, base):
    """the outlet's fanPressure under `"outlet"` and `outletGroup`: the group's curve. Wrong: the quoted entry's"""
    q = rows.u_speed(fx) * fixtures.H * fixtures.D
    fan = 'type fanPressure; direction out; fanCurve table ((0 0) (%r %r)); p0 uniform 0; value uniform 0;'
    quoted, group = fan % (2 * q, 0.5 * rows.u_speed(fx) ** 2), fan % (2 * q, 2 * rows.u_speed(fx) ** 2)
    piov = 'type pressureInletOutletVelocity; value uniform (0 0 0);'
    a = rows.arm('groupCurve', 'p', 'outlet', [('p', 'outlet', None), ('p', '"outlet"', quoted), ('p', 'outletGroup', group),
                                               ('U', 'outlet', piov)],
                 [('p', '"outlet"', None), ('p', 'outletGroup', None), ('p', 'outlet', quoted)])
    a['boundary_edit'] = add_group('outlet', 'outletGroup')
    return [a]


def b_entry_reread(fx, base):
    """top's fixedShearStress under `"top"` and `wall`: the group's stress. Wrong: the quoted entry's"""
    tau = 0.1 * 0.5 * rows.u_speed(fx) ** 2
    shear = 'type fixedShearStress; tau (%r 0 0); value uniform (0 0 0);'
    quoted, group = shear % (3 * tau), shear % tau
    return [rows.arm('groupStress', 'U', 'top', [('U', 'top', None), ('U', '"top"', quoted), ('U', 'wall', group)],
                     [('U', '"top"', None), ('U', 'wall', None), ('U', 'top', quoted)])]


def b_point_group(fx, base):
    """the top's pointMotionUy under `"top"` and `wall`: the group's speed. Wrong: the quoted entry's"""
    a = rows_point.wall_arm(fx, 'groupSpeed', 'type fixedValue; value uniform 0.25;', 'type fixedValue; value uniform 0.1;')
    bottom = ('bottom', 'type fixedValue; value uniform 0;')
    a['system'] = {'../0/pointMotionUy': rows_point.vcl_file([('"top"', 'type fixedValue; value uniform 0.1;'),
                                                              ('wall', 'type fixedValue; value uniform 0.25;'), bottom])}
    return [a], rows_point.channel(fx)


def b_maxwell_group(fx, base):
    """rhoCentralFoam's maxwellSlipU under `"top"` (0.5) and `wall` (1): the group's; the group alone. Wrong: the quoted
    entry's; noSlip"""
    slip = 'type maxwellSlipU; accommodationCoeff %r; Uwall uniform (0 0 0); thermalCreep off; curvature off; ' \
           'value uniform (0 0 0);'
    over = rows.arm('groupOverPattern', 'U', 'top', [('U', 'top', None), ('U', '"top"', slip % 0.5), ('U', 'wall', slip % 1.0)],
                    [('U', '"top"', None), ('U', 'wall', None), ('U', 'top', slip % 0.5)])
    alone = rows.arm('groupAlone', 'U', 'top', [('U', 'top', None), ('U', 'wall', slip % 1.0)],
                     [('U', 'wall', None), ('U', 'top', 'type noSlip;')])
    return rows.rarefied(base, fx, [over, alone])


def b_total_rho_pattern(fx, base):
    """totalPressure with `rho thermo:rho` under `"inl.*"`: thermo:rho. Wrong: the registered rho"""
    out = []
    for a in rows_smisc.with_thermo_rho(rows.b_total_pressure)(fx, base):
        named = [x for x in a['edits'] if x[0] == 'p' and x[1] == 'inlet'][0][2]
        a = dict(a)
        a['name'] = 'patternRho'
        a['edits'] = [x for x in a['edits'] if not (x[0] == 'p' and x[1] == 'inlet')] + [('p', 'inlet', None),
                                                                                         ('p', '"inl.*"', named)]
        a['wrong'] = [('p', '"inl.*"', None)] + list(a['wrong'])
        out.append(a)
    return out


def b_pattern_replaced(fx, base):
    """`"out.*" 0;`, `".*"` and `"out.*"` on different fan curves: the replacing block's curve. Wrong: `".*"`'s. The
    fixture writes `key { entry }`, so the value is written in the key that precedes `".*"`'s block"""
    q = rows.u_speed(fx) * fixtures.H * fixtures.D
    fan = 'type fanPressure; direction out; fanCurve table ((0 0) (%r %r)); p0 uniform 0; value uniform 0;'
    first, last = fan % (2 * q, 2 * rows.u_speed(fx) ** 2), fan % (2 * q, 0.5 * rows.u_speed(fx) ** 2)
    piov = 'type pressureInletOutletVelocity; value uniform (0 0 0);'
    a = rows.arm('replacedFirst', 'p', 'outlet', [('p', 'outlet', None), ('p', '"out.*" 0;\n    ".*"', last),
                                                  ('p', '"out.*"', first), ('U', 'outlet', piov)],
                 [('p', '"out.*" 0;\n    ".*"', None), ('p', '"out.*"', None), ('p', 'outlet', last)])
    return [a]


def symmetry_pair(text):
    """the boundary file with top renamed symmetry, it and bottom of type symmetry, in the group symmetry alone"""
    for old, new in (('top', 'symmetry'), ('bottom', 'bottom')):
        m = re.search(r'\n(\s*)%s(\s*\n\s*\{)(.*?)\}' % old, text, re.S)
        if not m:
            raise SystemExit('rows_patchkey: no patch %s in the boundary file' % old)
        body = re.sub(r'type\s+\w+;', 'type            symmetry;', m.group(3), count=1)
        body = re.sub(r'\s*inGroups\s+\d*\s*\([^)]*\);', '', body)
        t = re.search(r'type\s+\w+;\n', body)
        body = body[:t.end()] + m.group(1) + '    inGroups        1(symmetry);\n' + body[t.end():]
        text = text[:m.start()] + '\n' + m.group(1) + new + m.group(2) + body + '}' + text[m.end():]
    return text


def b_group_type_clash(fx, base):
    """patches symmetry and bottom, type symmetry, U with `symmetry` alone: OpenFOAM stops and brae stops with it"""
    edits = []
    for f in sorted(base):
        edits += [(f, 'top', None), (f, 'symmetry', 'type symmetry;'), (f, 'bottom', None if f == 'U' else 'type symmetry;')]
    a = rows.arm('typeGroupDropped', 'U', 'bottom', edits, [])
    a['boundary_edit'] = symmetry_pair
    a['stop'] = (r'Cannot find patchField entry for bottom\b',
                 'the keyword finds the patch symmetry alone and its group is dropped (polyBoundaryMesh.C:93-103, '
                 ':796-800)')
    return [a]


def b_couple_group_clash(fx, base):
    """the baffle's coupleGroup top in both plate patches' inGroups: OpenFOAM stops and brae stops with it"""
    typ = 'compressible::thermalBaffle1D<hConstSolidThermoPhysics>'
    own = rows_tbaf.tb1d(typ, rows_tbaf.solid_const(fx))
    clash = own.replace('coupleGroup %s;' % rows_tbaf.GROUP, 'coupleGroup top;')
    a = rows_tbaf.plate_arm(fx, base, 'T_plate_groupClash', 'wall', clash, rows_tbaf.ADIABATIC)
    a['system'] = {'createBafflesDict': rows_tbaf.plate_dict(fx, base, 'wall', own)}
    a['boundary_edit'] = lambda text: add_group(rows_tbaf.SLAVE, 'top')(add_group(rows_tbaf.MASTER, 'top')(text))
    a['stop'] = (r'Patch plate_(master|slave) should be in patchGroup top\b',
                 'the group top clashes with the patch and is dropped (polyBoundaryMesh.C:93-103, '
                 'coupleGroupIdentifier.C:52-66)')
    return [a], rows_tbaf.PLATE


def b_value_then_block(fx, base):
    """a value then a block for one keyword: the block under the value's keyword, in its place. Wrong: the other entry"""
    noslip = 'type noSlip;'
    order = keys_arm('literalValueGroupOrder', [('lid 0;\n    wall', MOVING), ('lid', noslip)], noslip)
    order['boundary_edit'] = add_group('top', 'lid')
    return [keys_arm('literalValueQuotedBlock', [('top 0;\n    "top"', MOVING), ('wall', noslip)], noslip), order,
            keys_arm('quotedValueLiteralBlock', [('"top" 0;\n    top', MOVING), ('wall', noslip)], MOVING),
            keys_arm('literalValueNamesPatch', [('top 0;\n    top', MOVING)], noslip)]


def b_block_then_value(fx, base):
    """top written as a block and then as a value: refused by name"""
    a = rows.arm('blockThenValue', 'U', 'top', [('U', 'top', None), ('U', 'top', MOVING),
                                                ('U', 'top 0;\n    wall', 'type noSlip;')], [])
    a['refused'] = r'boundaryField/top written as a block and then as a value, which replaces the block\b'
    return [a]


def b_repeat_mode(fx, base):
    """top written twice under protect, error, warn and overwrite: protect keeps the first, error and warn stop OpenFOAM
    and brae with its message, overwrite as merge"""
    noslip = 'type noSlip;'

    def under(a, mode):
        a['internal'] = {'U': '%s;\n#inputMode %s\n_mode 0' % (base['U']['internal'], mode)}
        return a

    def stop(a, mode, pattern, what):
        a = under(a, mode)
        a['stop'] = (pattern, what)
        return a

    first = 'top\n    {\n        %s\n    }\n    top' % noslip
    value_block = [('top 0;\n    top', MOVING), ('wall', noslip)]
    kept = under(keys_arm('protectValueBlock', value_block, MOVING), 'protect')
    return [under(keys_arm('protectBlockBlock', [(first, MOVING)], MOVING), 'protect'),
            under(keys_arm('protectBlockValue', [('top', MOVING), ('top 0;\n    wall', noslip)], noslip), 'protect'),
            kept,
            stop(keys_arm('errorValueBlock', value_block, noslip), 'error', r'duplicate entry: top\b',
                 'entry::New stops on the repeat under #inputMode error (entryIO.C:339-344)'),
            stop(keys_arm('warnValueBlock', value_block, noslip), 'warn', r"Unexpected '\}' while reading dictionary entry",
                 "the repeat's failed add ends boundaryField's read under #inputMode warn, and its `}` stops OpenFOAM "
                 "(entryIO.C:152-158)"),
            under(keys_arm('overwriteValueBlock', value_block, noslip), 'overwrite')]


HIDDEN = r'Cannot find patchField entry for top\b'


def b_value_hides_pattern(fx, base):
    """a value under top's name, or a later pattern value, hides the patterns from top: OpenFOAM and brae stop. A group
    or a literal block still names top, and an earlier pattern value is tried after a later pattern"""
    noslip = 'type noSlip;'
    what = "findDict finds the value, top is left unset (dictionarySearch.C:264-299, GeometricBoundaryField.C:270-337)"

    def stop(a, mode=None):
        if mode:
            a['internal'] = {'U': '%s;\n#inputMode %s\n_mode 0' % (base['U']['internal'], mode)}
        a['stop'] = (HIDDEN, what)
        return a

    value_pattern = [('top 0;\n    ".*"', MOVING)]
    return ([stop(keys_arm('valuePattern', value_pattern, MOVING)),
             stop(keys_arm('quotedValuePattern', [('"top" 0;\n    ".*"', MOVING)], MOVING)),
             stop(keys_arm('patternValueAfter', [('".*"', MOVING), ('"t.*" 0;\n    "none.*"', noslip)], MOVING)),
             stop(keys_arm('protectValueBlockPattern', [('top 0;\n    top', noslip), ('".*"', MOVING)], MOVING),
                  'protect')]
            + [stop(keys_arm('valuePattern' + m.capitalize(), value_pattern, MOVING), m)
               for m in ('protect', 'warn', 'error', 'overwrite')]
            + [keys_arm('valueGroupPattern', [('top 0;\n    wall', noslip), ('".*"', MOVING)], MOVING),
               keys_arm('valueBlockPattern', [('top 0;\n    top', noslip), ('".*"', MOVING)], MOVING),
               keys_arm('patternValueBefore', [('"t.*" 0;\n    ".*"', MOVING)], noslip)])


# the top's sampling as a mappedWall reads it: the first cell's centre below each face (mappedPatchBase.C:309, :1405)
TOP_SAMPLE = 'sampleMode nearestCell; offset (0 %r 0)' % (-0.5 * fixtures.H / fixtures.NY)


def drop_groups(patch):
    """the boundary file with `patch`'s inGroups left out"""
    def edit(text):
        m = re.search(r'\n(\s*)%s\s*\n\s*\{(.*?)\}' % re.escape(patch), text, re.S)
        if not m:
            raise SystemExit('rows_patchkey: no patch %s in the boundary file' % patch)
        body = re.sub(r'\n\s*inGroups\s+\d*\s*\([^)]*\);', '', m.group(2))
        return text[:m.start(2)] + body + text[m.end(2):]
    return edit


def b_mapped_patch_group(fx, base):
    """the inlet a mappedPatch listing no groups, U under `mappedPatch` and `".*"`: the group's. Wrong: the pattern's
    half inflow"""
    inflow = base['U']['patches']['inlet']
    half = 'type fixedValue; value uniform (%r 0 0);' % (0.5 * rows.u_speed(fx))
    a = rows.arm('mappedPatchGroup', 'U', 'inlet', [('U', 'inlet', None), ('U', 'mappedPatch', inflow), ('U', '".*"', half)],
                 [('U', 'mappedPatch', None), ('U', '".*"', None), ('U', 'inlet', half)], {'inlet': rows_map.cell_patch()})
    a['boundary_edit'] = drop_groups('inlet')
    return [a]


def b_mapped_wall_group(fx, base):
    """the top a mappedWall, U under `wall` and then `mappedPatch`: the last's. Wrong: noSlip, the wall group's"""
    a = keys_arm('mappedWallGroup', [('wall', 'type noSlip;'), ('mappedPatch', MOVING)], 'type noSlip;')
    a['patch_types'] = {'top': 'mappedWall; ' + TOP_SAMPLE}
    a['boundary_edit'] = drop_groups('top')
    return [a]


def variable_thickness(text):
    """the boundary file with the mappedWall top retyped mappedWallVariableThickness, its thickness 0.01"""
    m = re.search(r'\n(\s*)top\s*\n\s*\{(.*?)\}', text, re.S)
    if not m or not re.search(r'type\s+mappedWall;', m.group(2)):
        raise SystemExit('rows_patchkey: no mappedWall top in the boundary file')
    body = re.sub(r'type\s+mappedWall;', 'type            mappedWallVariableThickness;', m.group(2), count=1)
    body += '    thickness       uniform 0.01;\n' + m.group(1)
    return text[:m.start(2)] + body + text[m.end(2):]


def b_variable_thickness_wall(fx, base):
    """the top a mappedWallVariableThickness, its library not loaded: OpenFOAM stops and brae stops with it"""
    a = rows.arm('variableThickness', 'U', 'top', [], [], {'top': 'mappedWall; ' + TOP_SAMPLE})
    a['boundary_edit'] = variable_thickness
    a['stop'] = (r'Unknown fvPatch type mappedWallVariableThickness\b', 'its fvPatch is in libregionModels')
    return [a]


def b_variable_thickness_lib(fx, base):
    """the top a mappedWallVariableThickness, libregionModels loaded, no thermalBaffle model: OpenFOAM stops and brae
    stops with it"""
    a = rows.arm('variableThicknessLib', 'U', 'top', [], [], {'top': 'mappedWall; ' + TOP_SAMPLE})
    a['boundary_edit'] = variable_thickness
    a['stop'] = (r'failed lookup of thermalBaffleProperties\b', 'its fvPatch needs a thermalBaffle region model')
    return [a], {'libs': ['regionModels']}


def b_cyclic_slip_group(fx, base):
    """the walls a cyclicSlip (or nonuniformTransformCyclic) pair, every field `cyclic` alone: OpenFOAM stops and brae
    stops with it"""
    out = []
    for typ in ('cyclicSlip', 'nonuniformTransformCyclic'):
        edits = []
        for f in sorted(base):
            edits += [(f, 'top', None), (f, 'bottom', None), (f, 'cyclic', 'type cyclic;')]
        a = rows.arm(typ + 'Group', 'U', 'top', edits, [],
                     {'top': '%s; neighbourPatch bottom' % typ, 'bottom': '%s; neighbourPatch top' % typ})
        a['stop'] = (r'Cannot find patchField entry for top\b',
                     'the patch is in the group %s, not cyclic (polyPatch.C:100-103)' % typ)
        out.append(a)
    return out


def b_cyclic_slip_entry(fx, base):
    """rows.py's cyclicSlip pair listing no groups, every field `cyclicSlip` by group. Wrong: the pair cut"""
    out = []
    for a in rows.b_cyclic_like('cyclicSlip')(fx, base):
        a = dict(a, name='cyclicSlipGroupEntry')
        a['edits'] = [e for e in a['edits'] if e[1] not in ('top', 'bottom')] \
            + [(f, p, None) for f in sorted(base) for p in ('top', 'bottom')] \
            + [(f, 'cyclicSlip', 'type cyclicSlip;') for f in sorted(base)]
        a['boundary_edit'] = lambda text: drop_groups('bottom')(drop_groups('top')(text))
        out.append(a)
    return out


TYPES = {
    'U-patchKeyWord': ('any', b_word_key, 'simpleFoam pimpleFoam', False),
    'U-patchKeyQuoted': ('any', b_quoted_key, 'simpleFoam pimpleFoam', False),
    'U-patchKeyGroupWrite': ('any', b_group_write, 'simpleFoam pimpleFoam', True),
    'U-patchKeyRepeatQuoting': ('any', b_repeat_quoting, 'simpleFoam pimpleFoam', False),
    'U-patchGroupClash': ('any', b_group_clash, 'simpleFoam pimpleFoam', False),
    'p-patchKeyGroupReread': ('any', b_group_reread, 'simpleFoam pimpleFoam', False),
    'U-patchEntryReread': ('any', b_entry_reread, 'simpleFoam pimpleFoam', False),
    'pointMotionUy-patchKeyGroup': ('lam', b_point_group, 'pimpleFoam', False),
    'U-maxwellSlipGroup': ('lam', b_maxwell_group, 'rhoCentralFoam', False),
    'p-totalPressureRhoPattern': ('any', b_total_rho_pattern, 'rhoSimpleFoam', False),
    'p-patchPatternReplaced': ('any', b_pattern_replaced, 'simpleFoam pimpleFoam', False),
    'U-patchGroupTypeClash': ('any', b_group_type_clash, 'simpleFoam pimpleFoam', False),
    'T-coupleGroupClash': ('any', b_couple_group_clash, 'rhoSimpleFoam rhoCentralFoam', False),
    'U-patchValueThenBlock': ('any', b_value_then_block, 'simpleFoam pimpleFoam', False),
    'U-patchBlockThenValue': ('any', b_block_then_value, 'simpleFoam pimpleFoam', False),
    'U-patchRepeatMode': ('any', b_repeat_mode, 'simpleFoam pimpleFoam', False),
    'U-patchValueHidesPattern': ('any', b_value_hides_pattern, 'simpleFoam pimpleFoam', False),
    'U-mappedPatchGroup': ('any', b_mapped_patch_group, 'simpleFoam pimpleFoam', False),
    'U-mappedWallGroup': ('any', b_mapped_wall_group, 'simpleFoam pimpleFoam', False),
    'U-mappedWallVariableThickness': ('any', b_variable_thickness_wall, 'simpleFoam pimpleFoam', False),
    'U-mappedWallVariableThicknessLib': ('any', b_variable_thickness_lib, 'simpleFoam pimpleFoam', False),
    'U-cyclicSlipGroup': ('any', b_cyclic_slip_group, 'simpleFoam pimpleFoam', False),
    'U-cyclicSlipGroupEntry': ('lam', b_cyclic_slip_entry, 'simpleFoam pimpleFoam', False),
}
