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

The controls: BRAE_CONTROL_PATCH_KEY_CHARS=1 (a keyword with a regular-expression character is a pattern, quoted or not:
patchKeyWord and patchKeyQuoted go red), BRAE_CONTROL_PATCH_WRITER_OWN_MATCH=1 (the writer's own match, the last group or
pattern entry: patchKeyGroupWrite's restart goes red), BRAE_CONTROL_FIELD_REPEAT_QUOTING_OWN=1 (each write's own quoting:
patchKeyRepeatQuoting), BRAE_CONTROL_PATCH_GROUP_CLASH_KEPT=1 (a group named as a patch kept: patchGroupClash),
BRAE_CONTROL_PATCH_REREAD_BY_NAME=1 (an entry read again by the patch's name: patchKeyGroupReread).
rows.py reads TYPES here (unit_types).
"""
import re

import fixtures
import rows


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


TYPES = {
    'U-patchKeyWord': ('any', b_word_key, 'simpleFoam pimpleFoam', False),
    'U-patchKeyQuoted': ('any', b_quoted_key, 'simpleFoam pimpleFoam', False),
    'U-patchKeyGroupWrite': ('any', b_group_write, 'simpleFoam pimpleFoam', True),
    'U-patchKeyRepeatQuoting': ('any', b_repeat_quoting, 'simpleFoam pimpleFoam', False),
    'U-patchGroupClash': ('any', b_group_clash, 'simpleFoam pimpleFoam', False),
    'p-patchKeyGroupReread': ('any', b_group_reread, 'simpleFoam pimpleFoam', False),
}
