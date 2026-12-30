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

The controls: BRAE_CONTROL_PATCH_KEY_CHARS=1 (a keyword with a regular-expression character is a pattern, quoted or not:
patchKeyWord and patchKeyQuoted go red), BRAE_CONTROL_PATCH_WRITER_OWN_MATCH=1 (the writer's own match, the last group or
pattern entry: patchKeyGroupWrite's restart goes red).
rows.py reads TYPES here (unit_types).
"""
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


TYPES = {
    'U-patchKeyWord': ('any', b_word_key, 'simpleFoam pimpleFoam', False),
    'U-patchKeyQuoted': ('any', b_quoted_key, 'simpleFoam pimpleFoam', False),
    'U-patchKeyGroupWrite': ('any', b_group_write, 'simpleFoam pimpleFoam', True),
}
