"""A switch written as a quoted string where a patch, mesh or expression reader takes it off its stream (unit
SWITCHQUOTE). OpenFOAM reads a bool through Switch (bool.C:53-57), which takes a bool, a label or a word and stops on a
string token: "Wrong token - expected bool/switch, found ... string" (Switch.C:74-77, :227-246). brae's readers that
take the token themselves dropped its quotes and read `"false"` as false.

  U-useImplicitQuoted       U's inlet `useImplicit "false"` (fvPatchFieldBase.C:109): OpenFOAM stops as it reads U, and
                            brae stops with its message
  cyclicAMI-quotedSwitch    requireMatch and restartUncoveredSourceFace written `"true"` on both halves of the pair
                            (AMIInterpolation.C:562, faceAreaWeightAMI.C:599): OpenFOAM stops as it reads the mesh, and
                            brae stops with its message
  exprFixedValue-debugQuoted  exprFixedValue's `debug "true"` (patchExprFieldBase.C:132): OpenFOAM stops as it reads the
                            field, and brae stops with its message

The control: BRAE_CONTROL_SWITCH_SITES_QUOTED_READ=1 lets these readers take the quoted word as a switch again, and brae
runs on (the rows go red).
rows.py reads TYPES here (unit_types).
"""
import rows
import rows_ami
import rows_coded2

# OpenFOAM's message names the token after its line (`found on line 23: string "false"`), which brae does not count:
# brae must say the message's start, OpenFOAM must say the token
QUOTED = r'Wrong token - expected bool/switch, found(?= on line \d+: string "%s")'


def stop(a, word, what):
    a['stop'] = (QUOTED % word, what)
    return a


def b_use_implicit(fx, base):
    """U's inlet with `useImplicit "false"`: OpenFOAM stops reading U"""
    inlet = base['U']['patches']['inlet']
    a = rows.arm('useImplicit_quoted', 'U', 'inlet', [('U', 'inlet', inlet + ' useImplicit "false";')], [])
    return [stop(a, 'false', 'Switch stops on a string (Switch.C:74-77, fvPatchFieldBase.C:109)')]


def b_ami(fx, base):
    """requireMatch and restartUncoveredSourceFace written `"true"` on the pair: OpenFOAM stops reading the mesh"""
    out = []
    for key, where in (('requireMatch', 'AMIInterpolation.C:562'), ('restartUncoveredSourceFace', 'faceAreaWeightAMI.C:599')):
        a = rows_ami.carried(base, key + '_quoted', ((key, '"true"'),), None)
        a.pop('wrong_system', None)
        out.append(stop(a, 'true', 'Switch stops on a string (Switch.C:74-77, %s)' % where))
    return out


def b_expr_debug(fx, base):
    """exprFixedValue's k at the inlet with `debug "true"`: OpenFOAM stops reading k"""
    a = rows_coded2.b_expr_fixed_value(fx, base)[0]
    a['name'] = 'k_inlet_debug_quoted'
    tag = 'type exprFixedValue;'
    a['edits'] = [(f, p, e.replace(tag, tag + ' debug "true";', 1) if tag in e else e) for f, p, e in a['edits']]
    a['wrong'] = []
    return [stop(a, 'true', 'Switch stops on a string (Switch.C:74-77, patchExprFieldBase.C:132)')]


TYPES = {
    'U-useImplicitQuoted': ('any', b_use_implicit, 'simpleFoam pimpleFoam', False),
    'cyclicAMI-quotedSwitch': ('lam', b_ami, 'simpleFoam pimpleFoam', False),
    'exprFixedValue-debugQuoted': ('any', b_expr_debug, 'simpleFoam pimpleFoam', False),
}
