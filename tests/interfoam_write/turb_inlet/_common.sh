# Shared by this folder: the device closures' turbulent inlets on a pressureInletOutletVelocity patch.
#
# OpenFOAM's turbulentIntensityKineticEnergyInlet sets refValue = 1.5*I^2*|Up|^2 from U's PATCH FIELD
# (turbulentIntensityKineticEnergyInletFvPatchScalarField.C:136-142), and the mixing-length inlets theirs from k's
# (turbulentMixingLengthDissipationRateInletFvPatchScalarField.C:153-159, turbulentMixingLengthFrequencyInlet...:142-148):
# the values those fields' last evaluate left. The device kEpsilon and kOmegaSST closures (interFoam's device loop and
# the rhoSimpleFoam OF-mirror's CUDA arm) took U's and k's refValue arrays instead. That is the same number on a
# fixedValue face, and not on a pressureInletOutletVelocity inflow face, where U's refValue is the tangential velocity
# (zero) and the patch value carries the normal component: k there was 0, and epsilon|omega from it. The host closures
# read the patch values (kEpsilon_cpp.cu, kOmegaSST_cpp.cu: U.boundary[pi]->value(), k.boundary[pi]->value()).
#
# No stock interFoam tutorial pairs these inlets with a non-fixedValue U: angledDuct's U inlet is a
# flowRateInletVelocity, whose refValue is its value, so its row cannot see the read. Both fixtures are STAGED: the
# atmosphere of RAS/damBreak (kEpsilon) and of RAS/waterChannel (kOmegaSST) -- pressureInletOutletVelocity U,
# totalPressure p_rgh, air drawn in -- carries k turbulentIntensityKineticEnergyInlet (intensity 0.05) and the second
# field the mixing-length inlet, in place of the tutorial's inletOutlet. Nothing else changes.
# Under kOmegaSST the k inlet is now refused by the shared reader (water_channel.sh holds the refusal); the waterChannel
# arms below are the refusal and a report of omega's inlet alone.
#
# PREMISE, on OpenFOAM's own output at the compared time: the atmosphere has inflow faces (phi < 0) whose U is not
# zero, and k there is 1.5*I^2*|U_b|^2 of U's written patch values -- so the fixture reads U's patch values, and a
# refValue read gives 0 there. CONTROL: BRAE_CONTROL_TURB_INLET_REFVALUE=1 (the refValue arrays, as before) on the
# device arm goes red.

# turb_inlet_stage <case> <epsilon|omega> <mixingLength>: the atmosphere's k and second-field entries replaced (or,
# where the file names the patch only through a pattern, added ahead of it: an exact key wins)
turb_inlet_stage()
{
    python3 - "$1" "$2" "$3" <<'EOF_TI'
import re
import sys
d, second, length = sys.argv[1:4]
entries = {
    'k': 'type            turbulentIntensityKineticEnergyInlet;\n        intensity       0.05;',
    'epsilon': 'type            turbulentMixingLengthDissipationRateInlet;\n        mixingLength    %s;' % length,
    'omega': 'type            turbulentMixingLengthFrequencyInlet;\n        mixingLength    %s;' % length,
}
for f in ('k', second):
    p = '%s/0/%s' % (d, f)
    t = open(p).read()
    body = '\n    atmosphere\n    {\n        %s\n        value           $internalField;\n    }\n' % entries[f]
    t, n = re.subn(r'\n    atmosphere\s*\{[^}]*\}\n', body, t, count=1)
    if n == 0:
        t, n = re.subn(r'(\nboundaryField\s*\{\n)', r'\1' + body.replace('\\', '\\\\')[1:], t, count=1)
    assert n == 1, f
    open(p, 'w').write(t)
EOF_TI
}

# turb_inlet_premise <case> <time>: "<inflow faces> <max |U_b| on them> <worst |k_b - 1.5 I^2 |U_b|^2| / max k_b>"
turb_inlet_premise()
{
    python3 - "$1/$2" <<'EOF_PR'
import re
import sys
d = sys.argv[1]
def patch(f):
    s = open('%s/%s' % (d, f)).read()
    s = s[s.find('boundaryField'):]
    m = re.search(r'\n\s*atmosphere\s*\{(.*?)\n\s*\}', s, re.S)
    v = re.search(r'value\s+nonuniform\s+List<(\w+)>\s*\d+\s*\((.*?)\)\s*;', m.group(1), re.S)
    if v is None:
        return None
    if v.group(1) == 'vector':
        return [tuple(float(x) for x in q.split()) for q in re.findall(r'\(([^()]*)\)', v.group(2))]
    return [float(x) for x in v.group(2).split()]
phi, k, U = patch('phi'), patch('k'), patch('U')
if not (phi and k and U):
    print('0 0 inf')
    sys.exit(0)
inflow = [i for i, x in enumerate(phi) if x < 0]
mag2 = [sum(c * c for c in U[i]) for i in inflow]
kmax = max(abs(x) for x in k) or 1.0
worst = max([abs(k[i] - 1.5 * 0.05 * 0.05 * m) / kmax for i, m in zip(inflow, mag2)] + [0.0])
print('%d %.3e %.3e' % (len(inflow), max(mag2 + [0.0]) ** 0.5, worst))
EOF_PR
}

# turb_inlet_control <src> <epsilon|omega> <mixingLength> <stage arguments...>: the device arm under
# BRAE_CONTROL_TURB_INLET_REFVALUE=1 against OpenFOAM after ONE step. The refValue form puts k = 0 on every inflow face
# of the atmosphere (U's refValue there is the tangential velocity, zero), and the mixing-length inlet 0 from it; on
# damBreak nut there is then 0/0 and the run does not reach the gated time, so the control is judged at the first step,
# where it is already a number. A non-finite file counts as red (NaN > bound is false, so `judge` alone would pass it);
# a run that writes nothing at all proves nothing and FAILS.
turb_inlet_control()
{
    local src=$1 second=$2 len=$3
    shift 3
    stage "$src" "$W/of_ctl" "$@" || return 1
    turb_inlet_stage "$W/of_ctl" "$second" "$len" || return 1
    runof "$W/of_ctl"
    local t
    t=$(timedirs "$W/of_ctl" | awk '{print $1}')
    stage "$src" "$W/ctl" "$@" || return 1
    turb_inlet_stage "$W/ctl" "$second" "$len" || return 1
    ( cd "$W/ctl" && env BRAE_CONTROL_TURB_INLET_REFVALUE=1 stdbuf -oL "$BIN" -case . -device > log.brae 2>&1 )
    if [ -z "$t" ] || [ ! -d "$W/ctl/$t" ]; then
        say "CONTROL  BRAE_CONTROL_TURB_INLET_REFVALUE=1: the device run wrote no first step [$t] ($(grep -v NOTICE "$W/ctl/log.brae" | tail -1 | cut -c1-90))" FAIL
        return 0
    fi
    python3 "$CMP" "$W/of_ctl" "$W/ctl" "$t" > "$W/cmp_ctl.txt" 2>&1
    python3 - "$W/cmp_ctl.txt" "$t" "$BOUND_FIELDS" <<'EOF_RED'
import json, math, sys
path, t, bound = sys.argv[1], sys.argv[2], float(sys.argv[3])
r = json.loads([l for l in open(path) if l.startswith('RESULT ')][-1][7:])
k = r['files'].get('%s/k' % t)
rel = k['rel'] if k else float('nan')
red = k is not None and (not math.isfinite(rel) or rel > bound)
print('%s/k %s' % (t, ('%.3e' % rel) if math.isfinite(rel) else 'non-finite'))
sys.exit(0 if red else 1)
EOF_RED
    local rc=$?
    local v
    v=$(python3 -c "
import json, sys
r = json.loads([l for l in open('$W/cmp_ctl.txt') if l.startswith('RESULT ')][-1][7:])
k = r['files'].get('$t/k')
print('%.3e' % k['rel'] if k else 'missing')" 2>/dev/null)
    [ $rc = 0 ] && say "CONTROL  BRAE_CONTROL_TURB_INLET_REFVALUE=1 puts the device's k over the bound after one step ($t: $v)" ok \
                || say "CONTROL  BRAE_CONTROL_TURB_INLET_REFVALUE=1 puts the device's k over the bound after one step ($t: $v)" FAIL
}
