#!/usr/bin/env bash
# PIMPLE residualControl on the transient driver, against real OpenFOAM pimpleFoam: the outer-corrector count of every time step,
# and the fields.
#
# OPENFOAM'S RULE (pimpleControl::criteriaSatisfied, pimpleControl.C:61-126; solutionControl::maxResidual,
# solutionControl.C:216-267): at the top of every outer corrector from the second on (not the first, not the last), each field
# solved so far in the step that a residualControl entry matches (the first matching entry, solutionControl.C:142-157; a name with
# a regular-expression character is a pattern, wordReI.H:117-130) tests the INITIAL residual of its LAST solve against
# `tolerance`; from the third corrector on also that residual over the INITIAL residual of the field's FIRST solve of the step,
# which the second corrector stores (pimpleControlI.H:79-83), against `relTol`. A vector field's components by their maximum. Either
# test passes a field; every tested field must pass. When they do, the corrector is run as the final one and the loop ends: "PIMPLE:
# converged in N iterations"; else "PIMPLE: not converged within N iterations" (pimpleControl.C:200-265).
#
# THE CASE: the committed pitzDaily (kEpsilon). OpenFOAM simpleFoam serial runs it 50 iterations with the fixture's own SIMPLE
# settings; from that start (every field varying, no limiter decided by a tie) both codes run 20 steps of 2e-5 s, Euler, PIMPLE
# with nOuterCorrectors 5 and nCorrectors 1, every equation solved to 1e-12 (relTol 0), so where a linear solver stopped is not
# part of the comparison. Three arms, each its own residualControl:
#   rel   p { tolerance 0.013; relTol 0.075; }: OpenFOAM ends a step at the third corrector on relTol alone, at the fourth, at the
#         third on the tolerance and at the second (measured: 3, 4, 3 x 8, 2 x 10)
#   pat   "(U|p)" { tolerance 0.013; relTol 0; }: a pattern naming both fields, U tested with p (measured: 4 x 2, 3 x 8, 2 x 10)
#   mpo   momentumPredictor no, with U { tolerance 0; relTol 0; } and arm rel's p entry. UEqn.H solves U only under
#         momentumPredictor (UEqn.H:19-24) and pEqn.H sets it from HbyA (pEqn.H:61-62), so nothing of U's enters the solver-
#         performance record criteriaSatisfied loops over (pimpleControl.C:75-81) and the U entry, which no residual can pass
#         (a residual is never below 0), is never tested: p decides alone (measured: 3 x 10, 2 x 10). Its p entry also holds a key
#         OpenFOAM does not read (unusedEntry: solutionControl.C:79-81 reads tolerance and relTol alone), for the audit below
#   pc    nCorrectors 2 and nNonOrthogonalCorrectors 1, p { tolerance 0; relTol 0.000178; }: four solves of p an outer
#         corrector, every one recorded (meshState::setSolverPerformance), so the test reads the step's last solve -- the last
#         corrector's last pass -- over its first. relTol from OpenFOAM's own residuals on this window with every corrector
#         run (Arrhenius 6208900): 3 x 10, 4 x 10 there, the closest decision 6.4 % from it
#
# THE REFERENCE: OpenFOAM serial. Its own variability: the same window decomposed in two (simple) and in four (scotch),
# reconstructed. The field bound is the developed-start gate's (pimple_pressure_reference_developed_vs_openfoam.sh): per field and
# write time, 10 x the larger of OpenFOAM's np2 and np4 differences from its serial run, never below 1e-13, as
# max|difference| / max|OpenFOAM serial| over the internal field.
#
# PREMISES, each arm: OpenFOAM's count varies between steps and ends early in some; the rule above, applied to OpenFOAM's own
# printed residuals, gives OpenFOAM's own count in every step, and every such decision lies at least 1 % from its tolerance (so no
# decision here is a coin flip between two correct codes); OpenFOAM np2 and np4 end every step where its serial run does.
#
# THE CHECKS, each arm: brae's count ("PIMPLE: converged in N iterations" / "not converged within N") is OpenFOAM's in every step;
# U, p, k, epsilon and nut within the bound at every write time.
#
# THE CONTROL, each arm: BRAE_CONTROL_PIMPLE_RESIDUAL_FINAL=1, the rule brae had before (the last solve's FINAL residual tested,
# and the second corrector storing its reference without a test), must end some step at another count than OpenFOAM's. Arm mpo
# also: BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U=1, U recorded although the predictor did not solve it (residual zero), as the loop
# over the entries tested it before brae took OpenFOAM's rule: its U entry then holds every step to all five correctors. Arm pc
# also, one for each choice of p's solve: BRAE_CONTROL_PIMPLE_RESIDUAL_P_FIRST_PASS=1, p recorded at a corrector's first
# non-orthogonal pass only (the last corrector's first pass tested); BRAE_CONTROL_PIMPLE_RESIDUAL_P_LAST_CORRECTOR_REF=1, p's
# reference the first outer corrector's last pressure corrector, not the step's first solve. brae tested both so before.
#
# THE AUDIT (dict_audit.cuh: the dictionary entries brae never asked for, on stderr at the end of the run): each arm's brae log names
# no residualControl entry as a "whole sub-dictionary never read" (brae reads each, by name); and in arm mpo it names
# PIMPLE/residualControl/p/unusedEntry, the one key there that neither code reads: the audit walked into the entry. Before the entry
# was marked read the audit printed "PIMPLE/residualControl/p/ (whole sub-dictionary never read)" in place of both, which both
# checks see.
set -u
BIN="${1:?brae_pimpleFoam binary}"
SRC="${2:?committed pitzDaily case dir}"
W="${3:?work dir}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
FLOOR=${BRAE_RESCTL_FLOOR:-1e-13}

[ -x "$BIN" ] || { echo "SKIP: no brae_pimpleFoam at $BIN"; exit 125; }
[ -f "$SRC/constant/polyMesh/points" ] || { echo "SKIP: fixture '$SRC' not present"; exit 125; }
[ -f "$OFBASHRC" ] || { echo "SKIP: real OpenFOAM not available"; exit 125; }
python3 -c 'import numpy' 2> /dev/null || { echo "SKIP: no numpy"; exit 125; }
set +u
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
for c in pimpleFoam simpleFoam decomposePar reconstructPar mpirun; do
    command -v $c > /dev/null 2>&1 || { echo "SKIP: $c not on PATH"; exit 125; }
done
export PYTHONDONTWRITEBYTECODE=1
fails=0
passes=0
ok()   { echo "  ok:   $*"; passes=$((passes + 1)); }
fail() { echo "  FAIL: $*"; fails=$((fails + 1)); }
rm -rf "$W"
mkdir -p "$W"

# ---- the start: OpenFOAM simpleFoam's iteration 50 ----------------------------------------------------------------------
mkdir -p "$W/start/0"
cp -r "$SRC/constant" "$SRC/system" "$W/start/"
rm -f "$W"/start/constant/polyMesh/.brae_*
for f in U p k epsilon nut; do
    cp "$SRC/0/$f" "$W/start/0/" || { echo "FAIL: the fixture has no 0/$f"; exit 1; }
done
python3 - "$W/start" <<'PYEOF' || { echo "FAIL: staging the start"; exit 1; }
import re, sys
d = sys.argv[1]
c = open(d + '/system/controlDict').read()
c = re.sub(r'functions\s*\{.*?\n\}', 'functions\n{\n}', c, flags=re.S)
for k, v in (('endTime', '50'), ('writeInterval', '50'), ('writePrecision', '17')):
    c, n = re.subn(r'(?m)^%s\s+[^;]+;' % k, '%s %s;' % (k, v), c)
    assert n == 1, k
open(d + '/system/controlDict', 'w').write(c)
s = open(d + '/system/fvSolution').read()
s, n = re.subn(r'residualControl\s*\{.*?\n    \}', 'residualControl\n    {\n    }', s, flags=re.S)
assert n == 1, 'the fixture\'s SIMPLE residualControl'
open(d + '/system/fvSolution', 'w').write(s)
PYEOF
( cd "$W/start" && simpleFoam > log.simpleFoam 2>&1 ) || { echo "FAIL: OpenFOAM simpleFoam"; tail -20 "$W/start/log.simpleFoam"; exit 1; }
[ -f "$W/start/50/U" ] || { echo "FAIL: simpleFoam wrote no 50"; exit 1; }

# window <dir> <arm> [np method]: the start as 0, 20 steps of 2e-5 written at every step, PIMPLE 5 x 1, every solve to 1e-12; the
# arm's residualControl entries (name:tolerance:relTol, ',' between entries), its other PIMPLE entries, and the key neither code
# reads (<entry>:<key>) if it has one
window()
{
    local d=$1
    rm -rf "$d"
    mkdir -p "$d/0"
    cp -r "$W/start/constant" "$W/start/system" "$d/"
    cp "$W"/start/50/* "$d/0/" 2> /dev/null
    rm -rf "$d/0/uniform"
    python3 - "$d" "$(entries "$2")" "${3:-}" "${4:-}" "$(pimple_extra "$2")" "$(unread_key "$2")" "$(piso "$2")" <<'PYEOF' || return 1
import re, sys
d, entries, n, method, extra, unread, piso = sys.argv[1:8]
ncorr, nnonorth = piso.split()
open(d + '/system/controlDict', 'w').write(
    'FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n'
    'application pimpleFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime 0.0004;\ndeltaT 2e-05;\n'
    'writeControl timeStep;\nwriteInterval 1;\npurgeWrite 0;\nwriteFormat ascii;\nwritePrecision 17;\nwriteCompression off;\n'
    'timeFormat general;\ntimePrecision 6;\nrunTimeModifiable false;\nadjustTimeStep no;\n')
s = open(d + '/system/fvSchemes').read()
s, k = re.subn(r'ddtSchemes\s*\{[^}]*\}', 'ddtSchemes\n{\n    default         Euler;\n}', s, flags=re.S)
assert k == 1, 'the fixture has no ddtSchemes block'
open(d + '/system/fvSchemes', 'w').write(s)
ps = '{ solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; }'
us = '{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0; }'
rc = ''
for e in entries.split(','):
    name, tol, rel = e.rsplit(':', 2)
    more = ''
    if unread and unread.split(':')[0] == name:
        more = '            %s 1;\n' % unread.split(':')[1]
    if any(ch in name for ch in '.*+?()|[]'):
        name = '"%s"' % name
    rc += '        %s\n        {\n            tolerance %s;\n            relTol %s;\n%s        }\n' % (name, tol, rel, more)
open(d + '/system/fvSolution', 'w').write(
    'FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n'
    'solvers\n{\n    p %s\n    pFinal %s\n    "(U|k|epsilon)" %s\n    "(U|k|epsilon)Final" %s\n}\n'
    'PIMPLE\n{\n    nOuterCorrectors 5;\n    nCorrectors %s;\n    nNonOrthogonalCorrectors %s;\n%s'
    '    residualControl\n    {\n%s    }\n}\n' % (ps, ps, us, us, ncorr, nnonorth,
                                                ''.join('    %s\n' % x for x in extra.split(',') if x), rc))
if n:
    open(d + '/system/decomposeParDict', 'w').write(
        'FoamFile{version 2.0;format ascii;class dictionary;object decomposeParDict;}\n'
        'numberOfSubdomains %s;\nmethod %s;\ncoeffs{n (%s 1 1);}\n' % (n, method, n))
PYEOF
}

ARMS="rel pat mpo pc"
entries()
{
    case $1 in
    rel)
        echo "p:0.013:0.075"
        ;;
    pat)
        echo "(U|p):0.013:0"
        ;;
    mpo)
        echo "U:0:0,p:0.013:0.075"
        ;;
    pc)
        echo "p:0:0.000178"
        ;;
    esac
}
# an arm's nCorrectors and nNonOrthogonalCorrectors
piso()
{
    case $1 in
    pc)
        echo "2 1"
        ;;
    *)
        echo "1 0"
        ;;
    esac
}
# an arm's other PIMPLE entries, ',' between them
pimple_extra()
{
    case $1 in
    mpo)
        echo "momentumPredictor no;"
        ;;
    esac
}
# the key an arm's entry holds that neither code reads: <entry>:<key>
unread_key()
{
    case $1 in
    mpo)
        echo "p:unusedEntry"
        ;;
    esac
}

# ---- OpenFOAM serial, np2, np4; brae and its control ------------------------------------------------------------------------
for a in $ARMS; do
    window "$W/$a-of" "$a" && window "$W/$a-of2" "$a" 2 simple && window "$W/$a-of4" "$a" 4 scotch \
        || { echo "FAIL: staging arm $a"; exit 1; }
    ( cd "$W/$a-of" && pimpleFoam > log.pimpleFoam 2>&1 ) || { echo "FAIL: OpenFOAM serial, arm $a"; exit 1; }
    for n in 2 4; do
        ( cd "$W/$a-of$n" && decomposePar > log.decomposePar 2>&1 && mpirun -np $n pimpleFoam -parallel > log.pimpleFoam 2>&1 \
              && reconstructPar > log.reconstructPar 2>&1 ) \
            || { echo "FAIL: OpenFOAM np$n, arm $a"; tail -5 "$W/$a-of$n/log.pimpleFoam"; exit 1; }
    done
    window "$W/$a-brae" "$a" && ( cd "$W/$a-brae" && "$BIN" -case . > log.brae 2>&1 ) \
        || { echo "FAIL: brae_pimpleFoam, arm $a"; tail -20 "$W/$a-brae/log.brae"; exit 1; }
    window "$W/$a-ctl" "$a" && ( cd "$W/$a-ctl" && env BRAE_CONTROL_PIMPLE_RESIDUAL_FINAL=1 "$BIN" -case . > log.brae 2>&1 ) \
        || { echo "FAIL: brae_pimpleFoam with the control, arm $a"; tail -20 "$W/$a-ctl/log.brae"; exit 1; }
    if [ "$a" = mpo ]; then
        window "$W/$a-ctlu" "$a" && ( cd "$W/$a-ctlu" && env BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U=1 "$BIN" -case . > log.brae 2>&1 ) \
            || { echo "FAIL: brae_pimpleFoam with the unsolved-U control, arm $a"; tail -20 "$W/$a-ctlu/log.brae"; exit 1; }
    fi
    if [ "$a" = pc ]; then
        for k in pf:P_FIRST_PASS pr:P_LAST_CORRECTOR_REF; do
            window "$W/$a-ctl${k%%:*}" "$a" \
                && ( cd "$W/$a-ctl${k%%:*}" && env "BRAE_CONTROL_PIMPLE_RESIDUAL_${k#*:}=1" "$BIN" -case . > log.brae 2>&1 ) \
                || { echo "FAIL: brae_pimpleFoam with the control ${k#*:}, arm $a"; tail -20 "$W/$a-ctl${k%%:*}/log.brae"; exit 1; }
        done
    fi
done
echo "OpenFOAM: simpleFoam's iteration 50, then per arm ($ARMS) 20 steps serial, np2 (simple), np4 (scotch); brae and its control"

# ---- the counts, the premises, the fields ------------------------------------------------------------------------------------
res=$(python3 - "$W" "$FLOOR" "$ARMS" 2>&1 <<'PYEOF'
import collections, math, os, re, sys
import numpy as np
W, floor, arms = sys.argv[1], float(sys.argv[2]), sys.argv[3].split()
ENTRIES = {'rel': 'p:0.013:0.075', 'pat': '(U|p):0.013:0', 'mpo': 'U:0:0,p:0.013:0.075', 'pc': 'p:0:0.000178'}
NOUTER = 5
MARGIN = 0.01
ROOTVSMALL = 1e-150
F = ('U', 'p', 'k', 'epsilon', 'nut')

def pattern(name):
    return any(c in name for c in '.*+?()|[]')

def matches(name, field):
    return re.fullmatch(name, field) is not None if pattern(name) else name == field

def of_steps(path):
    # OpenFOAM's log: each step's solves by outer corrector ("PIMPLE: iteration"), and its closing count
    out, cur = [], None
    for line in open(path, errors='ignore'):
        if line.startswith('Time = '):
            cur = {'t': line.split()[2], 'corr': [], 'count': None}
            out.append(cur)
        elif cur is None:
            continue
        elif line.startswith('PIMPLE: iteration'):
            cur['corr'].append([])
        elif line.startswith('PIMPLE: converged in') or line.startswith('PIMPLE: not converged within'):
            cur['count'] = int(re.search(r'(\d+) iterations', line).group(1))
        else:
            m = re.search(r'Solving for (\w+), Initial residual = ([^,]+),', line)
            if m and cur['corr']:
                cur['corr'][-1].append((m.group(1), float(m.group(2))))
    return out

def brae_counts(path):
    # brae's log: the solver's closing line, then the driver's "Time = " line of the same step
    out, pending = [], None
    for line in open(path, errors='ignore'):
        m = re.match(r'PIMPLE: (?:converged in|not converged within) (\d+) iterations', line)
        if m:
            pending = int(m.group(1))
        elif line.startswith('Time = '):
            out.append((line.split()[2], pending))
            pending = None
    return out

def rule(step, entries):
    # pimpleControl::criteriaSatisfied on the step's printed residuals: (count, smallest margin of a decision)
    first, last = collections.OrderedDict(), {}
    stored = [0.0] * len(entries)
    margin = math.inf
    for c in range(1, NOUTER + 1):
        if 2 <= c < NOUTER:
            achieved, checked = True, False
            for f in first:
                ei = next((i for i, e in enumerate(entries) if matches(e[0], f)), None)
                if ei is None:
                    continue
                checked = True
                tol, rel = entries[ei][1], entries[ei][2]
                ab = last[f] < tol
                mab = abs(math.log(last[f] / tol)) if tol > 0 and last[f] > 0 else math.inf
                rc, mrel = False, math.inf
                if c == 2:
                    stored[ei] = first[f]
                else:
                    r = last[f] / (stored[ei] + ROOTVSMALL)
                    rc = r < rel
                    mrel = abs(math.log(r / rel)) if rel > 0 and r > 0 else math.inf
                okf = ab or rc
                achieved = achieved and okf
                margin = min(margin, max(mab if ab else 0.0, mrel if rc else 0.0) if okf else min(mab, mrel))
            if checked and achieved:
                return c, margin
        if c > len(step['corr']):
            break
        sol, i = step['corr'][c - 1], 0
        while i < len(sol):
            f, r = sol[i]
            if f in ('Ux', 'Uy', 'Uz'):
                m = 0.0
                while i < len(sol) and sol[i][0] in ('Ux', 'Uy', 'Uz'):
                    m = max(m, sol[i][1])
                    i += 1
                f, r = 'U', m
            else:
                i += 1
            if f not in first:
                first[f] = r
            last[f] = r
    return NOUTER, margin

def rd(p):
    s = open(p).read()
    m = re.search(r'internalField\s+nonuniform\s+List<(vector|scalar)>\s*(\d+)\s*\((.*?)\n\)\s*;', s, re.S)
    if not m:
        raise SystemExit('BAD %s has no nonuniform internalField' % p)
    if m.group(1) == 'vector':
        return np.array([[float(x) for x in t.split()] for t in re.findall(r'\(([^()]*)\)', m.group(3))])
    return np.array([float(x) for x in m.group(3).split()])

def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(a)))

for arm in arms:
    entries = [(e.rsplit(':', 2)[0], float(e.rsplit(':', 2)[1]), float(e.rsplit(':', 2)[2])) for e in ENTRIES[arm].split(',')]
    of = of_steps('%s/%s-of/log.pimpleFoam' % (W, arm))
    counts = [s['count'] for s in of]
    hist = collections.Counter(counts)
    desc = ', '.join('%d x %d' % (hist[k], k) for k in sorted(hist, key=lambda x: (x is None, x)))
    # premises on OpenFOAM serial
    if len(of) != 20 or None in counts:
        print('PREMISE %s FAIL OpenFOAM serial: %d steps, %d without a closing PIMPLE line' % (arm, len(of), counts.count(None)))
        continue
    if len(hist) < 2 or min(counts) >= NOUTER:
        print('PREMISE %s FAIL OpenFOAM\'s count does not vary or never ends early: %s' % (arm, desc))
    else:
        print('PREMISE %s OK OpenFOAM serial\'s counts vary and end early: %s' % (arm, desc))
    wrong, worst = [], math.inf
    for s in of:
        n, m = rule(s, entries)
        worst = min(worst, m)
        if n != s['count']:
            wrong.append('%s: rule %d, OpenFOAM %d' % (s['t'], n, s['count']))
    if wrong:
        print('PREMISE %s FAIL pimpleControl\'s rule on OpenFOAM\'s residuals gives another count: %s' % (arm, '; '.join(wrong[:4])))
    elif worst < MARGIN:
        print('PREMISE %s FAIL a decision lies %.3f %% from its tolerance' % (arm, 100 * (math.exp(worst) - 1)))
    else:
        print('PREMISE %s OK the rule on OpenFOAM\'s own residuals gives its count in every step; closest decision %.2f %% '
              'from its tolerance' % (arm, 100 * (math.exp(worst) - 1)))
    if arm == 'mpo':
        # momentumPredictor off: OpenFOAM solved no component of U, and brae says it does not either
        nu = sum(1 for line in open('%s/%s-of/log.pimpleFoam' % (W, arm), errors='ignore') if 'Solving for U' in line)
        said = any('PIMPLE momentumPredictor off' in line for line in open('%s/%s-brae/log.brae' % (W, arm), errors='ignore'))
        print('PREMISE %s %s OpenFOAM serial solved U %d times (momentumPredictor off)' % (arm, 'OK' if nu == 0 else 'FAIL', nu))
        print('PREMISE %s %s brae says the predictor is off ("PIMPLE momentumPredictor off")' % (arm, 'OK' if said else 'FAIL'))
    for n in (2, 4):
        on = [s['count'] for s in of_steps('%s/%s-of%d/log.pimpleFoam' % (W, arm, n))]
        if on != counts:
            print('PREMISE %s FAIL OpenFOAM np%d ends its steps elsewhere: %s against %s' % (arm, n, on[:8], counts[:8]))
        else:
            print('PREMISE %s OK OpenFOAM np%d ends every step where its serial run does' % (arm, n))
    # brae's count, and its control's
    times = [s['t'] for s in of]
    for who in ('brae', 'ctl') + (('ctlu',) if arm == 'mpo' else ()) + (('ctlpf', 'ctlpr') if arm == 'pc' else ()):
        bc = brae_counts('%s/%s-%s/log.brae' % (W, arm, who))
        differ = []
        if [t for t, _ in bc] != times:
            differ.append('steps %s, not OpenFOAM\'s %s' % (' '.join(t for t, _ in bc[:3]), ' '.join(times[:3])))
        else:
            differ = ['%s: brae %s, OpenFOAM %d' % (t, n, o) for (t, n), o in zip(bc, counts) if n != o]
        kind = {'brae': 'COUNT', 'ctl': 'CTLCOUNT', 'ctlu': 'CTLUCOUNT', 'ctlpf': 'CTLPFCOUNT', 'ctlpr': 'CTLPRCOUNT'}[who]
        if differ:
            print('%s %s DIFFER %d of %d steps: %s' % (kind, arm, len(differ), len(times), '; '.join(differ[:5])))
        else:
            print('%s %s SAME brae\'s count is OpenFOAM\'s in all %d steps (%s)' % (kind, arm, len(times), desc))
    # fields
    worst_f, over = (0.0, ''), []
    for t in times:
        for f in F:
            o = rd('%s/%s-of/%s/%s' % (W, arm, t, f))
            env = max(rel(o, rd('%s/%s-of2/%s/%s' % (W, arm, t, f))), rel(o, rd('%s/%s-of4/%s/%s' % (W, arm, t, f))))
            b = max(10 * env, floor)
            if not os.path.isdir('%s/%s-brae/%s' % (W, arm, t)):
                raise SystemExit('BAD brae wrote no %s in arm %s' % (t, arm))
            v = rel(o, rd('%s/%s-brae/%s/%s' % (W, arm, t, f)))
            if v > b:
                over.append('%s:%s(%.2e>%.2e)' % (t, f, v, b))
            if v / b > worst_f[0]:
                worst_f = (v / b, '%s at t = %s: %.2e against a bound of %.2e (OpenFOAM np2/np4 %.2e)' % (f, t, v, b, env))
    print('FIELDS %s %s %.3f %s' % (arm, 'FAIL' if over else 'OK', worst_f[0], ' '.join(over[:6]) if over else worst_f[1]))
PYEOF
)
[ -n "$res" ] || { echo "FAIL: the comparison did not run"; exit 1; }
while read -r kind arm verdict rest; do
    case "$kind $verdict" in
        "PREMISE OK")    ok "premise, arm $arm: $rest" ;;
        "PREMISE FAIL")  fail "premise, arm $arm: $rest" ;;
        "COUNT SAME")    ok "arm $arm: $rest" ;;
        "COUNT DIFFER")  fail "arm $arm: brae's count differs from OpenFOAM's in $rest" ;;
        "CTLCOUNT DIFFER") ok "control, arm $arm: red, the old rule's count differs from OpenFOAM's in $rest" ;;
        "CTLCOUNT SAME") fail "control, arm $arm: the old rule's count is OpenFOAM's in every step" ;;
        "CTLUCOUNT DIFFER") ok "control, arm $arm: red, with U recorded although unsolved the count differs from OpenFOAM's in $rest" ;;
        "CTLUCOUNT SAME") fail "control, arm $arm: with U recorded although unsolved the count is OpenFOAM's in every step" ;;
        "CTLPFCOUNT DIFFER") ok "control, arm $arm: red, with p's first non-orthogonal pass tested the count differs from OpenFOAM's in $rest" ;;
        "CTLPFCOUNT SAME") fail "control, arm $arm: with p's first non-orthogonal pass tested the count is OpenFOAM's in every step" ;;
        "CTLPRCOUNT DIFFER") ok "control, arm $arm: red, with p's reference the last corrector's the count differs from OpenFOAM's in $rest" ;;
        "CTLPRCOUNT SAME") fail "control, arm $arm: with p's reference the last corrector's the count is OpenFOAM's in every step" ;;
        "FIELDS OK")     ok "arm $arm: brae within 10x OpenFOAM's own np2/np4 spread at all 20 write times, U p k epsilon nut; closest (${rest%% *} of its bound): ${rest#* }" ;;
        "FIELDS FAIL")   fail "arm $arm: brae above the bound: $rest" ;;
        BAD*)            fail "comparison: $arm $verdict $rest" ;;
        *)               fail "unread line: $kind $arm $verdict $rest" ;;
    esac
done <<< "$res"
for a in $ARMS; do
    grep -q "CONTROL BRAE_CONTROL_PIMPLE_RESIDUAL_FINAL" "$W/$a-ctl/log.brae" \
        && ok "control, arm $a: announced itself" || fail "control, arm $a: did not announce itself"
done
grep -q "CONTROL BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U" "$W/mpo-ctlu/log.brae" \
    && ok "control BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U, arm mpo: announced itself" \
    || fail "control BRAE_CONTROL_PIMPLE_RESIDUAL_UNSOLVED_U, arm mpo: did not announce itself"
for k in pf:P_FIRST_PASS pr:P_LAST_CORRECTOR_REF; do
    grep -q "CONTROL BRAE_CONTROL_PIMPLE_RESIDUAL_${k#*:}" "$W/pc-ctl${k%%:*}/log.brae" \
        && ok "control BRAE_CONTROL_PIMPLE_RESIDUAL_${k#*:}, arm pc: announced itself" \
        || fail "control BRAE_CONTROL_PIMPLE_RESIDUAL_${k#*:}, arm pc: did not announce itself"
done

# ---- the audit -------------------------------------------------------------------------------------------------------------
for a in $ARMS; do
    whole=$(grep -a 'brae NOTICE \[unread\].*residualControl/.*whole sub-dictionary never read' "$W/$a-brae/log.brae")
    if [ -z "$whole" ]; then
        ok "audit, arm $a: no residualControl entry named as a whole sub-dictionary never read"
    else
        fail "audit, arm $a: $(echo "$whole" | head -n 2 | tr '\n' ' ')"
    fi
done
if grep -aq 'brae NOTICE \[unread\] *PIMPLE/residualControl/p/unusedEntry$' "$W/mpo-brae/log.brae"; then
    ok "audit, arm mpo: names PIMPLE/residualControl/p/unusedEntry, the key neither code reads"
else
    fail "audit, arm mpo: no line naming PIMPLE/residualControl/p/unusedEntry ($(grep -a 'NOTICE \[unread\].*residualControl' "$W/mpo-brae/log.brae" | head -n 2 | tr '\n' ' '))"
fi
echo "pimple_residual_control_vs_openfoam: $passes passed, $fails failed (work in $W)"
[ "$fails" = 0 ] && [ "$passes" -ge 45 ]
