#!/usr/bin/env bash
# The index-order Gauss-Seidel path rule: which sweep a matrix takes, by the cells a level of its mesh.
#
# The user's decision of 2026-12-18: the level-scheduled device loop by default only where the measurements justify
# it, a deterministic fallback where it offers no benefit. device_amg_gauss_seidel.cu sends a matrix without a
# coupled pair to the device loop when its mesh averages at least 138 cells a level (nCells over the levels of the
# schedule the walk would run; 400 when its widest level takes the per-level launches) and to the host smoother
# below that; BRAE_GS_HOST_SMOOTHER=1/0 overrides it for every matrix. The two paths are the same arithmetic (tests/gs_host_smoother_identity.sh), so what this gate holds
# is the SELECTION: each fixture takes the path the rule says, announces it once a field with the numbers it read,
# and gives what the explicitly selected path gives.
#
#   NARROW  validation/T3A under V2 (26,820 cells, 465 levels: 57.7 a level), 10 iterations, nothing set: every
#           field announces the host smoother "under the 138", none the device loop; every Time=/Solving-for line
#           and every written field identical to the BRAE_GS_HOST_SMOOTHER=1 run's. On this mesh the device loop
#           was 2.5x slower over 300 iterations (Arrhenius 6919195).
#   WIDE    validation/cav3d_cf (13,824 cells, 70 levels: 197.5 a level), 10 iterations, nothing set: every field
#           announces the device loop "at or over the 138", none the host smoother; lines and fields identical to
#           the BRAE_GS_HOST_SMOOTHER=0 run's. The device loop was 10 % faster here over 300 iterations (6919195).
#   COUNT   the levels and the widest level each default announce read are the ones the device schedule holds:
#           T3A's default line against its =0 run's "(465 levels, widest ...)", cav3d_cf's within one line (the
#           run stops if they differ).
#   ONCE    one announce per field: every path line of a default run comes in its first iteration.
#   SWITCH  the control: BRAE_GS_HOST_SMOOTHER=0 on T3A announces the device loop and =1 on cav3d_cf the host
#           smoother, so the NARROW and WIDE checks read announces that do change with the path.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BRAE="${BRAE_BIN:-$ROOT/build/brae}"
[ -x "$BRAE" ] || { echo "SKIP: no brae at $BRAE"; exit 77; }
command -v nvidia-smi >/dev/null 2>&1 || { echo "SKIP: no GPU"; exit 77; }
for f in T3A cav3d_cf; do [ -d "$ROOT/validation/$f" ] || { echo "SKIP: fixture $f missing"; exit 77; }; done
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
prep() {   # prep <dir> <fixture> <endTime>
    mkdir -p "$1"; cp -r "$ROOT/validation/$2/constant" "$ROOT/validation/$2/system" "$1/"
    if [ -d "$ROOT/validation/$2/0.orig" ]; then cp -r "$ROOT/validation/$2/0.orig" "$1/0"; else cp -r "$ROOT/validation/$2/0" "$1/0"; fi
    python3 - "$1" "$3" <<'PY'
import re, sys
d, n = sys.argv[1:3]
c = d + '/system/controlDict'; s = open(c).read()
s = re.sub(r'functions\s*\{.*?\n\}', 'functions\n{\n}', s, flags=re.S)
s = re.sub(r'\bendTime\s+[^;]*;', 'endTime %s;' % n, s)
s = re.sub(r'\bwriteInterval\s+[^;]*;', 'writeInterval %s;' % n, s)
s = re.sub(r'\bwritePrecision\s+[^;]*;', 'writePrecision 15;', s)
open(c, 'w').write(s)
PY
}
lines() { grep -E "^Time = |Solving for" "$1/log"; }
paths() { grep -E "^  smoothSolver: (host smoother|device loop) for field " "$1/log"; }
run() { ( cd "$1" && env $2 "$BRAE" "$1" > log 2>&1 ) || { echo "FAIL: brae crashed in $1"; tail -5 "$1/log"; exit 1; }; }
same_fields() {   # same_fields <label> <a> <b> <time> <fields...>
    local label=$1 a=$2 b=$3 t=$4 ok=1 f; shift 4
    for f in "$@"; do [ -f "$a/$t/$f" ] || { ok=0; echo "  missing: $t/$f"; continue; }; cmp -s "$a/$t/$f" "$b/$t/$f" || { ok=0; echo "  differs: $t/$f"; }; done
    [ $ok -eq 1 ] && say "$label  ...and the written fields at $t are identical files" ok || say "$label  ...and the written fields at $t are identical files" FAIL
}
same_lines() {   # same_lines <label> <a> <b> <min lines>
    local nl; nl=$(lines "$2" | wc -l)
    [ "$nl" -ge "$4" ] || say "$1  the runs printed at least $4 report lines ($nl)" FAIL
    if diff <(lines "$2") <(lines "$3") > /dev/null; then say "$1  every Time=/Solving-for line identical ($nl)" ok
    else say "$1  every Time=/Solving-for line identical" FAIL; diff <(lines "$2") <(lines "$3") | head -4; fi
}

# NARROW: T3A
for a in d h s; do prep "$W/t3a_$a" T3A 10; done
run "$W/t3a_d" "-u BRAE_GS_HOST_SMOOTHER BRAE_SIMPLEFOAM_V2=1"
run "$W/t3a_h" "BRAE_GS_HOST_SMOOTHER=1 BRAE_SIMPLEFOAM_V2=1"
run "$W/t3a_s" "BRAE_GS_HOST_SMOOTHER=0 BRAE_SIMPLEFOAM_V2=1"
np=$(paths "$W/t3a_d" | wc -l)
nh=$(paths "$W/t3a_d" | grep -c "host smoother for field .*cells a level: under the 138 from which the single-block walk")
nd=$(paths "$W/t3a_d" | grep -c "device loop")
echo "  T3A default: $(paths "$W/t3a_d" | head -1 | sed 's/^ *//' | cut -c1-150)"
[ "$np" -ge 2 ] && [ "$nh" -eq "$np" ] && [ "$nd" -eq 0 ] \
    && say "NARROW  T3A, nothing set: $np fields, every one on the host smoother under the 138 a level" ok \
    || say "NARROW  T3A, nothing set: every field on the host smoother ($nh of $np, $nd on the device loop)" FAIL
grep -q "smoothSolver: device loop\|symGaussSeidel: fused walk" "$W/t3a_d/log" \
    && say "NARROW  ...and no device-loop or fused-walk announce at all" FAIL || say "NARROW  ...and no device-loop or fused-walk announce at all" ok
same_lines "NARROW  default and BRAE_GS_HOST_SMOOTHER=1:" "$W/t3a_d" "$W/t3a_h" 40
same_fields "NARROW " "$W/t3a_d" "$W/t3a_h" 10 U p k omega nut ReThetat gammaInt phi
lv_rule=$(paths "$W/t3a_d" | head -1 | grep -oE "[0-9]+ levels, widest [0-9]+, [0-9.]+ cells a level" | grep -oE "^[0-9]+ levels, widest [0-9]+")
lv_dev=$(grep -oE "gather \([0-9]+ levels, widest [0-9]+" "$W/t3a_s/log" | head -1 | sed 's/^gather (//')
[ -n "$lv_rule" ] && [ "$lv_rule" = "$lv_dev" ] \
    && say "COUNT  T3A: the rule counted $lv_rule, the device schedule holds $lv_dev" ok \
    || say "COUNT  T3A: the rule counted '${lv_rule:-?}', the device schedule holds '${lv_dev:-?}'" FAIL
grep -q "smoothSolver: device loop for field .*selected by BRAE_GS_HOST_SMOOTHER=0" "$W/t3a_s/log" \
    && ! grep -q "smoothSolver: host smoother" "$W/t3a_s/log" \
    && say "SWITCH  T3A with BRAE_GS_HOST_SMOOTHER=0 announces the device loop, not the host smoother" ok \
    || say "SWITCH  T3A with BRAE_GS_HOST_SMOOTHER=0 announces the device loop, not the host smoother" FAIL

# WIDE: cav3d_cf
for a in d h s; do prep "$W/cav_$a" cav3d_cf 10; done
run "$W/cav_d" "-u BRAE_GS_HOST_SMOOTHER BRAE_SIMPLEFOAM_V2=1"
run "$W/cav_s" "BRAE_GS_HOST_SMOOTHER=0 BRAE_SIMPLEFOAM_V2=1"
run "$W/cav_h" "BRAE_GS_HOST_SMOOTHER=1 BRAE_SIMPLEFOAM_V2=1"
np=$(paths "$W/cav_d" | wc -l)
nd=$(paths "$W/cav_d" | grep -c "device loop for field .*cells a level: at or over the 138 from which the single-block walk .*gather (")
nh=$(paths "$W/cav_d" | grep -c "host smoother")
echo "  cav3d_cf default: $(paths "$W/cav_d" | head -1 | sed 's/^ *//' | cut -c1-150)"
[ "$np" -ge 1 ] && [ "$nd" -eq "$np" ] && [ "$nh" -eq 0 ] \
    && say "WIDE  cav3d_cf, nothing set: $np field(s), every one on the device loop at or over the 138 a level" ok \
    || say "WIDE  cav3d_cf, nothing set: every field on the device loop ($nd of $np, $nh on the host smoother)" FAIL
grep -q "smoothSolver: host smoother" "$W/cav_d/log" \
    && say "WIDE  ...and no host-smoother announce at all" FAIL || say "WIDE  ...and no host-smoother announce at all" ok
same_lines "WIDE  default and BRAE_GS_HOST_SMOOTHER=0:" "$W/cav_d" "$W/cav_s" 20
same_fields "WIDE " "$W/cav_d" "$W/cav_s" 10 U p phi
lv_rule=$(paths "$W/cav_d" | head -1 | grep -oE "[0-9]+ levels, widest [0-9]+, [0-9.]+ cells a level" | grep -oE "^[0-9]+ levels, widest [0-9]+")
lv_dev=$(paths "$W/cav_d" | head -1 | grep -oE "gather \([0-9]+ levels, widest [0-9]+" | sed 's/^gather (//')
[ -n "$lv_rule" ] && [ "$lv_rule" = "$lv_dev" ] \
    && say "COUNT  cav3d_cf: the rule counted $lv_rule, the device schedule holds $lv_dev" ok \
    || say "COUNT  cav3d_cf: the rule counted '${lv_rule:-?}', the device schedule holds '${lv_dev:-?}'" FAIL
grep -q "smoothSolver: host smoother for field .*selected by BRAE_GS_HOST_SMOOTHER" "$W/cav_h/log" \
    && ! grep -q "smoothSolver: device loop" "$W/cav_h/log" \
    && say "SWITCH  cav3d_cf with BRAE_GS_HOST_SMOOTHER=1 announces the host smoother, not the device loop" ok \
    || say "SWITCH  cav3d_cf with BRAE_GS_HOST_SMOOTHER=1 announces the host smoother, not the device loop" FAIL

# ONCE: a field announces its path at its first solve and never again -- no path line after the second iteration
# begins (V2 prints no Solving-for line for its turbulence solves, so the lines cannot be counted against them)
for d in t3a_d cav_d; do
    npl=$(paths "$W/$d" | wc -l)
    late=$(awk '/^Time = /{t++} t>=2 && /^  smoothSolver: (host smoother|device loop) for field /{n++} END{print n+0}' "$W/$d/log")
    nit=$(grep -c "^Time = " "$W/$d/log")
    [ "$npl" -ge 1 ] && [ "$late" -eq 0 ] && [ "$nit" -ge 3 ] \
        && say "ONCE  $d: $npl path line(s) in the first iteration, none in the $((nit - 1)) after it" ok \
        || say "ONCE  $d: $npl path line(s), $late of them after the first iteration (of $nit)" FAIL
done
[ $fail -eq 0 ] && echo "PASS: the Gauss-Seidel path rule sends each mesh to the path its cells a level say, and says so"
exit $fail
