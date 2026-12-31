#!/usr/bin/env bash
# tools/of_refs replays OpenFOAM's runs, never brae's: a row whose brae result is broken fails with OpenFOAM replayed
# as it does with OpenFOAM fresh. One row is recorded into a store of its own and published, then replayed twice
# through its CTest launcher: with brae as built it passes; with every float of brae's written result scaled by
# 1 + 1e-7 (tests/of_refs_break.py) every GATE line fails and every PREMISE and CONTROL line reads as before. Both
# replays must take every OpenFOAM run from the store.
#   of_refs_broken_brae.sh <source dir> <brae> [row, default simpleFoam/fixedValue]
# OpenFOAM is reached as the gates reach it: OFBASHRC if set (a machine's own route, which must put
# BRAE_OF_REFS_SHIMS first on PATH), else tools/of_refs/bashrc over OpenFOAM's bashrc with shims made here.
set -uo pipefail
src=$1 brae=$2 row=${3:-simpleFoam/fixedValue}
w=$(mktemp -d "${TMPDIR:-/tmp}/brae-broken.XXXXXX") || exit 1
trap 'rm -rf "$w"' EXIT
fail() { echo "FAIL: $1"; [ -n "${2:-}" ] && tail -40 "$w/$2.log"; exit 1; }
ofbashrc=${OFBASHRC:-$src/tools/of_refs/bashrc}
shims=${BRAE_OF_REFS_SHIMS:-}
if [ -z "$shims" ]; then
    shims=$w/shims
    # OpenFOAM's bashrc sources each file it is given, so it must see no arguments (it would source itself)
    bash -c 'b=$1 s=$2 d=$3; set --; source "$b" > /dev/null 2>&1; python3 "$s/tools/of_refs/ofrefs.py" shims "$d"' _ \
        "${BRAE_OF_REFS_REAL_BASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}" "$src" "$shims" > /dev/null \
        || fail "tools/of_refs could not make its shims"
fi
cat > "$w/brae" <<EOF
#!/usr/bin/env bash
"$brae" "\$@"
rc=\$?
python3 "$src/tests/of_refs_break.py" 1e-7 >> "$w/breaks.txt" || exit 99
exit \$rc
EOF
chmod +x "$w/brae"
gate() {   # <mode> <brae> <name>: the row through its CTest launcher, OpenFOAM recorded or replayed
    local store=$w/store
    local -a man=(BRAE_OF_REFS_MANIFEST="$w/manifest.txt")
    [ "$1" = generate ] && { store=$w/staging; man=(); }
    env OFBASHRC="$ofbashrc" OF_BASHRC="$ofbashrc" BRAE_OF_CACHE=off BRAE_OF_REFS="$1" BRAE_OF_REFS_SHIMS="$shims" \
        BRAE_OF_REFS_HASHES="$w/hashes" BRAE_OF_REFS_ROOT="$src" BRAE_OF_REFS_STORE="$store" "${man[@]}" \
        BRAE_OF_REFS_LOG="$w/$3.refs.jsonl" \
        bash "$src/tests/default_path_run.sh" "BRAE_BIN=$2" python3 "$src/tests/bc_rows/row_gate.py" "$row" \
        > "$w/$3.log" 2>&1 < /dev/null
}
replayed_all() {   # <name>: every OpenFOAM run of that gate came from the store
    local s
    s=$(python3 "$src/tools/of_refs/ofrefs.py" stats "$w/$1.refs.jsonl" 2>&1)
    case "$s" in *"hit rate 100.0%"*) ;; *) fail "not every OpenFOAM run of the $1 gate was replayed: ${s:-no log}" ;; esac
    echo "$s" | sed -n 's/.*\(hit rate [^;]*\).*/\1/p'
}
verdicts() {   # <name> <kind>: each line of that kind, its words and ok/FAIL, without the measured value
    sed -n -E "s/^ *([^ ]+): $2 (.*[^ ]) +(ok|FAIL)( .*)?$/\1 \2 \3/p" "$w/$1.log"
}
gate generate "$brae" generate || fail "the row fails with OpenFOAM fresh: nothing to compare" generate
python3 "$src/tools/of_refs/ofrefs.py" publish "$w/staging" "$w/store" "$w/manifest.txt" > "$w/publish.log" 2>&1 \
    || fail "its records did not publish" publish
gate replay "$brae" ok || fail "brae as built fails with OpenFOAM replayed" ok
hit_ok=$(replayed_all ok) || { echo "$hit_ok"; exit 1; }
gate replay "$w/brae" broken && fail "brae's broken result passed with OpenFOAM replayed" broken
hit_broken=$(replayed_all broken) || { echo "$hit_broken"; exit 1; }
nb=$(grep -c . "$w/breaks.txt" 2> /dev/null)
[ "${nb:-0}" -gt 0 ] && [ "$(grep -c '^BROKEN: [1-9]' "$w/breaks.txt")" = "$nb" ] \
    || fail "brae's result was not broken after every run: $(sort "$w/breaks.txt" 2> /dev/null | uniq -c | head -3)" broken
ng=$(verdicts ok GATE | wc -l)
[ "$ng" -gt 0 ] || fail "the row printed no GATE line" ok
[ "$(verdicts broken GATE | grep -c ' FAIL$')" = "$ng" ] || fail "not every GATE line failed with brae broken" broken
for k in PREMISE CONTROL; do
    [ "$(verdicts ok $k)" = "$(verdicts broken $k)" ] || fail "a $k line reads differently with brae broken" broken
done
echo "PASS: $row: brae as built passes with OpenFOAM replayed ($hit_ok); its result broken by 1e-7 after each of" \
     "$nb runs fails all $ng GATE lines ($hit_broken), PREMISE and CONTROL lines unchanged"
