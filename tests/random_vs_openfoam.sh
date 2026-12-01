#!/usr/bin/env bash
# brae's OFRandom (of_random.cuh) against OpenFOAM's Random, bit for bit.
#
# WHAT IT HOLDS. A stochastic boundary condition (turbulentDigitalFilterInlet, turbulentDFSEMInlet) draws from
# Foam::Random: the Rand48 engine (Rand48.H), a std::uniform_real_distribution over it (scalar01) and the polar method
# (GaussNormal, Random.C:73-99). Seeded as OpenFOAM seeds it, brae must draw the same numbers in the same order, or no
# instantaneous inlet can be compared with OpenFOAM's. The oracle is OpenFOAM's own library: tests/of_random_oracle.C calls
# the sample01<scalar> and GaussNormal<scalar> specialisations compiled into libOpenFOAM (Random.H:170-177), with the standard
# library OpenFOAM was built against.
# THE ARM: seeds 0, 1, 1764600000 and 2147483647; 8 uniforms and 2,000,000 Gaussians each, every value's bits hashed and
# the first eight and every 100000th printed exactly. The two outputs must be byte-identical.
# CONTROL, which must differ: BRAE_CONTROL_RANDOM_ONE_DRAW=1 (a uniform from one engine draw, 31 bits, not two).
# Honours OFBASHRC; exits 77 without OpenFOAM's headers and library, a C++ compiler or the test binary.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BRAE_TEST_OF_RANDOM:-$ROOT/build/test_of_random}"
OFBASHRC=${OF_BASHRC:-${OFBASHRC:-/usr/lib/openfoam/openfoam2412/etc/bashrc}}
[ -x "$BIN" ] || { echo "SKIP: $BIN not built"; exit 77; }
[ -f "$OFBASHRC" ] || { echo "SKIP: no OpenFOAM v2412 at $OFBASHRC"; exit 77; }
command -v g++ > /dev/null 2>&1 || { echo "SKIP: no g++ to build the oracle"; exit 77; }
set --
set +u   # the bashrc reads unset variables
# shellcheck disable=SC1090
source "$OFBASHRC" > /dev/null 2>&1 || true
set -u
[ -f "${FOAM_SRC:-}/OpenFOAM/lnInclude/Random.H" ] || { echo "SKIP: no OpenFOAM headers under FOAM_SRC"; exit 77; }
[ -f "${FOAM_LIBBIN:-}/libOpenFOAM.so" ] || { echo "SKIP: no libOpenFOAM.so under FOAM_LIBBIN"; exit 77; }
W=${BRAE_RANDOM_KEEP:-$(mktemp -d)}
[ -n "${BRAE_RANDOM_KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W"
fail=0
say() { printf '  %-96s %s\n' "$1" "$2"; [ "$2" = FAIL ] && fail=1 || true; }
# serial: libOpenFOAM takes its Pstream from the `dummy` library (an OpenFOAM application links it through wmake)
if ! g++ -std=c++17 -O2 -DOPENFOAM=2412 -DWM_DP -DWM_LABEL_SIZE="${WM_LABEL_SIZE:-32}" -DNoRepository \
    -I"$FOAM_SRC/OpenFOAM/lnInclude" -I"$FOAM_SRC/OSspecific/POSIX/lnInclude" \
    "$ROOT/tests/of_random_oracle.C" -o "$W/oracle" -L"$FOAM_LIBBIN" -L"$FOAM_LIBBIN/dummy" -lOpenFOAM -lPstream \
    -Wl,-rpath,"$FOAM_LIBBIN" -Wl,-rpath,"$FOAM_LIBBIN/dummy" > "$W/oracle.log" 2>&1; then
    # an OpenFOAM whose libraries were built against another C library than this host's (one that runs in a container)
    # cannot be linked here: nothing about brae is being judged
    if grep -q "GLIBC_\|GLIBCXX_" "$W/oracle.log"; then
        echo "SKIP: OpenFOAM's libraries need another C library than this host's ($(grep -o 'GLIBC[XX]*_[0-9.]*' "$W/oracle.log" | sort -u | head -2 | tr '\n' ' '))"
        exit 77
    fi
    echo "FAIL: building the OpenFOAM oracle"
    tail -5 "$W/oracle.log"
    exit 1
fi
SEEDS="0 1 1764600000 2147483647"
if ! "$W/oracle" 2000000 $SEEDS > "$W/of.txt" 2> "$W/oracle.run.log"; then
    if grep -q "GLIBC_\|GLIBCXX_" "$W/oracle.run.log"; then
        echo "SKIP: OpenFOAM's libraries need another C library than this host's"
        exit 77
    fi
    echo "FAIL: the oracle did not run"
    tail -3 "$W/oracle.run.log"
    exit 1
fi
"$BIN" 2000000 $SEEDS > "$W/brae.txt" || { echo "FAIL: test_of_random did not run"; exit 1; }
if cmp -s "$W/of.txt" "$W/brae.txt"; then
    say "seeds $SEEDS: 8 uniforms and 2,000,000 Gaussians each, bit for bit" PASS
else
    say "seeds $SEEDS: 8 uniforms and 2,000,000 Gaussians each, bit for bit (first difference below)" FAIL
    diff "$W/of.txt" "$W/brae.txt" | head -6 | sed 's/^/      /'
fi
BRAE_CONTROL_RANDOM_ONE_DRAW=1 "$BIN" 2000000 $SEEDS > "$W/ctl.txt"
if cmp -s "$W/of.txt" "$W/ctl.txt"; then
    say "control RANDOM_ONE_DRAW: the sequence differs" FAIL
else
    say "control RANDOM_ONE_DRAW: the sequence differs" PASS
fi
[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
