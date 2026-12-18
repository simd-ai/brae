#!/usr/bin/env python3
"""known_red_check.py -- hold the known-red rhoCentralFoam gates to their registered open checks.

Six rhoCentralFoam gates carry the ctest label `known-red` (CMakeLists.txt): they stay red on purpose, because each of
their FAILs is an analysed open check in tests/data/rho_central_open_checks.tsv, which the gate prints as a FAIL with
its category on the line below. The GB10 CI's ctest step leaves the label out (-LE known-red), so on its own it would
never see a NEW failure in those six. This runs them (or reads their saved output) and passes only when what is red is
exactly what is registered, as tests/data/rho_central_known_red.tsv counts it:

  * every FAIL line is matched by a registry row of its gate, by the gate library's own rule (the first row whose glob
    matches the message, tests/rho_central_gate_lib.sh `fail`);
  * every registry row matches as many FAIL lines as the expectations say: fewer is a registered check that went green
    or stopped running, more is a new failure that happens to fit the glob;
  * every gate prints its summary line and passes exactly its expected number of checks: fewer is an arm that stopped
    running (the gates do not assert their own counts), more is a new arm the expectations do not know yet;
  * every registered FAIL is within the magnitude ceiling of its row in tests/data/rho_central_known_red_ceilings.tsv
    (the figure the FAIL line prints: the field ratios and field-time count, the Courant ratio, the timestep
    sequence, the count of solves that differ): a registered check that gets worse fails here like a new one, and a
    FAIL line the checker cannot read fails too.

`--env-red` holds a gate that is not known-red to tests/data/rho_central_env_red.tsv instead: each of its FAILs must
match a row whose condition (the host compiler brae was built with) holds, within the row's ceiling.

It changes nothing about the gates: their exit codes, thresholds and output are untouched, the output is echoed, and
the report lists every registered FAIL by category. A change in either direction fails here until the registry,
the expectations and VALIDATION.md's table are updated together, in review. A gate that skips (exit 77: no OpenFOAM)
makes the whole check skip (77).

  tools/known_red_check.py --test-dir build [-j N]    run the six gates through ctest, then check
  tools/known_red_check.py --log GATE=FILE ...        check saved gate output (a gate's stdout, or ctest -V's)
  tools/known_red_check.py --selftest                 check the checker on synthetic output
  tools/known_red_check.py --env-red --test-dir build --log GATE=FILE   a gate's FAILs against the env-red rows
"""
import argparse
import fnmatch
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY = os.path.join(ROOT, "tests", "data", "rho_central_open_checks.tsv")
EXPECT = os.path.join(ROOT, "tests", "data", "rho_central_known_red.tsv")
CEILINGS = os.path.join(ROOT, "tests", "data", "rho_central_known_red_ceilings.tsv")
ENVRED = os.path.join(ROOT, "tests", "data", "rho_central_env_red.tsv")


def rows(path):
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            yield line.split("\t")


def load(registry, expect):
    """(registry rows per gate, expected passes per gate, expected FAILs per (gate, glob)), or raise on a mismatch."""
    reg = {}
    for c in rows(registry):
        if len(c) < 3:
            raise ValueError("%s: a row with fewer than three columns: %r" % (registry, "\t".join(c)))
        reg.setdefault(c[0], []).append((c[1], c[2]))
    passes, fails = {}, {}
    for c in rows(expect):
        if len(c) == 3 and c[1] == "passed":
            passes[c[0]] = int(c[2])
        elif len(c) == 4 and c[1] == "failed":
            fails[(c[0], c[3])] = int(c[2])
        else:
            raise ValueError("%s: not a `passed` or `failed` row: %r" % (expect, "\t".join(c)))
    regkeys = {(g, pat) for g, rr in reg.items() for pat, _ in rr}
    if regkeys != set(fails):
        miss = sorted(regkeys - set(fails))
        extra = sorted(set(fails) - regkeys)
        raise ValueError("the expectations and the registry name different rows: no expected count for %s; "
                         "no registry row for %s" % (miss, extra))
    if set(reg) != set(passes):
        raise ValueError("gates with registry rows %s, gates with an expected pass count %s"
                         % (sorted(reg), sorted(passes)))
    return reg, passes, fails


NUM = r"([0-9.eE+-]+)"
FORMS = {
    # tests/rho_central_gate_lib.sh `fail "$name: fields above the bound at$over"`, each item ` t:f(value>bound)`
    "fields": re.compile(r".*: fields above the bound at((?: \S+?:\w+\(%s>%s\))+)$" % (NUM, NUM)),
    # `fail "$name: max Courant number $wco at step $wcos, above $cobound"`
    "courant": re.compile(r".*: max Courant number %s at step \d+, above %s$" % (NUM, NUM)),
    # `fail "$name: $nb steps against $no; names $names; deltaT same $same (worst $wdt at $wdts)"`
    "timestep": re.compile(r".*: (\d+) steps against (\d+); names \d+; deltaT same (\d+) \(worst %s at \d+\)$" % NUM),
    # the gates' `fail "$c (CUDA): iteration counts differ from solve $ifirst ($iok of $nb the same)"`
    "solves": re.compile(r".*: iteration counts differ from solve \d+ \((\d+) of (\d+) the same\)$"),
}
ITEM = re.compile(r" (\S+?:\w+)\(%s>%s\)" % (NUM, NUM))


def limits(text):
    """`ratio=1.2,count=1,times=9:T` -> {'ratio': '1.2', ...}"""
    out = {}
    for kv in text.split(","):
        k, v = kv.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def within(kind, lim, msg):
    """None when the FAIL message is within the ceiling, else the reason it is not (unreadable included)."""
    m = FORMS[kind].match(msg)
    if not m:
        return "not a `%s` FAIL line the checker can read" % kind
    if kind == "fields":
        items = [(t, float(v), float(b)) for t, v, b in ITEM.findall(m.group(1))]
        worst = max(v/b for _, v, b in items)
        if "times" in lim:
            extra = [t for t, _, _ in items if t not in lim["times"].split("|")]
            if extra:
                return "field-times %s beyond the only ones allowed (%s)" % (" ".join(extra), lim["times"])
        if len(items) > int(lim["count"]):
            return "%d field-times above the bound, ceiling %s" % (len(items), lim["count"])
        if worst > float(lim["ratio"]):
            return "%.3g x the bound, ceiling %s x" % (worst, lim["ratio"])
    elif kind == "courant":
        r = float(m.group(1))/float(m.group(2))
        if r > float(lim["ratio"]):
            return "Courant %.3g x the bound, ceiling %s x" % (r, lim["ratio"])
    elif kind == "timestep":
        nb, no, same, worst = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
        if abs(nb - no) > int(lim["steps"]):
            return "%d steps against %d, ceiling %s apart" % (nb, no, lim["steps"])
        if same < int(lim["same"]):
            return "deltaT the same for %d steps, floor %s" % (same, lim["same"])
        if worst > float(lim["worst"]):
            return "worst deltaT difference %.4g, ceiling %s" % (worst, lim["worst"])
    elif kind == "solves":
        differ = int(m.group(2)) - int(m.group(1))
        if differ > int(lim["differ"]):
            return "%d solves differ, ceiling %s" % (differ, lim["differ"])
    return None


def loadCeilings(path, fails):
    """(gate, registry glob) -> [(sub-glob, kind, limits, lines, example)], or raise unless every registry row has
    ceiling rows accounting for exactly its expected FAIL lines, and every example is within its own ceiling."""
    ceil = {}
    for c in rows(path):
        if len(c) < 7:
            raise ValueError("%s: a row with fewer than seven columns: %r" % (path, "\t".join(c)))
        gate, pat, sub, kind, lim, lines, example = c[:7]
        if kind not in FORMS:
            raise ValueError("%s: unknown kind %r" % (path, kind))
        lim = limits(lim)
        why = within(kind, lim, example)
        if why or not fnmatch.fnmatchcase(example, pat) or not fnmatch.fnmatchcase(example, sub):
            raise ValueError("%s: the example of %s / %s is not within its own row: %s" % (path, pat, sub, why))
        ceil.setdefault((gate, pat), []).append((sub, kind, lim, int(lines), example))
    if set(ceil) != set(fails):
        raise ValueError("ceilings and registry name different rows: no ceiling for %s; no registry row for %s"
                         % (sorted(set(fails) - set(ceil)), sorted(set(ceil) - set(fails))))
    for key, rr in ceil.items():
        if sum(r[3] for r in rr) != fails[key]:
            raise ValueError("%s: the ceiling rows of %s account for %d FAIL lines, the expectations say %d"
                             % (path, key[1], sum(r[3] for r in rr), fails[key]))
    return ceil


def ceilingOf(ceil, gate, pat, msg):
    return next((r for r in ceil.get((gate, pat), []) if fnmatch.fnmatchcase(msg, r[0])), None)


def parse(text, gate):
    """FAIL messages, the gate's summary (passed, failed) or None, and whether it skipped."""
    fl, summary, skipped = [], None, False
    sumre = re.compile(r"^%s: (\d+) passed, (\d+) failed" % re.escape(gate))
    for raw in text.splitlines():
        line = re.sub(r"^\d+: ", "", raw)   # ctest -V prefixes a test's lines with its number
        if line.startswith("FAIL "):
            fl.append(line[5:])
        m = sumre.match(line)
        if m:
            summary = (int(m.group(1)), int(m.group(2)))
        if line.startswith("SKIP"):
            skipped = True
    return fl, summary, skipped


def check(outputs, reg, passes, fails, ceil, out=sys.stdout):
    """outputs: gate -> text (None: the gate did not run). Returns 0, 1 or 77."""
    bad, skipped, known = [], [], []
    for gate in sorted(passes):
        text = outputs.get(gate)
        if text is None:
            bad.append("%s: no output (the gate did not run)" % gate)
            continue
        fl, summary, skip = parse(text, gate)
        if skip and summary is None:
            skipped.append(gate)
            continue
        if summary is None:
            bad.append("%s: no summary line (the gate stopped before its end)" % gate)
        count = {pat: 0 for pat, _ in reg[gate]}
        for msg in fl:
            hit = next(((pat, cat) for pat, cat in reg[gate] if fnmatch.fnmatchcase(msg, pat)), None)
            if hit is None:
                bad.append("%s: FAIL not in the registry: %s" % (gate, msg))
            else:
                count[hit[0]] += 1
                known.append((gate, hit[1], msg))
                row = ceilingOf(ceil, gate, hit[0], msg)
                why = "no ceiling row matches it" if row is None else within(row[1], row[2], msg)
                if why:
                    bad.append("%s: registered FAIL past its ceiling (%s): %s" % (gate, why, msg))
        for pat, n in count.items():
            want = fails[(gate, pat)]
            if n != want:
                bad.append("%s: registered row `%s` matched %d FAIL line(s), expected %d" % (gate, pat, n, want))
        if summary is not None:
            if summary[0] != passes[gate]:
                bad.append("%s: %d checks passed, expected %d" % (gate, summary[0], passes[gate]))
            if summary[1] != len(fl):
                bad.append("%s: the summary counts %d FAILs, %d FAIL lines printed" % (gate, summary[1], len(fl)))
    total = sum(fails.values())
    print("\nknown-red gates: %d registered open checks expected in %d gates" % (total, len(passes)), file=out)
    bycat = {}
    for gate, cat, msg in known:
        bycat.setdefault(cat.split(" (")[0], []).append((gate, msg))
    for cat in sorted(bycat):
        print("  KNOWN-RED  %d  %s" % (len(bycat[cat]), cat), file=out)
        for gate, msg in bycat[cat]:
            print("             %s: %s" % (gate.replace("rho_central_", "").replace("_vs_openfoam", ""), msg[:110]),
                  file=out)
    for b in bad:
        print("  UNEXPECTED %s" % b, file=out)
    for g in skipped:
        print("  SKIPPED    %s" % g, file=out)
    if bad:
        print("known-red check: FAILED -- %d difference(s) from the registered open checks" % len(bad), file=out)
        return 1
    if skipped:
        print("known-red check: SKIPPED -- %d gate(s) did not run" % len(skipped), file=out)
        return 77
    print("known-red check: ok -- red is exactly the %d registered open checks (still FAILs, listed above)" % total,
          file=out)
    return 0


def loadEnvRed(path):
    """gate -> [(condition, glob, kind, limits, example)]; every example must be within its own row."""
    env = {}
    for c in rows(path):
        if len(c) < 6:
            raise ValueError("%s: a row with fewer than six columns: %r" % (path, "\t".join(c)))
        gate, cond, pat, kind, lim, example = c[:6]
        lim = limits(lim)
        why = within(kind, lim, example)
        if why or not fnmatch.fnmatchcase(example, pat) or not re.fullmatch(r"gcc>=\d+(\.\d+)*", cond):
            raise ValueError("%s: row %s / %s does not hold its own example or condition: %s" % (path, gate, pat, why))
        env.setdefault(gate, []).append((cond, pat, kind, lim, example))
    return env


def version(text):
    return tuple(int(x) for x in re.findall(r"\d+", text))


def holds(cond, compiler):
    """`gcc>=14.3` against ('gcc', '14.3.0')."""
    name, ver = compiler
    want = cond.split(">=", 1)
    return name == want[0] and version(ver) >= version(want[1])


def hostCompiler(test_dir):
    """('gcc', '14.3.0') for the compiler nvcc hands brae's host code to: CMAKE_CUDA_HOST_COMPILER, else the C++
    compiler."""
    cache = {}
    for line in open(os.path.join(test_dir, "CMakeCache.txt"), errors="replace"):
        m = re.match(r"^(CMAKE_CUDA_HOST_COMPILER|CMAKE_CXX_COMPILER)(?::[A-Z]+)?=(.*)$", line.strip())
        if m:
            cache[m.group(1)] = m.group(2)
    cc = cache.get("CMAKE_CUDA_HOST_COMPILER") or cache.get("CMAKE_CXX_COMPILER") or "c++"
    first = subprocess.run([cc, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    ver = subprocess.run([cc, "-dumpfullversion"], stdout=subprocess.PIPE, text=True).stdout.strip()
    name = "gcc" if re.search(r"g\+\+|gcc|GCC", first.splitlines()[0] if first else "") else "other"
    return name, ver


def checkEnvRed(outputs, env, compiler, out=sys.stdout):
    """Each named gate's FAILs against its env-red rows under this compiler. Returns 0 or 1."""
    bad = []
    for gate, text in sorted(outputs.items()):
        fl, summary, skip = parse(text, gate)
        if summary is None and not skip:
            bad.append("%s: no summary line (the gate stopped before its end)" % gate)
        elif summary is not None and summary[1] != len(fl):
            bad.append("%s: the summary counts %d FAILs, %d FAIL lines printed" % (gate, summary[1], len(fl)))
        for msg in fl:
            row = next((r for r in env.get(gate, []) if fnmatch.fnmatchcase(msg, r[1])), None)
            if row is None:
                bad.append("%s: FAIL no env-red row names: %s" % (gate, msg))
            elif not holds(row[0], compiler):
                bad.append("%s: FAIL registered only under %s, this build is %s %s: %s"
                           % (gate, row[0], compiler[0], compiler[1], msg))
            else:
                why = within(row[2], row[3], msg)
                if why:
                    bad.append("%s: env-red FAIL past its ceiling (%s): %s" % (gate, why, msg))
                else:
                    print("  ENV-RED    %s (%s): %s" % (gate, row[0], msg[:110]), file=out)
    for b in bad:
        print("  UNEXPECTED %s" % b, file=out)
    print("env-red check (%s %s): %s" % (compiler[0], compiler[1], "FAILED" if bad else "ok"), file=out)
    return 1 if bad else 0


def run_ctest(test_dir, gates, jobs):
    """Run the gates through ctest -V and split the interleaved output by test number."""
    regex = "^(%s)$" % "|".join(re.escape(g) for g in sorted(gates))
    cmd = ["ctest", "--test-dir", test_dir, "-R", regex, "-V", "-j", str(jobs)]
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        # flushed line by line: on a CI log (a pipe) the output otherwise surfaced only at the end, or not at all
        # when the step was stopped
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    p.wait()
    num = {}
    for line in lines:
        m = re.match(r"^\s*(?:\d+/\d+\s+)?(?:Start|Test)\s+#?(\d+):\s+(\S+)", line)
        if m and m.group(2) in gates:
            num[m.group(1)] = m.group(2)
    outputs = {}
    for line in lines:
        m = re.match(r"^(\d+): ", line)
        if m and m.group(1) in num:
            outputs.setdefault(num[m.group(1)], []).append(line[len(m.group(0)):])
    return {g: "".join(v) for g, v in outputs.items()}


def selftest():
    """The checker against synthetic gate output built from the expectations and the ceilings' measured examples:
    exact, five departures from the registry, six from the ceilings, and the env-red rows."""
    reg, passes, fails = load(REGISTRY, EXPECT)
    ceil = loadCeilings(CEILINGS, fails)

    def synth(drop=None, add=None, dpass=0, nosummary=None, skip=None, edit=None):
        o = {}
        for gate in passes:
            if gate == skip:
                o[gate] = "SKIP: no OpenFOAM\n"
                continue
            fl = []
            for pat, _ in reg[gate]:
                for r in ceil[(gate, pat)]:
                    fl += [r[4]] * r[3]
            if edit and gate == edit[0]:
                fl = [f.replace(edit[1], edit[2], 1) if f.startswith(edit[3]) else f for f in fl]
            if gate == drop:
                fl = fl[1:]
            if gate == add:
                fl.append("brand_new (CUDA): fields above the bound at 1")
            text = "".join("ok   synthetic %d\n" % i for i in range(passes[gate]))
            for f in fl:
                text += "FAIL %s\n     [category]\n" % f
            if gate != nosummary:
                text += "%s: %d passed, %d failed (work in /tmp)\n" % (gate, passes[gate] + dpass, len(fl))
            o[gate] = text
        return o

    g = sorted(passes)[0]
    sink = open(os.devnull, "w")
    cases = [("exact", synth(), 0),
             ("an unregistered FAIL", synth(add=g), 1),
             ("a registered FAIL gone", synth(drop=g), 1),
             ("one check fewer passed", synth(dpass=-1), 1),
             ("a gate with no summary", synth(nosummary=g), 1),
             ("a gate that skipped", synth(skip=g), 77)]
    R = "rho_central_riemann_vs_openfoam"
    N = "rho_central_nozzle_vs_openfoam"
    T = "rho_central_turb_vs_openfoam"
    cases += [
        # a ratio past its ceiling: strong_MUSCL's rho 1.577e-12 (3.7x) made 3.5e-12 (8.2x, ceiling 7.41x)
        ("a field ratio past its ceiling",
         synth(edit=(R, "rho(1.577e-12>", "rho(3.500e-12>", "strong_MUSCL (")), 1),
        # one more field-time than registered: strong_MUSCL with a second one
        ("a field-time more",
         synth(edit=(R, "0.03:rho(1.577e-12>4.259e-13)", "0.03:rho(1.577e-12>4.259e-13) 0.06:rho(1.0e-12>9.0e-13)",
                     "strong_MUSCL (")), 1),
        # the timestep sequence parting earlier than OpenFOAM against itself does
        ("deltaT the same for fewer steps",
         synth(edit=(R, "deltaT same 1619", "deltaT same 1000", "lax_SuperBee (")), 1),
        ("a Courant ratio past its ceiling",
         synth(edit=(N, "number 4.709e-11", "number 9.900e-11", "ladenburg_long (")), 1),
        ("more solves differing",
         synth(edit=(T, "(107327 of 107925", "(107200 of 107925", "plate_sst (")), 1),
        ("a FAIL line it cannot read",
         synth(edit=(T, "the same)", "alike)", "plate_lts (")), 1),
        # plate_sst at 689 solves differing, the ceiling itself
        ("within every ceiling, at its edge",
         synth(edit=(T, "(107327 of 107925", "(107236 of 107925", "plate_sst (")), 0)]
    ok = True
    for name, o, want in cases:
        got = check(o, reg, passes, fails, ceil, out=sink)
        print("%-4s %-28s exit %d (expected %d)" % ("ok" if got == want else "FAIL", name, got, want))
        ok &= got == want
    # the registry and the expectations must name the same rows
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as t:
        t.write(open(REGISTRY).read() + "rho_central_3d_vs_openfoam\tnew_row (CUDA): *\tround-off amplification\tx\n")
    try:
        load(t.name, EXPECT)
        print("FAIL a registry row with no expected count is not refused")
        ok = False
    except ValueError:
        print("ok   a registry row with no expected count is refused")
    finally:
        os.unlink(t.name)
    # every registry row must have its ceiling rows
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as t:
        t.write("".join(l for l in open(CEILINGS) if "plate_lts" not in l))
    try:
        loadCeilings(t.name, fails)
        print("FAIL a registry row with no ceiling is not refused")
        ok = False
    except ValueError:
        print("ok   a registry row with no ceiling is refused")
    finally:
        os.unlink(t.name)
    # the env-red rows: the wedge's host-reference FAIL under GCC 14.3 is the registered one; under GCC 13.3, a second
    # field-time, a ratio past 1.2x or a CUDA-arm FAIL it is not
    env = loadEnvRed(ENVRED)
    W = "rho_central_wedge_vs_openfoam"
    host = env[W][0][4]

    def wedge(*msgs):
        return {W: "".join("ok   synthetic %d\n" % i for i in range(3)) + "".join("FAIL %s\n" % m for m in msgs)
                   + "%s: 3 passed, %d failed (work in /tmp)\n" % (W, len(msgs))}
    ecases = [("env-red: the registered FAIL, GCC 14.3", wedge(host), ("gcc", "14.3.0"), 0),
              ("env-red: the same, GCC 15.2", wedge(host), ("gcc", "15.2.0"), 0),
              ("env-red: no FAIL at all", wedge(), ("gcc", "13.3.0"), 0),
              ("env-red: the same FAIL under GCC 13.3", wedge(host), ("gcc", "13.3.0"), 1),
              ("env-red: a second field-time", wedge(host.replace("9:T(1.168e-09>1.110e-09)",
                                                                   "9:T(1.168e-09>1.110e-09) 8:p(1.0e-09>9.0e-10)")),
               ("gcc", "14.3.0"), 1),
              ("env-red: 9:T past 1.2x the bound", wedge(host.replace("1.168e-09>", "1.400e-09>")),
               ("gcc", "14.3.0"), 1),
              ("env-red: the CUDA arm fails", wedge(host, host.replace("(host reference)", "(CUDA)")),
               ("gcc", "14.3.0"), 1)]
    for name, o, comp, want in ecases:
        got = checkEnvRed(o, env, comp, out=sink)
        print("%-4s %-40s exit %d (expected %d)" % ("ok" if got == want else "FAIL", name, got, want))
        ok &= got == want
    print("selftest: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test-dir", help="a configured build directory: run the gates through ctest")
    ap.add_argument("-j", type=int, default=2, help="gates run at once (ctest -j)")
    ap.add_argument("--log", action="append", default=[], metavar="GATE=FILE", help="a gate's saved output")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--env-red", action="store_true",
                    help="hold the --log gates to tests/data/rho_central_env_red.tsv, under the host compiler of "
                         "--test-dir (or --host-compiler)")
    ap.add_argument("--host-compiler", metavar="NAME=VERSION", help="e.g. gcc=14.3.0, instead of --test-dir's")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.env_red:
        if not a.log:
            ap.error("--env-red needs --log GATE=FILE")
        if a.host_compiler:
            compiler = tuple(a.host_compiler.split("=", 1))
        elif a.test_dir:
            compiler = hostCompiler(a.test_dir)
        else:
            ap.error("--env-red needs --test-dir or --host-compiler")
        outputs = {}
        for spec in a.log:
            gate, path = spec.split("=", 1)
            outputs[gate] = open(path, errors="replace").read()
        return checkEnvRed(outputs, loadEnvRed(ENVRED), compiler)
    reg, passes, fails = load(REGISTRY, EXPECT)
    ceil = loadCeilings(CEILINGS, fails)
    if a.log:
        outputs = {}
        for spec in a.log:
            gate, path = spec.split("=", 1)
            outputs[gate] = open(path, errors="replace").read()
    elif a.test_dir:
        outputs = run_ctest(a.test_dir, set(passes), a.j)
    else:
        ap.error("give --test-dir, --log or --selftest")
    return check(outputs, reg, passes, fails, ceil)


if __name__ == "__main__":
    sys.exit(main())
