#!/usr/bin/env python3
"""One measured brae run of one case built by tests/perf/perf_cases.py, on the default path.

  perf_run.py time <case dir> <brae> <work dir> <out json>
      a fresh copy of the case, `brae -case <copy>` started through tests/default_path_run.sh (no BRAE_* variable
      reaches brae), and what it took: wall time, start-up, the time per step over a window after warm-up, peak device
      memory, peak host memory, the linear solves' iteration counts and the set of brae's notices
  perf_run.py nsys <case dir> <brae> <work dir> <out json> [n1,n2 or n1:n2]
      the same run under Nsight Systems twice, n1 and n2 steps (default 5,15), and the CUDA memory copies, memsets,
      synchronisations and launches per step: (count at n2 - count at n1) / (n2 - n1), so start-up and the final
      write cancel. A batch that adds a transfer or a host synchronisation to the step shows here

THE CLOCK. brae prints a line per step (per 50 iterations in rhoSimpleFoam) and none carries a fine time, so the
lines are time-stamped as they arrive. brae writes with printf, which a pipe would buffer in 4 KiB blocks and stamp
late; its stdout is a pseudo-terminal here, which the C library flushes at every newline (brae never asks isatty,
so nothing else changes). The run's figure is the window's time over its steps (`mean_s`); the window starts after
the case's warm-up and never holds the final write (the case writes once, at the end, after the last step line). Its
spread inside the run is read from blocks of consecutive step lines at least 50 ms long (BLOCK_SECONDS).

THE MEMORY. Device: `nvidia-smi --query-compute-apps` every 100 ms, the most any process of the run's session held
(brae execs its solver, so it is one pid), and the device's memory.used over the same polls less its value before
the start. Host: the run's VmHWM from /proc, the last read before it exits. A poll can miss a peak shorter than
100 ms; the pool brae allocates from holds its high-water, so the figure is the pool's, not a transient.
"""
import json
import os
import pty
import re
import select
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH_RUN = os.path.join(ROOT, 'tests', 'default_path_run.sh')

# the step line of each solver: the regex (group 1 the time value) and whether it is printed at the start or at the
# end of its step (start-up is the time to the first one, so it holds step 1 where the line comes at the end)
MARKERS = {
    'simpleFoam': (r'^Time = (\S+)\s*$', 'start'),
    'pimpleFoam': (r'^Time = (\S+)\s*$', 'end'),
    'rhoSimpleFoam': (r'^Time = (\S+)\s+Ux ', 'end'),
    'interFoam': (r'^\s+t = (\S+)\s+dt = ', 'end'),
    'rhoCentralFoam': (r'^Time = (\S+)\s*$', 'start'),
}
SOLVE = re.compile(r'Solving for (\w+), Initial residual = [^,]+, Final residual = [^,]+, No Iterations (\d+)')
NOTICE = re.compile(r'^(brae NOTICE .*|  [a-zA-Z(][^=]*: .*BRAE_\w+=.*)$')


def controls():
    """PERF_CONTROL's NAME=VALUE words, which default_path_run.sh sets for brae after removing every other BRAE_*
    variable: a fail-proof's deliberately worse build (a blocking read-back, an extra copy, a leak) without a second
    binary. Empty for a measurement."""
    return os.environ.get('PERF_CONTROL', '').split()


def fresh_copy(case, work):
    """the built case copied to `work`, without any cache brae wrote beside a mesh (a run reads none: every run
    builds what the first customer run builds)"""
    if os.path.exists(work):
        shutil.rmtree(work)
    shutil.copytree(case, work, ignore=shutil.ignore_patterns('.brae_*', 'log.*'))
    return work


class GpuPoll:
    """nvidia-smi every 100 ms: the most the session's processes held, and the device's memory.used"""

    def __init__(self, sid):
        self.sid = sid
        self.proc_peak = {}
        self.uuids = set()
        self.dev_peak = {}
        self.dev_first = {}
        self.ok = shutil.which('nvidia-smi') is not None
        self.ps = []
        if not self.ok:
            return
        a = subprocess.Popen(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                              '--format=csv,noheader,nounits', '-lms', '100'],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        b = subprocess.Popen(['nvidia-smi', '--query-gpu=uuid,memory.used', '--format=csv,noheader,nounits',
                              '-lms', '100'],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.ps = [a, b]
        threading.Thread(target=self.read_apps, args=(a,), daemon=True).start()
        threading.Thread(target=self.read_device, args=(b,), daemon=True).start()

    def ours(self, pid):
        try:
            return os.getsid(pid) == self.sid
        except OSError:
            return False

    def read_apps(self, p):
        for line in p.stdout:
            f = [x.strip() for x in line.split(',')]
            if len(f) != 3 or not f[1].isdigit() or not f[2].isdigit():
                continue
            pid = int(f[1])
            if pid not in self.proc_peak and not self.ours(pid):
                continue
            self.uuids.add(f[0])
            self.proc_peak[pid] = max(self.proc_peak.get(pid, 0), int(f[2]))

    def read_device(self, p):
        for line in p.stdout:
            f = [x.strip() for x in line.split(',')]
            if len(f) != 2 or not f[1].isdigit():
                continue
            self.dev_first.setdefault(f[0], int(f[1]))
            self.dev_peak[f[0]] = max(self.dev_peak.get(f[0], 0), int(f[1]))

    def stop(self):
        time.sleep(0.25)
        for p in self.ps:
            p.terminate()
            p.wait()
        used = sorted(self.uuids)
        return {
            'process_peak_mib': sum(self.proc_peak.values()) if self.proc_peak else None,
            'process_count': len(self.proc_peak),
            'device_peak_mib': sum(self.dev_peak[u] for u in used if u in self.dev_peak) if used else None,
            'device_before_mib': sum(self.dev_first[u] for u in used if u in self.dev_first) if used else None,
            'gpus': used,
        }


def host_hwm(pid, last):
    """VmHWM and VmRSS (kB) of `pid` now, or `last` once it is gone"""
    try:
        s = open('/proc/%d/status' % pid).read()
    except OSError:
        return last
    hwm = re.search(r'VmHWM:\s*(\d+)', s)
    rss = re.search(r'VmRSS:\s*(\d+)', s)
    if not hwm:
        return last
    return (int(hwm.group(1)), max(last[1], int(rss.group(1)) if rss else 0))


def launch(cmd, cwd, log_path, err_path, timeout):
    """run `cmd` with its stdout on a pseudo-terminal, killed after `timeout` seconds (0: never); returns
    (rc, [(t, line)], t0, t_end, host, gpu, timed out)"""
    master, slave = pty.openpty()
    err = open(err_path, 'w')
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=slave, stderr=err, start_new_session=True,
                         close_fds=True)
    os.close(slave)
    gpu = GpuPoll(p.pid)
    lines = []
    buf = b''
    host = (0, 0)
    last_poll = 0.0
    timed_out = False
    log = open(log_path, 'wb')
    while True:
        r, _, _ = select.select([master], [], [], 0.1)
        now = time.monotonic()
        if r:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                chunk = b''
            if not chunk:
                break
            log.write(chunk)
            log.flush()
            buf += chunk
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                lines.append((now, line.rstrip(b'\r').decode('utf-8', 'replace')))
        if now - last_poll >= 0.1:
            host = host_hwm(p.pid, host)
            last_poll = now
        if timeout and now - t0 > timeout and p.poll() is None:
            timed_out = True
            os.killpg(p.pid, signal.SIGKILL)
        if p.poll() is not None and not r:
            break
    rc = p.wait()
    t_end = time.monotonic()
    if buf:
        lines.append((t_end, buf.rstrip(b'\r').decode('utf-8', 'replace')))
    log.close()
    os.close(master)
    err.close()
    return rc, lines, t0, t_end, host, gpu.stop(), timed_out


def step_marks(lines, solver, dt):
    """[(step index, t)] from the step lines: the index is the time value over deltaT (start time 0)"""
    rx = re.compile(MARKERS[solver][0])
    marks = []
    for t, line in lines:
        m = rx.match(line)
        if not m:
            continue
        try:
            v = float(m.group(1))
        except ValueError:
            continue
        marks.append((int(round(v / dt)), t))
    return marks


# A step line is stamped when its read returns, and one read can carry many lines: rhoCentralFoam's forwardStep
# steps in 0.1 ms (its own figure, 96 us, Arrhenius job 6889803) and its lines came in bursts whose intervals read
# 0.005 ms. So the window is cut into blocks of consecutive steps at least this long, and a sample is a block's mean;
# a step longer than this is a block of its own.
BLOCK_SECONDS = 0.05


def blocks(marks, least):
    """[(seconds per step, steps)] of consecutive runs of step lines each at least `least` seconds long"""
    out = []
    a = 0
    for b in range(1, len(marks)):
        (ia, ta), (ib, tb) = marks[a], marks[b]
        if ib <= ia:
            a = b
            continue
        if tb - ta >= least:
            out.append(((tb - ta) / (ib - ia), ib - ia))
            a = b
    return out


def summarise(samples):
    """median, mean, spread figures of a list of per-step seconds (each weighted by its steps)"""
    if not samples:
        return None
    flat = []
    for sec, n in samples:
        flat.extend([sec] * n)
    flat.sort()
    q = statistics.quantiles(flat, n=10) if len(flat) >= 2 else [flat[0]] * 9
    total = sum(sec * n for sec, n in samples)
    steps = sum(n for sec, n in samples)
    return {
        'median_s': statistics.median(flat),
        'mean_s': total / steps,
        'p10_s': q[0],
        'p90_s': q[8],
        'min_s': flat[0],
        'max_s': flat[-1],
        'steps': steps,
        'intervals': len(samples),
    }


def solves(lines):
    """per field: the number of solves and their summed iteration counts, where the log prints them"""
    out = {}
    for _, line in lines:
        m = SOLVE.search(line)
        if m:
            e = out.setdefault(m.group(1), [0, 0])
            e[0] += 1
            e[1] += int(m.group(2))
    return {k: {'solves': v[0], 'iterations': v[1]} for k, v in sorted(out.items())}


def brae_reports(lines):
    """the figures brae prints itself, where it does (rhoCentralFoam's diag lines)"""
    out = {}
    for _, line in lines:
        m = re.match(r'diag device-memory ([\d.eE+-]+) MiB', line)
        if m:
            out['device_memory_mib'] = float(m.group(1))
        m = re.match(r'diag steps (\d+) step-seconds ([\d.eE+-]+) per-step-us ([\d.eE+-]+)', line)
        if m:
            out['steps'] = int(m.group(1))
            out['step_seconds'] = float(m.group(2))
            out['per_step_us'] = float(m.group(3))
    return out


def case_spec(case):
    return json.load(open(os.path.join(case, 'case.json')))


def run_time(case, brae, work, out):
    spec = case_spec(case)
    solver, dt, warmup, steps = spec['solver'], float(spec['dt']), int(spec['warmup']), int(spec['steps'])
    w = fresh_copy(case, work)
    cmd = ['bash', DEFAULT_PATH_RUN] + controls() + [brae, '-case', w]
    timeout = float(os.environ.get('PERF_TIMEOUT', '900'))
    rc, lines, t0, t_end, host, gpu, timed_out = launch(cmd, w, os.path.join(w, 'brae.log'),
                                                         os.path.join(w, 'brae.err'), timeout)
    marks = step_marks(lines, solver, dt)
    samples = blocks([m for m in marks if m[0] >= warmup], BLOCK_SECONDS)
    # a notice that prints how long something took, or where the copy was, would differ between two runs of one build
    notices = sorted(set(re.sub(r'\b\d+(\.\d+)?([eE][-+]?\d+)? ?(s|ms)\b', '<time>',
                                line.strip().replace(w, '<case>'))[:240]
                         for _, line in lines if NOTICE.match(line)))
    first = marks[0][1] - t0 if marks else None
    res = {
        'case': spec['id'],
        'solver': solver,
        'cells': spec['cells'],
        'brae': os.path.abspath(brae),
        'exit_code': rc,
        'timed_out': timed_out,
        'control': controls(),
        'steps_expected': steps,
        'steps_seen': marks[-1][0] if marks else 0,
        'step_lines': len(marks),
        'marker_at': MARKERS[solver][1],
        'warmup_steps': warmup,
        'wall_s': t_end - t0,
        'startup_s': first,
        'after_last_step_s': (t_end - marks[-1][1]) if marks else None,
        'per_step': summarise(samples),
        'gpu': gpu,
        'host_hwm_mib': host[0] / 1024.0 if host[0] else None,
        'host_rss_peak_mib': host[1] / 1024.0 if host[1] else None,
        'solves': solves(lines),
        'brae_reports': brae_reports(lines),
        'notices': notices,
        'log_tail': [line for _, line in lines[-8:]] if rc != 0 else [],
        'stderr_tail': open(os.path.join(w, 'brae.err')).read().splitlines()[-8:] if rc != 0 else [],
        'host': os.uname().nodename,
        'date_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    json.dump(res, open(out, 'w'), indent=1)
    ps = res['per_step']
    print('%-28s rc %d  wall %7.2f s  start-up %s  per step %s  gpu %s MiB  host %s MiB'
          % (spec['id'], rc, res['wall_s'], '%.2f s' % first if first is not None else '-',
             '%.3f ms (%d steps)' % (ps['mean_s'] * 1e3, ps['steps']) if ps else '-',
             gpu['process_peak_mib'], '%.0f' % res['host_hwm_mib'] if res['host_hwm_mib'] else '-'), flush=True)
    return 0 if rc == 0 and ps else 1


def set_steps(case_dir, spec, n):
    """the copy's controlDict cut to `n` steps, its one write at the end"""
    f = os.path.join(case_dir, 'system', 'controlDict')
    s = open(f).read()
    s = re.sub(r'(?m)^endTime\s+[^;]*;', 'endTime %.12g;' % (n * float(spec['dt'])), s)
    s = re.sub(r'(?m)^writeInterval\s+[^;]*;', 'writeInterval %d;' % n, s)
    open(f, 'w').write(s)


def read_csv(path):
    import csv
    with open(path) as fh:
        return list(csv.DictReader(fh))


def nsys_counts(rep, prefix):
    """{name: (count, bytes)} of the memory operations and {api: count} of the CUDA API calls in a report"""
    subprocess.call(['nsys', 'stats', '--force-export=true', '--force-overwrite=true', '--format', 'csv',
                     '--report', 'cuda_gpu_mem_size_sum', '--report', 'cuda_api_sum', '--output', prefix, rep],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mem, api = {}, {}
    d = os.path.dirname(prefix)
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if not f.startswith(os.path.basename(prefix)) or not f.endswith('.csv'):
            continue
        rows = read_csv(p)
        if 'cuda_gpu_mem_size_sum' in f:
            for r in rows:
                name = r.get('Operation', '').strip()
                mb = float(r.get('Total (MB)', 0) or 0)
                mem[name] = (int(float(r.get('Count', 0) or 0)), mb)
        elif 'cuda_api_sum' in f:
            for r in rows:
                api[r.get('Name', '').strip()] = int(float(r.get('Num Calls', 0) or 0))
    return mem, api


def run_nsys(case, brae, work, out, ns):
    spec = case_spec(case)
    n1, n2 = ns
    got = {}
    for n in (n1, n2):
        w = fresh_copy(case, '%s_%d' % (work, n))
        set_steps(w, spec, n)
        rep = os.path.join(w, 'nsys')
        cmd = ['bash', DEFAULT_PATH_RUN] + controls() + ['nsys', 'profile', '--trace=cuda', '--cuda-graph-trace=node', '--sample=none',
               '--cpuctxsw=none', '--force-overwrite=true', '--output', rep, brae, '-case', w]
        with open(os.path.join(w, 'nsys.log'), 'w') as fh:
            try:
                rc = subprocess.call(cmd, cwd=w, stdout=fh, stderr=subprocess.STDOUT,
                                     timeout=float(os.environ.get('PERF_TIMEOUT', '900')))
            except subprocess.TimeoutExpired:
                rc = -9
        if rc != 0 or not os.path.exists(rep + '.nsys-rep'):
            json.dump({'case': spec['id'], 'error': 'nsys run of %d steps exited %d' % (n, rc)}, open(out, 'w'))
            print('%-28s nsys FAIL at %d steps (rc %d)' % (spec['id'], n, rc), flush=True)
            return 1
        got[n] = nsys_counts(rep + '.nsys-rep', os.path.join(w, 'stats'))
    (m1, a1), (m2, a2) = got[n1], got[n2]
    per = float(n2 - n1)
    mem = {}
    for k in sorted(set(m1) | set(m2)):
        c1, b1 = m1.get(k, (0, 0.0))
        c2, b2 = m2.get(k, (0, 0.0))
        mem[k] = {'per_step': (c2 - c1) / per, 'mb_per_step': (b2 - b1) / per, 'total_at_n1': c1, 'total_at_n2': c2}
    api = {}
    for k in sorted(set(a1) | set(a2)):
        api[k] = {'per_step': (a2.get(k, 0) - a1.get(k, 0)) / per, 'total_at_n1': a1.get(k, 0),
                  'total_at_n2': a2.get(k, 0)}
    res = {'case': spec['id'], 'solver': spec['solver'], 'steps': [n1, n2], 'memory_ops': mem, 'api': api,
           'control': controls(),
           'brae': os.path.abspath(brae), 'host': os.uname().nodename,
           'date_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    json.dump(res, open(out, 'w'), indent=1)

    def per_step(name):
        for k, v in mem.items():
            if name in k:
                return v['per_step']
        return 0.0
    sync = sum(v['per_step'] for k, v in api.items() if 'Synchronize' in k)
    print('%-28s nsys per step: HtoD %.1f  DtoH %.1f  DtoD %.1f  memset %.1f  synchronize %.1f'
          % (spec['id'], per_step('Host-to-Device'), per_step('Device-to-Host'), per_step('Device-to-Device'),
             per_step('memset'), sync), flush=True)
    return 0


def main(argv):
    if len(argv) >= 6 and argv[1] == 'time':
        return run_time(os.path.abspath(argv[2]), os.path.abspath(argv[3]), os.path.abspath(argv[4]), argv[5])
    if len(argv) >= 6 and argv[1] == 'nsys':
        ns = [int(x) for x in re.split(r'[,:]', argv[6] if len(argv) > 6 else '5,15')]
        return run_nsys(os.path.abspath(argv[2]), os.path.abspath(argv[3]), os.path.abspath(argv[4]), argv[5], ns)
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
