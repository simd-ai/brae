#!/usr/bin/env python3
"""Summarise a run_perf.sh output directory, and compare two summaries.

  perf_compare.py summarize <out dir>
      <out dir>/summary.json and <out dir>/table.md from runs/<case>/run*.json and nsys/<case>.json
  perf_compare.py merge <summary.json> <summary.json> [...] <merged.json>
      several summaries of ONE binary (separate jobs, so separate nodes) as one: every case's runs pooled, so the
      spread holds the node-to-node part as well as the run-to-run part
  perf_compare.py compare <baseline summary.json> <new summary.json> [--table <file>]
      every case of the new set against the baseline's. Exit 1 when any case is flagged.

THE RULE. A case is FLAGGED when
  - its time per step (the median over its runs of each run's figure: brae's own step timer where the solver prints
    one, else the window's time over its steps) is slower than the baseline's by more than
    max(3 x the baseline's spread, 3 %), the spread being (max - min) / median of the baseline runs' figures (a
    baseline pooled from jobs on two nodes, perf_compare.py merge, carries the node-to-node part too);
  - its peak device memory (the process's) is higher by more than max(3 x the baseline's spread, 3 %);
  - it copies more to or from the device, synchronises the host with the device more, or launches more, per step
    (Nsight Systems' counts, any increase);
  - it failed, or ran another number of steps.
Reported but not flagged: start-up and wall time (they hold the AMG hierarchy's build and the case's reads, which
move with things a boundary condition does not), host memory, a change in the linear solves' iteration counts (a
numerical change explains a time change, it does not excuse it) and in brae's notices (a path that changed).
"""
import glob
import json
import os
import re
import statistics
import sys


def spread(xs):
    """(max - min) / median, or None"""
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = statistics.median(xs)
    return (max(xs) - min(xs)) / m if m else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def case_free(notices):
    """notices with the working copy's path (run_perf.sh's <out>/work/<case>) written as <case>"""
    if notices is None:
        return None
    return sorted(set(re.sub(r'\S*/work/[A-Za-z0-9_]+', '<case>', n) for n in notices))


def figures(runs):
    """the case's figures over its runs"""
    ok = [r for r in runs if r.get('exit_code') == 0 and r.get('per_step')]
    step_meds = [r['per_step']['median_s'] for r in ok]
    step_means = [r['per_step']['mean_s'] for r in ok]
    own_step = [r.get('brae_reports', {}).get('per_step_us') for r in ok]
    # THE FIGURE: brae's own step timer where the solver prints one (rhoCentralFoam: its host loop runs ahead of the
    # device, so its step lines come in bursts), else the window's mean (its time over its steps). The window mean
    # and not the median of the blocks: a steady case's iterations get cheaper as it converges and an AMI step's
    # cost moves with the rotor, so the median depends on where the middle falls; measured over 6 runs on 2 nodes
    # (Arrhenius 6890066, 6890067) the mean's spread was at or below the median's in every case (mixerVesselAMI
    # 11.7 % against 20.0 %, forwardStep 6.2 % against 22.0 %).
    if ok and all(x is not None for x in own_step):
        figure = [x * 1e-6 for x in own_step]
        source = 'brae step timer'
    else:
        figure = step_means
        source = 'step lines, window mean'
    within = [(r['per_step']['p90_s'] - r['per_step']['p10_s']) / r['per_step']['median_s'] for r in ok
              if r['per_step']['median_s']]
    gpu = [r['gpu'].get('process_peak_mib') for r in ok]
    dev = [r['gpu'].get('device_peak_mib') for r in ok]
    dev0 = [r['gpu'].get('device_before_mib') for r in ok]
    host = [r.get('host_hwm_mib') for r in ok]
    startup = [r.get('startup_s') for r in ok]
    wall = [r.get('wall_s') for r in ok]
    iters = [json.dumps(r.get('solves'), sort_keys=True) for r in ok]
    notices = [json.dumps(case_free(r.get('notices'))) for r in ok]
    reported = [r.get('brae_reports', {}).get('device_memory_mib') for r in ok]
    return {
        'runs': len(runs),
        'runs_ok': len(ok),
        'steps_seen': sorted(set(r.get('steps_seen') for r in runs)),
        'steps_expected': runs[0].get('steps_expected') if runs else None,
        'window_steps': ok[0]['per_step']['steps'] if ok else None,
        'per_step_s': med(figure),
        'per_step_runs_s': figure,
        'per_step_spread': spread(figure),
        'per_step_source': source,
        'per_step_lines_mean_s': med(step_means),
        'per_step_lines_mean_spread': spread(step_means),
        'per_step_block_median_s': med(step_meds),
        'per_step_block_median_spread': spread(step_meds),
        'per_step_within_run_p10_p90': med(within),
        'startup_s': med(startup),
        'startup_spread': spread(startup),
        'startup_runs_s': startup,
        'wall_s': med(wall),
        'wall_spread': spread(wall),
        'gpu_process_peak_mib': med(gpu),
        'gpu_process_peak_runs_mib': gpu,
        'gpu_process_peak_spread': spread(gpu),
        'gpu_device_peak_mib': med(dev),
        'gpu_device_before_mib': med(dev0),
        'brae_reported_device_mib': med(reported),
        'brae_reported_per_step_us': med(own_step),
        'brae_reported_per_step_spread': spread(own_step),
        'host_hwm_mib': med(host),
        'host_hwm_spread': spread(host),
        'solves': ok[0].get('solves') if ok else None,
        'solves_identical_across_runs': len(set(iters)) <= 1,
        'notices': case_free(ok[0].get('notices')) if ok else None,
        'notices_identical_across_runs': len(set(notices)) <= 1,
        'hosts': sorted(set(r.get('host') for r in runs)),
        'failures': [{'exit_code': r.get('exit_code'), 'log_tail': r.get('log_tail'),
                      'stderr_tail': r.get('stderr_tail')} for r in runs if r not in ok],
    }


BLOCKING_COPY = re.compile(r'^(cudaMemcpy|cudaMemcpy2D|cudaMemcpy3D|cudaMemcpyToSymbol|cudaMemcpyFromSymbol|cuMemcpyDtoH|'
                           r'cuMemcpyHtoD|cuMemcpy)(_ptds|_v\d+)*$')


def transfers(n):
    """the per-step counts a regression check reads, from an nsys/<case>.json: copies by direction (count and MB),
    memsets, the API calls that block the host (the *Synchronize calls, and a cudaMemcpy that is not Async, which
    returns only when the copy is done), and launches (kernels and graphs)"""
    if not n or 'memory_ops' not in n:
        return None
    out = {}
    for k, v in n['memory_ops'].items():
        if 'Host-to-Device' in k:
            out['HtoD'] = out.get('HtoD', 0) + v['per_step']
            out['HtoD_MB'] = out.get('HtoD_MB', 0) + v['mb_per_step']
        elif 'Device-to-Host' in k:
            out['DtoH'] = out.get('DtoH', 0) + v['per_step']
            out['DtoH_MB'] = out.get('DtoH_MB', 0) + v['mb_per_step']
        elif 'Device-to-Device' in k:
            out['DtoD'] = out.get('DtoD', 0) + v['per_step']
        elif 'memset' in k.lower():
            out['memset'] = out.get('memset', 0) + v['per_step']
        else:
            out[k] = v['per_step']
    sync = 0.0
    blocking = 0.0
    launch = 0.0
    for k, v in n['api'].items():
        if 'Synchronize' in k:
            sync += v['per_step']
        if BLOCKING_COPY.match(k):
            blocking += v['per_step']
        if k.startswith('cudaLaunch') or k.startswith('cuLaunch') or k.startswith('cudaGraphLaunch'):
            launch += v['per_step']
    out['synchronize'] = sync
    out['blocking_memcpy'] = blocking
    out['launches'] = launch
    return out


def summarize(out):
    meta = {}
    if os.path.exists(os.path.join(out, 'meta.json')):
        meta = json.load(open(os.path.join(out, 'meta.json')))
    cases = {}
    for d in sorted(glob.glob(os.path.join(out, 'runs', '*'))):
        cid = os.path.basename(d)
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, 'run*.json')))]
        if not runs:
            continue
        spec = {}
        cj = os.path.join(os.environ.get('PERF_CASES', os.path.join(out, 'cases')), cid, 'case.json')
        if os.path.exists(cj):
            spec = json.load(open(cj))
        n = None
        nj = os.path.join(out, 'nsys', cid + '.json')
        if os.path.exists(nj):
            n = json.load(open(nj))
        c = figures(runs)
        c.update({'solver': runs[0].get('solver'), 'cells': runs[0].get('cells'), 'watches': spec.get('watches'),
                  'why': spec.get('why'), 'changes': spec.get('changes'), 'dt': spec.get('dt'),
                  'warmup_steps': spec.get('warmup'), 'transfers_per_step': transfers(n),
                  'nsys_error': n.get('error') if n else None, 'raw_runs': runs})
        cases[cid] = c
    s = {'meta': meta, 'cases': cases}
    json.dump(s, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    open(os.path.join(out, 'table.md'), 'w').write(table(s))
    print(table(s))
    return 0


def merge(paths, dest):
    ss = [json.load(open(p)) for p in paths]
    cases = {}
    for s in ss:
        for cid, c in s['cases'].items():
            cases.setdefault(cid, {'base': c, 'runs': []})['runs'].extend(c['raw_runs'])
    out = {'meta': {'merged_from': [s['meta'] for s in ss]}, 'cases': {}}
    for cid, e in cases.items():
        c = dict(e['base'])
        c.update(figures(e['runs']))
        c['raw_runs'] = e['runs']
        out['cases'][cid] = c
    json.dump(out, open(dest, 'w'), indent=1)
    print(table(out))
    return 0


def pct(x):
    return '-' if x is None else '%.1f %%' % (100 * x)


def num(x, f='%.3f'):
    return '-' if x is None else f % x


def table(s):
    rows = ['| case | solver | cells | runs | window | time per step | spread | within-run p10-p90 | start-up '
            '(spread) | wall | GPU peak MiB (spread) | host HWM MiB | HtoD / DtoH / sync / blocking memcpy per step | threshold |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for cid, c in s['cases'].items():
        t = c.get('transfers_per_step')
        tr = '%.1f / %.1f / %.1f / %.1f' % (t.get('HtoD', 0), t.get('DtoH', 0), t['synchronize'],
                                           t.get('blocking_memcpy', 0)) if t else '-'
        thr = threshold(c.get('per_step_spread'))
        rows.append('| %s | %s | %s | %d/%d | %s | %s ms | %s | %s | %s s (%s) | %s s | %s (%s) | %s | %s | %s |' % (
            cid, c['solver'], '{:,}'.format(c['cells']) if c.get('cells') else '-', c['runs_ok'], c['runs'],
            c.get('window_steps') or '-', num(c['per_step_s'] * 1e3 if c['per_step_s'] else None),
            pct(c['per_step_spread']), pct(c['per_step_within_run_p10_p90']), num(c['startup_s'], '%.2f'),
            pct(c['startup_spread']), num(c['wall_s'], '%.1f'), num(c['gpu_process_peak_mib'], '%.0f'),
            pct(c['gpu_process_peak_spread']), num(c['host_hwm_mib'], '%.0f'), tr, pct(thr)))
    rows.append('')
    rows.append('Time per step: brae\'s own step timer where the solver prints one (rhoCentralFoam\'s `diag steps ... '
                'per-step-us`), else the window\'s time over its steps from the time-stamped step lines. Spread: (max - '
                'min) / median over the runs. Within-run: p10-p90 of the 50 ms blocks over their median.')
    for cid, c in s['cases'].items():
        if c.get('per_step_source') == 'brae step timer':
            rows.append('- %s: step lines give %s ms (spread %s)' % (
                cid, num(c['per_step_lines_mean_s'] * 1e3 if c.get('per_step_lines_mean_s') else None),
                pct(c.get('per_step_lines_mean_spread'))))
    return '\n'.join(rows) + '\n'


def threshold(sp):
    return max(3 * sp, 0.03) if sp is not None else 0.03


# per-step counts are differences of two runs' totals over (n2 - n1) steps; the same build counts the same copies
TRANSFER_TOL = 1e-6


def compare(base_path, new_path, table_path=None):
    b = json.load(open(base_path))
    n = json.load(open(new_path))
    flagged = 0
    lines = ['| case | per step base -> new | change | threshold | GPU peak base -> new | change | threshold | '
             'start-up base -> new | per step: copies, host-blocking calls, launches | verdict |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for cid, nc in n['cases'].items():
        bc = b['cases'].get(cid)
        if not bc:
            lines.append('| %s | (no baseline) | | | | | | | | - |' % cid)
            continue
        flags, notes = [], []
        if nc['runs_ok'] < nc['runs'] or not nc['runs_ok']:
            flags.append('FAILED %d of %d runs' % (nc['runs'] - nc['runs_ok'], nc['runs']))
        if nc['steps_seen'] != bc['steps_seen']:
            flags.append('steps %s, baseline %s' % (nc['steps_seen'], bc['steps_seen']))
        dt = dm = None
        thr_t = threshold(bc.get('per_step_spread'))
        if bc.get('per_step_source') != nc.get('per_step_source'):
            flags.append('per-step figures from different sources')
        if bc.get('per_step_s') and nc.get('per_step_s'):
            dt = nc['per_step_s'] / bc['per_step_s'] - 1
            if dt > thr_t:
                flags.append('SLOWER per step')
            elif dt < -thr_t:
                notes.append('faster per step')
        thr_m = threshold(bc.get('gpu_process_peak_spread'))
        if bc.get('gpu_process_peak_mib') and nc.get('gpu_process_peak_mib'):
            dm = nc['gpu_process_peak_mib'] / bc['gpu_process_peak_mib'] - 1
            if dm > thr_m:
                flags.append('MORE device memory')
            elif dm < -thr_m:
                notes.append('less device memory')
        bt, nt = bc.get('transfers_per_step'), nc.get('transfers_per_step')
        tcell = '-'
        if bt and nt:
            parts = []
            for k in ('HtoD', 'DtoH', 'synchronize', 'blocking_memcpy', 'launches'):
                x, y = bt.get(k, 0), nt.get(k, 0)
                parts.append('%s %.1f->%.1f' % (k, x, y) if abs(x - y) > TRANSFER_TOL else '%s %.1f' % (k, y))
                if y > x + TRANSFER_TOL:
                    if k == 'launches':
                        notes.append('more launches per step')
                    else:
                        flags.append('more %s per step' % k)
            tcell = ', '.join(parts)
        elif bt and not nt:
            notes.append('no transfer counts in the new set')
        if json.dumps(bc.get('solves'), sort_keys=True) != json.dumps(nc.get('solves'), sort_keys=True):
            notes.append('linear-solve iteration counts differ')
        if bc.get('notices') != nc.get('notices'):
            added = sorted(set(nc.get('notices') or []) - set(bc.get('notices') or []))
            removed = sorted(set(bc.get('notices') or []) - set(nc.get('notices') or []))
            notes.append('notices +%d -%d' % (len(added), len(removed)))
        if flags:
            flagged += 1
        verdict = ('FLAG: ' + '; '.join(flags)) if flags else 'ok'
        if notes:
            verdict += ' (' + '; '.join(notes) + ')'
        lines.append('| %s | %s -> %s ms | %s | %s | %s -> %s | %s | %s | %s -> %s s | %s | %s |' % (
            cid, num(bc['per_step_s'] * 1e3 if bc.get('per_step_s') else None),
            num(nc['per_step_s'] * 1e3 if nc.get('per_step_s') else None), pct(dt), pct(thr_t),
            num(bc.get('gpu_process_peak_mib'), '%.0f'), num(nc.get('gpu_process_peak_mib'), '%.0f'), pct(dm),
            pct(thr_m), num(bc.get('startup_s'), '%.2f'), num(nc.get('startup_s'), '%.2f'), tcell, verdict))
    text = '\n'.join(lines) + '\n\n%d case(s) flagged\n' % flagged
    print(text)
    if table_path:
        open(table_path, 'w').write(text)
    return 1 if flagged else 0


def main(argv):
    if len(argv) == 3 and argv[1] == 'summarize':
        return summarize(argv[2])
    if len(argv) >= 5 and argv[1] == 'merge':
        return merge(argv[2:-1], argv[-1])
    if len(argv) >= 4 and argv[1] == 'compare':
        tp = argv[argv.index('--table') + 1] if '--table' in argv else None
        return compare(argv[2], argv[3], tp)
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
