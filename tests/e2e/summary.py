#!/usr/bin/env python3
"""The per-case table of a set of end-to-end verdicts (tests/e2e/compare.py), as markdown and as one json.

  summary.py <root> [out.md]   every <root>/<id>/verdict*.json; the table on stdout (and in out.md), the rows in
                               <root>/summary.json

One row a verdict: class, why, the worst quantity (brae's d against the envelope at that write, and the frozen
ceiling), the end reached by each code, both wall times, and the frozen rule's revision and hash.
"""

import glob
import json
import os
import sys


def worst(v):
    w = v.get('per_write_worst') or {}
    if not w:
        return '', '', ''
    f, x = max(w.items(), key=lambda kv: kv[1]['ratio'])
    return f, '%.3g at %s' % (x['d'], x['write']), '%.3g (ceiling %.3g, ratio %.2f)' % (x['envelope'], x['ceiling'],
                                                                                         x['ratio'])


def row(path):
    v = json.load(open(path))
    case = os.path.basename(os.path.dirname(path))
    arm = v.get('arm', 'brae')
    of = (v.get('openfoam_runs') or {}).get('of') or {}
    br = v.get('brae_run') or {}
    f, d, e = worst(v)
    return {'case': case if arm == 'brae' else '%s [%s]' % (case, arm), 'arm': arm, 'class': v.get('class'),
            'why': (v.get('why') or '').replace('|', '/'), 'worst_quantity': f, 'brae_d': d, 'envelope': e,
            'openfoam_end': v.get('openfoam_end_reached'), 'brae_end': v.get('brae_end_reached'),
            'openfoam_wall_s': of.get('wall_s'), 'brae_wall_s': br.get('wall_s'),
            'rule': v.get('judge_revision') or (v.get('rule') or {}).get('revision'),
            'frozen_sha256': v.get('frozen_sha256')}


def main():
    root = sys.argv[1]
    rows = [row(p) for p in sorted(glob.glob(os.path.join(root, '*', 'verdict*.json')))]
    with open(os.path.join(root, 'summary.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    md = ['| case | class | worst quantity | brae d | envelope | end OF/brae | wall s OF/brae | why |',
          '|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append('| %s | %s | %s | %s | %s | %s/%s | %s/%s | %s |' % (
            r['case'], r['class'], r['worst_quantity'], r['brae_d'], r['envelope'], r['openfoam_end'], r['brae_end'],
            r['openfoam_wall_s'], r['brae_wall_s'], r['why'][:160]))
    # the classes of brae's default path; a control or diagnostic arm ([arm] in its row) is not a case's verdict
    counts = {}
    for r in rows:
        if r['arm'] == 'brae':
            counts[r['class']] = counts.get(r['class'], 0) + 1
    md += ['', 'classes (default path): ' + ', '.join('%s: %d' % (k, counts[k]) for k in sorted(counts, key=str))]
    text = '\n'.join(md) + '\n'
    sys.stdout.write(text)
    if len(sys.argv) > 2:
        with open(sys.argv[2], 'w') as f:
            f.write(text)


if __name__ == '__main__':
    main()
