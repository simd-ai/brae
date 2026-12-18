#!/usr/bin/env python3
"""The P1 model's radiative energy balance of a written rhoSimpleFoam case, and brae's against OpenFOAM's.

  energy_balance.py <case> <time>                  the balance of one case
  energy_balance.py <brae case> <OpenFOAM case> <time>
      both, and each integral's relative difference; exit 1 when one is above BOUND

THE BALANCE. P1's G equation (P1.C:224-231) is laplacian(gammaRad, G) - a G = -4 e sigma T^4 - E. Summed over the cells
its internal faces cancel (upper = lower) and so does the corrected laplacian's correction (zero on uncoupled patches),
which leaves the medium's net absorption equal to what enters through the patches:

    S = sum_cells V (a G - 4 e sigma T^4 - E)   =   Q = sum_faces gammaRad |Sf| snGrad(G) = -sum_faces qr |Sf|

with qr = -gammaRad snGrad(G) as P1 writes it on every uncoupled patch (P1.C:234-246). S is the domain integral of the
radiative heating the energy equation receives (Sh = Ru - Rp T^4 at the solve's he, radiationModel.C:247-262, with
Ru = a G - E and Rp = 4 e sigma). Read from the WRITTEN fields, S takes the T thermo.correct() left after the last energy
solve, where the last G solve read the T before it, so S and Q of one case differ by that last T update: OpenFOAM's own
difference is the oracle, and brae's S and Q are held to OpenFOAM's.

The constants a, e and E are constantAbsorptionEmission's, read from constant/radiationProperties.
"""
import os
import re
import sys

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import check_fields  # noqa: E402

SIGMA = 5.670374e-08   # physicoChemical::sigma (constants), what radiation_properties.cuh's stefanBoltzmann() takes
BOUND = 1e-8           # the bc rows' bound on every field these integrals are linear in (tests/bc_rows/row_gate.py)


def _body(path):
    s = open(path).read()
    s = re.sub(r'/\*.*?\*/', '', s, flags=re.S)
    s = re.sub(r'//[^\n]*', '', s)
    return s[s.index('}', s.index('FoamFile')) + 1:]


def _labels(path):
    s = _body(path)
    m = re.search(r'(\d+)\s*\(', s)
    return [int(x) for x in s[m.end():s.index(')', m.end())].split()]


def read_mesh(case):
    pm = os.path.join(case, 'constant', 'polyMesh')
    s = _body(os.path.join(pm, 'points'))
    pts = numpy.array([[float(v) for v in t.split()] for t in re.findall(r'\(([^()]+)\)', s)])
    s = _body(os.path.join(pm, 'faces'))
    m = re.search(r'(\d+)\s*\(', s)
    faces = [[int(v) for v in t.split()] for t in re.findall(r'\d+\(([^()]+)\)', s[m.end():])]
    owner = _labels(os.path.join(pm, 'owner'))
    nei = _labels(os.path.join(pm, 'neighbour'))
    s = _body(os.path.join(pm, 'boundary'))
    patches = []
    for name, body in re.findall(r'(\w+)\s*\{([^{}]*)\}', s):
        typ = re.search(r'\btype\s+(\w+)', body).group(1)
        n = int(re.search(r'nFaces\s+(\d+)', body).group(1))
        start = int(re.search(r'startFace\s+(\d+)', body).group(1))
        patches.append((name, typ, start, n))
    return pts, faces, owner, nei, patches


def face_geometry(pts, face):
    """area vector and centre from triangles about the points' average (primitiveMeshFaceCentresAndAreas.C's
    decomposition)"""
    p = pts[face]
    if len(face) == 3:
        return 0.5 * numpy.cross(p[1] - p[0], p[2] - p[0]), p.mean(axis=0)
    c0 = p.mean(axis=0)
    sumN = numpy.zeros(3)
    sumA = 0.0
    sumAc = numpy.zeros(3)
    for i in range(len(face)):
        a, b = p[i], p[(i + 1) % len(face)]
        n = numpy.cross(b - a, c0 - a)
        an = float(numpy.linalg.norm(n))
        sumN += n
        sumA += an
        sumAc += an * (a + b + c0)
    return 0.5 * sumN, sumAc / (3.0 * sumA) if sumA > 0 else c0


def cell_volumes(pts, faces, owner, nei):
    """V = sum over the cell's faces of Sf . Cf / 3, Sf outward (exact for planar faces)"""
    nC = max(owner) + 1
    V = numpy.zeros(nC)
    for f, face in enumerate(faces):
        Sf, Cf = face_geometry(pts, face)
        x = float(Sf @ Cf) / 3.0
        V[owner[f]] += x
        if f < len(nei):
            V[nei[f]] -= x
    return V


def constants(case):
    s = _body(os.path.join(case, 'constant', 'radiationProperties'))
    out = {}
    for key in ('absorptivity', 'emissivity', 'E'):
        m = re.search(r'\b%s\s+%s\s+\[[^\]]*\]\s+([-+0-9.eE]+)\s*;' % (key, key), s)
        out[key] = float(m.group(1))
    return out['absorptivity'], out['emissivity'], out['E']


def balance(case, time):
    pts, faces, owner, nei, patches = read_mesh(case)
    V = cell_volumes(pts, faces, owner, nei)
    a, e, E = constants(case)
    G = check_fields.read(os.path.join(case, time, 'G'))
    T = check_fields.read(os.path.join(case, time, 'T'))
    qr = check_fields.read(os.path.join(case, time, 'qr'))
    nC = len(V)
    g = numpy.broadcast_to(numpy.asarray(G['internal'], dtype=float).ravel(), (nC,))
    t = numpy.broadcast_to(numpy.asarray(T['internal'], dtype=float).ravel(), (nC,))
    S = float(numpy.sum(V * (a * g - 4.0 * e * SIGMA * t ** 4 - E)))
    Q = 0.0
    per = {}
    for name, typ, start, n in patches:
        if typ == 'empty' or n == 0:
            continue
        mag = numpy.array([numpy.linalg.norm(face_geometry(pts, faces[start + i])[0]) for i in range(n)])
        q = numpy.broadcast_to(numpy.asarray(qr[name], dtype=float).ravel(), (n,))
        per[name] = -float(numpy.sum(q * mag))
        Q += per[name]
    return S, Q, per


def show(label, S, Q, per):
    print('%-10s S = %.12e  Q = %.12e  (S - Q)/|S| = %.3e  %s' % (
        label, S, Q, (S - Q) / abs(S) if S else float('nan'),
        ' '.join('%s %.6e' % kv for kv in sorted(per.items()))))


def main():
    args = sys.argv[1:]
    if len(args) == 2:
        S, Q, per = balance(args[0], args[1])
        show('case', S, Q, per)
        return 0
    if len(args) != 3:
        print(__doc__)
        return 2
    Sb, Qb, pb = balance(args[0], args[2])
    So, Qo, po = balance(args[1], args[2])
    show('brae', Sb, Qb, pb)
    show('OpenFOAM', So, Qo, po)
    dS = abs(Sb - So) / abs(So)
    dQ = abs(Qb - Qo) / abs(Qo)
    print('brae vs OpenFOAM: S %.3e, Q %.3e (bound %g)' % (dS, dQ, BOUND))
    return 0 if dS <= BOUND and dQ <= BOUND else 1


if __name__ == '__main__':
    sys.exit(main())
