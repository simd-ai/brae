#!/usr/bin/env python3
"""check_fields.relative on the results a gate must fail: a NaN in either code's field, scalar or vector. A NaN
compares false with every bound, so before relative() mapped it to infinity a caller's `r > bound` never failed it,
and an all-NaN run read as agreeing with OpenFOAM. The controls: equal fields measure 0, a known difference measures
its value, and both stay finite."""
import math
import os
import sys

import numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_fields  # noqa: E402

nan = float('nan')
fail = 0


def say(what, ok, measured):
    global fail
    print('  %-72s %s  MEASURED %r' % (what, 'ok' if ok else 'FAIL', measured))
    if not ok:
        fail = 1


r = check_fields.relative(numpy.array([1.0, 2.0]), numpy.array([1.0, 2.0]))
say('control: equal scalar fields measure 0', r == 0.0, r)
r = check_fields.relative(numpy.array([1.0, 2.1]), numpy.array([1.0, 2.0]))
say('control: a known difference measures its value, 0.1/sqrt(5)', abs(r - 0.1 / math.sqrt(5)) < 1e-12, r)
r = check_fields.relative(numpy.array([nan, 2.0]), numpy.array([1.0, 2.0]))
say('a NaN in the result fails every bound', r > 1e300, r)
r = check_fields.relative(numpy.array([1.0, 2.0]), numpy.array([1.0, nan]))
say('a NaN in the reference fails every bound', r > 1e300, r)
r = check_fields.relative(numpy.array([[nan, nan, nan]]), numpy.array([[1.0, 0.0, 0.0]]))
say('an all-NaN vector field fails every bound', r > 1e300, r)
r = check_fields.relative(numpy.array([[1.0, 0.0, 0.0]]), numpy.array([[1.0, nan, 0.0]]), scale=1.0)
say('a NaN component of a patch held to the field scale fails', r > 1e300, r)

print('== PASSED ==' if fail == 0 else '== FAILED ==')
sys.exit(fail)
