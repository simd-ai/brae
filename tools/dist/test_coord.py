#!/usr/bin/env python3
"""tools/dist/coord.py refuses a frozen list it cannot distribute faithfully."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

COORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coord.py')


def frozen(*tests):
    return {'kind': 'ctestInfo', 'tests': [
        {'name': n, 'properties': [{'name': 'DEPENDS', 'value': deps}] if deps else []} for n, deps in tests]}


class Coord(unittest.TestCase):
    def run_coord(self, doc):
        with tempfile.TemporaryDirectory(prefix='dist-coord-test-') as d:
            path = os.path.join(d, 'frozen.json')
            json.dump(doc, open(path, 'w'))
            return subprocess.run([sys.executable, COORD, '--tests', path, '--out', os.path.join(d, 'out'),
                                   '--deadline', '1', '--poll', '0.05'], capture_output=True, text=True, timeout=60)

    def test_a_test_that_depends_on_another_test_is_refused_by_name(self):
        p = self.run_coord(frozen(('reader', ['writer']), ('writer', [])))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('reader -> writer', p.stderr)

    def test_depends_on_a_build_target_is_ignored_as_ctest_does(self):
        p = self.run_coord(frozen(('uses_binary', ['brae_rhoSimpleFoam'])))
        self.assertNotIn('cannot be distributed', p.stderr)


if __name__ == '__main__':
    unittest.main()
