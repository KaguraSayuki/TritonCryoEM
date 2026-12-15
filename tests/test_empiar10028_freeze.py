"""CPU-only tests for the 80S Stage 0 template freeze schedule."""
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.cryoem import run_empiar10028_blind as driver


def history_for(scores):
    history = []
    for i, cc in enumerate(scores):
        history.append(dict(epoch=i+1, radius=driver.RADII[i], frozen=False,
                            template_cc=None if cc is None else
                            dict(median=cc, p10=cc, minimum=cc)))
    return history


class TemplateFreezeTests(unittest.TestCase):
    def test_cc_uses_signed_centered_images(self):
        a = np.random.default_rng(32).normal(size=(32, 12, 12))
        b = 4*a + 1
        b[0] = -a[0]
        b[1] = 7.
        a_before = a.copy()
        cc = driver.template_cc(a, b)
        np.testing.assert_allclose(cc['per_class'], [-1., 0.] + [1.]*30, atol=1e-12)
        np.testing.assert_array_equal(a, a_before)
        self.assertAlmostEqual(cc['median'], 1.)
        self.assertAlmostEqual(cc['minimum'], -1.)
        # A moving class is a veto even if the other 31 classes are stable.
        rows = history_for([None, .999, .999, .999, .999])
        rows[-1]['template_cc'] = cc
        self.assertEqual(driver.stage0_plan(rows, 2), (8, 10))

    def test_consecutive_and_low_tail(self):
        rows = history_for([None, .95, .999, .999, .999, .999, .999])
        self.assertEqual(driver.stage0_plan(rows[:4], 2), (8, 10))
        rows[4]['template_cc'].update(p10=.989, minimum=.985)
        self.assertEqual(driver.stage0_plan(rows[:6], 2), (8, 10))
        self.assertEqual(driver.stage0_plan(rows, 2), (7, 9))
        self.assertEqual(driver.stage0_plan(rows, 1), (7, 8))
        self.assertEqual(driver.stage0_plan(rows, None), (8, 10))

    def test_resume_early_and_lock_radius(self):
        rows = history_for([None, .99, .99, .999, .999])
        self.assertEqual(driver.stage0_plan(rows, 2), (5, 7))
        rows.append(dict(epoch=6, radius=16, frozen=True, template_cc=None))
        resumed = json.loads(json.dumps(rows))
        driver.check_stage0_history(resumed, 2, complete=False)
        self.assertEqual(driver.stage0_plan(resumed, 2), (5, 7))
        with self.assertRaises(ValueError):
            driver.check_stage0_history(resumed, 2, complete=True)
        driver.check_stage0_history(resumed, 1, complete=True)
        resumed.append(dict(epoch=7, radius=16, frozen=True, template_cc=None))
        driver.check_stage0_history(resumed, 2, complete=True)
        resumed[-1]['radius'] = 20
        with self.assertRaises(ValueError):
            driver.check_stage0_history(resumed, 2, complete=True)

    def test_fallback_and_legacy_handoff(self):
        old = [dict(epoch=i+1, radius=r) for i, r in enumerate(driver.RADII)]
        driver.check_stage0_history(old, None, complete=True)
        with self.assertRaises(ValueError):
            driver.check_stage0_history(old[:-1], None, complete=True)
        rows = history_for([None]+[.97]*7)
        self.assertEqual(driver.stage0_plan(rows, 2), (8, 10))
        self.assertEqual(driver.stage0_plan(rows, 1), (8, 9))
        rows.append(dict(epoch=9, radius=20, frozen=True, template_cc=None))
        driver.check_stage0_history(rows, 1, complete=True)

    def test_cli(self):
        base = ['driver', '--cache', 'cache', '--out', 'out']
        for extra, expected in [([], None), (['--stage0-auto-freeze'], 2),
                                (['--stage0-auto-freeze', '1'], 1)]:
            with patch.object(sys, 'argv', base+extra):
                self.assertEqual(driver.args().stage0_auto_freeze, expected)


if __name__ == '__main__':
    unittest.main()
