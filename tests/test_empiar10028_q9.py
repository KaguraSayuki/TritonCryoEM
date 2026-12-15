"""CPU checks for local translation search on the 80S blind run."""
import unittest
from types import SimpleNamespace

import torch

from benchmarks.cryoem import empiar10028_q49 as p1
from benchmarks.cryoem import run_empiar10028_blind as driver
from benchmarks.cryoem.jitter4 import conditional as cond


class LocalGridTests(unittest.TestCase):
    def test_cutoff_and_phase2_handoff(self):
        plan = p1.settings(9)
        self.assertEqual(plan['shared_seed_shell'], driver.GLOBALS[0][0])
        self.assertAlmostEqual(plan['shared_limit_A'], 30.15)
        self.assertEqual([b[0] for b in plan['buckets']], [6, 9, 12, 16])
        self.assertEqual((plan['steps'], plan['pass_count']), (730, 1))
        self.assertEqual(driver.N - 729 * plan['batch'], 84)
        rows = torch.tensor([8, 3, 9, 6])
        seed = dict(radius=16, shift_units='px@128', row_ids=rows, visits=torch.ones(4),
                    S_mean=torch.arange(8).reshape(4, 2).float())
        for h in (0, 1):
            st = SimpleNamespace(half_id=h, summary={'n_half0': 2}, N=2, row_ids=rows[2*h:2*h+2])
            torch.testing.assert_close(driver.phase1_centers(seed, st, plan), seed['S_mean'][2*h:2*h+2])
        for change in (dict(radius=20), dict(visits=torch.tensor([1, 1, 0, 1])),
                       dict(visits=torch.full((4,), 2)), dict(row_ids=rows.flip(0))):
            with self.assertRaises(ValueError):
                driver.phase1_centers({**seed, **change}, st, plan)
        full = p1.settings(9, 20)
        self.assertEqual((full['steps'], full['pass_count']), (1460, 2))
        driver.phase1_centers(dict(seed, radius=20, visits=torch.full((4,), 2)), st, full)

    def test_absolute_centers(self):
        centers = torch.tensor([[2.25, -3.5], [-11.5, 0.75]])
        offsets = p1.offsets9(centers)
        shifts, lp = p1.grid9(centers, offsets)
        expected = torch.tensor([[y, x] for y in (-1., 0., 1.) for x in (-1., 0., 1.)])
        torch.testing.assert_close(shifts - centers[:, None], expected.expand(2, -1, -1))
        torch.testing.assert_close(shifts[:, 4], centers)
        prior = torch.exp(-shifts.square().sum(2)/(2*p1.SIGMA**2))
        torch.testing.assert_close(lp.exp(), prior/prior.sum(1, keepdim=True))
        mu = (shifts * lp.exp()[..., None]).sum(1)
        second, _ = p1.grid9(mu, offsets)
        torch.testing.assert_close(second[:, 4], mu)
        self.assertEqual(cond._draw_mode(9, True, None, None), (True, "fp32"))
        self.assertEqual(p1.settings(9)["steps"], p1.settings(49)["steps"])
        self.assertEqual(p1.settings()["quadrature"], 49)
        self.assertEqual(p1.settings(9)["quadrature"], 9)

    def test_flat_likelihood_returns_prior(self):
        d = p1.D
        centers = torch.tensor([[0., 0.], [3., -4.]])
        shifts, lp = p1.grid9(centers, p1.offsets9(centers))
        grid = p1.PolarRingGrid(d, radius=6, n_rings=12, bandlimit=63, n_phi=256, device="cpu")
        v = torch.zeros(d, d, d//2+1, dtype=torch.complex64)
        scorer = p1.PolarRingScorer(v, grid=grid, n_views=128, active_radius=6)
        generator = torch.Generator().manual_seed(421)
        raw = torch.randn(2, d, d//2+1, dtype=v.dtype, generator=generator)
        ct = torch.tensor([[12000., 11000., 0., .0197, 2.7e7, .1, p1.FOV/d, 0., 0.]]).repeat(2, 1)
        noise = torch.ones(d//2+1)
        rot, post, ht = cond.marginal_draw(scorer, raw, ct, shifts, lp, noise, generator)
        torch.testing.assert_close(post, lp.exp()[:, None].expand(-1, p1.K, -1))
        self.assertTrue(torch.isfinite(ht).all() and (ht > 0).all())
        coords = p1.fourier_coordinates(d, 6)
        shells = coords.float().norm(dim=-1).round().long()
        result = cond.accumulate(v, raw, ct, coords, shells, noise, rot, post, ht, shifts)
        self.assertTrue(all(torch.isfinite(a).all() for a in result))


if __name__ == "__main__":
    unittest.main()
