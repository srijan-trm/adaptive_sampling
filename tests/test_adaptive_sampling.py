"""Unit and regression tests for Box/Quad primitives, S1-S4 compatibility, and adaptive sampler."""

import os
import sys
import unittest
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from renderer.vec3 import vec3, dot
from renderer.ray import Ray
from renderer.hit import Quad, Box, T_MIN
from renderer.step4_test import Diffuse, Emissive
from renderer.tracer import (
    WIDTH,
    HEIGHT,
    pack_scene,
    pack_scene_all,
    render_scene,
    render_frame_nb,
    render_frame_all_stats_nb,
    render_pixel_batch,
    render_pixel_batch_nb,
    render_pixel_batch_all_nb,
)
from scenes import s1, s2, s3, s4, s5, s6, s7
from sampler.samplers import (
    SceneRunner,
    compute_priority,
    shrunk_variance,
    allocate_samples,
    adaptive,
    uniform,
    get_rule_metric_pair,
)


class TestPrimitivesAndRegression(unittest.TestCase):
    def test_s1_to_s4_pixel_identical(self):
        """S1-S4 render bit-identical to the original Sphere-only tracer."""
        for mod in (s1, s2, s3, s4):
            img_new, se_new = render_scene(mod, spp=8, seed=42, num_threads=4)
            centers, radii, m, a, f = pack_scene(mod.build_scene())
            img_old, se_old = render_frame_nb(
                WIDTH, HEIGHT, 8, 42, float(mod.APERTURE), float(mod.FOCUS_DIST),
                centers, radii, m, a, f,
            )
            self.assertEqual(float(np.max(np.abs(img_new - img_old))), 0.0)
            self.assertEqual(float(np.max(np.abs(se_new - se_old))), 0.0)

        # Also check against Step 6 saved S1 10 spp artifacts
        _, se10 = render_scene(s1, spp=10, seed=42)
        saved_se10 = np.load("out/s1_stderr_spp10.npy")
        self.assertEqual(float(np.max(np.abs(se10 - saved_se10))), 0.0)

        # Check all-primitive kernel matches sphere-only kernel on S1
        packed_all = pack_scene_all(s1.build_scene())
        sum_a, sum2_a = render_frame_all_stats_nb(
            WIDTH, HEIGHT, 8, 42, float(s1.APERTURE), float(s1.FOCUS_DIST), *packed_all
        )
        img_old, _ = render_scene(s1, spp=8, seed=42)
        self.assertLess(float(np.max(np.abs(sum_a / 8.0 - img_old))), 1e-15)

    def test_quad_and_box_normals_inside_room(self):
        """Quad and Box normals always point against the incoming ray (including inside a room)."""
        q = Quad(vec3(-1, -1, -2), vec3(2, 0, 0), vec3(0, 2, 0))
        # Ray from origin going -Z hits front; ray from (0,0,-4) going +Z hits back
        for orig, d in [(vec3(0, 0, 0), vec3(0, 0, -1)), (vec3(0, 0, -4), vec3(0, 0, 1))]:
            ray = Ray(orig, d)
            rec = q.hit(ray, T_MIN, 1e30)
            self.assertIsNotNone(rec)
            self.assertLess(dot(d, rec.normal), 0.0)

        # Box enclosing the origin: camera inside hits walls with inward normals
        b = Box(vec3(-2, -2, -3), vec3(2, 2, 1))
        for d in [vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0), vec3(0, 0, -1), vec3(0, 0, 1)]:
            ray = Ray(vec3(0, 0, 0), d)
            rec = b.hit(ray, T_MIN, 1e30)
            self.assertIsNotNone(rec)
            self.assertFalse(rec.front_face)
            self.assertLess(dot(d, rec.normal), 0.0)

        # Numba tracer matches Python for an emissive Box hit from inside
        room = [(Box(vec3(-2, -2, -3), vec3(2, 2, 1)), Emissive(vec3(0.4, 0.6, 0.8), 2.0))]
        sc, sc2 = render_pixel_batch(room, 200, 150, 5, 7)
        np.testing.assert_allclose(sc / 5.0, np.array([0.8, 1.2, 1.6]), atol=1e-12)
        np.testing.assert_allclose(sc2 / 5.0, np.array([0.8, 1.2, 1.6]) ** 2, atol=1e-12)

    def test_new_scenes_deterministic_and_enclosed(self):
        """S5-S7 build deterministically and render enclosed images without NaNs."""
        for mod in (s5, s6, s7):
            objs_a = mod.build_scene()
            objs_b = mod.build_scene()
            self.assertEqual(len(objs_a), len(objs_b))
            img1, _ = render_scene(mod, spp=2, seed=3)
            img2, _ = render_scene(mod, spp=2, seed=3)
            self.assertEqual(float(np.max(np.abs(img1 - img2))), 0.0)
            self.assertFalse(np.any(np.isnan(img1)))
            self.assertTrue(np.all(img1 >= 0.0))


class TestAdaptiveSampler(unittest.TestCase):
    def test_rule_metric_config_pair(self):
        """Rule and metric are paired so relative is never paired with RMSE."""
        self.assertEqual(get_rule_metric_pair("sigma_over_n")[:2], ("sigma_over_n", "rmse"))
        self.assertEqual(get_rule_metric_pair("se")[:2], ("se", "rmse"))
        self.assertEqual(get_rule_metric_pair("relative")[:2], ("relative", "rel_rmse"))

    def test_sigma_over_n_ranking_order(self):
        """sigma/n ranks proportionally to sigma/n (and gives ~2x samples for 2x sigma, vs ~4x for SE)."""
        sigma = np.array([1.0, 2.0, 4.0])
        mu = np.array([0.5, 0.5, 0.5])
        n = np.array([10.0, 10.0, 10.0])

        prio_sn = compute_priority(sigma, mu, n, rule="sigma_over_n")
        np.testing.assert_allclose(prio_sn, np.array([0.1, 0.2, 0.4]))
        self.assertTrue(prio_sn[2] > prio_sn[1] > prio_sn[0])

        # With n=[10, 20, 40], sigma/n is equalized (0.1), whereas SE is NOT
        n_prop = np.array([10.0, 20.0, 40.0])
        prio_sn_eq = compute_priority(sigma, mu, n_prop, rule="sigma_over_n")
        np.testing.assert_allclose(prio_sn_eq, np.array([0.1, 0.1, 0.1]))

        # Relative rule ranks by sigma / ((mu + eps) * n)
        prio_rel = compute_priority(sigma, np.array([0.1, 0.5, 0.5]), n, rule="relative", eps=0.02)
        self.assertGreater(prio_rel[0], prio_rel[1])

        # Allocation test: two regions with sigma=1 vs sigma=2 under oneshot AND legacy batch loop
        sig_map = np.ones((20, 20), dtype=np.float64)
        sig_map[10:, :] = 2.0
        mu_map = np.full((20, 20), 0.5, dtype=np.float64)
        for mode in ("oneshot", "batch"):
            n_sn = allocate_samples(
                sig_map, mu_map, final_budget=400 * 60, floor_spp=2,
                rule="sigma_over_n", alloc_mode=mode, batch_size=1,
            )
            n_se = allocate_samples(
                sig_map, mu_map, final_budget=400 * 60, floor_spp=2,
                rule="se", alloc_mode=mode, batch_size=1,
            )
            ratio_sn = n_sn[10:, :].mean() / n_sn[:10, :].mean()
            ratio_se = n_se[10:, :].mean() / n_se[:10, :].mean()
            self.assertAlmostEqual(ratio_sn, 2.0, delta=0.15)
            self.assertAlmostEqual(ratio_se, 4.0, delta=0.25)

    def test_oneshot_exact_budget_floor_and_flat_uniform(self):
        """One-shot allocation hits exact budget, respects floor, and allocates uniformly for flat sigma."""
        H, W = 30, 40
        P = H * W
        sig_flat = np.full((H, W), 0.75, dtype=np.float64)
        mu_flat = np.full((H, W), 0.4, dtype=np.float64)

        # Divisible remaining budget -> exact uniform allocation
        n_uni = allocate_samples(sig_flat, mu_flat, final_budget=50 * P, floor_spp=2, alloc_mode="oneshot")
        self.assertEqual(int(n_uni.sum()), 50 * P)
        self.assertTrue(np.all(n_uni == 50))

        # Non-divisible budget + floor enforcement -> exact sum and min >= floor
        n_rem = allocate_samples(sig_flat, mu_flat, final_budget=50 * P + 123, floor_spp=3, alloc_mode="oneshot", tie_seed=7)
        self.assertEqual(int(n_rem.sum()), 50 * P + 123)
        self.assertGreaterEqual(int(n_rem.min()), 3)
        self.assertLessEqual(int(n_rem.max()) - int(n_rem.min()), 1)

    def test_zero_variance_pixel_still_sampled(self):
        """A pixel with identical pilot samples (var_hat=0) still receives extra samples in a noisy neighborhood."""
        H, W = 20, 20
        n_pilot = 8
        S = np.full((H, W, 3), 0.5 * n_pilot, dtype=np.float64)
        S2 = np.full((H, W, 3), n_pilot * (0.25 + 1.0 * (n_pilot - 1) / n_pilot), dtype=np.float64)
        S[0, 0, :] = 0.5 * n_pilot
        S2[0, 0, :] = n_pilot * (0.5 ** 2)

        for smode in ("global", "3x3", "5x5"):
            var_tilde, sigma_tilde, mu_hat, s0, _, _ = shrunk_variance(
                S, S2, n_pilot=n_pilot, shrink_k=2.0, shrink_mode=smode
            )
            self.assertGreater(s0, 0.0)
            self.assertGreater(var_tilde[0, 0], 0.0)
            floor_spp = 2
            final_budget = H * W * 56
            n_final = allocate_samples(
                sigma_tilde, mu_hat,
                final_budget=final_budget,
                floor_spp=floor_spp,
                rule="sigma_over_n",
                alloc_mode="oneshot",
            )
            self.assertGreater(int(n_final[0, 0]), floor_spp)
            self.assertEqual(int(n_final.sum()), final_budget)

    def test_flat_region_next_to_noisy_region(self):
        """With local shrinkage, a flat (sky-like) interior gets the floor while a noisy region gets much more."""
        H, W = 40, 40
        n_pilot = 8
        S = np.full((H, W, 3), 0.0, dtype=np.float64)
        S2 = np.full((H, W, 3), 0.0, dtype=np.float64)
        # Bottom half is noisy (mean 0.5, var 1.0); top half is pure black sky (var=0)
        S[20:, :, :] = 0.5 * n_pilot
        S2[20:, :, :] = n_pilot * (0.25 + 1.0 * (n_pilot - 1) / n_pilot)

        _, sigma_tilde, mu_hat, _, _, _ = shrunk_variance(
            S, S2, n_pilot=n_pilot, shrink_k=2.0, shrink_mode="3x3"
        )
        floor_spp = 2
        final_budget = H * W * 56
        n_final = allocate_samples(
            sigma_tilde, mu_hat, final_budget=final_budget, floor_spp=floor_spp,
            rule="sigma_over_n", alloc_mode="oneshot",
        )
        # Interior sky rows (0..15) are >2 px away from boundary so they stay at exact floor
        self.assertTrue(np.all(n_final[:15, :] == floor_spp))
        self.assertGreater(float(n_final[25:, :].mean()), 10.0 * floor_spp)

    def test_no_row_structure_on_flat_noise_scene(self):
        """Spatially uniform-noise synthetic scene shows no significant row-to-row count variation."""
        rng = np.random.default_rng(12345)
        n_pilot = 8
        # Simulate independent identically distributed Bernoulli(p=0.5) radiance across all 300x400 pixels
        samples = rng.integers(0, 2, size=(HEIGHT, WIDTH, n_pilot)).astype(np.float64)
        S = np.repeat(samples.sum(axis=2, keepdims=True), 3, axis=2)
        S2 = np.repeat((samples ** 2).sum(axis=2, keepdims=True), 3, axis=2)

        _, sigma_tilde, mu_hat, _, _, _ = shrunk_variance(
            S, S2, n_pilot=n_pilot, shrink_k=2.0, shrink_mode="3x3"
        )
        for mode in ("oneshot", "batch"):
            n_final = allocate_samples(
                sigma_tilde, mu_hat,
                final_budget=56 * WIDTH * HEIGHT,
                floor_spp=2,
                rule="sigma_over_n",
                alloc_mode=mode,
                batch_size=16,
                batch_frac=0.25,
                tie_seed=7,
            )
            row_means = n_final.mean(axis=1)
            # With W=400 i.i.d. pixels per row, std of row_means should be small (< 2.5 spp) and no outlier bands
            self.assertLess(float(row_means.std()), 2.5)
            self.assertLess(float(row_means.max() - row_means.min()), 12.0)

    def test_pilot_and_final_buffers_independent(self):
        """Default path (pilot_reuse=False) returns purely the independent final buffer."""
        runner = SceneRunner(s1)
        img, n_tot, info = adaptive(
            s1, avg_spp=32, seed=2, rule="sigma_over_n",
            pilot_spp=8, shrink_k=2.0, shrink_mode="3x3", floor_spp=2,
            pilot_reuse=False, runner=runner, return_details=True,
        )
        self.assertNotEqual(info["pilot_seed"], info["final_seed"])
        S_final_check, _ = runner.render_counts(info["n_final"], info["final_seed"], balanced=True)
        img_check = (S_final_check / info["n_final"][..., None]).astype(np.float32)
        self.assertEqual(float(np.max(np.abs(img - img_check))), 0.0)
        self.assertGreater(float(np.max(np.abs(img - info["pilot_image"]))), 0.01)

        img_reuse, n_tot_reuse = adaptive(
            s1, avg_spp=32, seed=2, rule="sigma_over_n",
            pilot_spp=8, shrink_k=2.0, shrink_mode="3x3", floor_spp=2,
            pilot_reuse=True, runner=runner,
        )
        np.testing.assert_array_equal(n_tot, n_tot_reuse)
        self.assertGreater(float(np.max(np.abs(img_reuse - img))), 1e-4)

    def test_budget_never_exceeded(self):
        """Total rays (pilot + final) never exceed avg_spp * active_pixels across rules and budgets."""
        runner = SceneRunner(s1)
        P = WIDTH * HEIGHT
        for rule in ("sigma_over_n", "se", "relative"):
            for budget in (16, 32, 64):
                img, n_tot = adaptive(
                    s1, avg_spp=budget, seed=0, rule=rule,
                    pilot_spp=8, shrink_k=2.0, shrink_mode="3x3", floor_spp=2,
                    runner=runner,
                )
                self.assertEqual(int(n_tot.sum()), budget * P)
                self.assertGreaterEqual(int(n_tot.min()), 8 + 2)
                self.assertEqual(img.dtype, np.float32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
