import tempfile
import unittest
from pathlib import Path

import numpy as np

from spine_bridge import (
    HEADS,
    POSITIONS,
    WIDTH,
    bf16_bits,
    dense_oracle,
    export_fixture,
    fixture_inputs,
    round_bf16,
    spine_step,
)


def assert_bf16_one_ulp(got, expected):
    np.testing.assert_array_equal(got, round_bf16(got))
    got_bits = bf16_bits(got).astype(np.int32)
    expected_bits = bf16_bits(expected).astype(np.int32)
    # This fixture has no outputs close to a signed-zero rounding boundary.
    np.testing.assert_array_less(np.abs(got_bits - expected_bits), 2)


class SpineBridgeTests(unittest.TestCase):
    def test_warm_and_cold_match_independent_dense_oracle(self):
        for recurrent in (False, True):
            with self.subTest(recurrent=recurrent):
                inputs = fixture_inputs()
                if not recurrent:
                    inputs["prev"] = None
                actual = spine_step(**inputs)
                golden = dense_oracle(**inputs)
                np.testing.assert_allclose(actual[0], golden[0], atol=2e-6, rtol=2e-6)
                assert_bf16_one_ulp(actual[1], golden[1])
                np.testing.assert_array_equal(actual[2][..., :WIDTH], inputs["en"][..., 4 * WIDTH:])
                assert_bf16_one_ulp(actual[2][..., WIDTH:], golden[2][..., WIDTH:])

    def test_prefix_attention_does_not_read_future_positions_or_requests(self):
        inputs = fixture_inputs()
        before = spine_step(**inputs)
        perturb = inputs["en"].copy()
        perturb[0, 4:, :2 * WIDTH] += np.float32(0.75)
        after = spine_step(**{**inputs, "en": perturb})
        for original, modified in zip(before, after):
            np.testing.assert_array_equal(original[0, :4], modified[0, :4])
            np.testing.assert_array_equal(original[1], modified[1])
            self.assertGreater(np.max(np.abs(original[0, 4:] - modified[0, 4:])), 0.01)

    def test_anchor_value_and_recurrence_have_known_answers(self):
        hn = np.zeros((1, POSITIONS, 3 * WIDTH), dtype=np.float32)
        en = np.zeros((1, POSITIONS, 4 * WIDTH), dtype=np.float32)
        en[:, 0, WIDTH:2 * WIDTH] = 2.0
        en[:, 0, 2 * WIDTH:3 * WIDTH] = 1.0
        alibi = np.zeros((HEADS, POSITIONS, POSITIONS), dtype=np.float32)
        bias = np.zeros(WIDTH, dtype=np.float32)
        prev = np.full((1, POSITIONS, WIDTH), 2.0, dtype=np.float32)

        cold = spine_step(hn, en, alibi, bias, bias, steer=False)
        warm = spine_step(hn, en, alibi, bias, bias, prev, steer=False)
        np.testing.assert_array_equal(cold[0][:, 0], np.float32(1.5))
        np.testing.assert_array_equal(warm[0][:, 0], np.float32(2.5))
        np.testing.assert_array_equal(warm[1][:, 0], np.float32(2.5))
        self.assertIsNone(warm[2])
        with self.assertRaisesRegex(ValueError, "projected embedding latent"):
            spine_step(hn, en, alibi, bias, bias)

    def test_rounding_at_bfloat16_halfway_uses_even_lsb(self):
        values = np.asarray([1.00390625, 1.01171875, -1.00390625], dtype=np.float32)
        expected = np.asarray([1.0, 1.015625, -1.0], dtype=np.float32)
        np.testing.assert_array_equal(round_bf16(values), expected)

    def test_export_is_little_endian_and_replays_both_hops(self):
        with tempfile.TemporaryDirectory() as directory:
            for recurrent in (False, True):
                output = Path(directory) / "spine-golden.bin"
                export_fixture(output, recurrent=recurrent)
                with output.open("rb") as file:
                    b, stride, has_prev, has_steer = np.fromfile(file, "<u4", 4)
                    self.assertEqual((b, stride, has_prev, has_steer), (2, 2560, recurrent, 1))
                    slots = b * POSITIONS
                    np.fromfile(file, "<u2", slots * (3 * WIDTH + stride))
                    if has_prev:
                        np.fromfile(file, "<f4", slots * WIDTH)
                    np.fromfile(file, "<f4", HEADS * POSITIONS ** 2 + 2 * WIDTH)
                    expected_u_next = np.fromfile(file, "<f4", slots * WIDTH)
                    expected_u_mod = np.fromfile(file, "<u2", slots * WIDTH)
                    expected_steer = np.fromfile(file, "<u2", slots * 2 * WIDTH)
                    self.assertEqual(file.read(1), b"")
                inputs = fixture_inputs()
                if not recurrent:
                    inputs["prev"] = None
                actual = spine_step(**inputs)
                np.testing.assert_allclose(actual[0].ravel(), expected_u_next, rtol=2e-6, atol=2e-6)
                self.assertEqual(expected_u_mod.size, actual[1].size)
                self.assertEqual(expected_steer.size, actual[2].size)
                np.testing.assert_array_less(np.abs(bf16_bits(actual[1]).ravel().astype(int) - expected_u_mod), 2)
                np.testing.assert_array_less(np.abs(bf16_bits(actual[2]).ravel().astype(int) - expected_steer), 2)


if __name__ == "__main__":
    unittest.main()
