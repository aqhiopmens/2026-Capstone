"""[탐색적] 입력 변형(prereg §13)과 길이 정의 변형(prereg §14 부록) 테스트. 기대값은 손으로 계산한 값."""

import unittest

import numpy as np

from src.track_b.variants import VARIANTS, clip_len, resegment, transform

RAW = np.zeros((1, 30), dtype=int)
RAW[0, :5] = [100, -1460, 200, -300, 50]  # C2S 100, S2C 1460, C2S 200, S2C 300, C2S 50


def row(values, n=30):
    out = np.zeros(n, dtype=int)
    out[:len(values)] = values
    return out.tolist()


class VariantTests(unittest.TestCase):
    def test_base_keeps_first_k_signed_lengths(self):
        self.assertEqual(transform(RAW, 3, "base")[0].tolist(), row([100, -1460, 200]))

    def test_a_masks_server_lengths_but_keeps_direction_and_order(self):
        self.assertEqual(transform(RAW, 4, "A")[0].tolist(), row([100, -1, 200, -1]))

    def test_b_keeps_only_client_packets_pulled_to_the_front(self):
        self.assertEqual(transform(RAW, 2, "B")[0].tolist(), row([100, 200]))
        self.assertEqual(transform(RAW, 10, "B")[0].tolist(), row([100, 200, 50]))

    def test_c_quantizes_to_64_byte_bins_rounding_up_and_keeping_sign(self):
        self.assertEqual(transform(RAW, 3, "C")[0].tolist(), row([2, -23, 4]))

    def test_ac_masks_then_quantizes(self):
        self.assertEqual(transform(RAW, 3, "AC")[0].tolist(), row([2, -1, 4]))

    def test_variants_listed(self):
        self.assertEqual(VARIANTS, ("base", "A", "B", "C", "AC"))


class LengthDefinitionTests(unittest.TestCase):
    def test_clip_caps_magnitude_and_keeps_sign(self):
        x = np.array([row([100, -3000, 1461, 0])])
        self.assertEqual(clip_len(x, 1460)[0].tolist(), row([100, -1460, 1460]))

    def test_resegment_splits_merged_segments_into_mss_sized_packets_in_order(self):
        # 3000 = 1460 + 1460 + 80, 방향 부호 유지, 뒤 패킷은 뒤로 밀린다
        x = np.array([row([100, -3000, 50])])
        self.assertEqual(resegment(x, 1460)[0].tolist(), row([100, -1460, -1460, -80, 50]))

    def test_resegment_truncates_to_30_packets_and_leaves_small_values_alone(self):
        x = np.array([row([-1460 * 40])])  # 40개 MSS로 쪼개지지만 앞 30개만
        self.assertEqual(resegment(x, 1460)[0].tolist(), [-1460] * 30)
        y = np.array([row([517, -1460, 64])])
        self.assertEqual(resegment(y, 1460)[0].tolist(), row([517, -1460, 64]))


if __name__ == "__main__":
    unittest.main()
