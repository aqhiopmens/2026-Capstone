"""[prereg §18] 후보 입력 변환 테스트. 기대값은 손으로 계산한 값."""

import unittest

import numpy as np

from src.track_b.robust_inputs import CANDIDATES, augment, make_input


def row(values, n=30):
    out = np.zeros(n, dtype=int)
    out[:len(values)] = values
    return out


RAW = np.array([row([517, -2856, 126, -300, 80, 90]), row([-1400, 300, -50, 200])])


class MakeInputTests(unittest.TestCase):
    def test_base_and_aug_keep_only_the_first_k_observed_values(self):
        self.assertEqual(make_input(RAW, 3, "base")[0].tolist(), row([517, -2856, 126]).tolist())
        self.assertEqual(make_input(RAW, 3, "AUG")[0].tolist(), row([517, -2856, 126]).tolist())

    def test_b_zeroes_server_values_inside_the_first_k_without_pulling_later_client_packets(self):
        # k=3: [517,-2856,126] → [517,0,126]. 뒤의 80·90을 당겨 오지 않는다(§13의 B와 다름)
        self.assertEqual(make_input(RAW, 3, "B")[0].tolist(), row([517, 0, 126]).tolist())

    def test_hm_zeroes_the_first_client_value_found_by_direction(self):
        self.assertEqual(make_input(RAW, 3, "HM")[0].tolist(), row([0, -2856, 126]).tolist())
        # 첫 값이 서버 방향이면 그 뒤 첫 + 값을 가린다
        self.assertEqual(make_input(RAW, 3, "HM")[1].tolist(), row([-1400, 0, -50]).tolist())
        self.assertEqual(make_input(RAW, 3, "AUG+HM")[1].tolist(), row([-1400, 0, -50]).tolist())

    def test_b_plus_hm_does_both(self):
        self.assertEqual(make_input(RAW, 4, "B+HM")[0].tolist(), row([0, 0, 126, 0]).tolist())

    def test_hm_ignores_client_values_after_k(self):
        x = np.array([row([-100, -200, 300])])
        self.assertEqual(make_input(x, 2, "HM")[0].tolist(), row([-100, -200]).tolist())

    def test_all_candidates_are_known(self):
        self.assertEqual(CANDIDATES, ("base", "B", "HM", "AUG", "AUG+HM", "B+HM"))
        with self.assertRaises(ValueError):
            make_input(RAW, 3, "X")


class AugmentTests(unittest.TestCase):
    def test_augment_appends_resegmented_copies_with_the_same_labels(self):
        x, y = augment(RAW, np.array(["a", "b"]), (1448, 1460))
        self.assertEqual(x.shape, (6, 30))
        self.assertEqual(y.tolist(), ["a", "b", "a", "b", "a", "b"])
        # 1448: -2856 → -1448, -1408
        self.assertEqual(x[2][:4].tolist(), [517, -1448, -1408, 126])
        # 1460: -2856 → -1460, -1396
        self.assertEqual(x[4][:4].tolist(), [517, -1460, -1396, 126])
        self.assertEqual(x[0].tolist(), RAW[0].tolist())


if __name__ == "__main__":
    unittest.main()
