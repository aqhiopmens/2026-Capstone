"""[탐색적] CESNET HTTPS brute-force를 HIKARI 입력 형식으로 바꾸는 함수 테스트. 기대값은 손으로 계산한 값."""

import unittest

import numpy as np
import pandas as pd

from src.track_b.cesnet_pool import burst, keep_row, parse_ppi, sample_rows, split_of, to_seq


def row(values, n=30):
    out = np.zeros(n, dtype=int)
    out[:len(values)] = values
    return out.tolist()


class ParseTests(unittest.TestCase):
    def test_parse_ppi_reads_pipe_separated_brackets_and_handles_empty(self):
        self.assertEqual(parse_ppi("[1|-1|1]"), [1, -1, 1])
        self.assertEqual(parse_ppi("[1460]"), [1460])
        self.assertEqual(parse_ppi("[]"), [])
        self.assertEqual(parse_ppi(float("nan")), [])

    def test_to_seq_multiplies_direction_by_length_keeps_first_30_and_zero_pads(self):
        self.assertEqual(to_seq([1, -1, 1], [517, 1460, 100]).tolist(), row([517, -1460, 100]))
        long = to_seq([1] * 40, list(range(100, 140)))
        self.assertEqual(len(long), 30)
        self.assertEqual(long[29], 129)


class BurstTests(unittest.TestCase):
    def test_burst_merges_same_direction_runs_inside_the_first_k_packets(self):
        seq = np.array(row([517, -1448, -1448, -801, 80, -300]))
        self.assertEqual(burst(seq[None, :], 6)[0].tolist(), row([517, -3697, 80, -300]))   # 1448+1448+801=3697
        self.assertEqual(burst(seq[None, :], 3)[0].tolist(), row([517, -2896]))              # k=3이면 앞 3개만 합침

    def test_burst_caps_magnitude_at_8000_and_keeps_sign(self):
        seq = np.array(row([100, -5000, -5000]))
        self.assertEqual(burst(seq[None, :], 3)[0].tolist(), row([100, -8000]))

    def test_burst_makes_different_segmentations_of_the_same_exchange_identical(self):
        a = np.array(row([517, -1448, -1448, -801, 80]))
        b = np.array(row([517, -2896, -801, 80]))
        c = np.array(row([517, -1448, -801, -1448, 80]))
        got = [burst(x[None, :], 5)[0].tolist() for x in (a, b, c)]
        self.assertEqual(got[0], got[1])
        self.assertEqual(got[0], got[2])


class FilterSplitSampleTests(unittest.TestCase):
    def test_keep_row_needs_client_first_at_least_100_bytes_and_both_directions(self):
        self.assertTrue(keep_row([1, -1], [517, 1460]))
        self.assertFalse(keep_row([-1, 1], [1460, 517]))   # 첫 payload가 서버→클라이언트(이어진 행)
        self.assertFalse(keep_row([1, -1], [50, 1460]))    # 첫 payload 100바이트 미만
        self.assertFalse(keep_row([1, 1, 1], [517, 200, 300]))  # 단방향

    def test_split_assigns_attack_apps_and_backbone_captures_to_train_or_test(self):
        self.assertEqual(split_of("mediawiki_patator"), "test")
        self.assertEqual(split_of("grafana_hydra"), "test")
        self.assertEqual(split_of("joomla_patator"), "test")
        self.assertEqual(split_of("redmine_patator"), "test")
        self.assertEqual(split_of("wordpress_hydra"), "train")
        self.assertEqual(split_of("apache-basic_ncrack"), "train")
        self.assertEqual(split_of("backbone_capture_6"), "test")
        self.assertEqual(split_of("backbone_capture_7"), "test")
        self.assertEqual(split_of("backbone_capture_3"), "train")

    def test_sample_rows_caps_per_scenario_and_is_deterministic(self):
        df = pd.concat([pd.DataFrame(dict(SCENARIO="wordpress_hydra", CLASS=1, i=range(500))),
                        pd.DataFrame(dict(SCENARIO="backbone_capture_0", CLASS=0, i=range(3000))),
                        pd.DataFrame(dict(SCENARIO="backbone_capture_2", CLASS=0, i=range(50)))], ignore_index=True)
        a = sample_rows(df, attack_cap=300, benign_cap=2000, seed=0)
        b = sample_rows(df, attack_cap=300, benign_cap=2000, seed=0)
        self.assertEqual(a.groupby("SCENARIO").size().to_dict(), {"wordpress_hydra": 300, "backbone_capture_0": 2000, "backbone_capture_2": 50})
        self.assertEqual(a.i.tolist(), b.i.tolist())


if __name__ == "__main__":
    unittest.main()
