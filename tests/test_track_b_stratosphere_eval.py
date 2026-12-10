"""[탐색적, prereg §16] Stratosphere C&C 평가의 분할·모집단·입력 함수 테스트. 기대값은 손으로 계산한 값."""

import unittest

import numpy as np
import pandas as pd

from src.track_b.stratosphere_eval import assign, balanced_error, capture_id, has_server_payload, prepare, sample_cap, unseen_mask


def row(values, n=30):
    out = np.zeros(n, dtype=int)
    out[:len(values)] = values
    return out


class AssignTests(unittest.TestCase):
    def test_capture_id_shortens_malware_and_normal_directory_names(self):
        self.assertEqual(capture_id("CTU-Malware-Capture-Botnet-261-2/2017-06-07_win12.pcap"), "B261-2")
        self.assertEqual(capture_id("CTU-Normal-21/2017-05-02_kali-normal.classic.pcap"), "N21")
        self.assertEqual(capture_id("Botnet-153-1/2016-02-12-capture_win4.pcap"), "B153-1")

    def test_assign_follows_the_prereg_split_table(self):
        self.assertEqual(assign("B261-2"), ("train", "c2"))
        self.assertEqual(assign("B260-1"), ("train", "c2"))
        self.assertEqual(assign("B238-1"), ("test", "c2"))
        self.assertEqual(assign("B346-1"), ("test", "c2"))
        self.assertEqual(assign("N14"), ("train", "benign"))
        self.assertEqual(assign("N20"), ("test", "benign"))
        self.assertEqual(assign("N18"), ("control", "benign"))
        self.assertEqual(assign("B153-1"), ("control", "c2"))
        for cap in ("B277-1", "B323-1", "B245-1", "B113-1", "B218-1", "B259-1"):
            self.assertEqual(assign(cap)[0], "excluded")


class InputTests(unittest.TestCase):
    def test_has_server_payload_looks_only_at_the_first_k_values(self):
        seq = np.array([row([517, -1400, 100]), row([517]), row([517, 300, 200, -50])])
        self.assertEqual(has_server_payload(seq, 10).tolist(), [True, False, True])
        self.assertEqual(has_server_payload(seq, 3).tolist(), [True, False, False])  # 세 번째 행의 -50은 k=3 밖

    def test_prepare_merges_same_direction_runs_and_zeroes_the_first_value(self):
        seq = np.array([row([517, -1448, -1448, -801, 80])])
        # burst: [517, -3697, 80] → 첫 값 제외: [0, -3697, 80]
        self.assertEqual(prepare(seq, 10)[0].tolist(), row([0, -3697, 80]).tolist())


class UnseenTests(unittest.TestCase):
    def test_unseen_needs_both_a_new_vector_and_a_server_ip_not_used_by_training_c2(self):
        train_x = np.array(row([0, -2000, 80]))[None, :]
        train_c2_ips = {"1.1.1.1"}
        test_x = np.array([row([0, -2000, 80]), row([0, -2100, 80]), row([0, -2100, 80]), row([0, -2000, 80])])
        test_ip = np.array(["9.9.9.9", "9.9.9.9", "1.1.1.1", "1.1.1.1"])
        # 벡터 새것 & IP 새것인 것만: 둘째만
        self.assertEqual(unseen_mask(test_x, test_ip, train_x, train_c2_ips).tolist(), [False, True, False, False])


class SampleMetricTests(unittest.TestCase):
    def test_sample_cap_caps_each_capture_and_is_deterministic(self):
        df = pd.DataFrame(dict(cap=["a"] * 10 + ["b"] * 2, i=range(12)))
        a, b = sample_cap(df, 3, seed=0), sample_cap(df, 3, seed=0)
        self.assertEqual(a.groupby("cap").size().to_dict(), {"a": 3, "b": 2})
        self.assertEqual(a.i.tolist(), b.i.tolist())

    def test_balanced_error_is_one_minus_mean_of_recall_and_specificity(self):
        y = np.array([1, 1, 1, 1, 0, 0])
        p = np.array([1, 1, 0, 0, 0, 1])   # 재현율 2/4, 특이도 1/2 → 균형 정확도 0.5 → 오류 0.5
        self.assertAlmostEqual(balanced_error(y, p), 0.5)


if __name__ == "__main__":
    unittest.main()
