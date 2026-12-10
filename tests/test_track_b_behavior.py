"""[prereg §21] 행동·모양 입력 테스트. 기대값은 손으로 계산한 값."""

import math
import unittest

import numpy as np
import pandas as pd

from src.track_b.behavior import client_features, log_shape, w2_features, window_features


def row(values, n=30):
    out = np.zeros(n, dtype=int)
    out[:len(values)] = values
    return out


class ShapeTests(unittest.TestCase):
    def test_log_shape_keeps_sign_and_power_of_two_bucket_and_cuts_after_k(self):
        x = np.array([row([517, -2896, -1439, 64, 0])])
        # 517→ceil(log2 518)=10, 2896→ceil(log2 2897)=12, 1439→11, 64→ceil(log2 65)=7
        self.assertEqual(log_shape(x, 3)[0].tolist(), row([10, -12, -11]).tolist())

    def test_close_lengths_in_the_same_bucket_become_equal(self):
        a, b = np.array([row([-1439])]), np.array([row([-1200])])
        self.assertEqual(log_shape(a, 10).tolist(), log_shape(b, 10).tolist())


def flows(rows):
    df = pd.DataFrame(rows, columns=["pcap", "client_ip", "server_ip", "start_ts", "s0", "s1"])
    seq = np.zeros((len(df), 30), dtype=int)
    seq[:, 0], seq[:, 1] = df.s0, df.s1
    for i in range(30):
        df[f"seq_{i}"] = seq[:, i]
    return df


class WindowTests(unittest.TestCase):
    def test_counts_use_only_earlier_connections_inside_60_seconds_of_the_same_pcap(self):
        df = flows([("p", "c", "s", 0.0, 517, -1400), ("p", "c", "s", 10.0, 517, -1400), ("p", "c", "t", 20.0, 300, -50),
                    ("p", "c", "s", 100.0, 517, -1400), ("q", "c", "s", 15.0, 517, -1400)])
        w = window_features(df)
        # 행 1(10초): 앞선 같은 쌍 1개(0초), 같은 클라이언트 1개, 서버 1개, 간격 없음(이전 1개뿐) → 중앙값 −1, 모양 같은 비율 1/1
        self.assertAlmostEqual(w.pair_n[1], math.log1p(1))
        self.assertAlmostEqual(w.client_n[1], math.log1p(1))
        self.assertAlmostEqual(w.client_servers[1], math.log1p(1))
        self.assertEqual(w.pair_gap[1], -1)
        self.assertAlmostEqual(w.pair_same_shape[1], 1.0)
        # 행 2(20초, 서버 t): 같은 쌍 0, 같은 클라이언트 2(0·10초), 서버 1(s) → log1p(1), 모양 비율 −1
        self.assertAlmostEqual(w.pair_n[2], 0.0)
        self.assertAlmostEqual(w.client_n[2], math.log1p(2))
        self.assertAlmostEqual(w.client_servers[2], math.log1p(1))
        self.assertEqual(w.pair_same_shape[2], -1)
        # 행 3(100초): 60초 안에 앞선 연결 없음(0·10·20초는 범위 밖)
        self.assertAlmostEqual(w.pair_n[3], 0.0)
        self.assertAlmostEqual(w.client_n[3], 0.0)
        # 행 4(다른 pcap q): p의 연결을 세지 않음
        self.assertAlmostEqual(w.pair_n[4], 0.0)

    def test_pair_gap_is_median_of_gaps_between_earlier_starts(self):
        df = flows([("p", "c", "s", t, 517, -1400) for t in (0.0, 1.0, 3.0, 6.0)])
        w = window_features(df)
        # 행 3(6초): 앞선 시작 0,1,3 → 간격 1,2 → 중앙값 1.5
        self.assertAlmostEqual(w.pair_gap[3], math.log1p(1.5))

    def test_same_shape_ratio_compares_first_five_log_shape_values(self):
        df = flows([("p", "c", "s", 0.0, 517, -1400), ("p", "c", "s", 1.0, 517, -1200), ("p", "c", "s", 2.0, 517, -300)])
        w = window_features(df)
        # 행 2: 모양 [10,-9]; 앞선 [10,-11],[10,-11] → 같은 것 0/2
        self.assertAlmostEqual(w.pair_same_shape[2], 0.0)
        # 행 1: -1200과 -1400은 같은 구간 → 1/1
        self.assertAlmostEqual(w.pair_same_shape[1], 1.0)


class W2Tests(unittest.TestCase):
    def test_gap_cv_share_and_rank(self):
        df = flows([("p", "c", "s", t, 517, -1400) for t in (0.0, 1.0, 3.0, 6.0)] + [("p", "c", "u", 6.5, 300, -50)])
        w = window_features(df)
        w2 = w2_features(df, w)
        # 행 3(6초): 간격 1,2 → 평균 1.5, 표준편차 0.5 → CV 1/3
        self.assertAlmostEqual(w2.pair_gap_cv[3], 1 / 3)
        self.assertEqual(w2.pair_gap_cv[1], -1)            # 간격 2개 미만
        # 행 4(6.5초, 서버 u): 같은 쌍 0, 같은 클라이언트 4 → share 0
        self.assertAlmostEqual(w2.pair_share[4], 0.0)
        # 행 3: 같은 쌍 3, 같은 클라이언트 3 → share 1
        self.assertAlmostEqual(w2.pair_share[3], 1.0)
        self.assertEqual(w2.pair_share[0], -1)             # 앞선 연결 없음
        # pair_n 순위: 행 0과 4는 0(공동 최하), 행 3이 최상 → 1.0
        self.assertAlmostEqual(w2.pair_rank[3], 1.0)


class ClientTests(unittest.TestCase):
    def test_client_level_repetition_diversity_share_and_cv(self):
        # 클라이언트 a: 같은 벡터 3개(서버 s), 다른 벡터 1개(서버 t) / 클라이언트 b: 1개
        df = flows([("p", "a", "s", 0.0, 517, -100), ("p", "a", "s", 1.0, 517, -100), ("p", "a", "s", 2.0, 517, -100),
                    ("p", "a", "t", 3.0, 300, -300), ("p", "b", "s", 4.0, 517, -100)])
        c = client_features(df)
        self.assertAlmostEqual(c.c_dup[0], 3 / 4)
        self.assertAlmostEqual(c.c_dup[3], 1 / 4)
        self.assertAlmostEqual(c.c_div[0], 2 / 4)
        self.assertAlmostEqual(c.c_share[0], 3 / 4)
        self.assertAlmostEqual(c.c_share[3], 1 / 4)
        # 서버 쪽 바이트 100,100,100,300 → 평균 150, 표준편차 sqrt(7500)=86.60 → CV 0.5774
        self.assertAlmostEqual(c.c_resp_cv[0], (7500 ** 0.5) / 150)
        self.assertEqual(c.c_resp_cv[4], -1)               # 연결 1개
        self.assertAlmostEqual(c.c_rank[0], 1.0)          # a의 연결 수가 pcap에서 가장 많음


if __name__ == "__main__":
    unittest.main()
