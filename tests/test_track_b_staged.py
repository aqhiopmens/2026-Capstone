"""단계적 판정(staged) 경계 테스트. 합성 입력, 기대값은 손으로 계산한 값(prereg §1 규칙)."""

import unittest

import numpy as np
import pandas as pd

from src.track_b.staged import DECIDED, HOLD_CONF, HOLD_INPUT, LABELS, decide


def probs(*rows):
    return np.array(rows, dtype=float)


class DecideTests(unittest.TestCase):
    def test_labels_follow_sklearn_classes_order(self):
        # 확률 열 순서는 RF classes_ 사전순. 표시 순서(CLASSES)와 다르다.
        self.assertEqual(LABELS, ("benign", "bruteforce_https", "bruteforce_xml", "probing"))

    def test_confirms_at_first_stage_reaching_tau_including_benign(self):
        # 연결 4개, 단계 (5, 10), τ=0.8
        proba = np.stack([
            probs([0.9, 0.1, 0, 0], [0.9, 0.1, 0, 0]),      # A: k=5에서 정상 확정(정상 확정도 확정)
            probs([0.4, 0.6, 0, 0], [0.1, 0.85, 0.05, 0]),  # B: k=5 미만 → k=10에서 HTTPS 확정
            probs([0.5, 0.5, 0, 0], [0.6, 0.4, 0, 0]),      # C: 끝까지 미만 → 확신 부족
            probs([0.5, 0.5, 0, 0], [0.5, 0.5, 0, 0]),      # D: payload 7, 종료 근거 없음 → 입력 부족
        ])
        payload = np.array([12, 12, 12, 7])
        ended = np.zeros(4, dtype=bool)
        midstream = np.zeros(4, dtype=bool)

        dec = decide(proba, payload, ended, midstream, stages=(5, 10), tau=0.8)

        self.assertEqual(list(dec.status), [DECIDED, DECIDED, HOLD_CONF, HOLD_INPUT])
        self.assertEqual(list(dec.stage_k), [5, 10, 10, 10])
        self.assertEqual(list(dec.predicted), ["benign", "bruteforce_https", "", ""])


    def test_padded_stage_is_final_midstream_holds_and_tau_boundary_is_inclusive(self):
        low, high = [0.5, 0.5, 0, 0], [0.9, 0.1, 0, 0]
        proba = np.stack([
            probs(low, high),                  # E: payload 7, 종료 근거 있음 → k=10 padded 판정
            probs(low, high),                  # F: payload 3, 종료 근거 있음 → k=5가 padded 마지막 단계, 미만이라 확신 부족
            probs(high, high),                 # G: midstream → 입력 부족
            probs([0.95, 0.05, 0, 0], high),   # H: conf 0.95는 부동소수로 τ=0.95와 경계(>= 포함)
        ])
        dec = decide(proba, np.array([7, 3, 12, 12]), np.array([True, True, False, False]),
                     np.array([False, False, True, False]), stages=(5, 10), tau=0.95 - 0.0)
        # E는 k=5에서 0.5 < τ → k=10에서 0.9 < 0.95 → padded 마지막 단계이므로 확신 부족
        self.assertEqual(list(dec.status), [HOLD_CONF, HOLD_CONF, HOLD_INPUT, DECIDED])
        self.assertEqual(list(dec.stage_k), [10, 5, 5, 5])
        self.assertEqual(list(dec.padded), [True, True, False, False])

        dec = decide(proba[:1], np.array([7]), np.array([True]), np.array([False]), stages=(5, 10), tau=0.9)
        self.assertEqual((dec.status[0], dec.stage_k[0], dec.predicted[0], bool(dec.padded[0])), (DECIDED, 10, "benign", True))


class DecideContinuousTests(unittest.TestCase):
    def test_attack_alerts_at_first_crossing_but_benign_waits_for_the_last_check(self):
        from src.track_b.staged import decide_continuous

        # K=3 시점, τ=0.7, payload 5개(≥K), 종료 근거 없음. LABELS 순서 [benign, https, xml, probing]
        proba = np.stack([
            probs([0.95, 0.05, 0, 0], [0.95, 0.05, 0, 0], [0.95, 0.05, 0, 0]),  # A: 정상은 k=1에서 높아도 마지막(k=3)에서만 확정
            probs([0.6, 0.4, 0, 0], [0.3, 0.7, 0, 0], [0.3, 0.7, 0, 0]),        # B: k=2에서 공격 0.7(경계 포함) → 즉시 경보
        ])
        dec = decide_continuous(proba, np.array([5, 5]), np.zeros(2, bool), np.zeros(2, bool), tau=0.7)

        self.assertEqual(list(dec.status), [DECIDED, DECIDED])
        self.assertEqual(list(dec.stage_k), [3, 2])
        self.assertEqual(list(dec.predicted), ["benign", "bruteforce_https"])
        self.assertEqual(list(dec.padded), [False, False])


    def test_short_connections_pad_only_with_end_evidence_and_midstream_never_scores(self):
        from src.track_b.staged import decide_continuous

        low, benign, attack = [0.5, 0.5, 0, 0], [0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0]
        proba = np.stack([
            probs(low, low, attack, benign),   # E: payload 2, 종료 근거 있음. k=3 열의 공격 0.9는 입력이 없는 열이라 무시 → 패딩한 k=4에서 정상 확정
            probs(low, low, low, attack),      # F: payload 2, 종료 근거 있음. 패딩한 마지막 확인에서도 공격 경보가 먼저
            probs(low, low, low, low),         # G: payload 2, 종료 근거 없음, 경보 없음 → 입력 부족 보류
            probs(low, attack, low, low),      # H: payload 2, 종료 근거 없음이어도 k=2에서 이미 난 경보는 유지
            probs(attack, attack, attack, attack),  # I: midstream → 점수를 내지 않음
            probs(low, low, low, low),         # J: payload 2, 종료 근거 있음, 마지막 확인에서 둘 다 미충족 → 확신 부족 보류
        ])
        payload = np.array([2, 2, 2, 2, 12, 2])
        ended = np.array([True, True, False, False, False, True])
        midstream = np.array([False, False, False, False, True, False])

        dec = decide_continuous(proba, payload, ended, midstream, tau=0.8)

        self.assertEqual(list(dec.status), [DECIDED, DECIDED, HOLD_INPUT, DECIDED, HOLD_INPUT, HOLD_CONF])
        self.assertEqual(list(dec.stage_k)[:2] + [dec.stage_k[3]], [4, 4, 2])
        self.assertEqual(list(dec.predicted), ["benign", "bruteforce_https", "", "bruteforce_https", "", ""])
        self.assertEqual(list(dec.padded), [True, True, False, False, False, True])

    def test_tie_at_tau_half_goes_to_attack(self):
        from src.track_b.staged import decide_continuous

        proba = probs([0.5, 0.5, 0, 0])[None, :, :]  # 정상 0.5, HTTPS 0.5 동률, K=1
        dec = decide_continuous(proba, np.array([3]), np.zeros(1, bool), np.zeros(1, bool), tau=0.5)
        self.assertEqual((dec.status[0], dec.predicted[0], dec.stage_k[0]), (DECIDED, "bruteforce_https", 1))


class DecideTiersTests(unittest.TestCase):
    def test_four_tiers_attack_suspect_normal_hold_with_highest_tier_winning(self):
        from src.track_b.staged import ATTACK, HOLD, NORMAL, SUSPECT, decide_tiers

        lo, mid, hi, benign = [0.7, 0.3, 0, 0], [0.4, 0.6, 0, 0], [0.05, 0.95, 0, 0], [0.8, 0.2, 0, 0]
        weak = [0.5, 0.2, 0, 0]
        proba = np.stack([
            probs(lo, hi, lo),        # A: k=2에서 공격 0.95 ≥ 0.86 → 공격
            probs(lo, mid, benign),   # B: k=2에서 공격 0.6(의심), 마지막에 정상 0.8이어도 의심이 이긴다
            probs(lo, lo, benign),    # C: 의심 없음, 마지막 정상 0.8 ≥ 0.72 → 정상
            probs(lo, lo, weak),      # D: 공격 낮고 정상 0.5 < 0.72 → 보류(확신 부족)
            probs(lo, lo, lo),        # E: payload 2, 종료 근거 없음 → 보류(입력 부족)
            probs(lo, mid, lo),       # F: payload 2, 종료 근거 없음이어도 k=2의 의심은 유지
            probs(hi, hi, hi),        # G: midstream → 점수 안 냄, 보류(입력 부족)
        ])
        payload = np.array([5, 5, 5, 5, 2, 2, 9])
        ended = np.zeros(7, bool)
        midstream = np.array([False] * 6 + [True])

        dec = decide_tiers(proba, payload, ended, midstream, tau_attack=0.86, tau_suspect=0.5, tau_benign=0.72)

        self.assertEqual(list(dec.status), [ATTACK, SUSPECT, NORMAL, HOLD, HOLD, SUSPECT, HOLD])
        self.assertEqual(list(dec.reason), ["", "", "", "confidence", "input", "", "input"])
        self.assertEqual(list(dec.stage_k)[:2], [2, 2])
        self.assertEqual((dec.predicted[0], dec.predicted[1], dec.predicted[2], dec.predicted[3]), ("bruteforce_https", "bruteforce_https", "benign", ""))


class TauBenignTests(unittest.TestCase):
    def test_lower_benign_threshold_only_turns_holds_into_normal_and_never_changes_alerts(self):
        from src.track_b.staged import decide_continuous

        proba = np.stack([
            probs([0.7, 0.3, 0, 0], [0.7, 0.3, 0, 0], [0.7, 0.3, 0, 0]),    # A: 정상 0.7, 공격 경보 없음
            probs([0.4, 0.6, 0, 0], [0.04, 0.96, 0, 0], [0.04, 0.96, 0, 0]),  # B: k=2에서 공격 0.96 경보
        ])
        args = (proba, np.array([5, 5]), np.zeros(2, bool), np.zeros(2, bool))

        same = decide_continuous(*args, tau=0.9)                       # 공통 τ=0.9: A는 정상 0.7 < 0.9라 확신 부족 보류
        low = decide_continuous(*args, tau=0.9, tau_benign=0.6)        # 정상 확정 문턱만 0.6
        self.assertEqual(list(same.status), [HOLD_CONF, DECIDED])
        self.assertEqual(list(low.status), [DECIDED, DECIDED])
        self.assertEqual(low.predicted[0], "benign")
        self.assertEqual((low.predicted[1], low.stage_k[1]), (same.predicted[1], same.stage_k[1]))  # 경보는 그대로


class KStartTests(unittest.TestCase):
    def test_k_start_ignores_alerts_before_the_first_allowed_check(self):
        from src.track_b.staged import decide_continuous

        low, attack = [0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0]
        proba = probs(low, attack, low, attack, low)[None, :, :]  # K=5: k=2와 k=4에서 공격 0.9
        args = (proba, np.array([8]), np.zeros(1, bool), np.zeros(1, bool))

        self.assertEqual(decide_continuous(*args, tau=0.8).stage_k[0], 2)               # 기본: k=1부터
        self.assertEqual(decide_continuous(*args, tau=0.8, k_start=4).stage_k[0], 4)    # 대체 규칙 k=4..: k=2 경보는 무시


def seed_row(**over):
    row = dict(common=100, benign_n=100, attack_n=200, det_cont=200, det_fixed=200, type_cont=200, type_fixed=200,
               fp_cont=0, fp_fixed=0, median_diff=-0.5, cum_cont=(0, 150, 200), cum_fixed=(0, 100, 200))
    row.update(over)
    return row


class JudgeCaptureTests(unittest.TestCase):
    def judge(self, **over):
        from src.track_b.staged import judge_capture

        return judge_capture([seed_row(**over)] * 3)

    def test_helped_when_not_worse_and_earlier_with_cumulative_detection_at_least_fixed(self):
        from src.track_b.staged import HELPED

        self.assertEqual(self.judge(), HELPED)

    def test_recall_drop_over_one_point_is_worse_and_exactly_one_point_is_not(self):
        from src.track_b.staged import HELPED, WORSE

        self.assertEqual(self.judge(det_cont=197), WORSE)     # 3건 = 1.5%p 하락(분모 200)
        self.assertEqual(self.judge(det_cont=198, type_cont=198), HELPED)  # 2건 = 정확히 1.0%p는 허용(정수 비교)
        self.assertEqual(self.judge(type_cont=196), WORSE)    # 유형까지 맞힌 재현율도 본다

    def test_too_few_common_detections_or_benign_is_undetermined_but_recall_drop_still_worse(self):
        from src.track_b.staged import UNDETERMINED, WORSE

        self.assertEqual(self.judge(common=29), UNDETERMINED)
        self.assertEqual(self.judge(benign_n=29), UNDETERMINED)
        self.assertEqual(self.judge(common=29, det_cont=190), WORSE)  # 재현율 하락은 표본 수와 무관하게 안 됨

    def test_false_alarm_above_baseline_is_worse_and_slow_or_lower_cumulative_is_no_difference(self):
        from src.track_b.staged import NO_DIFF, WORSE

        self.assertEqual(self.judge(fp_cont=1), WORSE)
        self.assertEqual(self.judge(median_diff=0.0), NO_DIFF)                 # 중앙값 < 0이 아님
        self.assertEqual(self.judge(cum_cont=(0, 90, 200)), NO_DIFF)           # 10패킷 지점 누적 탐지율이 고정 k=10보다 낮음

    def test_every_seed_must_satisfy_the_helped_condition(self):
        from src.track_b.staged import HELPED, NO_DIFF, judge_capture

        rows = [seed_row(), seed_row(), seed_row(median_diff=0.1)]
        self.assertEqual(judge_capture(rows), NO_DIFF)
        self.assertEqual(judge_capture([seed_row()] * 3), HELPED)


class OverallJudgmentTests(unittest.TestCase):
    def test_overall_follows_prereg_rule(self):
        from src.track_b.staged import HELPED, NO_DIFF, UNDETERMINED, WORSE, overall_judgment

        self.assertEqual(overall_judgment([HELPED, NO_DIFF, UNDETERMINED]), "helped")
        self.assertEqual(overall_judgment([HELPED, WORSE]), "not_helpful")     # 안 됨이 하나라도 있으면 도움 됨 아님
        self.assertEqual(overall_judgment([UNDETERMINED, UNDETERMINED]), "undetermined")
        self.assertEqual(overall_judgment([NO_DIFF, UNDETERMINED]), "not_helpful")


class ContinuousTimeTests(unittest.TestCase):
    def test_first_alert_time_is_the_kth_payload_arrival(self):
        from src.track_b.staged import decide_continuous, decision_time

        proba = probs([0.6, 0.4, 0, 0], [0.3, 0.7, 0, 0], [0.3, 0.7, 0, 0])[None, :, :]  # k=2에서 경보
        times = np.full((1, 30), np.nan)
        times[0, :5] = [0.1, 0.4, 0.9, 1.5, 2.0]
        dec = decide_continuous(proba, np.array([5]), np.zeros(1, bool), np.zeros(1, bool), tau=0.7)
        self.assertEqual(decision_time(dec, times, end_s=np.array([np.nan]))[0], 0.4)  # t_1 = 두 번째 payload 도착 시각


class PolicyMetricsTests(unittest.TestCase):
    def test_counts_follow_denominator_rules(self):
        from src.track_b.staged import policy_metrics

        dec = pd.DataFrame(dict(
            status=[DECIDED, HOLD_CONF, HOLD_INPUT, DECIDED, DECIDED, HOLD_CONF],
            predicted=["probing", "", "", "bruteforce_https", "benign", ""]))
        actual = ["benign", "benign", "benign", "bruteforce_https", "bruteforce_https", "bruteforce_xml"]
        source = ["probing_test", "probing_test", "probing_test", "https_0416", "https_0416_new_victim", "xml_0417"]

        m = policy_metrics(dec, actual, source)

        # 오탐은 정상이 공격으로 확정된 것뿐(보류는 오탐 아님), 보류한 공격은 분모에 남고 hit에는 안 들어간다
        self.assertEqual((m["total"], m["benign_n"], m["fp"]), (6, 3, 1))
        self.assertEqual((m["decided"], m["hold_input"], m["hold_confidence"]), (3, 1, 2))
        self.assertEqual((m["attack_n"], m["detected"]), (3, 1))
        self.assertEqual((m["n_bruteforce_https"], m["hit_bruteforce_https"]), (2, 1))
        self.assertEqual((m["n_bruteforce_xml"], m["hit_bruteforce_xml"]), (1, 0))
        self.assertEqual((m["n_https_existing"], m["hit_https_existing"]), (1, 1))
        self.assertEqual((m["n_https_new_victim"], m["hit_https_new_victim"]), (1, 0))


def metric_row(seed, tau=None, fp=0, hit=95, decided=100):
    """공격 100건이 전부 probing인 합성 선택 자료. 다른 유형·기존/새 피해자 분모는 0."""
    row = dict(seed=seed, fp=fp, detected=hit, attack_n=100, decided=decided, hit_probing=hit, n_probing=100)
    row.update({f"{p}_{c}": 0 for p in ("n", "hit") for c in ("bruteforce_xml", "bruteforce_https", "https_existing")})
    if tau is not None:
        row["tau"] = tau
    return row


class SelectTauTests(unittest.TestCase):
    baseline = pd.DataFrame([metric_row(s, hit=95, decided=100) for s in (0, 1, 2)])

    def test_picks_smallest_tau_passing_all_three_conditions_in_every_seed(self):
        from src.track_b.staged import select_tau

        rows = []
        for s in (0, 1, 2):
            rows.append(metric_row(s, 0.50, fp=1 if s == 1 else 0, hit=95, decided=100))  # 시드 1 오탐 1건 → 탈락
            rows.append(metric_row(s, 0.51, hit=94, decided=90))   # 하락 정확히 1%p, 판정 정확히 90% → 경계 통과
            rows.append(metric_row(s, 0.52, hit=93, decided=90))   # 하락 2%p → 탈락

        tau, table = select_tau(pd.DataFrame(rows), self.baseline)

        self.assertEqual(tau, 0.51)
        self.assertEqual(list(table.tau), [0.50, 0.51, 0.52])
        self.assertEqual(list(table.passed), [False, True, False])

    def test_tau_missing_a_seed_is_rejected_and_none_when_nothing_passes(self):
        from src.track_b.staged import select_tau

        rows = [metric_row(s, 0.50) for s in (0, 2)]            # 시드 1 행이 없는 τ는 건너뛰지 않고 탈락
        rows += [metric_row(s, 0.60, hit=90) for s in (0, 1, 2)]  # 하락 5%p
        tau, table = select_tau(pd.DataFrame(rows), self.baseline)

        self.assertIsNone(tau)
        self.assertEqual(list(table.passed), [False, False])


class DecisionTimeTests(unittest.TestCase):
    def test_time_is_kth_payload_arrival_or_observed_end_and_nan_when_held(self):
        from src.track_b.staged import decision_time

        times = np.full((3, 30), np.nan)
        times[0, :12] = np.arange(12) * 0.1 + 0.1      # 연결 0: 5번째 payload 패킷(t_4)이 0.5초가 아니라 0.5가 되도록 0.1 간격
        times[1, :7] = np.arange(7) * 0.2 + 0.2         # 연결 1: payload 7개뿐, t_9는 NaN
        dec = pd.DataFrame(dict(status=[DECIDED, DECIDED, HOLD_CONF], stage_k=[5, 10, 10], padded=[False, True, False]))

        got = decision_time(dec, times, end_s=np.array([np.nan, 2.5, np.nan]))

        # 연결 0: t_4 = 0.5, 연결 1: padded이므로 종료 근거 시각 2.5(t_9=NaN을 쓰면 안 됨), 연결 2: 보류라 시각 없음
        self.assertAlmostEqual(got[0], 0.5)
        self.assertEqual(got[1], 2.5)
        self.assertTrue(np.isnan(got[2]))


class FitProbaTests(unittest.TestCase):
    def test_columns_follow_sklearn_order_not_display_order(self):
        from src.track_b.four_class import CLASSES
        from src.track_b.staged import fit_proba

        # 특징 하나가 클래스를 완전히 가르는 장난감 자료, 학습 행을 일부러 섞어 둔다
        values = {"benign": 0.0, "probing": 10.0, "bruteforce_xml": 20.0, "bruteforce_https": 30.0}
        labels = ["probing", "benign", "bruteforce_https", "bruteforce_xml"] * 10
        x_train = np.array([[values[c]] for c in labels])

        proba = fit_proba(0, x_train, np.array(labels), np.array([[10.0]]))

        self.assertEqual(proba.shape, (1, 4))
        self.assertEqual(int(proba.argmax()), LABELS.index("probing"))      # 3
        self.assertNotEqual(LABELS.index("probing"), CLASSES.index("probing"))  # 표시 순서(1)로 읽으면 틀린다

    def test_missing_class_in_training_is_an_error_not_a_shifted_column(self):
        from src.track_b.staged import fit_proba

        labels = ["benign", "probing"] * 10
        with self.assertRaises(ValueError):
            fit_proba(0, np.arange(20, dtype=float).reshape(-1, 1), np.array(labels), np.array([[1.0]]))


class DecisionTimeLateDataTests(unittest.TestCase):
    def test_padded_decision_cannot_precede_the_last_observed_payload_packet(self):
        from src.track_b.staged import decision_time

        # 종료 근거(RST/FIN) 이후에도 payload가 도착한 연결(실제 데이터에서 0.3%): 판정은 마지막 payload를 본 뒤에야 가능하다
        times = np.full((1, 30), np.nan)
        times[0, :3] = [0.1, 1.0, 3.0]
        dec = pd.DataFrame(dict(status=[DECIDED], stage_k=[5], padded=[True]))

        got = decision_time(dec, times, end_s=np.array([2.5]))

        self.assertEqual(got[0], 3.0)  # 종료 근거 2.5가 아니라 마지막 payload 3.0


FIN, SYN, RST, ACK = 0x01, 0x02, 0x04, 0x10


class EndEvidenceTests(unittest.TestCase):
    def test_end_is_rst_or_both_fins_per_flow_and_nan_without_evidence(self):
        from src.track_b.staged import end_evidence

        flows = pd.DataFrame(dict(
            client_ip=["10.0.0.1", "10.0.0.2", "10.0.0.3"], client_port=[5001, 5002, 5003],
            server_ip=["9.9.9.9"] * 3, start_ts=[100.0, 200.0, 300.0], duration=[10.0, 5.0, 8.0]))
        # (ts, src, sport, dst, dport, flags, seq, payload_len)
        packets = [
            (105.0, "10.0.0.1", 5001, "9.9.9.9", 443, FIN | ACK, 1, 0),   # 연결 0: 클라이언트 FIN
            (106.0, "9.9.9.9", 443, "10.0.0.1", 5001, FIN | ACK, 1, 0),   # 연결 0: 서버 FIN → 양방향 완료 = 106
            (203.0, "9.9.9.9", 443, "10.0.0.2", 5002, RST, 1, 0),         # 연결 1: RST = 203
            (305.0, "10.0.0.3", 5003, "9.9.9.9", 443, FIN | ACK, 1, 0),   # 연결 2: FIN 한쪽뿐 → 근거 아님
            (150.0, "10.0.0.1", 5001, "8.8.8.8", 80, RST, 1, 0),          # 다른 서버·포트 패킷은 무시
        ]

        end_s = end_evidence(iter(packets), flows)

        self.assertEqual(end_s[0], 6.0)
        self.assertEqual(end_s[1], 3.0)
        self.assertTrue(np.isnan(end_s[2]))  # closed==1이 되는 연결이지만 종료 근거는 아님


if __name__ == "__main__":
    unittest.main()
