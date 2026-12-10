"""[prereg §18] HIKARI 4클래스 후보 입력. 모두 실제로 관측한 앞 k개 payload를 먼저 자른 뒤 변환한다(뒤 패킷을 당겨 쓰지 않음).
AUG는 입력이 base와 같고 학습 때만 MSS 재분할 사본(augment)을 더한다. 재분할은 세그먼트 변화 스트레스로만 해석한다.
"""

import numpy as np

from src.track_b.variants import resegment

CANDIDATES = ("base", "B", "HM", "AUG", "AUG+HM", "B+HM")


def make_input(raw, k, candidate):
    """raw (n, 30) 방향 부호 길이 → 후보 입력 (n, 30). B: 앞 k개 중 서버 값 0. HM: 앞 k개 중 첫 + 값 0."""
    if candidate not in CANDIDATES:
        raise ValueError(f"알 수 없는 후보: {candidate}")
    x = np.where(np.arange(np.asarray(raw).shape[1])[None, :] < k, raw, 0)
    if "B" in candidate.split("+"):
        x = np.where(x < 0, 0, x)
    if "HM" in candidate.split("+"):
        rows = np.flatnonzero((x > 0).any(axis=1))
        x[rows, (x[rows] > 0).argmax(axis=1)] = 0
    return x


def augment(raw, y, mss_values=(1448, 1460)):
    """원본 뒤에 MSS별 재분할 사본을 붙이고 라벨을 같은 순서로 복제한다(결정적)."""
    raw = np.asarray(raw)
    xs = [raw] + [resegment(raw, mss=m, n=raw.shape[1]) for m in mss_values]
    return np.vstack(xs), np.concatenate([np.asarray(y)] * len(xs))
