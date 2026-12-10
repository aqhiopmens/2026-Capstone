"""[탐색적] 입력 변형(prereg §13): 서버→클라이언트(음수) 길이 종속 여부를 보려고 seq 표현만 바꾼다. 입력은 (n, 30) 방향 부호 길이."""

import numpy as np

VARIANTS = ("base", "A", "B", "C", "AC")
BIN = 64  # C: 64바이트 단위 올림 구간 번호


def _prefix(x, k):
    return np.where(np.arange(x.shape[1])[None, :] < k, x, 0)


def _client_only(x, k):
    out = np.zeros_like(x)
    for i, row in enumerate(x):
        c2s = row[row > 0][:k]  # 원본 순서의 클라이언트→서버 패킷만 앞으로 당겨 앞 k개
        out[i, :len(c2s)] = c2s
    return out


def transform(raw, k, variant):
    """raw: (n, 30) 방향 부호 길이(앞 30개 payload 패킷). 변형별 모델 입력 (n, 30)을 돌려준다.
    base: 앞 k개. A: 앞 k개 중 음수를 모두 -1로(방향·순서는 남기고 서버 응답 크기 제거). B: 양수만 앞으로 당겨 앞 k개.
    C: 앞 k개를 부호 유지 64바이트 올림 구간으로. AC: A 뒤에 C."""
    x = np.asarray(raw)
    if variant == "B":
        return _client_only(x, k)
    x = _prefix(x, k)
    if variant in ("A", "AC"):
        x = np.where(x < 0, -1, x)
    if variant in ("C", "AC"):
        x = np.sign(x) * np.ceil(np.abs(x) / BIN).astype(int)
    return x


def clip_len(raw, cap=1460):
    """[탐색적, prereg §14 부록] 길이 크기를 cap으로 자르고 부호를 유지한다(패킷 위치는 그대로)."""
    x = np.asarray(raw)
    return np.sign(x) * np.minimum(np.abs(x), cap)


def resegment(raw, mss=1460, n=30):
    """[탐색적, prereg §14 부록] 병합된 큰 세그먼트를 mss 크기 패킷 여러 개로 쪼갠다(방향 부호 유지, 순서 유지). 앞 n개만 남긴다."""
    x = np.asarray(raw)
    out = np.zeros((x.shape[0], n), dtype=x.dtype)
    for i, row in enumerate(x):
        seq = []
        for v in row[row != 0]:
            sign, mag = (1 if v > 0 else -1), abs(int(v))
            while mag > mss and len(seq) < n:
                seq.append(sign * mss)
                mag -= mss
            seq.append(sign * mag)
            if len(seq) >= n:
                break
        seq = seq[:n]
        out[i, :len(seq)] = seq
    return out
