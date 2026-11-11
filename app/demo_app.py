"""시연 대시보드(Streamlit): 저장된 pcap 분석 · 판정 시점 표시. 실행: streamlit run app/demo_app.py (DATA_DIR 환경변수 필요).

모델은 4클래스 RF(원본 seq, k=10, 시드 0). 첫 화면에 분석 결과 요약과 가장 중요한 한계를 먼저 보이고, 탭은 자료·모델 / 연결 목록 / 연결 상세 / 평가 요약.
기술 용어와 검증 정보는 "자세히 보기"에 접어 두고, 채점 분모와 제외 사유는 ④ 평가 요약에서 숫자로 확인한다.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.common.config import DATA_DIR
from src.track_b.demo_infer import SCORABLE, analyze_pcap, file_sha256, match_to_original, score_connections
from src.track_b.demo_model import K, V2, load_model
from src.track_b.four_class import CLASSES

ROOT = Path(__file__).resolve().parents[1]
STATUS_KR = {"reached_k": "앞 10개 패킷을 모두 관측해 판정", "short_closed_padded": "패킷이 10개 미만 — 연결 종료를 확인한 뒤 판정",
             "short_unconfirmed": "패킷이 10개 미만이고 종료를 확인하지 못함 — 판정 보류", "short_late_payload_excluded": "종료 확인 뒤에도 데이터가 이어져 채점 제외",
             "midstream_excluded": "연결 시작을 관측하지 못해 채점 제외"}
SOURCE_KR = {"https_0416": "HTTPS 04-16 (알려진 피해자 .242.104 + 정상)", "https_0416_new_victim": "HTTPS 04-16 새 피해자 .88.81 (한계 사례)", "xml_0417": "XML 04-17",
             "probing_test": "Probing 시험 구간"}
NAME_KR = {"benign": "정상", "probing": "Probing", "bruteforce_xml": "Bruteforce-XML", "bruteforce_https": "Bruteforce-HTTPS"}
VERDICT_STYLE = {"공격으로 판정": "background-color:#fde2e2;color:#b00020;font-weight:600", "정상으로 판정": "background-color:#e3f4e1;color:#1b5e20",
                 "판정 보류": "background-color:#eceff1;color:#455a64"}

st.set_page_config(page_title="저장된 pcap 분석 · 판정 시점 표시", layout="wide")
st.title("저장된 pcap 분석 · 판정 시점 표시")


@st.cache_resource
def get_model(model_dir):
    return load_model(model_dir)


@st.cache_data(show_spinner="pcap 분석 중…")
def analyze(path, sha, model_dir, with_labels):
    model, _ = get_model(model_dir)
    conn, timing = analyze_pcap(path, model)
    if with_labels:
        conn = match_to_original(conn, pd.read_csv(path + ".match.csv", keep_default_na=False), sha)
    return conn, timing


demo_dir, model_root = DATA_DIR / "demo_pcaps", DATA_DIR / "models"
has_inputs = lambda p: Path(str(p) + ".match.csv").exists() and "orig_seq_9" in pd.read_csv(str(p) + ".match.csv", nrows=0).columns  # 입력 일치 검사가 가능한 대응표만
pcaps = sorted(p.stem for p in demo_dir.glob("*.pcap") if has_inputs(p)) if demo_dir.exists() else []
models = sorted(p.name for p in model_root.glob("track_b_demo_*")) if model_root.exists() else []

with st.sidebar:
    st.header("분석할 자료")
    model_name = st.selectbox("모델", models) if models else None
    source = st.radio("자료", ["시연 pcap(정답 대응표 있음)", "다른 pcap 올리기(정답 없음)"])
    path, with_labels = None, False
    if source.startswith("시연") and pcaps:
        choice = st.selectbox("시연 pcap", pcaps, index=next((i for i, n in enumerate(pcaps) if n.endswith("_64")), 0))
        path, with_labels = str(demo_dir / f"{choice}.pcap"), True
    elif source.startswith("다른"):
        up = st.file_uploader("classic libpcap(.pcap)", type=["pcap"])
        if up:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
                tmp.write(up.getvalue())
            path = tmp.name

st.warning("저장된 pcap을 분석한 결과이며 **실시간 운영 결과가 아닙니다**. 연결마다 **앞 10개 패킷만** 보고 정상/공격 유형을 판정합니다. **학습에 없던 공격 유형·새 피해자는 탐지를 보증하지 않습니다.**")
if not (path and model_name):
    st.info("왼쪽에서 모델과 pcap을 고르세요.")
    st.stop()

sha = file_sha256(path)
conn, timing = analyze(path, sha, str(model_root / model_name), with_labels)
if conn.empty:
    st.info("분석할 연결이 없습니다(데이터가 오간 443 연결 0개).")
    st.stop()

judged = conn.status.isin(SCORABLE)
conn = conn.assign(verdict=np.select([judged & (conn.predicted != "benign"), judged], ["공격으로 판정", "정상으로 판정"], "판정 보류"))
scored_mask = judged & (conn.match == "matched") & conn.input_match if with_labels else pd.Series(False, index=conn.index)
conn["scoring"] = np.where(scored_mask, "채점", np.where(judged, "채점 제외", "-"))
if with_labels:
    conn["outcome"] = np.select([scored_mask & (conn.actual != "benign") & (conn.predicted != "benign"), scored_mask & (conn.actual != "benign")], ["잡아낸 공격", "놓친 공격"], "")

# 첫 화면: 결과 요약 카드와 가장 중요한 한계
if with_labels:
    sc = score_connections(conn)
    scored = conn[scored_mask]
    attack = scored[scored.actual != "benign"]
    detected = int((attack.predicted != "benign").sum())
    cards = st.columns(5)
    for c, (label, value) in zip(cards, [("분석 연결", f"{len(conn):,}개"), ("채점", f"{sc['scored']:,}개"), ("공격 탐지", f"{detected}/{len(attack)}건"),
                                         ("미탐", f"{len(attack) - detected}건"), ("정상 오탐", f"{sc['benign_false_alarms']}/{sc['benign_scored']}건")]):
        c.metric(label, value)
    known, new = attack[attack.source == "https_0416"], attack[attack.source == "https_0416_new_victim"]
    if len(new):
        st.error(f"이 시연에서 알려진 피해자의 공격은 **{int((known.predicted != 'benign').sum())}/{len(known)}건** 탐지했고, "
                 f"새 피해자의 공격은 **{int((new.predicted != 'benign').sum())}/{len(new)}건** 탐지했습니다. 학습에 없던 새 피해자의 공격은 이 모델이 놓칩니다.")
    else:
        st.info(f"이 시연 자료의 공격 {len(attack)}건 중 {detected}건을 탐지했습니다. 학습에 없던 공격 유형·새 피해자는 탐지를 보증하지 않습니다.")
else:
    cards = st.columns(4)
    for c, (label, value) in zip(cards, [("분석 연결", f"{len(conn):,}개"), ("공격으로 판정", f"{int((conn.verdict == '공격으로 판정').sum())}개"),
                                         ("정상으로 판정", f"{int((conn.verdict == '정상으로 판정').sum())}개"), ("판정 보류", f"{int((conn.verdict == '판정 보류').sum())}개")]):
        c.metric(label, value)
    st.info("정답을 대조할 수 없는 자료라 미탐·오탐은 표시하지 않습니다.")

t1, t2, t3, t4 = st.tabs(["① 자료·모델", "② 연결 목록", "③ 연결 상세", "④ 평가 요약"])
meta = load_model(model_root / model_name)[1]

with t1:
    if with_labels:
        st.write("시험 구간 pcap의 앞부분(64 MiB)을 같은 규칙으로 잘라 만든 **시연용 자료**입니다. 자르는 크기는 모델의 판정 결과를 보지 않고 정했고, "
                 "처음 만든 HTTPS 10 MiB 자료를 먼저 확인한 뒤 고정한 **시연용으로 추가 구성한 사례**입니다. 정답은 채점에만 쓰고 모델에는 주지 않습니다.")
    st.write(f"모델: 4클래스 분류기(정상·Probing·Bruteforce-XML·Bruteforce-HTTPS), 연결마다 앞 {meta['k']}개 패킷 길이만 사용, 시드 {meta['seed']}.")
    with st.expander("자세히 보기(검증 정보)"):
        st.markdown(f"모델 `{meta['run_id']}` · 원 평가 `{meta['source_eval_id']}` · 입력 원본 `seq`  \n"
                    f"확률 열 순서(`classes_`): {meta['model_classes']} / 화면 표시 순서: {meta['display_classes']}  \n"
                    f"기존 평가 예측과 대조: 키 {'일치' if meta['v2_comparison']['keys_equal'] else '불일치'}, 라벨 {meta['v2_comparison']['label_match']:,}/{meta['v2_comparison']['rows']:,}  \n"
                    f"pcap SHA `{sha[:12]}…`")

with t2:
    p_cols = [c for c in conn.columns if c.startswith("p_")]
    view = pd.DataFrame(dict(연결=conn.client_ip + ":" + conn.client_port.astype(str) + " → " + conn.server_ip, 판정=conn.verdict, 유형=conn.predicted.map(NAME_KR).fillna("-"),
                             확률=conn[p_cols].max(axis=1).round(3), 기다린시간_초=conn.observation_wait_s.round(3), 채점=conn.scoring, 상태=conn.status.map(STATUS_KR)))
    if with_labels:
        view["정답"] = conn.actual.map(NAME_KR)
    pick = st.multiselect("판정 필터", list(VERDICT_STYLE), default=list(VERDICT_STYLE))
    st.dataframe(view[view.판정.isin(pick)].style.map(lambda v: VERDICT_STYLE.get(v, ""), subset=["판정"]), width="stretch", height=420)
    st.caption("판정은 나왔지만 정답을 대조할 수 없는 연결은 '채점 제외'로 표시합니다. 제외 사유별 건수는 ④ 평가 요약에 있습니다. "
               "'기다린시간'은 연결이 시작된 뒤 판정에 필요한 패킷이 도착하기까지 걸린 시간(패킷 시각 기준)입니다.")

with t3:
    options = ["모든 연결", "공격으로 판정", "정상으로 판정", "판정 보류"] + (["잡아낸 공격", "놓친 공격"] if with_labels else [])
    kind = st.selectbox("보고 싶은 연결", options)
    sub = conn if kind == "모든 연결" else (conn[conn.verdict == kind] if kind in VERDICT_STYLE else conn[conn.outcome == kind])
    if sub.empty:
        st.info("해당하는 연결이 없습니다.")
    else:
        label_of = lambda ix: f"{conn.client_ip[ix]}:{conn.client_port[ix]} → {conn.server_ip[ix]} ({conn.verdict[ix]})"
        ix = st.selectbox("연결 고르기", list(sub.index), format_func=label_of)
        r = conn.loc[ix]
        w = r.observation_wait_s
        if r.verdict == "판정 보류":
            st.warning(f"이 연결은 **판정을 보류**했습니다. {STATUS_KR[r.status]}.")
        else:
            prob = max(r[f"p_{c}"] for c in CLASSES)
            when = (f"연결이 시작된 지 **{w:.2f}초** 만에 앞 10개 패킷을 모아 판정했습니다." if r.status == "reached_k"
                    else f"패킷이 10개에 못 미치는 짧은 연결이라, 연결이 끝난 것을 확인한 **{w:.2f}초** 시점에 판정했습니다.")
            (st.error if r.verdict == "공격으로 판정" else st.success)(f"이 연결은 **{NAME_KR[r.predicted]}**(으)로 판정했습니다(확신 {prob:.0%}). {when}")
        if with_labels and isinstance(r.actual, str) and r.scoring == "채점":
            ok = r.predicted == r.actual
            (st.success if ok else st.error)(f"정답은 **{NAME_KR[r.actual]}**입니다 → {'맞혔습니다.' if ok else ('놓쳤습니다.' if r.actual != 'benign' else '오탐입니다.')}")
        st.caption("앞 10개 패킷 길이(위로 갈수록 클라이언트→서버, 아래로 갈수록 서버→클라이언트 방향). 모델은 이 10개 값만 봅니다.")
        st.bar_chart(pd.Series([r[f"len_{j}"] for j in range(K)], index=range(1, K + 1)), height=240)
        with st.expander("자세히 보기(기술 정보)"):
            st.write(f"상태: {STATUS_KR[r.status]} · 데이터가 오간 패킷 수 {int(r.payload_packets)}개")
            if r.status in SCORABLE:
                st.dataframe(pd.DataFrame({"클래스": [NAME_KR[c] for c in CLASSES], "확률": [round(float(r[f'p_{c}']), 4) for c in CLASSES]}), hide_index=True,
                             column_config={"확률": st.column_config.ProgressColumn("확률", min_value=0.0, max_value=1.0, format="%.3f")})

with t4:
    left, right = st.columns(2)
    with left:
        st.subheader("업로드한 pcap 채점 결과(시드 0)")
        if with_labels:
            s = score_connections(conn)
            st.write(f"전체 연결 {s['total']}개(분모: 데이터가 오간 연결) · 정답 확인 {s['matched']}개 · **실제 채점 {s['scored']}개**  \n"
                     f"채점 제외 사유: 연결 시작을 관측하지 못한 연결 {s['excluded_midstream']}개(그중 정답 대응표에 없어 확인하지 못한 연결 {s['excluded_midstream_unmatched']}개, 합계에 중복 계산하지 않음) · "
                     f"종료를 확인하지 못한 짧은 연결 {s['excluded_short_unconfirmed']}개 · 종료 확인 뒤에도 데이터가 이어진 짧은 연결 {s['excluded_late_payload']}개 · "
                     f"그 밖에 정답 확인 불가 {s['unmatched'] - s['excluded_midstream_unmatched']}개 · 정답 후보가 여러 개 {s['ambiguous']}개 · 입력 불일치 {s['excluded_input_mismatch']}개  \n"
                     f"앞 10개 패킷에 못 미친 연결 {s['short_total']}개({s['short_ratio']:.1%}) 중 종료 확인 후 판정 {s['short_closed_padded']}개")
            st.write(f"정상 오탐 {s['benign_false_alarms']} / 정상 채점 {s['benign_scored']}")
            st.dataframe(s["confusion"].rename(index=NAME_KR, columns=NAME_KR))
            if "source" in conn:
                ok = conn[scored_mask]
                by = ok.assign(맞힘=ok.predicted == ok.actual).groupby(["source", "actual"]).agg(채점=("맞힘", "size"), 맞힘=("맞힘", "sum")).reset_index()
                by["재현율"] = (by.맞힘 / by.채점).round(3)
                by["그룹"] = by.source.map(SOURCE_KR).fillna(by.source)
                st.caption("그룹별 채점(HTTPS는 피해자별). 새 피해자 .88.81은 학습에 없던 한계 사례입니다.")
                st.dataframe(by[["그룹", "actual", "채점", "맞힘", "재현율"]].rename(columns={"actual": "실제"}).assign(실제=lambda d: d.실제.map(NAME_KR)), hide_index=True)
            st.caption("행 = 실제, 열 = 예측. 이 시연 자료의 결과이며 연구 전체 성능이 아닙니다.")
        else:
            st.info("정답 대응표가 없는 pcap이라 채점하지 않습니다.")
    with right:
        st.subheader(f"기존 평가 요약(평가 ID {V2}, 전체 시험 3시드 평균)")
        f = ROOT / "outputs/results" / f"track_b_four_class_{V2}" / "summary.csv"
        if f.exists():
            row = pd.read_csv(f).query("kind == 'seq' and k == 10 and model == 'rf'").iloc[0]
            st.metric("macro-F1(전체 시험)", f"{row.macro_f1:.4f}")
            st.dataframe(pd.DataFrame({"클래스": [NAME_KR[c] for c in CLASSES], "재현율(3시드 평균)": [round(float(row[f"recall_{c}"]), 4) for c in CLASSES]}), hide_index=True)
            st.caption("새 피해자 .88.81 공격은 전부 정상으로 판정돼(재현율 0) 전체 값이 낮고, 이를 뺀 4클래스는 0.999 이상이나 각 유형이 서로 다른 도구·서버·캡처에서 나와 쉬운 구분입니다. 시연 모델은 시드 0 하나이며 이 표는 3시드 평균입니다.")
        else:
            st.info("평가 요약 파일이 이 브랜치에 없습니다.")
    st.divider()
    st.subheader("처리시간 vs 관측 대기시간(별도)")
    reached, padded = conn[conn.status == "reached_k"].observation_wait_s, conn[conn.status == "short_closed_padded"].observation_wait_s
    st.write(f"프로그램 처리시간(계산에 걸린 시간): 파일 읽기·연결 조립 {timing['parse_and_assemble_s']:.3f}s · 특징 만들기 {timing['features_s']:.3f}s · 예측 {timing['predict_s']:.3f}s "
             f"(합 {timing['total_s']:.3f}s, 연결 {timing['connections']:,}개, 이 노트북 측정)  \n"
             f"관측 대기시간(패킷이 도착하기를 기다린 시간, 패킷 시각 기준): 앞 10개 패킷을 모두 관측한 연결은 중앙값 {reached.median():.3f}s · 90% {reached.quantile(0.9):.3f}s"
             f" / 10개에 못 미쳐 종료 확인 후 판정한 연결은 연결 시작~종료 확인까지 중앙값 {padded.median():.3f}s")
