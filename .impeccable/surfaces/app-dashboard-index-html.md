---
version: 1
slug: "app-dashboard-index-html"
primary_target: "app/dashboard/index.html"
related_targets: []
---

# 대시보드 홈 (app/dashboard/index.html)

Mode: Operate. 보안 담당자·일반 실무 사용자가 저장 pcap을 올리고 먼저 볼 연결(공격·의심)을 찾는다. 수백~수천 연결.
피할 것: 해커 영화 느낌, 흔한 SaaS 템플릿 티, 너무 학술적, 장난감 같음.
기준 제품(품질 기준): Cloudflare 보안 대시보드, Elastic Security, Vercel/Linear, Grafana.

## Direction contract

THESIS: 업계 표준 보안 대시보드를 정석대로, 표가 주인공. 장식 차트·영웅 그래픽을 거부한다.
OWN-WORLD: 밝은 회백 바탕, 흰 패널, 1px 회색 선, 작은 반경. 상태색은 공격 빨강·의심 주황만, 상태 칸과 공격 막대에만. 나머지는 중립 회색과 먹색. 업무용 산세리프, 숫자는 고정폭 정렬.
STORY: 올리면 공격 건수와 유형을 바로 보고, 표에서 공격 행을 눌러 판정 시점·확률로 근거를 확인한다. 보류·범위 밖은 건수로 알고 필요할 때 연다.
FIRST VIEWPORT: 위 헤더(제목·업로드·정보), 요약 카드 4개(공격·의심·정상·보류/범위 밖 → 자세히), 공격 카드 안 유형별 가로 막대 하나, 아래 필터 줄과 연결 표가 화면 대부분.
FORM: canon(업계 표준), 사용자 선택, seed key 5ca6e680.
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
