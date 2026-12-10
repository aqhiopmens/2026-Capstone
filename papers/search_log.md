# 검색 로그

- 소스: OpenAlex `/works?search=`, 필터 2018~2026, type=article|preprint, 질의당 상위 25건
- DOI 없는 항목과 교통·네트워크·암호화 관련어가 제목·초록에 없는 항목은 제외
- 축 E = 조기·미확인 서버 확인용 질의(축 B 쪽으로 집계, early=Y)

| 축 | 질의 | OpenAlex 전체 결과 | 받은 수 | DOI·관련어 통과 |
|---|---|---|---|---|
| B | shortcut learning encrypted traffic classification | 324 | 25 | 25 |
| B | temporal drift concept drift network intrusion detection evaluation | 5167 | 25 | 19 |
| B | cross-dataset generalization encrypted traffic classifier | 3164 | 25 | 24 |
| B | dataset bias artifacts network intrusion detection dataset flaws | 623 | 25 | 23 |
| B | data leakage flow split evaluation traffic classification pitfalls | 335 | 25 | 23 |
| B | TLS handshake feature dependence server-specific bias | 91 | 25 | 22 |
| B | unseen server generalization malicious TLS detection | 292 | 25 | 22 |
| B | leave-one-server-out OR leave-one-victim-out network intrusion | 192787 | 25 | 25 |
| C | open-set recognition encrypted traffic classification | 6544 | 25 | 25 |
| C | zero-day unknown encrypted malicious traffic detection | 2840 | 25 | 25 |
| C | out-of-distribution detection network traffic | 147591 | 25 | 22 |
| C | few-shot learning encrypted traffic classification | 1684 | 25 | 23 |
| C | active learning network traffic classification labeling budget | 7561 | 25 | 21 |
| C | retrieval-based OR nearest neighbor encrypted traffic classification | 4461 | 25 | 25 |
| C | early detection first N packets malicious encrypted flow unseen | 1061 | 25 | 25 |
| C | domain adaptation encrypted traffic new network environment | 5916 | 25 | 25 |
| E | early classification first packets encrypted traffic generalization to unseen servers | 501 | 25 | 25 |
| E | first N packets malicious TLS flow detection cross-network evaluation | 1572 | 25 | 24 |
| E | early-stage encrypted malware detection leave-one-server-out cross-site | 544 | 25 | 25 |
| E | per-victim OR per-host split evaluation intrusion detection early packets | 6092 | 25 | 25 |

- 중복 제거 후 카탈로그 409편 (B 254, C 155), early=Y 137편
- 시드 검증: 15/17편 확인, 미확인 2편
- API 호출 47회

- 재실행 시 OpenAlex 무료 일일 예산(IP 공유)이 소진되어(429), 위 결과는 직전 실행본이다. early=Y 137편은 대부분 '조기·미확인 서버 질의에서 나왔다'는 질의 기준이며, 본문 기준 판별은 스크립트에 추가했으나 아직 반영 못 함(예산 초기화 후 재실행 필요)
- 상위 40편 DOI는 doi.org 리다이렉트(302)로 확인. 시드 미확인 2편은 unverified_seeds.csv

## 추가 검색 (A1 반례 확인)
- 대상: Malekghaini 외 IFIP Networking 2022, Computer Networks 2023 (C016이 인용한 [9][10])
- OpenAlex: 일일 예산 소진(429)으로 조회 못 함. Semantic Scholar도 429. arXiv(저자·제목 검색): 두 편 모두 없음(저자 논문은 AutoML4ETC만)
- Crossref: 두 편 DOI 확인(10.23919/ifipnetworking55013.2022.9829791, 10.1016/j.comnet.2023.109648). doi.org 열림 여부는 미확인
- 웹 검색: 저자 공개본 URL 2건과 석사 논문(UWSpace) 확인. 세 호스트 모두 ECONNREFUSED(curl, 웹 조회 3회)로 전문 미확보 → need_manual.csv
