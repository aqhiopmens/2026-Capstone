# 정상+공격 TLS/HTTPS 공개 데이터셋 후보 (2026-11-08 웹 검색·페이지 확인)

조건: 같은 서버·서비스로 가는 정상/공격, pcap 또는 패킷 길이 확보, 로그인 무차별 대입·웹 공격·스캔 중 하나 이상, 서버·피해자 2개 이상. 확인 못 한 항목은 "미확인".

| 후보 | 서버·피해자 수 | 라벨 방식 | 패킷 길이 | 용량 | 라이선스 | 다운로드 | 조건 충족 |
|---|---|---|---|---|---|---|---|
| **HIKARI-2021 v1.4.0** ([Zenodo 6463389](https://zenodo.org/records/6463389), 논문 DOI 10.3390/app11177868) | 미확인(Zenodo에 미기재, GitHub README 504로 못 읽음) | `ground-truth.zip`(97.3 MB) 제공, 라벨 규칙은 페이지에 미기재 | **raw pcap 포함**: BRUTEFORCE_HTTPS(2021-04-11 0.7 GB, 04-16 5.4 GB), BRUTEFORCE_XML(04-12, 04-17), SCANCMS(05-02 ×2, 각 약 2.2 GB), 2022 추가분(04-10~12, 최대 7.6 GB) | 전체 27.4 GB | CC BY 4.0 | 즉시 가능(Zenodo) | 암호화 + 무차별 대입·스캔 + pcap은 충족. 서버 수·정상과 같은 서버 여부는 **미확인**. 이미 사용 중인 데이터 |
| **CESNET HTTPS brute-force** ([Zenodo 4275775](https://zenodo.org/record/4275775), DOI 10.5281/zenodo.4275775) | 서버 수 **미기재**. 공격 대상 서비스: WordPress, Joomla, MediaWiki, Ghost, Grafana, Discourse, PhpBB, OpenCart, Redmine, Nginx, Apache | CLASS 0/1 + SCENARIO(도구·앱). 도구: Ncrack, Thc-hydra, Patator. IP·포트·SNI는 sha256 해시 | **pcap 없음.** 플로우 기록에 처음 최대 100패킷의 크기·방향·도착 간격·TCP 플래그 | 209.1 MB | CC BY 4.0 | 즉시 가능 | 무차별 대입 + 패킷 크기 시퀀스는 충족. **정상은 백본망 캡처 8개라 같은 서버가 아님**(같은 서버 조건 미충족), 촬영 기간 미기재 |
| **KIS 2019** ([UNIZA](https://nil.uniza.sk/dataset-kis-2019_en/)) | 피해자 4(Ubuntu 16.04, Ubuntu 18.04 ×2, Windows 7), 공격자 3 | 정상·공격 태그, 공격별 추가 태그. 피해자 로그·CICFlowMeter 특징 동봉 | **pcap 12 GB** | 12 GB | **미기재** | **이메일 요청**(dataset[AT]kis.fri.uniza.sk) | 스캔(Nmap)·SSH/FTP 무차별 대입(Patator)·웹 공격(SQLi, XSS) 있음. **TLS 여부 미확인**(프로토콜 목록에 HTTPS가 있다고만 표기), 하루(2019-04-23, 6시간) 캡처 |
| **HoneySELK** ([IEEE DataPort](https://ieee-dataport.org/open-access/dataset-cyber-attacks-honeyselk)) | 허니팟 여러 개(443 포트 포함), 2016~2018 | 미확인 | pcap | 미확인 | 미확인 | IEEE 로그인 필요 | 정상 트래픽·라벨 여부 **미확인**. 같은 서버 정상 조건 가능성 낮음 |
| **CICIoT2023** | IoT 장비 중심 | 공격 범주 라벨(웹 기반, 무차별 대입 포함) | pcap + CSV | 미확인 | 미확인 | 미확인 | 암호화(TLS) 비중 **미확인**, IoT 중심 |
| CIC-IDS2017, CSE-CIC-IDS2018 | 피해자 네트워크 있음(세부 미확인) | 시각·IP 기반(Engelen 외가 오류 지적, B005) | pcap | 대용량 | 미확인 | CIC 사이트 | 정상 쪽에 HTTPS 포함, **웹 공격이 TLS 위인지 미확인**(우리 계획서는 평문으로 보고 제외). 비권장 |
| CipherSpectrum (TLS 1.3, IEEE S&P 2025 SoK 데이터) | 40개 도메인 | 도메인(웹사이트) 라벨 | pcap, 120,000 세션 | 미확인 | 미확인 | [UNSW 페이지](https://cgi.cse.unsw.edu.au/~cspectrum/) | **공격 트래픽 없음**(분류용 정상 트래픽). 제외 |

## 정리
- 조건 전체(같은 서버의 정상·공격, pcap, TLS, 서버 2개 이상)를 **새로 확인한 후보는 없음.**
- HIKARI가 가장 근접하지만 이미 사용 중이고 서버 수는 확인 못 함. 2022년 추가분(2022-04 캡처)이 팀의 "다른 해" 실험에 이미 쓰였는지는 이 문서로 알 수 없음.
- CESNET은 패킷 크기 시퀀스가 있어 입력 형식은 맞지만 정상이 다른 망이라 "같은 서버" 비교는 불가 → 지름길(서버 고유 값) 분리 실험에는 오히려 위험한 대조군이 될 수 있음(서버가 다르면 서버 값이 라벨이 됨).
- KIS 2019는 요청하면 pcap을 받을 수 있으나 TLS 여부가 핵심 확인 사항.

## 못 한 확인
- HIKARI GitHub README(서버·피해자 수, 공격 범주) 504 두 번 → 나중에 재시도 또는 논문 본문(need_manual 등재)
- ETA-Resource(github.com/linwhitehat/ETA-Resource) 목록 504 → 미확인
- HoneySELK·CICIoT2023·CIC-IDS 계열의 TLS 비중과 라이선스
