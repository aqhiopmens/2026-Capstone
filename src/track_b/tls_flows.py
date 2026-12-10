"""[탐색적, prereg §16 예정] ClientHello로 TLS 연결을 찾는 포트 무관 추출기 (표준 라이브러리만).

pcap_flows.py는 443 포트만 본다. 여기서는 연결의 첫 payload가 TLS ClientHello이면 그 포트가 무엇이든 TLS 연결로 잡고,
ClientHello를 보낸 쪽을 클라이언트로 정한다. seq(방향 부호 × 길이, 앞 30개)·times는 pcap_flows와 같은 정의다.
종료 근거(end_s)는 RST 또는 양방향 FIN이 모두 보인 시점이다(FIN 한쪽만이면 NaN).
"""

import mmap
import socket
import struct
from dataclasses import dataclass, field

from src.track_b.pcap_flows import ACK, FIN, IDLE_TIMEOUT, K_MAX, RST, SYN, record_segment
from src.track_b.tls_hello import parse_client_hello, parse_server_hello

NAN = float("nan")


def is_client_hello(prefix):
    """TLS 레코드(handshake 0x16, 버전 0x03 0x00~0x04)의 첫 handshake 타입이 ClientHello(1)인지."""
    return len(prefix) >= 6 and prefix[0] == 0x16 and prefix[1] == 0x03 and prefix[2] <= 0x04 and prefix[5] == 0x01


@dataclass
class TlsFlow:
    client_ip: str
    client_port: int
    server_ip: str
    server_port: int
    start_ts: float
    last_ts: float
    midstream: bool = False
    packets: int = 0
    payload_packets: int = 0
    retransmissions: int = 0
    closed: bool = False
    seq: list = field(default_factory=list)
    times: list = field(default_factory=list)
    seq_ref: dict = field(default_factory=dict)
    ranges: dict = field(default_factory=dict)
    rst_ts: float = None
    fin_ts: dict = field(default_factory=dict)  # 방향(+1 클라이언트, -1 서버) → 첫 FIN 시각
    hello: bytes = b""          # 첫 클라이언트 payload 앞부분(ClientHello)
    server_hello: bytes = b""   # 첫 서버 payload 앞부분(ServerHello)

    @property
    def end_s(self):
        """종료 근거 시각(start 기준 초): RST, 아니면 양방향 FIN 중 늦은 쪽. 근거 없으면 NaN."""
        if self.rst_ts is not None:
            return self.rst_ts - self.start_ts
        if len(self.fin_ts) == 2:
            return max(self.fin_ts.values()) - self.start_ts
        return NAN


@dataclass
class _Conn:
    start_ts: float
    last_ts: float
    syn_client: tuple = None
    nontls: bool = False
    closed: bool = False
    flow: TlsFlow = None


def assemble_tls_flows(packets):
    """(ts, src, sport, dst, dport, flags, seq, plen, prefix) 순서열에서 ClientHello로 시작한 TLS 연결을 모은다."""
    done, active = [], {}
    for ts, src, sport, dst, dport, flags, seq, plen, prefix in packets:
        a, b = (src, sport), (dst, dport)
        key = (a, b) if a <= b else (b, a)
        conn = active.get(key)
        is_syn = bool(flags & SYN) and not flags & ACK
        if conn and (ts - conn.last_ts > IDLE_TIMEOUT or (is_syn and (conn.flow or conn.nontls or conn.closed))):
            if conn.flow:
                done.append(conn.flow)
            conn = None
        if conn is None:
            conn = active[key] = _Conn(ts, ts, syn_client=a if is_syn else None)
        conn.last_ts = ts
        if flags & (FIN | RST):
            conn.closed = True
        flow = conn.flow
        if flow is None and plen > 0 and not conn.nontls:
            if is_client_hello(prefix):
                flow = conn.flow = TlsFlow(src, sport, dst, dport, conn.start_ts, ts, midstream=conn.syn_client != a, hello=prefix)
            else:
                conn.nontls = True
        if flow is None:
            continue
        flow.packets += 1  # ClientHello 이전 핸드셰이크 패킷은 세지 않음
        flow.last_ts = ts
        direction = 1 if a == (flow.client_ip, flow.client_port) else -1
        if flags & RST and flow.rst_ts is None:
            flow.rst_ts, flow.closed = ts, True
        if flags & FIN:
            flow.fin_ts.setdefault(direction, ts)
            flow.closed = True
        if plen > 0:
            if not record_segment(flow, direction, seq, plen):
                flow.retransmissions += 1
                continue
            flow.payload_packets += 1
            if direction == -1 and not flow.server_hello:
                flow.server_hello = prefix
            if len(flow.seq) < K_MAX:
                flow.seq.append(direction * plen)
                flow.times.append(round(ts - flow.start_ts, 6))
    done.extend(c.flow for c in active.values() if c.flow)
    done.sort(key=lambda f: (f.start_ts, f.client_port))
    return done


def iter_packets_with_prefix(path, prefix_len=6):
    """classic libpcap(마이크로초)·이더넷(+VLAN)·IPv4·TCP 패킷을 (ts, src, sport, dst, dport, flags, seq, plen, prefix)로 낸다.
    prefix는 payload 앞 prefix_len바이트(캡처된 길이까지). 조각난 IP·비 TCP 패킷은 건너뛴다."""
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if mm[:4] != b"\xd4\xc3\xb2\xa1":
            raise ValueError(f"지원하지 않는 pcap 형식: {mm[:4].hex()} (리틀엔디안 마이크로초 classic만 지원)")
        if struct.unpack_from("<I", mm, 20)[0] != 1:
            raise ValueError("이더넷(linktype 1) 캡처만 지원합니다")
        pos, size = 24, len(mm)
        while pos + 16 <= size:
            ts_s, ts_u, incl, _ = struct.unpack_from("<IIII", mm, pos)
            start = pos + 16
            pos = start + incl
            if pos > size:
                break
            if incl < 14:
                continue
            ethertype, off = struct.unpack_from(">H", mm, start + 12)[0], 14
            if ethertype == 0x8100 and incl >= 18:
                ethertype, off = struct.unpack_from(">H", mm, start + 16)[0], 18
            if ethertype != 0x0800 or incl < off + 20 or mm[start + off + 9] != 6 or mm[start + off] >> 4 != 4:
                continue
            ihl = (mm[start + off] & 0x0F) * 4
            total = struct.unpack_from(">H", mm, start + off + 2)[0]
            if struct.unpack_from(">H", mm, start + off + 6)[0] & 0x3FFF or ihl < 20 or incl < off + ihl + 20:
                continue
            tcp = start + off + ihl
            sport, dport, seq = struct.unpack_from(">HHI", mm, tcp)
            data_off = (mm[tcp + 12] >> 4) * 4
            plen = total - ihl - data_off
            if data_off < 20 or plen < 0:
                continue
            begin = tcp + data_off
            prefix = bytes(mm[begin:min(begin + prefix_len, begin + plen, start + incl)])
            yield (ts_s + ts_u / 1e6, socket.inet_ntoa(mm[start + off + 12:start + off + 16]), sport,
                   socket.inet_ntoa(mm[start + off + 16:start + off + 20]), dport, mm[tcp + 13], seq, plen, prefix)


def flows_to_rows(flows, pcap_name):
    """pcap_flows.flow_rows와 같은 열(+ server_port, end_s)로. 라벨은 호출하는 쪽에서 붙인다."""
    rows = []
    for index, flow in enumerate(flows):
        row = dict(pcap=pcap_name, flow_id=index, client_ip=flow.client_ip, client_port=flow.client_port,
                   server_ip=flow.server_ip, server_port=flow.server_port, start_ts=round(flow.start_ts, 6),
                   duration=round(flow.last_ts - flow.start_ts, 6), packets=flow.packets,
                   payload_packets=flow.payload_packets, retransmissions=flow.retransmissions,
                   midstream=int(flow.midstream), closed=int(flow.closed),
                   end_s="" if flow.end_s != flow.end_s else round(flow.end_s, 6))
        padded = list(flow.seq) + [0] * (K_MAX - len(flow.seq))
        times = list(flow.times) + [""] * (K_MAX - len(flow.times))
        row.update({f"seq_{i}": padded[i] for i in range(K_MAX)})
        row.update({f"t_{i}": times[i] for i in range(K_MAX)})
        row.update(hello_fields(flow))
        rows.append(row)
    return rows


def hello_fields(flow):
    """ClientHello·ServerHello에서 읽은 필드(목록은 공백으로 이은 10진수). 읽지 못하면 빈 값."""
    ch, sh = parse_client_hello(flow.hello) or {}, parse_server_hello(flow.server_hello) or {}
    join = lambda v: " ".join(map(str, v or []))
    return dict(ch_version=ch.get("version", ""), ch_ciphers=join(ch.get("ciphers")), ch_exts=join(ch.get("ext_types")),
                ch_has_sni=int(bool(ch.get("has_sni"))), ch_alpn=",".join(ch.get("alpn") or []), ch_groups=join(ch.get("groups")),
                ch_sup_versions=join(ch.get("supported_versions")), ch_complete=int(bool(ch.get("complete"))),
                sh_cipher=sh.get("cipher", ""), sh_exts=join(sh.get("ext_types")), sh_selected_version=sh.get("selected_version", ""),
                sh_complete=int(bool(sh.get("complete"))))
