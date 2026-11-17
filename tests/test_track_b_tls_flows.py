"""[탐색적, prereg §16 예정] ClientHello 기반 TLS 연결 추출(포트 무관) 테스트. 기대값은 손으로 계산한 값."""

import os
import struct
import tempfile
import unittest

import numpy as np

from src.track_b.tls_flows import assemble_tls_flows, is_client_hello, iter_packets_with_prefix

SYN, ACK, FIN, RST, PSH = 0x02, 0x10, 0x01, 0x04, 0x08
HELLO = b"\x16\x03\x01\x02\x00\x01"  # TLS record(handshake, 0x0301), handshake type 1 = ClientHello
C, S = ("10.0.0.1", 50000), ("9.9.9.9", 4431)


def pkt(ts, src, dst, flags=ACK, seq=1, plen=0, prefix=b""):
    return (ts, src[0], src[1], dst[0], dst[1], flags, seq, plen, prefix)


class ClientHelloTests(unittest.TestCase):
    def test_is_client_hello_checks_record_type_version_and_handshake_type(self):
        self.assertTrue(is_client_hello(HELLO))
        self.assertTrue(is_client_hello(b"\x16\x03\x03\x00\xc8\x01"))        # TLS 1.2 레코드 버전
        self.assertFalse(is_client_hello(b"GET / "))                         # 평문 HTTP
        self.assertFalse(is_client_hello(b"\x16\x03\x01\x00\x30\x02"))       # ServerHello(type 2)
        self.assertFalse(is_client_hello(b"\x16\x03"))                       # 너무 짧아 판단 불가


class AssembleTests(unittest.TestCase):
    def test_flow_on_a_nonstandard_port_is_found_by_client_hello_and_signed_lengths_follow_direction(self):
        packets = [pkt(1.0, C, S, SYN), pkt(1.01, S, C, SYN | ACK), pkt(1.02, C, S, ACK),
                   pkt(1.03, C, S, PSH | ACK, seq=1, plen=517, prefix=HELLO),
                   pkt(1.05, S, C, PSH | ACK, seq=1, plen=1400, prefix=b"\x16\x03\x03\x00\x30\x02"),
                   pkt(1.06, C, S, PSH | ACK, seq=518, plen=126, prefix=b"\x14\x03\x03\x00\x01\x01")]
        flows = assemble_tls_flows(packets)
        self.assertEqual(len(flows), 1)
        f = flows[0]
        self.assertEqual((f.client_ip, f.client_port, f.server_ip, f.server_port), ("10.0.0.1", 50000, "9.9.9.9", 4431))
        self.assertEqual(f.seq, [517, -1400, 126])
        self.assertEqual(f.times, [0.03, 0.05, 0.06])     # start_ts(SYN 1.0) 대비 경과 초
        self.assertFalse(f.midstream)
        self.assertEqual(f.payload_packets, 3)

    def test_first_client_and_first_server_payload_prefixes_are_kept_as_hello_bytes(self):
        sh = b"\x16\x03\x03\x00\x30\x02"
        packets = [pkt(1.0, C, S, SYN), pkt(1.1, C, S, PSH | ACK, plen=517, prefix=HELLO),
                   pkt(1.2, S, C, PSH | ACK, plen=900, prefix=sh), pkt(1.3, S, C, PSH | ACK, plen=500, prefix=b"\x16\x03\x03\x0b\x00\x0b")]
        f = assemble_tls_flows(packets)[0]
        self.assertEqual((f.hello, f.server_hello), (HELLO, sh))

    def test_plaintext_first_payload_is_not_a_tls_flow(self):
        packets = [pkt(1.0, C, ("9.9.9.9", 80), SYN), pkt(1.1, C, ("9.9.9.9", 80), PSH | ACK, plen=100, prefix=b"GET / ")]
        self.assertEqual(assemble_tls_flows(packets), [])

    def test_client_hello_without_a_syn_is_marked_midstream(self):
        packets = [pkt(1.0, C, S, PSH | ACK, plen=517, prefix=HELLO), pkt(1.1, S, C, PSH | ACK, plen=900, prefix=b"\x16\x03\x03\x00\x30\x02")]
        f = assemble_tls_flows(packets)[0]
        self.assertTrue(f.midstream)
        self.assertEqual(f.seq, [517, -900])

    def test_retransmitted_segments_are_not_counted_twice(self):
        packets = [pkt(1.0, C, S, SYN), pkt(1.1, C, S, PSH | ACK, seq=1, plen=517, prefix=HELLO),
                   pkt(1.2, C, S, PSH | ACK, seq=1, plen=517, prefix=HELLO),      # 완전한 재전송
                   pkt(1.3, S, C, PSH | ACK, seq=1, plen=700, prefix=b"\x16\x03\x03\x00\x30\x02")]
        f = assemble_tls_flows(packets)[0]
        self.assertEqual(f.seq, [517, -700])
        self.assertEqual(f.retransmissions, 1)

    def test_end_evidence_is_rst_or_both_fins_and_nan_otherwise(self):
        def flow(extra):
            base = [pkt(1.0, C, S, SYN), pkt(1.1, C, S, PSH | ACK, plen=517, prefix=HELLO)]
            return assemble_tls_flows(base + extra)[0]

        self.assertAlmostEqual(flow([pkt(2.0, S, C, RST)]).end_s, 1.0)                                      # RST 2.0 − 시작 1.0
        self.assertAlmostEqual(flow([pkt(2.0, C, S, FIN | ACK), pkt(2.5, S, C, FIN | ACK)]).end_s, 1.5)    # 양방향 FIN 완료 시점
        self.assertTrue(np.isnan(flow([pkt(2.0, C, S, FIN | ACK)]).end_s))                                  # FIN 한쪽뿐은 근거 아님
        self.assertTrue(np.isnan(flow([]).end_s))

    def test_new_syn_after_a_closed_connection_starts_a_new_flow(self):
        first = [pkt(1.0, C, S, SYN), pkt(1.1, C, S, PSH | ACK, plen=517, prefix=HELLO), pkt(1.5, S, C, RST)]
        second = [pkt(5.0, C, S, SYN), pkt(5.1, C, S, PSH | ACK, plen=330, prefix=HELLO)]
        flows = assemble_tls_flows(first + second)
        self.assertEqual([f.seq for f in flows], [[517], [330]])


class PcapReaderTests(unittest.TestCase):
    def test_reader_yields_the_first_six_payload_bytes_for_tcp_packets(self):
        payload = HELLO + b"\x00" * 20
        tcp = struct.pack(">HHIIBBHHH", 50000, 4431, 1, 0, 5 << 4, PSH | ACK, 65535, 0, 0) + payload
        ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp), 0, 0, 64, 6, 0, bytes([10, 0, 0, 1]), bytes([9, 9, 9, 9])) + tcp
        frame = b"\x00" * 12 + b"\x08\x00" + ip
        data = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1) + struct.pack("<IIII", 1, 500000, len(frame), len(frame)) + frame
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.pcap")
            with open(path, "wb") as f:
                f.write(data)
            got = list(iter_packets_with_prefix(path))
        self.assertEqual(len(got), 1)
        ts, src, sport, dst, dport, flags, seq, plen, prefix = got[0]
        self.assertEqual((src, sport, dst, dport, plen, prefix), ("10.0.0.1", 50000, "9.9.9.9", 4431, len(payload), HELLO))


if __name__ == "__main__":
    unittest.main()
