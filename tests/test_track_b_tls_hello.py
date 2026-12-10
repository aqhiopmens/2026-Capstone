"""[탐색적, prereg §17 예정] ClientHello·ServerHello 필드 파서 테스트. 기대값은 손으로 계산한 값."""

import struct
import unittest

from src.track_b.tls_hello import parse_client_hello, parse_server_hello


def ext(kind, data=b""):
    return struct.pack(">HH", kind, len(data)) + data


def client_hello(ciphers, extensions, version=0x0303, session_id=b""):
    body = struct.pack(">H", version) + b"\x00" * 32 + bytes([len(session_id)]) + session_id
    body += struct.pack(">H", 2 * len(ciphers)) + b"".join(struct.pack(">H", c) for c in ciphers) + b"\x01\x00"
    ext_bytes = b"".join(extensions)
    body += struct.pack(">H", len(ext_bytes)) + ext_bytes
    hs = b"\x01" + struct.pack(">I", len(body))[1:] + body
    return b"\x16\x03\x01" + struct.pack(">H", len(hs)) + hs


def server_hello(cipher, extensions, version=0x0303):
    body = struct.pack(">H", version) + b"\x00" * 32 + b"\x00" + struct.pack(">H", cipher) + b"\x00"
    ext_bytes = b"".join(extensions)
    body += struct.pack(">H", len(ext_bytes)) + ext_bytes
    hs = b"\x02" + struct.pack(">I", len(body))[1:] + body
    return b"\x16\x03\x03" + struct.pack(">H", len(hs)) + hs


class ClientHelloTests(unittest.TestCase):
    def test_fields_are_read_in_order_and_grease_values_are_dropped(self):
        sni = ext(0, struct.pack(">HBH", 0, 0, 11) + b"example.com")   # server_name_list: 길이 0 처리와 무관하게 존재 여부만 본다
        alpn = ext(16, struct.pack(">H", 12) + b"\x02h2\x08http/1.1")
        groups = ext(10, struct.pack(">H", 6) + struct.pack(">HHH", 0x0a0a, 29, 23))
        pkt = client_hello([0x0a0a, 0xc02b, 0x1301], [ext(0x1a1a), sni, alpn, groups, ext(43, b"\x04\x03\x04\x03\x03")])
        h = parse_client_hello(pkt)
        self.assertEqual(h["version"], 0x0303)
        self.assertEqual(h["ciphers"], [0xc02b, 0x1301])            # GREASE 0x0a0a 제외
        self.assertEqual(h["ext_types"], [0, 16, 10, 43])           # GREASE 0x1a1a 제외, 순서 유지
        self.assertTrue(h["has_sni"])
        self.assertEqual(h["alpn"], ["h2", "http/1.1"])
        self.assertEqual(h["groups"], [29, 23])
        self.assertEqual(h["supported_versions"], [0x0304, 0x0303])
        self.assertTrue(h["complete"])

    def test_hello_without_extensions_has_no_sni(self):
        h = parse_client_hello(client_hello([0x002f, 0x0035], []))
        self.assertEqual((h["ciphers"], h["ext_types"], h["has_sni"], h["alpn"]), ([0x2f, 0x35], [], False, []))

    def test_truncated_hello_keeps_what_was_read_and_is_marked_incomplete(self):
        pkt = client_hello([0xc02b], [ext(0), ext(10, struct.pack(">H", 2) + struct.pack(">H", 29))])
        h = parse_client_hello(pkt[:52])      # 확장 길이 필드까지만(확장 본문 없음)
        self.assertFalse(h["complete"])
        self.assertEqual(h["version"], 0x0303)

    def test_non_client_hello_returns_none(self):
        self.assertIsNone(parse_client_hello(b"GET / HTTP/1.1"))
        self.assertIsNone(parse_client_hello(server_hello(0xc02b, [])))


class ServerHelloTests(unittest.TestCase):
    def test_server_hello_gives_cipher_extension_order_and_selected_version(self):
        h = parse_server_hello(server_hello(0x1301, [ext(43, b"\x03\x04"), ext(51, b"\x00\x1d")]))
        self.assertEqual((h["cipher"], h["ext_types"], h["selected_version"]), (0x1301, [43, 51], 0x0304))

    def test_server_hello_without_supported_versions_uses_legacy_version(self):
        h = parse_server_hello(server_hello(0xc02f, [], version=0x0303))
        self.assertEqual((h["cipher"], h["selected_version"]), (0xc02f, 0x0303))

    def test_client_hello_is_not_a_server_hello(self):
        self.assertIsNone(parse_server_hello(client_hello([0xc02b], [])))


if __name__ == "__main__":
    unittest.main()
