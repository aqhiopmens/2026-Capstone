"""[탐색적, prereg §17 예정] TLS ClientHello·ServerHello 바이트에서 필드를 읽는다(표준 라이브러리만).
GREASE 값(0x0a0a, 0x1a1a …)은 목록에서 뺀다. 잘린 바이트는 읽은 데까지만 반환하고 complete=False로 표시한다.
"""

import struct


def _grease(value):
    return (value & 0x0F0F) == 0x0A0A and (value >> 8) == (value & 0xFF)


def _u16s(data):
    return [v for v in struct.unpack(">%dH" % (len(data) // 2), data[:len(data) // 2 * 2]) if not _grease(v)]


def _extensions(data, pos, out):
    """pos에서 확장 블록을 읽어 out에 ext_types와 선택 필드를 채운다. 끝까지 읽으면 True."""
    if pos + 2 > len(data):
        return False
    end = pos + 2 + struct.unpack_from(">H", data, pos)[0]
    pos += 2
    while pos + 4 <= min(end, len(data)):
        kind, length = struct.unpack_from(">HH", data, pos)
        body = data[pos + 4:pos + 4 + length]
        if not _grease(kind):
            out["ext_types"].append(kind)
            if kind == 0:
                out["has_sni"] = True
            elif kind == 16 and len(body) >= 2:
                items, i = [], 2
                while i < len(body) and i + 1 + body[i] <= len(body):
                    items.append(body[i + 1:i + 1 + body[i]].decode("latin1"))
                    i += 1 + body[i]
                out["alpn"] = items
            elif kind == 10 and len(body) >= 2:
                out["groups"] = _u16s(body[2:])
            elif kind == 43:
                out["supported_versions"] = _u16s(body[1:]) if len(body) % 2 == 1 else _u16s(body)
        pos += 4 + length
    return end <= len(data)


def parse_client_hello(data):
    """ClientHello 레코드면 필드 dict, 아니면 None."""
    if len(data) < 10 or data[0] != 0x16 or data[5] != 1:
        return None
    out = dict(version=None, ciphers=[], ext_types=[], has_sni=False, alpn=[], groups=[], supported_versions=[], complete=False)
    pos = 9
    if pos + 2 <= len(data):
        out["version"] = struct.unpack_from(">H", data, pos)[0]
    pos += 2 + 32
    if pos >= len(data):
        return out
    pos += 1 + data[pos]                              # session id
    if pos + 2 > len(data):
        return out
    n = struct.unpack_from(">H", data, pos)[0]
    out["ciphers"] = _u16s(data[pos + 2:pos + 2 + n])
    pos += 2 + n
    if pos >= len(data):
        return out
    pos += 1 + data[pos]                              # compression methods
    out["complete"] = _extensions(data, pos, out) if pos < len(data) else pos == len(data)
    return out


def parse_server_hello(data):
    """ServerHello 레코드면 {cipher, ext_types, selected_version, complete}, 아니면 None."""
    if len(data) < 10 or data[0] != 0x16 or data[5] != 2:
        return None
    out = dict(cipher=None, ext_types=[], selected_version=None, complete=False, has_sni=False, alpn=[], groups=[], supported_versions=[])
    pos = 9
    legacy = struct.unpack_from(">H", data, pos)[0] if pos + 2 <= len(data) else None
    pos += 2 + 32
    if pos >= len(data):
        return out
    pos += 1 + data[pos]
    if pos + 3 > len(data):
        return out
    out["cipher"] = struct.unpack_from(">H", data, pos)[0]
    pos += 3                                          # cipher 2 + compression 1
    out["complete"] = _extensions(data, pos, out) if pos < len(data) else pos == len(data)
    out["selected_version"] = out["supported_versions"][0] if out["supported_versions"] else legacy
    return out
