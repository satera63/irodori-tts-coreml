#!/usr/bin/env python3
"""text-condition.mlmodelc (main + text64) から main だけの単独形式を作る。

配布物の .mlmodelc を直接書き換える方式:
- model.mil: text64 関数を削除し main のみ残す
- coremldata.bin: ModelDescription protobuf の functionDescriptions(field 20)/
  defaultFunctionName(field 21) を外し、main の入出力を
  input(field 1)/output(field 10) として書き直す。
  ヘッダ(83バイト、offset 75 に protobuf 長 uint64)と末尾レコードは
  単独形式モデル(speaker-condition等)と同じ形に合わせる。
- metadata.json: functions/defaultFunctionName を削除
- weights/weight.bin と analytics/coremldata.bin は無変更でコピー
"""
import json
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "model"
OUT = ROOT / "out" / "text-condition.mlmodelc"


def read_varint(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 127) << s
        if x < 128:
            return r, i
        s += 7


def write_varint(v):
    out = bytearray()
    while True:
        x = v & 127
        v >>= 7
        if v:
            out.append(x | 128)
        else:
            out.append(x)
            return bytes(out)


def parse_fields(b, start, end):
    """(field_number, wire_type, value_bytes_or_int, raw_bytes) のリスト"""
    fields = []
    i = start
    while i < end:
        at = i
        tag, i = read_varint(b, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = read_varint(b, i)
            fields.append((fn, wt, v, b[at:i]))
        elif wt == 2:
            ln, i = read_varint(b, i)
            fields.append((fn, wt, b[i:i + ln], b[at:i + ln]))
            i += ln
        elif wt == 5:
            fields.append((fn, wt, b[i:i + 4], b[at:i + 4]))
            i += 4
        elif wt == 1:
            fields.append((fn, wt, b[i:i + 8], b[at:i + 8]))
            i += 8
        else:
            raise ValueError(f"bad wire type {wt} at {at}")
    assert i == end, (i, end)
    return fields


def len_field(fn, payload):
    return write_varint((fn << 3) | 2) + write_varint(len(payload)) + payload


def convert_coremldata(src: bytes, metadata_field100: bytes) -> bytes:
    header = bytearray(src[:83])
    proto_len = struct.unpack("<Q", src[75:83])[0]
    fields = parse_fields(src, 83, 83 + proto_len)
    funcs = [f for f in fields if f[0] == 20]
    assert len(funcs) == 2, [f[0] for f in fields]
    main = None
    for fn, wt, payload, raw in funcs:
        sub = parse_fields(payload, 0, len(payload))
        name = [s[2] for s in sub if s[0] == 1][0]
        if name == b"main":
            main = sub
    assert main is not None
    out = bytearray()
    for fn, wt, payload, raw in main:
        if fn == 2:      # function input  -> ModelDescription.input (1)
            out += len_field(1, payload)
        elif fn == 3:    # function output -> ModelDescription.output (10)
            out += len_field(10, payload)
    out += metadata_field100  # field 100 (userDefinedMetadata), 単独形式モデルから流用
    struct.pack_into("<Q", header, 75, len(out))
    trailer = src[83 + proto_len:83 + proto_len + 16]  # 単独形式は1レコード
    assert len(trailer) == 16
    return bytes(header) + bytes(out) + trailer


def speaker_metadata_field100() -> bytes:
    b = (ROOT / "compare" / "speaker-condition.coremldata.bin").read_bytes()
    proto_len = struct.unpack("<Q", b[75:83])[0]
    for fn, wt, payload, raw in parse_fields(b, 83, 83 + proto_len):
        if fn == 100:
            return raw
    raise ValueError("field 100 not found")


def convert_mil(src: str) -> str:
    lines = src.splitlines(keepends=True)
    cut = next(i for i, l in enumerate(lines) if l.startswith("    func text64"))
    kept = lines[:cut]
    assert kept[-1].strip() == "} -> (state_workaround, keys, values);", kept[-1]
    return "".join(kept) + "}\n"


def convert_metadata(src: list) -> list:
    d = dict(src[0])
    funcs = d.pop("functions", [])
    assert [f["name"] for f in funcs] == ["main", "text64"]
    d.pop("defaultFunctionName", None)
    # top-level input/output schema は既に main のもの
    assert d["inputSchema"][0]["shape"] == "[1, 32, 768]"
    d["userDefinedMetadata"] = {
        "com.github.apple.coremltools.conversion_date": "2026-12-10",
        "com.github.apple.coremltools.source": "torch==2.5.1",
        "com.github.apple.coremltools.version": "9.0",
        "com.github.apple.coremltools.source_dialect": "TorchScript",
    }
    return [d]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analytics").mkdir(exist_ok=True)
    (OUT / "weights").mkdir(exist_ok=True)

    mil = convert_mil((SRC / "model.mil").read_text())
    (OUT / "model.mil").write_text(mil)

    data = convert_coremldata((SRC / "coremldata.bin").read_bytes(),
                              speaker_metadata_field100())
    (OUT / "coremldata.bin").write_bytes(data)

    meta = convert_metadata(json.loads((SRC / "metadata.json").read_text()))
    (OUT / "metadata.json").write_text(json.dumps(meta))

    shutil.copyfile(SRC / "analytics-coremldata.bin",
                    OUT / "analytics" / "coremldata.bin")

    weight = SRC / "weight.bin"
    if weight.exists():
        shutil.copyfile(weight, OUT / "weights" / "weight.bin")
    else:
        print("WARN: model/weight.bin が無いため weights は未配置", file=sys.stderr)

    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(p.relative_to(OUT), p.stat().st_size)


if __name__ == "__main__":
    main()
