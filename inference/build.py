import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
import zstandard as zstd
from onnx import external_data_helper as external, helper

BASE_SHA = "a80a654bcde4c39ad9e6210cfc810e6071e53f7c9f85bb5deb19008c7bf072ad"
LICENSES = ("BigVGAN-LICENSE.txt", "LICENSE", "Seed-VC-LICENSE.txt",
            "SwiftF0-MIT.txt", "THIRD_PARTY.md", "Whisper-LICENSE.txt")
GROUP = 128


def sha(data):
    return hashlib.sha256(data).hexdigest()


def add(pack, name, data, compress=True):
    item = zipfile.ZipInfo(name)
    item.compress_type = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    pack.writestr(item, data)


def fuse(data):
    model = onnx.load_from_string(data)
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    producer = {k: n for n in graph.node for k in n.output}
    alt = []
    for node in graph.node:
        if not node.name.endswith("/downsample/lowpass/Conv"):
            alt.append(node)
            continue
        base = node.name.removesuffix("/downsample/lowpass/Conv")
        up = producer[nodes[base + "/act/Mul_1"].input[0]]
        conv = producer[producer[up.input[0]].input[0]]
        pad = producer[conv.input[0]]
        if (up.op_type, conv.op_type, pad.op_type) != ("Slice", "ConvTranspose", "Pad"):
            raise ValueError(base)
        args = [pad.input[0], nodes[base + "/act/Exp"].output[0],
                nodes[base + "/act/Mul"].output[0], conv.input[1], node.input[1]]
        alt.append(helper.make_node("FIRSnake", args, list(node.output),
                                    domain="sz.v2", name=base + "/fused"))
    needed = {x.name for x in graph.output}
    live = []
    for node in reversed(alt):
        if needed.intersection(node.output):
            needed.update(node.input)
            live.append(node)
    if sum(n.op_type == "FIRSnake" for n in live) != 109:
        raise ValueError("Unexpected FIR graph")
    del graph.node[:]
    graph.node.extend(reversed(live))
    model.opset_import.extend([helper.make_opsetid("sz.v2", 1)])
    return model.SerializeToString()


def encode(name, tensor, array):
    if (name == "encoder" or array.dtype != np.float32 or array.ndim < 2
            or array.size < 65536 or array.size % GROUP or tensor.startswith("conv_pre.")):
        return array.tobytes(), array, False
    x = array.reshape(-1, GROUP)
    scale = np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1e-24)
    scale = scale / np.float32(16000) * np.float32(24)
    q = np.rint(x / scale).astype("<i2")
    data = scale.tobytes() + q.view("u1").reshape(-1, 2).T.tobytes()
    return data, q * scale, True


def split(pack, name, data, folder):
    model = onnx.load_from_string(data)
    external.convert_model_to_external_data(model, all_tensors_to_one_file=True,
                                            location="weights.bin", size_threshold=4096)
    path = folder / "model.onnx"
    onnx.save_model(model, str(path))
    del model
    graph = path.read_bytes()
    add(pack, name + "/model.onnx", graph)
    info = {"graph_sha256": sha(graph), "tensors": []}
    if name == "vocoder":
        fused = fuse(graph)
        add(pack, name + "/fused.onnx", fused)
        info["fused_sha256"] = sha(fused)
    weights = np.memmap(folder / "weights.bin", mode="r", dtype="u1")
    codec = zstd.ZstdCompressor(level=5, write_checksum=True)
    digest = hashlib.sha256()
    pos = 0
    for t in onnx.load_from_string(graph).graph.initializer:
        if not external.uses_external_data(t):
            continue
        attrs = {k.key: k.value for k in t.external_data}
        if int(attrs["offset"]) != pos or attrs["location"] != "weights.bin":
            raise ValueError(t.name)
        dtype = helper.tensor_dtype_to_np_dtype(t.data_type)
        arr = np.ndarray(tuple(t.dims), dtype=dtype, buffer=weights, offset=pos)
        raw, decoded, mixed = encode(name, t.name, arr)
        digest.update(decoded)
        idx = len(info["tensors"])
        add(pack, f"{name}/{idx}", codec.compress(raw), False)
        info["tensors"].append(dict(name=t.name, shape=list(t.dims), dtype=dtype.str,
                                    offset=pos, size=len(raw), mixed=mixed))
        pos += arr.nbytes
    if pos != weights.size:
        raise ValueError(name)
    info.update(bytes=pos, decoded_sha256=digest.hexdigest())
    return info


def build(root, target):
    data = (root / "manifest.json").read_bytes()
    if sha(data) != BASE_SHA:
        raise ValueError("Source manifest")
    sources = json.loads(data)
    metadata = dict(version="2.1", group=GROUP, sources=sources, graphs={})
    with zipfile.ZipFile(target, "x") as pack:
        for filename in LICENSES:
            key = "licenses/" + filename
            add(pack, key, (root / key).read_bytes())
        for name, entry in sources.items():
            raw = (root / entry["path"]).read_bytes()
            if sha(raw) != entry["sha256"] or len(raw) != entry["bytes"]:
                raise ValueError(name)
            if name in ("encoder", "field", "vocoder"):
                with tempfile.TemporaryDirectory() as tmp:
                    metadata["graphs"][name] = split(pack, name, raw, Path(tmp))
            else:
                add(pack, entry["path"], raw)
            print(name, flush=True)
            del raw
        add(pack, "v2.1.json", json.dumps(metadata, separators=(",", ":")).encode())
    with target.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), target.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    build(args.source, args.target)
