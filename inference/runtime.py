import argparse
import hashlib
import io
import json
import mmap
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import zstandard as zstd


RELEASE = json.loads(Path(__file__).with_name("v2.1.json").read_bytes())


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("SHA256 mismatch")
    return data


def decode(pack, name, graph, group, stream):
    codec = zstd.ZstdDecompressor()
    digest = hashlib.sha256()
    for i, tensor in enumerate(graph["tensors"]):
        block = pack.read(f"{name}/{i}")
        size = tensor["size"]
        if zstd.frame_content_size(block) != size or stream.tell() != tensor["offset"]:
            raise ValueError(tensor["name"])
        raw = codec.decompress(block, max_output_size=size)
        if tensor["mixed"]:
            rows = size // (4 + 2 * group)
            scale = np.frombuffer(raw, "<f4", rows).reshape(-1, 1)
            planes = np.frombuffer(raw, "u1", offset=4 * rows).reshape(2, -1)
            q = planes.T.copy().view("<i2").reshape(rows, group)
            raw = q * scale
        digest.update(raw)
        stream.write(raw)
    if stream.tell() != graph["bytes"] or digest.hexdigest() != graph["decoded_sha256"]:
        raise ValueError(name)


def release_pages(session):
    storage = getattr(session, "_storage", None)
    if storage and hasattr(storage[0]._mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        storage[0]._mmap.madvise(mmap.MADV_DONTNEED)


def create(model, options):
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def mapped(pack, name, info, group, model, options, folder):
    folder = Path(folder)
    path = folder / "weights.bin"
    with path.open("xb") as stream:
        decode(pack, name, info, group, stream)
    graph = folder / "model.onnx"
    graph.write_bytes(model)
    blob = np.memmap(path, mode="r", dtype="u1")
    values = []
    for t in info["tensors"]:
        array = np.ndarray(t["shape"], dtype=t["dtype"], buffer=blob, offset=t["offset"])
        value = ort.OrtValue.ortvalue_from_numpy(array)
        options.add_initializer(t["name"], value)
        values.append(value)
    session = create(str(graph), options)
    session._storage = blob, values
    release_pages(session)
    return session


class Core:
    def __init__(self, archive, *, low_disk=False, library=None, threads=4):
        self.path = Path(archive)
        self.low_disk = low_disk
        self.library = Path(library).resolve(strict=True) if library else None
        if threads < 1:
            raise ValueError("threads")
        self.threads = threads
        self.sessions = {}
        with self.path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != RELEASE["sha256"]:
                raise ValueError("Archive SHA256")
            with zipfile.ZipFile(stream) as pack:
                self.spec = json.loads(pack.read("v2.1.json"))

    def load(self, name):
        if name in self.sessions:
            return self.sessions[name]
        source = self.spec["sources"][name]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.add_session_config_entry("session.disable_prepacking", "1")
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        with zipfile.ZipFile(self.path) as pack:
            if name not in self.spec["graphs"]:
                raw = checked(pack.read(source["path"]), source["sha256"])
                session = create(raw, opts)
            else:
                info = self.spec["graphs"][name]
                group = self.spec["group"]
                if name == "vocoder" and self.library:
                    opts.register_custom_ops_library(str(self.library))
                    model = checked(pack.read(name + "/fused.onnx"), info["fused_sha256"])
                else:
                    model = checked(pack.read(name + "/model.onnx"), info["graph_sha256"])
                if self.low_disk:
                    with io.BytesIO() as buf:
                        decode(pack, name, info, group, buf)
                        with buf.getbuffer() as view:
                            opts.add_external_initializers_from_files_in_memory(
                                ["weights.bin"], [view], [len(view)])
                            session = create(model, opts)
                else:
                    with tempfile.TemporaryDirectory() as folder:
                        session = mapped(pack, name, info, group, model, opts, folder)
        if [x.name for x in session.get_inputs()] != source["inputs"]:
            raise ValueError(name)
        self.sessions[name] = session
        return session

    def preload(self, names=None, workers=2):
        keys = dict.fromkeys(self.spec["sources"] if names is None else names)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(self.load, keys))
        return self

    def run(self, name, inputs):
        session = self.load(name)
        try:
            values = session.run(None, inputs)
            return {key.name: value for key, value in zip(session.get_outputs(), values)}
        finally:
            release_pages(session)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("archive", type=Path)
    cli.add_argument("--low-disk", action="store_true")
    cli.add_argument("--library", type=Path)
    cli.add_argument("--threads", type=int, default=4)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("verify")
    run = commands.add_parser("run")
    run.add_argument("model", choices=RELEASE["models"])
    run.add_argument("inputs", type=Path)
    run.add_argument("outputs", type=Path)
    args = cli.parse_args()
    core = Core(args.archive, low_disk=args.low_disk, library=args.library, threads=args.threads)
    if args.action == "verify":
        core.preload()
        for key in core.spec["sources"]:
            print(key, "OK")
    else:
        with np.load(args.inputs, allow_pickle=False) as files:
            result = core.run(args.model, dict(files))
        with args.outputs.open("xb") as out:
            np.savez(out, **result)
