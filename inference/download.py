import argparse
import hashlib
import os
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://raw.githubusercontent.com/ghehyoein/wuu-tts/v2.1/inference/weights"
SHA256 = "508aa12fbd6847a52d3ee9dfa2ac107c45d94c1fe111550d6fe5fe2df85fe085"
PARTS = (
    "3b2428f3484a4013b6e267499efc8e736b35d97deeea1e0820c3f7f78dd7a8d1",
    "a801ca2ff6371ceef2ccfaa0ecb45760d7d80a3fb12be489e2fd9994ede318a6",
    "ae3742df7314dd72df1961b9e7897efc86ed14a7036df4a23305c0a503df3ed0",
    "9a2f8c08f09e8f95fc2abc327ff0e1fe53ccb33b391f5de4578f722307494176",
    "23c7577a03da8cb7bdc2b873ba1762a31c4cd146120cad383a6d0f99d81d2ef4",
    "9a77b67ac1b7db47b05f248836a363e002c9adc98bf2bd74046376901fbce71f",
    "f7d8acbfdd2633c592012976fd9f3931902932a025a0c02a177e8303631f8029",
    "659d5f096f925defdff200352901978d1a0f376560ba37564df795679bac62c2",
    "06a19fdbf00c8c878221cee3657fa29b6f647872410d821fa07285ee12e781c7",
    "60f9c66e9ac816dd311291dc605d36f6268a9ce88d6452edf07f9125bffe04e4",
    "d52291a54222216cfb2aa42e1bc865754cfc87c82ff9cd20f72e83b9db9f4839",
    "c91a0a4cfd87ff0229ee5f60bead36cf512a55da588f94223e89e0252c03b381",
    "e2b789d96f3161182bb684b15ae47931c7a8cd28182d8a44b9038204130dd749",
    "87988bd216bf66424301192718c0cccacaeabf0c137e6a9b809b822228d7bc04",
    "3378ab91fe85259c79520213515552a3e16888bdd65d0e72dc85d7ede08b8531",
    "8d904c0afc8c65708acdf9497072380752b657b1bae3dd019073e0c679bb681f",
    "ea3dda08ffb4a7bbfcf272c157b559b5b7560425d170373f22f0523a1a3cbcf4",
    "a60330f65b492553b476ba4676fb57de13340eacf425f883db6c983e2c0b2eac",
    "1eeb3f8ee8165bd1f04ffeb107de1aad9bae07809091f9e9708757e8a3c767ce",
    "c1e2cecf208210d24d36a33d9882b59edbde2de88cf70665b7d10ae22af41e0c",
    "299dcf168fcc65bb78ba5920c18225021369ca15fe7a08da6b54c106688f91f5",
    "911de9e6a0b829b6491ae2f9df15a2da8e00c0e52271436ce617bd9978775009",
    "1b90eb129f7ab58ae4502dc9680357c17be0ebc96323e602c14d11f0d38905a7",
    "ceb9d2a62c1708d774ad83103405dd76392745005f9204f5a4c61e6e65acc27c",
    "e79a715b8075756a131360429f9c4b944e923b2df791a207355f50197e3bf305",
    "a8a008e8f52ecdfb79a47d2e499316722f9b6e34196008105e417ddb239e5791",
    "f9432d8ec273beb564c184439b039f05d87376fa77c335646addd2895ff852bd",
    "51f3ac7150c2070e532580856b1d10721d8186863e7daa7a5011daa9a909c716",
    "d68673b2f36ed0c69ac075a8c2404d1efadc7aa89e95d2a19d628ae8b96a6ecd",
    "019e21986a04aaf3eeecc25addacd79d1cb975454950e3b806d967673b8d78d9",
    "463e39d24d0503446ce130f414d95e9ba70ebdb5026893f9e2865f238183781c",
    "02ca5ecb585543fd2859487efbb2bc8401eaeda082b95209b64e20118055eea4",
    "f194cd94b1b8526c1bf50d7b03e53b1d52d307d2f6f01b278d59aab773be4268",
    "1be923f58be20b19c62a132909a15390d7e86ecdd01cb8861ca829bccc95aa2a",
    "f2df04b9aee29f66ba272c83bb7660b4555c958ca5354572d8f9ef6c9c4c480c",
    "75b372731b57776356f0afa5182a2dfe3b36a46779bb57a58fa01044ffc80bba",
    "a3888757fc1a1198165001d97a124be0ea64077d5e673571366d1c2648b549bf",
    "9414c2dc8b918c7c4cea034ce03534744b29cf3d5abb8a270e63f922b8408c96",
    "9635c903ab5d4ab0f80ea39508b25aae26d74f947bb03cc93a594c833419ecc3",
    "417912e48da9dcce5737d5307043293c7e9b83303f08845ad4ba5b7bde7b23bc",
    "cd659a04c142f27f79f78e978b07b7c8548791ff71d5ef590e07dc2f710edde9",
    "a79a49a816b1bd9a916cebb5580952a98744ed815c04a0fe3a3e38b934caf1c3",
    "cf5b1569cd84247c9c2e8596a0214ea9f032f96c6c7156f87bf79bad240f5274",
    "81fbbb2105ba239dbae9015bdf20cd157a93cee2b7e8436757d60352cb3f081c",
    "f0cf6bf3628f96192feb1ba0f9f9ef0df5ac036d3d2bb5b4d19c407471434b2f",
    "f0d474b12ff5519e2d2b71f1e9c80b9c16fa1e09e74210791b90f02ccd9c4a86",
    "8f1643fd734e16b0b98019917e3024ce96f722ce7efdb82d21f8210a88e467ac",
)


def part(index):
    name = f"{index+1:03d}.bin"
    path = Path(__file__).resolve().parent / "weights" / name
    size = min(8388608, 386929739 - 8388608 * index)
    for attempt in range(4):
        try:
            if path.is_file():
                data = path.read_bytes()
            else:
                with urllib.request.urlopen(f"{BASE}/{name}", timeout=90) as response:
                    data = response.read(size + 1)
            if len(data) != size or hashlib.sha256(data).hexdigest() != PARTS[index]:
                raise ValueError(name)
            return data
        except (OSError, urllib.error.URLError) as exc:
            if attempt == 3:
                raise OSError(name) from exc
            time.sleep(2 ** attempt)


def restore(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    digest = hashlib.sha256()
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp, ThreadPoolExecutor(max_workers=4) as pool:
            for offset in range(0, len(PARTS), 4):
                batch = range(offset, min(offset + 4, len(PARTS)))
                for block in pool.map(part, batch):
                    digest.update(block)
                    tmp.write(block)
                print(f"{batch.stop}/{len(PARTS)}", flush=True)
        if digest.hexdigest() != SHA256:
            raise ValueError("SHA256")
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(SHA256, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path, nargs="?", default=Path("Wuu-TTS-2.1-Core.zip"))
    restore(cli.parse_args().output)
