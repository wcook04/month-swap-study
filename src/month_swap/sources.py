"""Pinned public inputs and deterministic file I/O."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def require(condition, message):
    if not condition:
        raise ValueError(message)


def download(url):
    with urlopen(url, timeout=20) as response:
        return response.read()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def atomic_write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(raw)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class PinnedSource:
    filename: str
    url: str
    sha256: str
    attribution_url: str | None = None

    def read(self, cache, fetch):
        path = cache / self.filename
        if path.exists():
            raw = path.read_bytes()
            require(digest(raw) == self.sha256, f"Unexpected cached bytes: {path}")
        elif fetch:
            raw = download(self.url)
            require(digest(raw) == self.sha256, f"Upstream content changed: {self.url}")
            atomic_write(path, raw)
        else:
            raise FileNotFoundError(f"Missing {path}. Fetch the pinned sources with --fetch.")
        return raw

    def receipt(self):
        return {"url": self.attribution_url or self.url, "sha256": self.sha256}


ARTICLE = "https://transformer-circuits.pub/2026/workspace/index.html"
DATA_ROOT = "https://transformer-circuits.pub/2026/workspace/data"
AUTHORS = [
    "Wes Gurnee", "Nicholas Sofroniew", "Adam Pearce", "Mateusz Piotrowski", "Isaac Kauvar",
    "Runjin Chen", "Anna Soligo", "Paul Bogdan", "Euan Ong", "Rowan Wang", "Ben Thompson",
    "David Abrahams", "Subhash Kantamneni", "Emmanuel Ameisen", "Joshua Batson", "Jack Lindsey",
]
APPENDIX = PinnedSource(
    "anthropic-workspace-flex-gen-systematic-appendix.json", f"{DATA_ROOT}/flex-gen-systematic/appendix.json",
    "e12c2982ab2a6c46d9372ff505ca4cbd224ba939ba7263d98a08b5f0b51846dd",
)
FIGURE = PinnedSource(
    "anthropic-workspace-flex-generalization-systematic-data.json", f"{DATA_ROOT}/flex-generalization-systematic/data.json",
    "1fd77c57b646e90c3f96f4fdd56d51dccdbb9976b6e7cee2464f30ec1d2bfa66",
)
MODELS = {
    "qwen05": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987",
               "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"),
    "smol360": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
                "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"),
}
SOURCE_HASHES = {
    "models/qwen05/config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
    "models/qwen05/generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
    "models/qwen05/tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "models/qwen05/tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
    "models/smol360/config.json": "34f7801487078de7e434e19162c497e5cc6ff397080e40e8586627cb68a5168a",
    "models/smol360/generation_config.json": "2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059",
    "models/smol360/tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "models/smol360/tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
}


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch(task):
    root, url, relative, expected = task
    path = root / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as sink:
                temporary_path = Path(sink.name)
                with urlopen(url, timeout=45) as source:
                    shutil.copyfileobj(source, sink, length=4 * 1024 * 1024)
            require(file_digest(temporary_path) == expected, f"Checksum mismatch: {url}")
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    actual = file_digest(path)
    require(actual == expected, f"Checksum mismatch: {path}")
    return {"url": url, "path": relative, "sha256": actual, "bytes": path.stat().st_size}



def fetch_models(root, short_names):
    tasks = []
    for short in short_names:
        model, revision, weight_hash = MODELS[short]
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            relative = f"models/{short}/{name}"
            sha256 = weight_hash if name == "model.safetensors" else SOURCE_HASHES[relative]
            tasks.append((root, f"https://huggingface.co/{model}/resolve/{revision}/{name}", relative, sha256))
    with ThreadPoolExecutor(max_workers=2) as workers:
        receipts = list(workers.map(fetch, tasks))
    return receipts
