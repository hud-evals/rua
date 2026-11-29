"""Pinned MuJoCo Menagerie files, fetched once into a cache and checked by sha256."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

MENAGERIE_SHA = "79a68d43c43bf2a2b281495be4c0fe7759506db2"
_URL = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{sha}/{model}/{file}"

MANIFEST: dict[str, dict[str, str]] = {
    "i2rt_yam": {
        "yam.xml": "8df71eb17fb713b610050ceac8978dc04291ca8d136c3cae8401662636505cfa",
        "scene.xml": "ebaec659011610ad1ab91c6e6ff869a8edf8dcd519ac952a0a4ce44ef89df3ca",
        "assets/model2.stl": "5ac61c0313ed00c38655e41681af1b8b307cf8d5ef57209a75f215cea02df754",
        "assets/model2__2.stl": "30dab41f14bae95d737abca3c934eb5d570ab107dff0b40952fbdfb9d07eab79",
        "assets/model2__3.stl": "9fd96f5ad387fe7dd96eaa65e386637800e2f5637b6167fbad4ecb37d8598f47",
        "assets/model2__4.stl": "33c0e7ef538e2c4473efa9c4ef2a8441b6094b65090b4dec71abe82001d974df",
        "assets/model2__5.stl": "09f08e7dead2d6363618471adadb1b94af39e8056676670f3fd21ec06c197b20",
        "assets/model2__6.stl": "888b5919d10dbfb59b964c3cafc2ddbdac3b5426e20dd13bcaf4baedd5ee15c9",
        "assets/model2__7.stl": "2d64b18f1e70b0460eb53335d340b7c879976a3093ec67b07bcb7245e371a91d",
        "assets/model2__8.stl": "db3708da6b14daf3fc9a1909a8325b68f65ff69146cdd20b69a9ddc4ce51f50d",
        "assets/model2__9.stl": "74969d09b8b7f75cc984c5c7e5526d2941c6724f48b3efa1fa8730cc7820f4f5",
        "assets/model2__10.stl": "b879cc07f547b7a2ac52e428dd206e80a0d4b0e805cb56b9a8230df04a690923",
        "assets/model2__11.stl": "af220d2a51e8444392aef36e2fe4a6f69aed22bc292a7f38e54da3b4f5253434",
        "assets/model2__12.stl": "e79614869bd2283f70fafa150ce748d5b6c03377a651448c6fe9893a22f6d1de",
        "assets/model2__13.stl": "32b62f14f00ea82bfc79b935f7dac32c7cb276a3abc0aae8362cbba3fb1326de",
        "assets/model2__14.stl": "72d2178789dd5e0358c2caf9dad90b8881e505f4c52a8d6d18c71b5e93e8c84b",
        "assets/model2__15.stl": "ca8788184d54f30c18482cb9b48dffb010a93dbc029054b6cc515083a740d324",
        "assets/model2__16.stl": "18bb99691eed524393e8f3a0ff29e79d97ab75689bc92144bbdfafa2cc79d37b",
        "assets/model2__17.stl": "6513dbd192d2bf3a4f7016231f1ba5eca93916c9ebfdc334e9b435ca1d302ff6",
    },
}


def menagerie(model: str) -> Path:
    """The cached directory of a pinned Menagerie model, downloading any missing or bad file.

    ``RUA_ASSET_DIR`` replaces the default cache root ``~/.cache/rua``.
    """
    root = Path(os.environ.get("RUA_ASSET_DIR") or Path.home() / ".cache" / "rua")
    target = root / "menagerie" / MENAGERIE_SHA / model
    for name, digest in MANIFEST[model].items():
        path = target / name
        if path.is_file() and _sha256(path.read_bytes()) == digest:
            continue
        _fetch(_URL.format(sha=MENAGERIE_SHA, model=model, file=name), path, digest)
    return target


def _fetch(url: str, path: Path, digest: str) -> None:
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
        data = response.read()
    if _sha256(data) != digest:
        raise RuntimeError(f"{url} does not match its pinned sha256, refusing to cache it")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
    Path(handle.name).replace(path)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
