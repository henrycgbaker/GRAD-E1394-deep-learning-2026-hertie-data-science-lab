"""Fake plain-file downloads; refuse every other network call loudly."""
from __future__ import annotations

import csv
import io
import json
import os
import tarfile
import tempfile
import zipfile

from . import DLWOfflineNetworkError, log
from . import _synth as S
from . import registry as R


# --------------------------------------------------------------------------
# Synthetic file contents
# --------------------------------------------------------------------------
def _names(r) -> str:
    syll = ["an", "el", "ia", "ar", "on", "ly", "en", "is", "ra", "mi", "ko", "ta", "le", "na"]
    out = list(R.NAMES)
    while len(out) < 3000:
        out.append(r.choice(R.NAMES)[:r.randint(2, 4)] + "".join(r.choice(syll) for _ in range(r.randint(0, 2))))
    return "\n".join(out) + "\n"


def _fake_foreign(r, s: str) -> str:
    # deterministic "translation": reversed word order + accented endings
    return " ".join(w[::-1] + r.choice(["é", "e", "à", "o", "en"]) for w in s.rstrip(".").split()[::-1]) + "."


def _tsv_pairs(r) -> str:
    lines = []
    for _ in range(2000):
        src = S.sentence(r, n_words=r.randint(2, 8))
        lines.append(f"{src}\t{_fake_foreign(r, src)}\tCC-BY 2.0 (France) Attribution: tatoeba.org (synthetic)")
    return "\n".join(lines) + "\n"


def _csv_value(col: str, r, i: int):
    c = col.lower()
    if c in ("sentiment", "polarity"):
        return r.choice(["positive", "negative"])
    if c in ("label", "labels", "target", "y", "class", "survived", "category"):
        return r.randint(0, 1)
    if c.endswith("id") or c in ("idx", "index"):
        return i
    if c in ("age", "fare", "price", "score", "value", "x"):
        return round(r.uniform(0, 80), 2)
    if c in ("sex", "gender"):
        return r.choice(["male", "female"])
    if c.startswith("pclass"):
        return r.randint(1, 3)
    if c in ("date", "time", "timestamp"):
        return f"2025-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
    if c in ("tgt", "target_text", "fr", "de", "es", "translation"):
        return _fake_foreign(r, S.sentence(r, n_words=r.randint(3, 10)))
    return S.sentence(r)


def _csv(r, cols: list[str], n: int = 400) -> str:
    # A column spec "name=a|b|c" makes a categorical column drawn from those values
    # (header "name"); plain names keep the guessing rules of _csv_value.
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([c.split("=", 1)[0] for c in cols])
    for i in range(n):
        w.writerow([r.choice(c.split("=", 1)[1].split("|")) if "=" in c else _csv_value(c, r, i)
                    for c in cols])
    return buf.getvalue()


def synthesise(url: str) -> tuple[bytes, str] | None:
    """Return (content, kind) for a URL we know how to fake, else None."""
    low = url.lower()
    if any(h in low for h in ("huggingface.co/", "hf.co/", "download.pytorch.org/")) and not any(
            __import__("re").search(p, low) for p in getattr(R, "PLAIN_FILE_ALLOW", [])):
        return None  # these must go through the library-level fakes, never as plain files
    hit = R.classify_url(url)
    if hit is None:
        return None
    kind, match = hit
    r = S.rng("url", url)
    return _make(kind, match, r), kind


def _pennfudan(r, n: int = 12) -> bytes:
    """Penn-Fudan-shaped zip: PennFudanPed/PNGImages/*.png (RGB) and
    PennFudanPed/PedMasks/*_mask.png (uint8, 0 = background, 1..k = pedestrian)."""
    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(n):
            h, w = r.randint(140, 200), r.randint(160, 240)
            img = np.full((h, w, 3), r.randint(60, 200), dtype=np.uint8)
            mask = np.zeros((h, w), dtype=np.uint8)
            for k in range(1, r.randint(1, 3) + 1):
                bw, bh = r.randint(15, 40), r.randint(40, 90)
                x0, y0 = r.randint(0, w - bw - 1), r.randint(0, h - bh - 1)
                mask[y0:y0 + bh, x0:x0 + bw] = k
                img[y0:y0 + bh, x0:x0 + bw] = (r.randint(0, 255), r.randint(0, 255), r.randint(0, 255))
            name = f"FudanPed{i + 1:05d}"
            for arr, path in ((img, f"PennFudanPed/PNGImages/{name}.png"),
                              (mask, f"PennFudanPed/PedMasks/{name}_mask.png")):
                b = io.BytesIO()
                Image.fromarray(arr).save(b, format="PNG")
                z.writestr(path, b.getvalue())
        z.writestr("PennFudanPed/readme.txt", "synthetic Penn-Fudan stand-in (DLW_OFFLINE)\n")
    return buf.getvalue()


def _make(kind: str, match, r) -> bytes:
    if kind.startswith(("zip:", "tar.gz:")):
        arch, inner_kind, inner_name = kind.split(":", 2)
        if match is not None and "{" in inner_name:
            inner_name = inner_name.format(*([match.group(0)] + list(match.groups())))
        payload = _make(inner_kind, None, r)
        buf = io.BytesIO()
        if arch == "zip":
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr(inner_name, payload)
        else:
            with tarfile.open(fileobj=buf, mode="w:gz") as t:
                info = tarfile.TarInfo(inner_name)
                info.size = len(payload)
                t.addfile(info, io.BytesIO(payload))
        return buf.getvalue()
    if kind == "pennfudan":
        return _pennfudan(r)
    if kind == "corpus":
        return S.corpus().encode()
    if kind == "names":
        return _names(r).encode()
    if kind == "tsv_pairs":
        return _tsv_pairs(r).encode()
    if kind == "tsv_pairs_prefixed":  # PyTorch eng-fra style: short "I am ... / he is ..." English sides
        pre = ["I am", "I'm", "He is", "She's", "You are", "We're", "They are", "she is", "you're"]
        lines = []
        for _ in range(3000):
            src = f"{r.choice(pre)} {S.sentence(r, n_words=r.randint(1, 6)).lower()}"
            lines.append(f"{src}\t{_fake_foreign(r, src)}")
        return ("\n".join(lines) + "\n").encode()
    if kind == "csv_pairs":
        return _csv(r, ["src", "tgt"]).encode()
    if kind.startswith("csv:"):
        return _csv(r, kind[4:].split(",")).encode()
    if kind == "json":
        return json.dumps([{"text": S.sentence(r), "label": r.randint(0, 1)} for _ in range(200)]).encode()
    if kind == "bytes":
        return bytes(r.getrandbits(8) for _ in range(4096))
    raise ValueError(f"unknown synthetic file kind {kind!r} in registry.URL_RULES")


def _refuse(url: str, via: str):
    msg = (f"{via}: no fake for URL {url!r}. Add a pattern to URL_RULES in "
           f"tools/nbtest/offline_shim/dlw_offline/registry.py if this is a plain file download.")
    log(msg)
    return DLWOfflineNetworkError(f"[DLW_OFFLINE] {msg}")


def _is_passthrough(url: str) -> bool:
    u = url.lower()
    return u.startswith(("file:", "data:")) or "://localhost" in u or "://127.0.0.1" in u


def fake_bytes(url: str, via: str) -> bytes:
    res = synthesise(url)
    if res is None:
        raise _refuse(url, via)
    content, kind = res
    log(f"faked download of {url} ({kind}, {len(content)} bytes) via {via}")
    return content


def fake_to_file(url: str, dest: str | os.PathLike, via: str) -> str:
    content = fake_bytes(url, via)
    dest = os.fspath(dest)
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(dest, "wb") as fh:
        fh.write(content)
    return dest


# --------------------------------------------------------------------------
# urllib
# --------------------------------------------------------------------------
class _FakeHTTPResponse(io.BytesIO):
    def __init__(self, url: str, content: bytes):
        super().__init__(content)
        import email.message

        self.url = url
        self.status = self.code = 200
        self.reason = "OK"
        self.headers = email.message.Message()
        self.headers["Content-Length"] = str(len(content))

    def getcode(self):
        return 200

    def geturl(self):
        return self.url

    def info(self):
        return self.headers

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def getheaders(self):
        return list(self.headers.items())


def patch_urllib(mod) -> None:
    orig_urlopen = mod.urlopen
    orig_urlretrieve = mod.urlretrieve

    def urlopen(url, *args, **kwargs):
        u = url.full_url if hasattr(url, "full_url") else str(url)
        if _is_passthrough(u):
            return orig_urlopen(url, *args, **kwargs)
        return _FakeHTTPResponse(u, fake_bytes(u, "urllib.request.urlopen"))

    def urlretrieve(url, filename=None, reporthook=None, data=None):
        u = str(url)
        if _is_passthrough(u):
            return orig_urlretrieve(url, filename, reporthook, data)
        if filename is None:
            fd, filename = tempfile.mkstemp()
            os.close(fd)
        fake_to_file(u, filename, "urllib.request.urlretrieve")
        resp = _FakeHTTPResponse(u, b"")
        if reporthook:
            size = os.path.getsize(filename)
            reporthook(1, size, size)
        return filename, resp.headers

    mod.urlopen = urlopen
    mod.urlretrieve = urlretrieve


# --------------------------------------------------------------------------
# requests
# --------------------------------------------------------------------------
def patch_requests(mod) -> None:
    from requests.models import Response
    from requests.sessions import Session
    from requests.structures import CaseInsensitiveDict

    orig_request = Session.request

    def request(self, method, url, *args, **kwargs):
        u = str(url)
        if _is_passthrough(u):
            return orig_request(self, method, url, *args, **kwargs)
        content = fake_bytes(u, f"requests.{method.lower()}")
        r = Response()
        r.status_code = 200
        r.reason = "OK"
        r.url = u
        r._content = content
        r._content_consumed = True
        r.raw = io.BytesIO(content)
        r.encoding = "utf-8"
        r.headers = CaseInsensitiveDict({"Content-Length": str(len(content))})
        return r

    Session.request = request


# --------------------------------------------------------------------------
# torch.hub and torchvision download helpers
# --------------------------------------------------------------------------
def patch_torch_hub(mod) -> None:
    def download_url_to_file(url, dst, hash_prefix=None, progress=True):
        fake_to_file(url, dst, "torch.hub.download_url_to_file")

    orig_load = mod.load

    def load(repo_or_dir, model, *args, source="github", **kwargs):
        if source == "local":
            return orig_load(repo_or_dir, model, *args, source=source, **kwargs)
        raise _refuse(f"github:{repo_or_dir}/{model}", "torch.hub.load")

    mod.download_url_to_file = download_url_to_file
    mod.load = load
    # load_state_dict_from_url is patched in _vision (needs the weights sentinel)
    from . import _vision

    _vision.patch_torch_hub_state_dict(mod)


def patch_torchvision_download_utils(mod) -> None:
    def download_url(url, root, filename=None, md5=None, max_redirect_hops=3):
        root = os.path.expanduser(os.fspath(root))
        filename = filename or os.path.basename(url.split("?")[0])
        fake_to_file(url, os.path.join(root, filename), "torchvision download_url")

    def download_and_extract_archive(url, download_root, extract_root=None, filename=None,
                                     md5=None, remove_finished=False):
        download_root = os.path.expanduser(os.fspath(download_root))
        extract_root = extract_root or download_root
        filename = filename or os.path.basename(url.split("?")[0])
        download_url(url, download_root, filename)
        archive = os.path.join(download_root, filename)
        if filename.endswith((".zip", ".tar", ".tar.gz", ".tgz", ".gz", ".bz2", ".xz")):
            mod.extract_archive(archive, extract_root, remove_finished)

    def download_file_from_google_drive(file_id, *a, **k):
        raise _refuse(f"https://drive.google.com/?id={file_id}", "torchvision download_file_from_google_drive")

    mod.download_url = download_url
    mod.download_and_extract_archive = download_and_extract_archive
    mod.download_file_from_google_drive = download_file_from_google_drive
