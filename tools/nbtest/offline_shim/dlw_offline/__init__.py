"""dlw_offline — fakes for every download the course notebooks make.

`install()` (called from sitecustomize when DLW_OFFLINE=1) does three things:

1. sets the Hugging Face *_OFFLINE env vars and drops proxy env vars, so that
   anything we do not fake goes straight to the socket guard;
2. installs a socket guard: any connection to a non-loopback address raises
   `DLWOfflineNetworkError` with the destination in the message;
3. registers post-import hooks: when one of the target modules finishes
   importing, the matching `patch_*` function below rewrites it.

The patches live in sibling modules:
    _net.py       urllib / requests / torch.hub / torchvision download helpers
    _vision.py    torchvision.datasets.* and torchvision weights
    _hf.py        transformers from_pretrained / pipeline / hub no-ops
    _datasets.py  datasets.load_dataset
    _evaluate.py  evaluate.load
    registry.py   tables you edit to extend the fakes (dataset schemas,
                  URL patterns, model-name -> family rules)
"""
from __future__ import annotations

import importlib
import importlib.abc
import os
import socket
import sys
import threading

__all__ = ["install", "log", "DLWOfflineNetworkError"]

_INSTALLED = False
_PREFIX = "[DLW_OFFLINE]"


class DLWOfflineNetworkError(ConnectionError):
    """Raised for network access the offline shim does not know how to fake."""


def log(msg: str) -> None:
    print(f"{_PREFIX} {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Post-import hooks
# --------------------------------------------------------------------------
# module name -> list of callables(module)
_HOOKS: dict[str, list] = {}
_DONE: set[tuple[str, int]] = set()
_LOCK = threading.RLock()


def _run_hooks(name: str, module) -> None:
    for i, fn in enumerate(_HOOKS.get(name, [])):
        key = (name, i)
        if key in _DONE:
            continue
        _DONE.add(key)
        try:
            fn(module)
        except Exception as exc:  # a broken fake must be visible, not fatal at import
            import traceback

            log(f"patch for {name} failed: {exc!r}")
            traceback.print_exc()


class _LoaderProxy(importlib.abc.Loader):
    def __init__(self, loader, name):
        self._loader = loader
        self._name = name

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _run_hooks(self._name, module)

    def __getattr__(self, item):  # e.g. get_source, is_package
        return getattr(self._loader, item)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _HOOKS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None and not isinstance(spec.loader, _LoaderProxy):
                    spec.loader = _LoaderProxy(spec.loader, fullname)
                return spec
        return None


def when_imported(name: str, fn) -> None:
    with _LOCK:
        _HOOKS.setdefault(name, []).append(fn)
        mod = sys.modules.get(name)
    if mod is not None:
        _run_hooks(name, mod)


# --------------------------------------------------------------------------
# Socket guard
# --------------------------------------------------------------------------
def _is_local(address) -> bool:
    if not isinstance(address, tuple):  # AF_UNIX path etc.
        return True
    host = str(address[0])
    return (host in ("localhost", "::1", "0.0.0.0", "::") or host.startswith("127.")
            or host.startswith("::ffff:127."))


def _install_socket_guard() -> None:
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not _is_local(address):
            msg = (f"blocked network connection to {address!r}. Nothing in the offline shim "
                   f"fakes this request; either it is a real bug (notebook needs a resource we "
                   f"cannot provide) or the fake needs extending (see tools/nbtest/README.md).")
            log(msg)
            raise DLWOfflineNetworkError(f"{_PREFIX} {msg}")

    def connect(self, address):
        _check(self, address)
        return orig_connect(self, address)

    def connect_ex(self, address):
        _check(self, address)
        return orig_connect_ex(self, address)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(var, None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("WANDB_MODE", "disabled")

    _install_socket_guard()
    sys.meta_path.insert(0, _PostImportFinder())

    from . import _net, _vision, _hf, _datasets, _evaluate

    when_imported("urllib.request", _net.patch_urllib)
    when_imported("requests", _net.patch_requests)
    when_imported("torch.hub", _net.patch_torch_hub)
    when_imported("torchvision.datasets.utils", _net.patch_torchvision_download_utils)

    when_imported("torchvision.datasets", _vision.patch_datasets)
    when_imported("torchvision.models._api", _vision.patch_weights)
    when_imported("torch.nn.modules.module", _vision.patch_load_state_dict)

    when_imported("transformers.configuration_utils", _hf.patch_config)
    when_imported("transformers.generation.configuration_utils", _hf.patch_generation_config)
    when_imported("transformers.modeling_utils", _hf.patch_modeling)
    when_imported("transformers.tokenization_utils_base", _hf.patch_tokenization)
    when_imported("transformers.image_processing_base", _hf.patch_image_processing)
    when_imported("transformers.feature_extraction_utils", _hf.patch_feature_extraction)
    when_imported("transformers.processing_utils", _hf.patch_processing)
    when_imported("transformers.models.auto.auto_factory", _hf.patch_auto_factory)
    when_imported("transformers.models.auto.configuration_auto", _hf.patch_auto_config)
    when_imported("transformers.models.auto.tokenization_auto", _hf.patch_auto_tokenizer)
    when_imported("transformers.models.auto.image_processing_auto", _hf.patch_auto_image_processor)
    when_imported("transformers.models.auto.processing_auto", _hf.patch_auto_processor)
    when_imported("transformers.models.auto.feature_extraction_auto", _hf.patch_auto_feature_extractor)
    when_imported("transformers.trainer", _hf.patch_trainer)
    when_imported("transformers.utils.hub", _hf.patch_push_to_hub_mixin)
    when_imported("huggingface_hub", _hf.patch_huggingface_hub)

    when_imported("datasets", _datasets.patch_datasets)
    when_imported("evaluate", _evaluate.patch_evaluate)

    # scikit-learn fetchers that download (California housing). Additive; guarded so a
    # problem here can never break the other fakes.
    try:
        from . import _sklearn
        when_imported("sklearn.datasets", _sklearn.patch_sklearn_datasets)
    except Exception as exc:  # pragma: no cover
        log(f"sklearn fakes not installed: {exc!r}")
