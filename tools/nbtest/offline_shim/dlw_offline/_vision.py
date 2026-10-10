"""Fake torchvision datasets and pretrained weights."""
from __future__ import annotations

import os
import zlib

from . import log

N_TRAIN = int(os.environ.get("DLW_OFFLINE_N_TRAIN", "512"))
N_TEST = int(os.environ.get("DLW_OFFLINE_N_TEST", "256"))

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CIFAR100_CLASSES = (
    "apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus butterfly "
    "camel can castle caterpillar cattle chair chimpanzee clock cloud cockroach couch crab crocodile cup "
    "dinosaur dolphin elephant flatfish forest fox girl hamster house kangaroo keyboard lamp lawn_mower "
    "leopard lion lizard lobster man maple_tree motorcycle mountain mouse mushroom oak_tree orange orchid "
    "otter palm_tree pear pickup_truck pine_tree plain plate poppy porcupine possum rabbit raccoon ray road "
    "rocket rose sea seal shark shrew skunk skyscraper snail snake spider squirrel streetcar sunflower "
    "sweet_pepper table tank telephone television tiger tractor train trout tulip turtle wardrobe whale "
    "willow_tree wolf woman worm").split()
MNIST_CLASSES = ["0 - zero", "1 - one", "2 - two", "3 - three", "4 - four", "5 - five",
                 "6 - six", "7 - seven", "8 - eight", "9 - nine"]
FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt",
                   "Sneaker", "Bag", "Ankle boot"]
KMNIST_CLASSES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]


def _images(name: str, n: int, shape: tuple[int, int, int], n_classes: int, train: bool):
    """Deterministic uint8 images (N, H, W, C) whose content depends on the
    label, so a model can learn something and loss curves move."""
    import torch

    g = torch.Generator().manual_seed(zlib.crc32(f"{name}|{train}|{n}".encode()))
    h, w, c = shape
    labels = torch.arange(n) % n_classes
    labels = labels[torch.randperm(n, generator=g)]
    tg = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    small = torch.rand(n_classes, c, max(2, h // 7), max(2, w // 7), generator=tg)
    templates = torch.nn.functional.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    x = 0.65 * templates[labels] + 0.35 * torch.rand(n, c, h, w, generator=g)
    x = (x.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()  # (N, H, W, C)
    return x, labels


def _wrap_index(index, n):
    """Real datasets are much larger than the fakes; notebooks that take
    Subset(ds, range(5000)) must still run, so indices wrap around."""
    index = int(index)
    if index >= n:
        return index % n
    return index


def _is_train(args, kwargs, default=True) -> bool:
    if "train" in kwargs:
        return bool(kwargs["train"])
    split = kwargs.get("split")
    if split is None and len(args) >= 1 and isinstance(args[0], str):
        split = args[0]
    if split is None and len(args) >= 1 and isinstance(args[0], bool):
        return args[0]
    if split is None:
        return default
    return str(split).startswith(("train", "trainval", "unlabeled", "extra"))


def _make_dataset_classes():
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.datasets.vision import VisionDataset

    class _FakeBase(VisionDataset):
        _fake_name = "fake"

        def _note(self, train, n):
            log(f"faked torchvision.datasets.{type(self).__name__} "
                f"({'train' if train else 'test/val'}, N={n}, root={self.root!r})")

    # ---------------- MNIST family: .data uint8 tensor (N,28,28), .targets tensor
    class _FakeMNISTLike(_FakeBase):
        classes = MNIST_CLASSES

        def __init__(self, root, *args, transform=None, target_transform=None, download=False, **kwargs):
            if type(self).__name__ == "EMNIST" and args and isinstance(args[0], str):
                kwargs.setdefault("split", args[0])
                args = args[1:]
            super().__init__(root, transform=transform, target_transform=target_transform)
            self.train = _is_train(args, kwargs)
            n = N_TRAIN if self.train else N_TEST
            x, y = _images(type(self).__name__, n, (28, 28, 1), len(self.classes), self.train)
            self.data = x[..., 0]
            self.targets = y
            self._note(self.train, n)

        @property
        def class_to_idx(self):
            return {c: i for i, c in enumerate(self.classes)}

        @property
        def train_data(self):
            return self.data

        @property
        def test_data(self):
            return self.data

        @property
        def train_labels(self):
            return self.targets

        @property
        def test_labels(self):
            return self.targets

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            index = _wrap_index(index, len(self))
            img, target = self.data[index], int(self.targets[index])
            img = Image.fromarray(img.numpy())
            if self.transform is not None:
                img = self.transform(img)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target

    def mnist_like(name, classes):
        return type(name, (_FakeMNISTLike,), {"classes": list(classes)})

    # ---------------- CIFAR: .data uint8 numpy (N,32,32,3), .targets list
    class _FakeCIFAR(_FakeBase):
        classes = CIFAR10_CLASSES

        def __init__(self, root, train=True, transform=None, target_transform=None, download=False, **kwargs):
            super().__init__(root, transform=transform, target_transform=target_transform)
            self.train = bool(train)
            n = N_TRAIN if self.train else N_TEST
            x, y = _images(type(self).__name__, n, (32, 32, 3), len(self.classes), self.train)
            self.data = x.numpy()
            self.targets = [int(t) for t in y]
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            self._note(self.train, n)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            index = _wrap_index(index, len(self))
            img, target = Image.fromarray(self.data[index]), self.targets[index]
            if self.transform is not None:
                img = self.transform(img)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target

    # ---------------- SVHN / STL10: .data uint8 numpy (N,C,H,W), .labels numpy
    class _FakeCHW(_FakeBase):
        _shape = (32, 32, 3)
        classes = [str(i) for i in range(10)]

        def __init__(self, root, split="train", transform=None, target_transform=None, download=False, **kwargs):
            super().__init__(root, transform=transform, target_transform=target_transform)
            self.split = split
            train = _is_train((split,), {})
            n = N_TRAIN if train else N_TEST
            x, y = _images(type(self).__name__, n, self._shape, len(self.classes), train)
            self.data = x.permute(0, 3, 1, 2).contiguous().numpy()
            self.labels = y.numpy().astype(np.int64)
            self._note(train, n)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            index = _wrap_index(index, len(self))
            img = Image.fromarray(np.transpose(self.data[index], (1, 2, 0)))
            target = int(self.labels[index])
            if self.transform is not None:
                img = self.transform(img)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target

    class SVHN(_FakeCHW):
        _shape = (32, 32, 3)

    class STL10(_FakeCHW):
        _shape = (96, 96, 3)
        classes = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]

    # ---------------- folder-style datasets returning PIL images; ._labels list
    class _FakeFolderStyle(_FakeBase):
        _n_classes = 10
        _size = 64

        def __init__(self, root, *args, transform=None, target_transform=None, download=False, **kwargs):
            super().__init__(root, transform=transform, target_transform=target_transform)
            train = _is_train(args, kwargs)
            n = max(64, (N_TRAIN if train else N_TEST) // 2)
            x, y = _images(type(self).__name__, n, (self._size, self._size, 3), self._n_classes, train)
            self._images = x.numpy()
            self._labels = [int(t) for t in y]
            self.targets = self._labels
            self.classes = [f"class_{i}" for i in range(self._n_classes)]
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            self._note(train, n)

        def __len__(self):
            return len(self._labels)

        def __getitem__(self, index):
            index = _wrap_index(index, len(self))
            img, target = Image.fromarray(self._images[index]), self._labels[index]
            if self.transform is not None:
                img = self.transform(img)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target

    def folder_style(name, n_classes):
        return type(name, (_FakeFolderStyle,), {"_n_classes": n_classes})

    classes = {
        "MNIST": mnist_like("MNIST", MNIST_CLASSES),
        "FashionMNIST": mnist_like("FashionMNIST", FASHION_CLASSES),
        "KMNIST": mnist_like("KMNIST", KMNIST_CLASSES),
        "QMNIST": mnist_like("QMNIST", MNIST_CLASSES),
        "EMNIST": mnist_like("EMNIST", [str(i) for i in range(10)] + [chr(c) for c in range(65, 91)]),
        "CIFAR10": type("CIFAR10", (_FakeCIFAR,), {"classes": CIFAR10_CLASSES}),
        "CIFAR100": type("CIFAR100", (_FakeCIFAR,), {"classes": CIFAR100_CLASSES}),
        "SVHN": SVHN,
        "STL10": STL10,
        "Flowers102": folder_style("Flowers102", 102),
        "OxfordIIITPet": folder_style("OxfordIIITPet", 37),
        "Food101": folder_style("Food101", 101),
        "DTD": folder_style("DTD", 47),
        "GTSRB": folder_style("GTSRB", 43),
        "EuroSAT": folder_style("EuroSAT", 10),
        "Caltech101": folder_style("Caltech101", 101),
        "StanfordCars": folder_style("StanfordCars", 196),
        "FGVCAircraft": folder_style("FGVCAircraft", 100),
        "Country211": folder_style("Country211", 211),
        "PCAM": folder_style("PCAM", 2),
    }
    for cls in classes.values():
        cls.__module__ = "torchvision.datasets (DLW_OFFLINE fake)"
    return classes


def patch_datasets(mod) -> None:
    import sys

    for name, cls in _make_dataset_classes().items():
        setattr(mod, name, cls)
        # also replace the defining submodule attribute (torchvision.datasets.mnist.MNIST, ...)
        for sub in ("mnist", "cifar", "svhn", "stl10", "flowers102", "oxford_iiit_pet", "food101",
                    "dtd", "gtsrb", "eurosat", "caltech", "stanford_cars", "fgvc_aircraft",
                    "country211", "pcam"):
            m = sys.modules.get(f"torchvision.datasets.{sub}")
            if m is not None and hasattr(m, name):
                setattr(m, name, cls)


# --------------------------------------------------------------------------
# Pretrained weights: build the architecture, skip loading
# --------------------------------------------------------------------------
class FakeStateDict(dict):
    """Empty state dict that `nn.Module.load_state_dict` accepts as a no-op."""

    def __init__(self, source: str = ""):
        super().__init__()
        self.source = source


def patch_load_state_dict(mod) -> None:
    Module = mod.Module
    if getattr(Module.load_state_dict, "_dlw", False):
        return
    orig = Module.load_state_dict

    def load_state_dict(self, state_dict, *args, **kwargs):
        if isinstance(state_dict, FakeStateDict):
            from torch.nn.modules.module import _IncompatibleKeys

            return _IncompatibleKeys([], [])
        return orig(self, state_dict, *args, **kwargs)

    load_state_dict._dlw = True
    Module.load_state_dict = load_state_dict


def patch_weights(mod) -> None:
    WeightsEnum = mod.WeightsEnum

    def get_state_dict(self, *args, **kwargs):
        log(f"faked pretrained weights {type(self).__name__}.{self.name} (random init, nothing downloaded)")
        return FakeStateDict(getattr(self, "url", ""))

    WeightsEnum.get_state_dict = get_state_dict
    if hasattr(mod, "load_state_dict_from_url"):
        mod.load_state_dict_from_url = _fake_load_state_dict_from_url


def _fake_load_state_dict_from_url(url, *args, **kwargs):
    log(f"faked torch.hub.load_state_dict_from_url({url!r}) -> empty FakeStateDict (random init kept)")
    return FakeStateDict(url)


def patch_torch_hub_state_dict(mod) -> None:
    mod.load_state_dict_from_url = _fake_load_state_dict_from_url
