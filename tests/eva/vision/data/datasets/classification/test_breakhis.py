"""BreaKHis dataset tests."""

import os
from pathlib import Path
from typing import List, Literal

import pytest
import torch
from PIL import Image
from torchvision import tv_tensors

from eva.vision.data import datasets


@pytest.mark.parametrize(
    "split, index",
    [
        ("train", 0),
        ("train", 1),
        ("val", 0),
    ],
)
def test_sample(breakhis_dataset: datasets.BreaKHis, index: int) -> None:
    """Tests the format of a dataset sample."""
    sample = breakhis_dataset[index]
    # assert data sample is a tuple
    assert isinstance(sample, tuple)
    assert len(sample) == 3
    # assert the format of the `image` and `target`
    image, target, _ = sample
    assert isinstance(image, tv_tensors.Image)
    assert image.shape == (3, 40, 40)
    assert isinstance(target, torch.Tensor)
    assert target in [0, 1, 2, 3, 4, 5, 6, 7]


@pytest.fixture(scope="function")
def breakhis_dataset(split: Literal["train", "val"], assets_path: str) -> datasets.BreaKHis:
    """BreaKHis dataset fixture."""
    dataset = datasets.BreaKHis(
        root=os.path.join(assets_path, "vision", "datasets", "breakhis"),
        split=split,
    )
    dataset.prepare_data()
    dataset.configure()

    return dataset


@pytest.fixture(scope="function")
def synthetic_breakhis_root(tmp_path: Path) -> Path:
    """Creates a synthetic multi-magnification BreaKHis directory tree."""
    patients = [
        ("benign/SOB/fibroadenoma/SOB_B_F_14-9133", "SOB_B_F", "14-9133"),
        ("malignant/SOB/mucinous_carcinoma/SOB_M_MC_14-19979", "SOB_M_MC", "14-19979"),
    ]
    for rel_dir, prefix, patient_id in patients:
        for total_mag in ("40X", "100X", "200X", "400X"):
            mag_num = total_mag[:-1]
            mag_dir = tmp_path / "BreaKHis_v1" / "histology_slides" / "breast" / rel_dir / total_mag
            mag_dir.mkdir(parents=True, exist_ok=True)
            img_path = mag_dir / f"{prefix}-{patient_id}-{mag_num}-001.png"
            Image.new("RGB", (40, 40), color=(128, 64, 32)).save(img_path)
    return tmp_path


def test_default_magnification_selects_40x_total_only(synthetic_breakhis_root: Path) -> None:
    """Tests that the default configuration selects only 40X (4x objective) samples."""
    assert datasets.BreaKHis._default_magnifications == ["40X"]

    dataset = datasets.BreaKHis(root=str(synthetic_breakhis_root), split=None)
    dataset.prepare_data()
    dataset.configure()

    filenames = [dataset.filename(i) for i in range(len(dataset))]
    assert len(filenames) == 2
    assert all(f"{os.sep}40X{os.sep}" in name for name in filenames)


@pytest.mark.parametrize(
    "magnifications",
    [
        ["100X"],
        ["200X"],
        ["400X"],
        ["200X", "400X"],
    ],
)
@pytest.mark.parametrize("split, expected_per_mag", [("train", 1), ("val", 1), (None, 2)])
def test_explicit_magnification_selection(
    synthetic_breakhis_root: Path,
    magnifications: List[Literal["40X", "100X", "200X", "400X"]],
    split: Literal["train", "val"] | None,
    expected_per_mag: int,
) -> None:
    """Tests selecting higher BreaKHis total magnifications while keeping patient splits."""
    dataset = datasets.BreaKHis(
        root=str(synthetic_breakhis_root),
        split=split,
        magnifications=magnifications,
    )
    dataset.prepare_data()
    dataset.configure()

    expected_count = expected_per_mag * len(magnifications)
    assert len(dataset) == expected_count

    filenames = [dataset.filename(i) for i in range(len(dataset))]
    assert all(
        any(f"{os.sep}{mag}{os.sep}" in name for mag in magnifications) for name in filenames
    )
    assert not any(f"{os.sep}40X{os.sep}" in name for name in filenames)
