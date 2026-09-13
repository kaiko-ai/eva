"""3D-RAD dataset tests."""

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from torchvision import tv_tensors

from eva.language.data.messages import UserMessage
from eva.multimodal.data.datasets.multiple_choice import three_d_rad
from eva.multimodal.data.datasets.typings import TextImageSample
from eva.multimodal.utils.text.messages import format_huggingface_message


@pytest.fixture(autouse=True)
def use_test_volume_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use compact arrays while retaining the official 32-slice depth."""
    monkeypatch.setattr(three_d_rad.ThreeDRAD, "_expected_volume_shape", (1, 32, 8, 8))


@pytest.fixture
def three_d_rad_root(tmp_path: Path) -> Path:
    """Create a small local 3D-RAD fixture."""
    _write_fixture(tmp_path)
    return tmp_path


@pytest.fixture
def three_d_rad_dataset(three_d_rad_root: Path) -> three_d_rad.ThreeDRAD:
    """Create and validate a small 3D-RAD dataset."""
    dataset = three_d_rad.ThreeDRAD(root=str(three_d_rad_root), num_slices=3)
    dataset._expected_metadata_file_count = 1
    dataset._expected_length = 1
    dataset.configure()
    dataset.validate()
    return dataset


def test_sample(three_d_rad_dataset: three_d_rad.ThreeDRAD) -> None:
    """Test closed-question filtering and the public sample format."""
    assert len(three_d_rad_dataset) == 1
    sample = three_d_rad_dataset[0]

    assert isinstance(sample, TextImageSample)
    assert isinstance(sample.text[0], UserMessage)
    assert "Is a lung nodule present?" in str(sample.text[0].content)
    assert "A. Yes" in str(sample.text[0].content)
    assert len(sample.images) == 3
    assert all(isinstance(image, tv_tensors.Image) for image in sample.images)
    assert all(tuple(image.shape) == (3, 8, 8) for image in sample.images)
    assert sample.target == 0
    assert sample.metadata is not None
    assert sample.metadata["answer"] == "Yes"
    assert sample.metadata["slice_indices"] == [0, 15, 31]


def test_default_loads_all_32_slices(three_d_rad_root: Path) -> None:
    """Test the default complete axial stack and message formatting."""
    dataset = three_d_rad.ThreeDRAD(root=str(three_d_rad_root))
    dataset.configure()
    sample = dataset[0]

    assert len(sample.images) == 32
    assert sample.metadata is not None
    assert sample.metadata["input_representation"] == "ordered_axial_multi_image"
    assert sample.metadata["slice_sampling"] == "all_axial"
    assert sample.metadata["slice_indices"] == list(range(32))

    formatted = format_huggingface_message(sample.text, sample.images, image_position="before_text")
    assert len([item for item in formatted[0]["content"] if item["type"] == "image"]) == 32


def test_uniform_slice_sampling_preserves_intensity_scale(three_d_rad_root: Path) -> None:
    """Test deterministic subsampling without per-slice normalization."""
    dataset = three_d_rad.ThreeDRAD(root=str(three_d_rad_root), num_slices=7)
    dataset.configure()

    images = dataset.load_images(0)
    metadata = dataset.load_metadata(0)

    assert metadata["slice_sampling"] == "uniform_axial"
    assert metadata["slice_indices"] == [0, 5, 10, 15, 20, 25, 31]
    assert [int(image[0, 0, 0]) for image in images] == [0, 41, 82, 123, 164, 205, 255]

    middle_slice = three_d_rad.ThreeDRAD(root=str(three_d_rad_root), num_slices=1)
    middle_slice.configure()
    assert middle_slice.load_metadata(0)["slice_indices"] == [16]


def test_download_occurs_only_during_prepare_data(tmp_path: Path) -> None:
    """Test that dataset construction never starts a download."""
    dataset = three_d_rad.ThreeDRAD(root=str(tmp_path), download=True)

    with mock.patch.object(dataset, "_download_dataset") as download_dataset:
        download_dataset.assert_not_called()
        dataset.prepare_data()

    download_dataset.assert_called_once_with()


def test_downloads_metadata_and_images_separately(tmp_path: Path) -> None:
    """Test the two official download steps and successful archive cleanup."""
    dataset = three_d_rad.ThreeDRAD(root=str(tmp_path), download=True)

    def fake_download(**kwargs) -> None:
        if kwargs["allow_patterns"] == ["Images/test.zip"]:
            (tmp_path / "Images").mkdir(parents=True)
            (tmp_path / "Images" / "test.zip").write_bytes(b"archive")

    with (
        mock.patch.object(dataset, "_is_complete", return_value=False),
        mock.patch.object(dataset, "_metadata_is_complete", side_effect=[False, True]),
        mock.patch.object(dataset, "_images_are_complete", side_effect=[False, True]),
        mock.patch.object(
            three_d_rad.huggingface_hub, "snapshot_download", side_effect=fake_download
        ) as snapshot_download,
        mock.patch.object(three_d_rad.utils, "extract_archive") as extract_archive,
    ):
        dataset.prepare_data()

    assert [call.kwargs["allow_patterns"] for call in snapshot_download.call_args_list] == [
        ["README.md", "test/**"],
        ["Images/test.zip"],
    ]
    extract_archive.assert_called_once()
    assert not (tmp_path / "Images" / "test.zip").exists()


def test_failed_extraction_retains_archive(tmp_path: Path) -> None:
    """Test that an incomplete extraction retains the archive for recovery."""
    dataset = three_d_rad.ThreeDRAD(root=str(tmp_path), download=True)

    def fake_download(**kwargs) -> None:
        (tmp_path / "Images").mkdir(parents=True)
        (tmp_path / "Images" / "test.zip").write_bytes(b"archive")

    with (
        mock.patch.object(dataset, "_is_complete", return_value=False),
        mock.patch.object(dataset, "_metadata_is_complete", return_value=True),
        mock.patch.object(dataset, "_images_are_complete", return_value=False),
        mock.patch.object(
            three_d_rad.huggingface_hub, "snapshot_download", side_effect=fake_download
        ),
        mock.patch.object(three_d_rad.utils, "extract_archive"),
        pytest.raises(RuntimeError, match="archive was retained"),
    ):
        dataset.prepare_data()

    assert (tmp_path / "Images" / "test.zip").is_file()


def test_missing_metadata_is_reported(tmp_path: Path) -> None:
    """Test the error for unavailable metadata."""
    dataset = three_d_rad.ThreeDRAD(root=str(tmp_path))

    with pytest.raises(FileNotFoundError, match="Set download=True"):
        dataset.configure()


def test_missing_metadata_column_is_reported(three_d_rad_root: Path) -> None:
    """Test malformed metadata handling."""
    csv_path = next((three_d_rad_root / "test").rglob("*.csv"))
    pd.read_csv(csv_path).drop(columns=["AnswerChoice"]).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="missing columns: AnswerChoice"):
        three_d_rad.ThreeDRAD(root=str(three_d_rad_root)).configure()


def test_missing_referenced_volume_fails_validation(three_d_rad_root: Path) -> None:
    """Test that validation checks every volume referenced by a closed question."""
    dataset = three_d_rad.ThreeDRAD(root=str(three_d_rad_root))
    dataset._expected_metadata_file_count = 1
    dataset._expected_length = 1
    dataset.configure()
    next((three_d_rad_root / "Images").rglob("test_2_a_1.npy")).unlink()

    with pytest.raises(ValueError, match="volumes.*missing"):
        dataset.validate()


@pytest.mark.parametrize(
    "volume, error",
    [
        (np.zeros((1, 31, 8, 8), dtype=np.float32), "Expected official 3D-RAD shape"),
        (np.zeros((1, 32, 8, 8), dtype=np.float64), "Expected float32"),
    ],
)
def test_invalid_volume_header_is_reported(
    three_d_rad_root: Path, volume: np.ndarray, error: str
) -> None:
    """Test strict shape and dtype checks when loading a volume."""
    np.save(next((three_d_rad_root / "Images").rglob("test_2_a_1.npy")), volume)
    dataset = three_d_rad.ThreeDRAD(root=str(three_d_rad_root))
    dataset.configure()

    with pytest.raises(ValueError, match=error):
        dataset.load_images(0)


def test_non_finite_voxel_value_is_reported(three_d_rad_root: Path) -> None:
    """Test that non-finite voxel values fail loading."""
    volume = np.zeros((1, 32, 8, 8), dtype=np.float32)
    volume[0, 0, 0, 0] = np.nan
    np.save(next((three_d_rad_root / "Images").rglob("test_2_a_1.npy")), volume)
    dataset = three_d_rad.ThreeDRAD(root=str(three_d_rad_root))
    dataset.configure()

    with pytest.raises(ValueError, match="non-finite values"):
        dataset.load_images(0)


def test_out_of_range_voxels_are_clipped_with_one_warning(three_d_rad_root: Path) -> None:
    """Test tolerant clipping without repeated warnings."""
    volume = np.full((1, 32, 8, 8), 1.5, dtype=np.float32)
    np.save(next((three_d_rad_root / "Images").rglob("test_2_a_1.npy")), volume)
    dataset = three_d_rad.ThreeDRAD(root=str(three_d_rad_root))
    dataset.configure()

    with mock.patch.object(three_d_rad.logger, "warning") as warning:
        images = dataset.load_images(0)

    warning.assert_called_once()
    assert all(int(image[0, 0, 0]) == 255 for image in images)


def test_invalid_options_are_reported(tmp_path: Path) -> None:
    """Test options that can be rejected before accessing data."""
    with pytest.raises(ValueError, match="'test' split"):
        three_d_rad.ThreeDRAD(root=str(tmp_path), split="train")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_slices"):
        three_d_rad.ThreeDRAD(root=str(tmp_path), num_slices=0)
    with pytest.raises(ValueError, match="num_slices"):
        three_d_rad.ThreeDRAD(root=str(tmp_path), num_slices=33)


def test_metadata_completeness_requires_official_file_count(three_d_rad_root: Path) -> None:
    """Test that partial metadata cannot satisfy completeness."""
    dataset = three_d_rad.ThreeDRAD(root=str(three_d_rad_root))
    dataset._expected_metadata_file_count = 2

    assert not dataset._metadata_is_complete()


def _write_fixture(root: Path) -> None:
    metadata_path = root / "test" / "Task1_Image_Observation"
    metadata_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "Task": 1,
                "Subtask": 1,
                "VolumeName": "test_1_a_1.nii.gz",
                "Question": "Where is the nodule?",
                "Answer": "Right upper lobe",
                "QuestionType": "Open",
                "AnswerChoice": "-",
                "Choice A": "-",
                "Choice B": "-",
                "Choice C": "-",
                "Choice D": "-",
            },
            {
                "Task": 4,
                "Subtask": 10,
                "VolumeName": "test_2_a_1.nii.gz",
                "Question": "Is a lung nodule present?",
                "Answer": "Yes",
                "QuestionType": "Close",
                "AnswerChoice": "A",
                "Choice A": "Yes",
                "Choice B": "No",
                "Choice C": "-",
                "Choice D": "-",
            },
        ]
    ).to_csv(metadata_path / "questions.csv", index=False)

    for stem in ("test_1_a_1", "test_2_a_1"):
        patient = "_".join(stem.split("_")[:2])
        study = "_".join(stem.split("_")[:-1])
        volume_path = root / "Images" / "test" / patient / study
        volume_path.mkdir(parents=True, exist_ok=True)
        levels = np.linspace(0, 1, 32, dtype=np.float32)[:, None, None]
        volume = np.broadcast_to(levels, (32, 8, 8))[None]
        np.save(volume_path / f"{stem}.npy", volume)
