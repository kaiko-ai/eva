"""3D-RAD dataset with text prompts for multimodal VQA."""

import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Set, cast

import huggingface_hub
import numpy as np
import pandas as pd
import torch
from loguru import logger
from torchvision import tv_tensors
from torchvision.datasets import utils
from typing_extensions import override

from eva.language.data.messages import MessageSeries, UserMessage
from eva.language.prompts import templates
from eva.language.prompts.templates.preambles import DEFAULT_QA_PREAMBLE
from eva.multimodal.data.datasets.schemas import TransformsSchema
from eva.multimodal.data.datasets.text_image import TextImageDataset


class ThreeDRAD(TextImageDataset[int]):
    """3D-RAD closed-question subset for multimodal VQA evaluation.

    The official test volumes are normalized ``.npy`` arrays with shape
    ``(1, 32, 256, 256)``. EVA represents a volume as evenly sampled axial
    images so it can be evaluated through the existing multi-image interface.
    By default, all 32 released slices are returned. A smaller, uniformly
    sampled subset can be requested for models with tighter image or token
    limits.

    Source: https://huggingface.co/datasets/Tang-xiaoxiao/3D-RAD
    """

    _dataset_name = "Tang-xiaoxiao/3D-RAD"
    """Hugging Face dataset repository."""

    _dataset_revision = "b8af47782bc74a6ca5e14b77bd52600cd88bcac9"
    """Pinned Hugging Face revision used for reproducible downloads."""

    _expected_length = 29218
    """Expected number of closed questions in the official test split."""

    _expected_volume_shape: tuple[int, int, int, int] = (1, 32, 256, 256)
    """Shape of every volume in the pinned preprocessed test release."""

    _expected_metadata_file_count = 41
    """Number of metadata files in the pinned test release."""

    _required_columns = {
        "Task",
        "Subtask",
        "VolumeName",
        "Question",
        "Answer",
        "QuestionType",
        "AnswerChoice",
        "Choice A",
        "Choice B",
        "Choice C",
        "Choice D",
    }
    """Columns required by the closed-question adapter."""

    _license = "Apache-2.0 (3D-RAD), CC-BY-NC-SA-4.0 (source CT-RATE content)"
    """Dataset license information."""

    _default_prompt_template = templates.JsonMultipleChoicePromptTemplate()
    """Default prompt template for formatting questions."""

    _default_render_kwargs: Dict[str, Any] = {
        "preamble": DEFAULT_QA_PREAMBLE,
        "use_option_letters": True,
    }
    """Default kwargs for the template.render() call."""

    def __init__(
        self,
        root: str,
        split: Literal["test"] = "test",
        download: bool = False,
        transforms: TransformsSchema | None = None,
        num_slices: int = 32,
        prompt_template: templates.PromptTemplate | None = None,
        prompt_render_kwargs: Dict[str, Any] | None = None,
    ) -> None:
        """Initialize the 3D-RAD dataset.

        Args:
            root: Path to the root directory for storing dataset files.
            split: Dataset split. The official release provides test images only.
            download: Whether to download the dataset during ``prepare_data``.
            transforms: Transforms to apply to the data samples.
            num_slices: Maximum number of evenly sampled axial images per CT
                volume. Defaults to all 32 released slices.
            prompt_template: Template used to render multiple-choice questions.
            prompt_render_kwargs: Additional kwargs used to render the prompt.
        """
        super().__init__(transforms=transforms)

        self._root = os.path.abspath(root)
        self._split = split
        self._download = download
        self._num_slices = num_slices
        self._prompt_template = prompt_template or self._default_prompt_template
        self._prompt_render_kwargs = {
            **self._default_render_kwargs,
            **(prompt_render_kwargs or {}),
        }
        self._samples: List[Dict[str, Any]] = []
        self._warned_about_intensity_range = False
        self._validate_options()

    @property
    def classes(self) -> List[str]:
        """Return the answer classes."""
        return ["A", "B", "C", "D"]

    @property
    def class_to_idx(self) -> Dict[str, int]:
        """Return a mapping from answer letters to class indices."""
        return {label: index for index, label in enumerate(self.classes)}

    @property
    def _metadata_path(self) -> Path:
        """Return the path containing the official question CSV files."""
        return Path(self._root, self._split)

    @property
    def _image_path(self) -> Path:
        """Return the path containing extracted CT volumes."""
        return Path(self._root, "Images", self._split)

    @override
    def __len__(self) -> int:
        return len(self._samples)

    @override
    def prepare_data(self) -> None:
        """Download the official test metadata and volumes when requested."""
        if self._download:
            self._download_dataset()

    @override
    def configure(self) -> None:
        """Load closed multiple-choice questions from the official CSV files."""
        csv_paths = sorted(self._metadata_path.rglob("*.csv"))
        if not csv_paths:
            raise FileNotFoundError(
                f"3D-RAD metadata was not found at '{self._metadata_path}'. "
                "Set download=True and call prepare_data(), or provide a valid root path."
            )

        frames = []
        for csv_path in csv_paths:
            frame = pd.read_csv(csv_path)
            missing_columns = self._required_columns.difference(frame.columns)
            if missing_columns:
                missing = ", ".join(sorted(missing_columns))
                raise ValueError(f"3D-RAD metadata '{csv_path}' is missing columns: {missing}.")
            frame["SourceFile"] = str(csv_path.relative_to(self._metadata_path))
            frames.append(frame)

        # The official CSVs use "-" as the sentinel for unavailable options.
        data = pd.concat(frames, ignore_index=True).fillna("-")
        data = cast(pd.DataFrame, data[data["QuestionType"].map(self._is_closed_question)])
        self._validate_closed_rows(data)
        self._samples = [
            {str(key): value for key, value in row.items()} for _, row in data.iterrows()
        ]

    @override
    def validate(self) -> None:
        """Validate options and all assets required by the official benchmark."""
        self._validate_options()

        if not self._metadata_is_complete():
            raise ValueError(
                "3D-RAD metadata does not match the pinned official test file set. "
                "Set download=True to restore the required metadata."
            )
        if len(self) != self._expected_length:
            raise ValueError(
                f"Dataset length mismatch: expected {self._expected_length}, but got {len(self)}."
            )
        if not self._images_are_complete():
            raise ValueError(
                "One or more 3D-RAD volumes referenced by the closed questions are missing."
            )

    @override
    def load_text(self, index: int) -> MessageSeries:
        sample = self._samples[index]
        answer_options = [
            str(sample[f"Choice {letter}"])
            for letter in self.classes
            if str(sample[f"Choice {letter}"]) != "-"
        ]
        prompt = self._prompt_template.render(
            question=str(sample["Question"]),
            context=None,
            answer_options=answer_options,
            **self._prompt_render_kwargs,
        )
        return [UserMessage(content=prompt)]

    @override
    def load_images(self, index: int) -> list[tv_tensors.Image]:
        volume_path = self._volume_path(self._samples[index]["VolumeName"])
        volume = self._load_volume(volume_path)

        return [
            self._slice_to_image(volume[slice_index], volume_path, slice_index)
            for slice_index in self._select_slice_indices(volume.shape[0])
        ]

    @override
    def load_target(self, index: int) -> int:
        answer_letter = str(self._samples[index]["AnswerChoice"]).strip().upper()
        if answer_letter not in self.class_to_idx:
            raise ValueError(
                f"Invalid answer choice at index {index}: expected A-D, got '{answer_letter}'."
            )
        return self.class_to_idx[answer_letter]

    @override
    def load_metadata(self, index: int) -> Dict[str, Any]:
        sample = self._samples[index]
        volume_path = self._volume_path(sample["VolumeName"])
        volume_depth = self._expected_volume_shape[1]
        slice_indices = self._select_slice_indices(volume_depth).tolist()
        slice_sampling = "all_axial" if len(slice_indices) == volume_depth else "uniform_axial"
        return {
            "answer": str(sample["Answer"]),
            "answer_choice": str(sample["AnswerChoice"]),
            "task": int(sample["Task"]),
            "subtask": int(sample["Subtask"]),
            "volume_name": str(sample["VolumeName"]),
            "volume_path": str(volume_path),
            "source_file": str(sample["SourceFile"]),
            "input_representation": "ordered_axial_multi_image",
            "volume_depth": volume_depth,
            "slice_sampling": slice_sampling,
            "requested_num_slices": self._num_slices,
            "num_slices": len(slice_indices),
            "slice_indices": slice_indices,
            "dataset_revision": self._dataset_revision,
        }

    def _select_slice_indices(self, depth: int) -> np.ndarray:
        """Return deterministic, uniformly spaced axial slice indices."""
        count = min(self._num_slices, depth)
        if count == 1:
            return np.array([depth // 2], dtype=np.int64)
        return np.linspace(0, depth - 1, count, dtype=np.int64)

    def _slice_to_image(
        self,
        image: np.ndarray,
        volume_path: Path,
        slice_index: int,
    ) -> tv_tensors.Image:
        """Convert one normalized grayscale slice to a three-channel image."""
        image = np.asarray(image, dtype=np.float32)
        if image.ndim != 2:
            raise ValueError(f"Expected a 2D slice in '{volume_path}', got shape {image.shape}.")
        if not np.isfinite(image).all():
            raise ValueError(
                f"3D-RAD volume '{volume_path}' contains non-finite values at slice {slice_index}."
            )

        minimum = float(image.min())
        maximum = float(image.max())
        if minimum < -1e-6 or maximum > 1.0 + 1e-6:
            if not self._warned_about_intensity_range:
                logger.warning(
                    "3D-RAD contains values outside the released [0, 1] intensity scale; "
                    "out-of-range values will be clipped."
                )
                self._warned_about_intensity_range = True

        # Preserve the shared intensity scale used by the released arrays instead
        # of normalizing individual slices.
        image = np.clip(image, 0.0, 1.0)
        image = np.ascontiguousarray(image * 255, dtype=np.uint8)
        tensor = torch.from_numpy(image).unsqueeze(0).repeat(3, 1, 1)
        return tv_tensors.Image(tensor)

    def _volume_path(self, volume_name: Any) -> Path:
        """Resolve an official volume name to its extracted NPY file."""
        stem = str(volume_name).removesuffix(".nii.gz")
        parts = stem.split("_")
        if len(parts) < 4:
            raise ValueError(f"Unexpected 3D-RAD volume name: {volume_name}")
        patient = "_".join(parts[:2])
        study = "_".join(parts[:-1])
        return self._image_path / patient / study / f"{stem}.npy"

    def _load_volume(self, volume_path: Path) -> np.ndarray:
        """Open one released volume and validate its official header."""
        if not volume_path.is_file():
            raise FileNotFoundError(f"3D-RAD volume not found: {volume_path}")

        volume = np.load(volume_path, mmap_mode="r", allow_pickle=False)
        if tuple(volume.shape) != self._expected_volume_shape:
            raise ValueError(
                f"Expected official 3D-RAD shape {self._expected_volume_shape}, "
                f"got {volume.shape} in '{volume_path}'."
            )
        if volume.dtype != np.float32:
            raise ValueError(
                f"Expected float32 3D-RAD data, got {volume.dtype} in '{volume_path}'."
            )

        image_volume = volume[0]
        return image_volume

    @staticmethod
    def _is_closed_question(question_type: Any) -> bool:
        """Return whether a source question is closed-form."""
        return str(question_type).strip().lower() in {"close", "closed"}

    def _validate_options(self) -> None:
        """Validate options that do not depend on downloaded data."""
        if self._split != "test":
            raise ValueError("3D-RAD currently provides images only for the 'test' split.")
        if not 1 <= self._num_slices <= self._expected_volume_shape[1]:
            raise ValueError(f"num_slices must be between 1 and {self._expected_volume_shape[1]}.")

    def _validate_closed_rows(self, data: pd.DataFrame) -> None:
        """Validate answer labels and options for every closed question."""
        for index, sample in data.iterrows():
            answer_choice = str(sample["AnswerChoice"]).strip().upper()
            if answer_choice not in self.class_to_idx:
                raise ValueError(
                    f"Invalid answer choice in closed 3D-RAD row {index}: "
                    f"expected A-D, got '{answer_choice}'."
                )
            if str(sample[f"Choice {answer_choice}"]) == "-":
                raise ValueError(
                    f"Closed 3D-RAD row {index} targets choice {answer_choice}, "
                    "but that option is missing."
                )

    def _metadata_is_complete(self) -> bool:
        """Return whether the official metadata files are present and readable."""
        csv_paths = sorted(self._metadata_path.rglob("*.csv"))
        if len(csv_paths) != self._expected_metadata_file_count:
            return False
        try:
            return all(
                self._required_columns.issubset(pd.read_csv(path, nrows=0).columns)
                for path in csv_paths
            )
        except (OSError, pd.errors.ParserError):
            return False

    def _referenced_volume_paths(self) -> Set[Path]:
        """Return all volumes referenced by closed questions in local metadata."""
        if self._samples:
            return {self._volume_path(sample["VolumeName"]) for sample in self._samples}

        volume_paths: Set[Path] = set()
        for csv_path in sorted(self._metadata_path.rglob("*.csv")):
            frame = pd.read_csv(csv_path)
            closed = frame["QuestionType"].map(self._is_closed_question)
            volume_paths.update(self._volume_path(name) for name in frame.loc[closed, "VolumeName"])
        return volume_paths

    def _images_are_complete(self) -> bool:
        """Return whether every CT referenced by a closed question is present."""
        try:
            paths = self._referenced_volume_paths()
        except (KeyError, OSError, ValueError, pd.errors.ParserError):
            return False
        if not paths:
            return False
        return all(path.is_file() for path in paths)

    def _is_complete(self) -> bool:
        """Return whether all required closed-question assets are present."""
        return self._metadata_is_complete() and self._images_are_complete()

    def _download_dataset(self) -> None:
        """Download and extract the official 3D-RAD test release."""
        if self._is_complete():
            return

        logger.info(f"Dataset license: {self._license}")
        if not self._metadata_is_complete():
            logger.info("Downloading 3D-RAD test metadata from Hugging Face...")
            huggingface_hub.snapshot_download(
                repo_id=self._dataset_name,
                repo_type="dataset",
                revision=self._dataset_revision,
                local_dir=self._root,
                allow_patterns=["README.md", "test/**"],
            )

        if not self._metadata_is_complete():
            raise RuntimeError(
                "3D-RAD metadata download finished, but the pinned metadata file set is incomplete."
            )

        if self._images_are_complete():
            return

        logger.info("Downloading 3D-RAD test volume archive from Hugging Face...")
        huggingface_hub.snapshot_download(
            repo_id=self._dataset_name,
            repo_type="dataset",
            revision=self._dataset_revision,
            local_dir=self._root,
            allow_patterns=["Images/test.zip"],
        )

        archive_path = Path(self._root, "Images", "test.zip")
        if not archive_path.is_file():
            raise FileNotFoundError(f"Downloaded 3D-RAD archive was not found at '{archive_path}'.")

        logger.info("Extracting 3D-RAD test volumes...")
        utils.extract_archive(
            str(archive_path),
            str(archive_path.parent),
            remove_finished=False,
        )
        if not self._images_are_complete():
            raise RuntimeError(
                "3D-RAD extraction finished, but one or more volumes referenced by the "
                "closed-question metadata are missing. The archive was retained for recovery."
            )
        archive_path.unlink()
