# 3D-RAD

[3D-RAD](https://huggingface.co/datasets/Tang-xiaoxiao/3D-RAD) is a chest CT visual
question answering dataset. EVA currently supports its closed multiple-choice test questions.

## Raw data

### Key stats

| Modality | Task | Domain | Sample Size | Question Format | License |
|----------|------|--------|-------------|-----------------|---------|
| CT + Text | Multiple Choice (A-D) | Chest CT | 29,218 test | Closed VQA | Apache-2.0 (3D-RAD), CC-BY-NC-SA-4.0 (source CT-RATE content) |

The official test release contains 41 CSV metadata files and 3,039 normalized CT volumes. The
closed-question subset references 1,473 unique volumes. Each volume is stored as an array with
shape `(1, 32, 256, 256)`. EVA represents a volume as an ordered list of axial images so it remains
compatible with the existing multimodal dataset interface.

By default, EVA returns all 32 released axial slices. Set `num_slices` to a smaller value to select
deterministic, uniformly spaced slices for a model with a lower image or visual-token limit. Each
volume is checked as `(1, 32, 256, 256)` with `float32` data when it is loaded.

All 32 slices preserve the complete released visual stack, but remain a multi-image input for 2D
vision-language models. Results from this route should be identified as **all-32 axial multi-image**,
not as native full-3D encoder results.

## Download and preprocessing

Set `download=True` and call `prepare_data()` to download the official test metadata and image
archive. Constructing or importing the dataset does not initiate a download.

```python
from eva.multimodal.data.datasets import ThreeDRAD

dataset = ThreeDRAD(
    root=".data/three_d_rad",
    split="test",
    download=True,
    num_slices=32,
)
dataset.prepare_data()
dataset.setup()
```

The test image archive is approximately 20 GB. Metadata and images are checked independently, so a
missing metadata file does not trigger another image-archive download. Downloads are pinned to a
specific dataset revision for reproducibility. The official release does not include corresponding
training images, so this adapter supports the `test` split only.

The provided EVA configuration is
`configs/multimodal/radiology/online/multiple_choice/three_d_rad.yaml`. Its default batch size is 1
because each sample contains 32 images. Set `NUM_SLICES` only when a model cannot accept the full
stack, and record that setting when comparing results.

The default Qwen2.5-VL configuration uses PyTorch SDPA so it works without the optional
FlashAttention package. Set `ATTN_IMPLEMENTATION=flash_attention_2` only in an environment where
FlashAttention is installed.

Any replacement selected through `MODEL_NAME` must support the configured number of images per
prompt.

EVA preserves the shared fixed intensity scale of the released arrays when converting slices to
RGB; it does not independently normalize each slice. Values outside `[0, 1]` are clipped with a
warning. The arrays do not retain original Hounsfield units, so clinical CT windowing cannot be
reconstructed from this release.

This adapter supplies ordered 2D images. A model integration can consume them as multiple images or
as video frames, depending on the model's supported input format.

## Relevant links

- [3D-RAD Hugging Face dataset](https://huggingface.co/datasets/Tang-xiaoxiao/3D-RAD)
- [3D-RAD source code](https://github.com/Tang-xiaoxiao/3D-RAD)
- [CT-RATE Hugging Face dataset](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE)

## License information

3D-RAD declares Apache-2.0 for the released dataset. Its images are derived from CT-RATE, whose
CC-BY-NC-SA-4.0 source terms continue to apply. Users are responsible for complying with both sets
of terms.
