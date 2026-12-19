"""CLIP image and text encoder built on open_clip.

Frames are made square before CLIP's own preprocessing. Three modes exist so
they can be compared:
  letterbox  the whole frame is scaled to fit inside the square and the empty
             area is filled with the model's mean colour, which becomes zero
             after normalisation (default)
  squash     the whole frame is stretched to the square, using every input
             pixel but distorting shapes
  crop       CLIP's usual behaviour: shortest side resized, centre cut out,
             which discards the left and right edges of a 16:9 frame

Optionally each frame also yields overlapping square tiles ("2x3" means 2 rows by
3 columns). A tile shows part of the frame at higher magnification, so small
objects cover more of CLIP's 224 px input. View 0 is always the full frame.

All returned embeddings are L2-normalised float32 arrays, so the dot product
of an image embedding and a text embedding is their cosine similarity.

Text is encoded over only as many token positions as the longest text in the
batch needs ("trimmed"), instead of CLIP's fixed 77. CLIP's text transformer is
causal: a position attends only to itself and earlier positions, and the text
embedding is read at the end-of-text token, so the padding after it cannot
change the result. Queries are 10 to 30 tokens long, so most of the 77-position
pass was spent on padding. The first call checks the trimmed result against
open_clip's own encode_text and falls back to the full pass if they differ by
more than TRIM_TOLERANCE or if the model is not a plain CLIP text tower.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

logger = logging.getLogger(__name__)

OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
RESIZE_MODES = ("letterbox", "squash", "crop")
WEIGHT_FILES = ("open_clip_model.safetensors", "open_clip_pytorch_model.bin")
TRIM_TOLERANCE = 1e-4
TRIM_PROBE = ("a photo of a white bus", "a photo of someone in light blue reaching toward the drinks on the table")


def letterbox(image_rgb: np.ndarray, size: int, fill_rgb: tuple[int, int, int]) -> np.ndarray:
    """Fit the whole image inside a size x size square without cropping."""
    height, width = image_rgb.shape[:2]
    scale = size / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = cv2.resize(image_rgb, (new_width, new_height), interpolation=cv2.INTER_AREA)
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:, :] = fill_rgb
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


def to_square(image_rgb: np.ndarray, size: int, mode: str, fill_rgb: tuple[int, int, int]) -> np.ndarray:
    """Turn a frame into a size x size image using one of RESIZE_MODES."""
    if mode == "letterbox":
        return letterbox(image_rgb, size, fill_rgb)
    if mode == "squash":
        return cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_AREA)
    if mode == "crop":
        height, width = image_rgb.shape[:2]
        scale = size / min(height, width)
        resized = cv2.resize(
            image_rgb, (max(size, round(width * scale)), max(size, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        top = (resized.shape[0] - size) // 2
        left = (resized.shape[1] - size) // 2
        return np.ascontiguousarray(resized[top:top + size, left:left + size])
    raise ValueError(f"Unknown resize mode '{mode}', expected one of {RESIZE_MODES}")


def parse_tiles(spec: str) -> tuple[int, int]:
    """Turn "2x3" into (2, 3) rows and columns; "none" or "1x1" means no tiles."""
    if spec is None or spec.strip().lower() in ("", "none", "1x1"):
        return (1, 1)
    try:
        rows, cols = (int(part) for part in spec.lower().split("x"))
    except ValueError as error:
        raise ValueError(f"Tiles must look like 2x3, got '{spec}'") from error
    if rows < 1 or cols < 1 or rows * cols > 24:
        raise ValueError(f"Tiles must have between 1 and 24 cells, got '{spec}'")
    return (rows, cols)


def tile_boxes(width: int, height: int, rows: int, cols: int) -> list[tuple[int, int, int]]:
    """Square tiles (x, y, side) laid out in a rows x cols grid that covers the whole frame.

    The side is 2 / (rows + 1) of the shorter frame side, so neighbouring rows
    overlap by half a tile; columns are spread evenly across the width. An object
    smaller than the overlap in both directions lies wholly inside at least one tile.
    """
    if (rows, cols) == (1, 1):
        return []
    side = round(2 * min(width, height) / (rows + 1))
    y_positions = [0] if rows == 1 else [round(i * (height - side) / (rows - 1)) for i in range(rows)]
    x_positions = [0] if cols == 1 else [round(i * (width - side) / (cols - 1)) for i in range(cols)]
    if cols > 1 and (width - side) / (cols - 1) > side:
        raise ValueError(f"{cols} columns of {side} px tiles leave gaps in a {width} px wide frame")
    if cols == 1 and width > side:
        raise ValueError(f"One column of {side} px tiles cannot cover a {width} px wide frame")
    return [(x, y, side) for y in y_positions for x in x_positions]


def tile_overlap(width: int, height: int, rows: int, cols: int) -> tuple[int, int]:
    """Smallest horizontal and vertical overlap between neighbouring tiles, in pixels."""
    boxes = tile_boxes(width, height, rows, cols)
    if not boxes:
        return (width, height)
    side = boxes[0][2]
    xs = sorted({x for x, _, _ in boxes})
    ys = sorted({y for _, y, _ in boxes})
    overlap_x = min((side - (b - a) for a, b in zip(xs, xs[1:])), default=side)
    overlap_y = min((side - (b - a) for a, b in zip(ys, ys[1:])), default=side)
    return (overlap_x, overlap_y)


def _sha256(path: Path) -> str:
    """Checksum of a file, read in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_identity(weights_source: str | None, with_checksum: bool = False) -> dict:
    """Locate the cached weights file and report its Hugging Face revision, size and checksum.

    The revision is the snapshot folder name in the Hugging Face cache, which is
    the commit hash of the model repository the weights were downloaded from.
    """
    identity = {"repo_id": None, "revision": None, "file": None, "size_bytes": None, "sha256": None}
    if not weights_source or "/" not in weights_source or weights_source.startswith("http"):
        return identity
    identity["repo_id"] = weights_source.strip("/")
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return identity
    for name in WEIGHT_FILES:
        try:
            cached = try_to_load_from_cache(identity["repo_id"], name)
        except Exception as error:
            logger.debug("Cache lookup failed for %s: %s", name, error)
            continue
        if isinstance(cached, str) and Path(cached).is_file():
            path = Path(cached)
            identity.update(revision=path.parent.name, file=name, size_bytes=path.stat().st_size)
            if with_checksum:
                identity["sha256"] = _sha256(path)
            break
    return identity


def _find_transform(preprocess, name: str):
    """Return the first transform of the given class name in a Compose, if any."""
    for transform in getattr(preprocess, "transforms", []):
        if type(transform).__name__ == name:
            return transform
    return None


def _model_input_size(model, preprocess) -> int:
    """Read the square input resolution the vision tower expects."""
    size = getattr(getattr(model, "visual", None), "image_size", None)
    if size is None:
        crop = _find_transform(preprocess, "CenterCrop")
        size = getattr(crop, "size", None)
    if size is None:
        raise RuntimeError("Could not determine the model's input image size")
    if isinstance(size, (tuple, list)):
        size = size[0]
    return int(size)


def _mean_colour(preprocess) -> tuple[int, int, int]:
    """Return the normalisation mean as an RGB colour in the 0-255 range."""
    normalize = _find_transform(preprocess, "Normalize")
    mean = getattr(normalize, "mean", None) or OPENAI_MEAN
    return tuple(int(round(float(value) * 255)) for value in mean)


class ClipEncoder:
    """Wraps an open_clip model and returns normalised image and text embeddings."""

    def __init__(
        self,
        model_name: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
        device: str | None = None,
        resize_mode: str = "letterbox",
        tiles: str = "none",
        trim_text: bool = True,
    ):
        if resize_mode not in RESIZE_MODES:
            raise ValueError(f"Unknown resize mode '{resize_mode}', expected one of {RESIZE_MODES}")
        self.model_name = model_name
        self.pretrained = pretrained
        self.resize_mode = resize_mode
        self.tile_grid = parse_tiles(tiles)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        logger.info("Loading %s (%s) on %s", model_name, pretrained, self.device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        model.eval()
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.input_size = _model_input_size(model, preprocess)
        self.pad_colour = _mean_colour(preprocess)
        self._embedding_dim: int | None = None
        self.trim_text = trim_text
        self.trim_check: dict | None = None

    def prepare(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return the square image exactly as it is handed to CLIP."""
        return to_square(image_rgb, self.input_size, self.resize_mode, self.pad_colour)

    def views(self, image_rgb: np.ndarray) -> list[np.ndarray]:
        """The square images CLIP sees for one frame: the full frame, then any tiles."""
        squares = [self.prepare(image_rgb)]
        height, width = image_rgb.shape[:2]
        for x, y, side in tile_boxes(width, height, *self.tile_grid):
            squares.append(to_square(image_rgb[y:y + side, x:x + side], self.input_size, "letterbox", self.pad_colour))
        return squares

    def _encode_squares(self, squares: Sequence[np.ndarray]) -> np.ndarray:
        """Run CLIP on already square images and return unit vectors."""
        batch = torch.stack([self.preprocess(Image.fromarray(square)) for square in squares]).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_image(batch)
        return self._to_unit_numpy(features)

    def encode_images(self, images_rgb: Sequence[np.ndarray]) -> np.ndarray:
        """Encode a batch of RGB frames (full view only) into an (N, D) array of unit vectors."""
        if len(images_rgb) == 0:
            raise ValueError("encode_images needs at least one image")
        return self._encode_squares([self.prepare(image) for image in images_rgb])

    def encode_frame_views(self, images_rgb: Sequence[np.ndarray]) -> np.ndarray:
        """Encode every view of every frame into an (N, V, D) array; view 0 is the full frame."""
        if len(images_rgb) == 0:
            raise ValueError("encode_frame_views needs at least one image")
        per_frame = [self.views(image) for image in images_rgb]
        count = len(per_frame[0])
        if any(len(views) != count for views in per_frame):
            raise ValueError("Every frame in a batch must give the same number of views")
        vectors = self._encode_squares([square for views in per_frame for square in views])
        return vectors.reshape(len(images_rgb), count, -1)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a list of strings into an (N, D) array of unit vectors."""
        if len(texts) == 0:
            raise ValueError("encode_texts needs at least one text")
        tokens = self.tokenizer(list(texts)).to(self.device)
        trimmed = self.trim_text and self.trim_ready()
        with torch.inference_mode():
            features = self._encode_tokens_trimmed(tokens) if trimmed else self.model.encode_text(tokens)
        return self._to_unit_numpy(features)

    def _encode_tokens_trimmed(self, tokens):
        """open_clip's CLIP.encode_text run on the first L token positions only, L = longest text + 1."""
        model = self.model
        if getattr(model, "text_pool_type", "argmax") != "argmax":
            raise ValueError(f"text pooling '{model.text_pool_type}' is not the end-of-text token")
        end = tokens.argmax(dim=-1)
        length = int(end.max().item()) + 1
        transformer = model.transformer
        cast = transformer.get_cast_dtype() if hasattr(transformer, "get_cast_dtype") else model.token_embedding.weight.dtype
        x = model.token_embedding(tokens[:, :length]).to(cast)
        x = x + model.positional_embedding[:length].to(cast)
        x = transformer(x, attn_mask=model.attn_mask[:length, :length])
        x = model.ln_final(x)
        x = x[torch.arange(x.shape[0], device=x.device), end]
        projection = model.text_projection
        if projection is not None:
            x = projection(x) if isinstance(projection, torch.nn.Module) else x @ projection
        return x

    def trim_ready(self) -> bool:
        """Whether trimmed text encoding matches the full 77-position pass; checked once per encoder."""
        if self.trim_check is None:
            try:
                tokens = self.tokenizer(list(TRIM_PROBE)).to(self.device)
                with torch.inference_mode():
                    full = self._to_unit_numpy(self.model.encode_text(tokens))
                    trimmed = self._to_unit_numpy(self._encode_tokens_trimmed(tokens))
                difference = float(np.abs(full - trimmed).max())
                self.trim_check = {"used": difference < TRIM_TOLERANCE, "max_difference": difference}
                if not self.trim_check["used"]:
                    logger.warning("Trimmed text encoding differs by %.2e; using the full 77-token pass", difference)
            except Exception as error:
                logger.warning("Trimmed text encoding unavailable (%s); using the full 77-token pass", error)
                self.trim_check = {"used": False, "max_difference": None, "error": str(error)}
        return bool(self.trim_check["used"])

    @staticmethod
    def _to_unit_numpy(features) -> np.ndarray:
        """Convert model output to float32 numpy rows with length 1."""
        array = features.float().cpu().numpy()
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        return (array / np.maximum(norms, 1e-12)).astype(np.float32)

    @property
    def embedding_dim(self) -> int:
        """Length of one embedding vector, measured once on a short text."""
        if self._embedding_dim is None:
            self._embedding_dim = int(self.encode_texts(["a photo"]).shape[1])
        return self._embedding_dim

    @property
    def weights_source(self) -> str | None:
        """Hugging Face repository (or URL) that open_clip loads these weights from."""
        try:
            config = open_clip.get_pretrained_cfg(self.model_name, self.pretrained)
        except Exception as error:
            logger.debug("Could not read pretrained config: %s", error)
            return None
        source = config.get("hf_hub") or config.get("url") or None
        return source.strip("/") if source else None

    def describe(self, with_checksum: bool = True) -> dict:
        """Identifiers and settings to record next to an index."""
        detail = f", pad colour {self.pad_colour}" if self.resize_mode == "letterbox" else ""
        return {
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "weights_source": self.weights_source,
            "weights": weights_identity(self.weights_source, with_checksum),
            "input_size": self.input_size,
            "embedding_dim": self.embedding_dim,
            "resize_mode": self.resize_mode,
            "tiles": "none" if self.tile_grid == (1, 1) else f"{self.tile_grid[0]}x{self.tile_grid[1]}",
            "views_per_frame": 1 + (0 if self.tile_grid == (1, 1) else self.tile_grid[0] * self.tile_grid[1]),
            "preprocessing": f"{self.resize_mode} to {self.input_size}x{self.input_size}{detail}, then open_clip preprocess",
            "device": self.device,
            "torch_version": torch.__version__,
            "open_clip_version": getattr(open_clip, "__version__", "unknown"),
        }


DEFAULT_CHECK_TEXTS = [
    "a large white bus in a parking lot",
    "a person riding a bicycle",
    "a person walking across a parking lot",
    "people sitting on benches in a waiting room",
]


def main() -> None:
    """Command-line check: encode a few frames and print their similarity to some texts."""
    from retrieval.video import sample_frames

    parser = argparse.ArgumentParser(description="Sanity-check the CLIP encoder on frames of one video.")
    parser.add_argument("video", help="Path to a video file")
    parser.add_argument("--times", type=float, nargs="+", default=[5.0, 16.0, 36.0, 52.5], help="Seconds to test")
    parser.add_argument("--texts", nargs="+", default=DEFAULT_CHECK_TEXTS, help="Texts to compare against")
    parser.add_argument("--preview", default=None, help="Optional PNG path showing what CLIP sees")
    parser.add_argument("--model", default="ViT-B-32-quickgelu")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--resize-mode", choices=RESIZE_MODES, default="letterbox")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    start = time.perf_counter()
    encoder = ClipEncoder(args.model, args.pretrained, resize_mode=args.resize_mode)
    logger.info("Model loaded in %.2f s", time.perf_counter() - start)
    for key, value in encoder.describe().items():
        logger.info("  %s: %s", key, value)

    frames = {frame.time_s: frame for frame in sample_frames(args.video, 2.0)}
    chosen = [frames[min(frames, key=lambda t: abs(t - wanted))] for wanted in args.times]

    start = time.perf_counter()
    image_vectors = encoder.encode_images([frame.image_rgb for frame in chosen])
    elapsed = time.perf_counter() - start
    logger.info("Encoded %d frames in %.3f s (%.1f ms per frame)", len(chosen), elapsed, 1000 * elapsed / len(chosen))

    text_vectors = encoder.encode_texts(args.texts)
    similarity = image_vectors @ text_vectors.T

    print("\nCosine similarity (rows = frames, columns = texts)")
    for index, text in enumerate(args.texts):
        print(f"  T{index}: {text}")
    print("  time_s  " + "  ".join(f"  T{index} " for index in range(len(args.texts))))
    for frame, row in zip(chosen, similarity):
        best = int(np.argmax(row))
        cells = "  ".join(f"{value:.3f}" + ("*" if column == best else " ") for column, value in enumerate(row))
        print(f"  {frame.time_s:6.1f}  {cells}")

    if args.preview:
        strip = np.hstack([encoder.prepare(frame.image_rgb) for frame in chosen])
        Image.fromarray(strip).save(args.preview)
        logger.info("Saved what CLIP sees to %s", args.preview)


if __name__ == "__main__":
    main()
