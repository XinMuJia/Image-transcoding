"""Pure image-to-C conversion logic for the Image Transcoding Tool."""

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

MODES = {"original": 8, "binary": 1}
DITHER_METHODS = {"none", "floyd", "bayer", "atkinson"}
PRINT_MAX_ROW_BYTES = 48
PRINT_MAX_ROWS = 255
GRAY_LEVEL_BITS = {2: 1, 4: 2, 16: 4, 256: 8}
GRAY_MAX_ROW_BYTES = 0xFFFF
GRAY_MAX_ROWS = 0xFFFF
GS_V0_MODES = (0, 1, 2, 3, 48, 49, 50, 51)
GS_V0_MAX_FIELD = 0xFFFF


@dataclass(frozen=True)
class ConversionConfig:
    char_width: int = 8
    char_height: int = 1
    mode: str = "binary"
    threshold: int = 128
    dither: str = "none"
    resize_width: int | None = 384
    resize_height: int | None = 200
    preserve_aspect: bool = False
    auto_threshold: bool = False
    enhance_details: bool = False
    black_boost: int = 0
    clean_line_noise: bool = False

    @property
    def bits_per_pixel(self) -> int:
        return MODES[self.mode]


@dataclass(frozen=True)
class ConversionResult:
    pixels: np.ndarray
    data: bytes
    width: int
    height: int
    cols: int
    rows: int
    bits_per_pixel: int
    mode: str
    char_width: int = 8
    char_height: int = 1
    # Keep Optional for PyCharm's generated dataclass constructor inference.
    luminance: Optional[np.ndarray] = field(default=None)  # noqa: UP045
    clean_line_noise: bool = False

    @property
    def total_chars(self) -> int:
        return self.cols * self.rows

    @property
    def bytes_per_char(self) -> int:
        return (self.char_width * self.bits_per_pixel + 7) // 8 * self.char_height


def validate_config(config: ConversionConfig) -> None:
    if config.char_width < 1 or config.char_width > 2048:
        raise ValueError("char_width must be between 1 and 2048")
    if config.char_height < 1 or config.char_height > 2048:
        raise ValueError("char_height must be between 1 and 2048")
    if config.mode not in MODES:
        raise ValueError(f"unsupported mode: {config.mode}")
    if not 0 <= config.threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")
    if config.dither not in DITHER_METHODS:
        raise ValueError(f"unsupported dither method: {config.dither}")
    if config.black_boost < -255 or config.black_boost > 255:
        raise ValueError("black_boost must be between -255 and 255")
    for name, value in (("resize_width", config.resize_width), ("resize_height", config.resize_height)):
        if value is not None and (value < 1 or value > 16384):
            raise ValueError(f"{name} must be between 1 and 16384")


def _target_size(image: Image.Image, config: ConversionConfig) -> tuple[int, int]:
    width, height = image.size
    target_width = config.resize_width or width
    target_height = config.resize_height or height
    if config.preserve_aspect and config.resize_width and config.resize_height:
        scale = min(config.resize_width / width, config.resize_height / height)
        target_width = max(1, round(width * scale))
        target_height = max(1, round(height * scale))
    return target_width, target_height


def _flatten_to_rgb(source: Image.Image) -> Image.Image:
    if source.mode in ("RGBA", "LA") or "transparency" in source.info:
        rgba = source.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return source.convert("RGB")


def _color_aware_luminance(image: Image.Image) -> np.ndarray:
    """Use MMJ-style chroma compensation with a neutral-gray-preserving base."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )
    red, green, blue = np.moveaxis(linear, -1, 0)
    x = (0.4124564 * red + 0.3575761 * green + 0.1804375 * blue) / 0.95047
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = (0.0193339 * red + 0.1191920 * green + 0.9503041 * blue) / 1.08883

    delta = 6.0 / 29.0
    limit = delta ** 3

    def lab_curve(value: np.ndarray) -> np.ndarray:
        return np.where(value > limit, np.cbrt(value), value / (3 * delta ** 2) + 4 / 29)

    fx, fy, fz = lab_curve(x), lab_curve(y), lab_curve(z)
    # Encode luminance back into the input gray scale, rather than treating
    # Lab L* as an sRGB gray value. Neutral RGB then agrees with an L image.
    lightness = np.where(y <= 0.0031308, 12.92 * y,
                         1.055 * np.power(y, 1 / 2.4) - 0.055) * 255.0
    channel_a = 500 * (fx - fy)
    channel_b = 200 * (fy - fz)
    chroma = np.hypot(channel_a, channel_b)
    chroma_gain = np.clip(chroma / 36.0, 0.0, 1.25)
    adjustment = (channel_a * 0.62 + channel_b * 0.10) * chroma_gain
    return np.rint(lightness - adjustment).clip(0, 255).astype(np.uint8)


def _resize_image(image: Image.Image, target: tuple[int, int]) -> Image.Image:
    if target == image.size:
        return image
    if target[0] < image.width or target[1] < image.height:
        resampling = Image.Resampling.BOX
    else:
        resampling = Image.Resampling.BICUBIC
    return image.resize(target, resampling)


def _line_art_luminance(image: Image.Image, target: tuple[int, int]) -> np.ndarray:
    """Use the same grayscale space before and after resizing line art."""
    return np.asarray(_resize_image(image.convert("L"), target), dtype=np.uint8)


def _resize_photo(image: Image.Image, target: tuple[int, int]) -> Image.Image:
    """Average shrinking axes; interpolate growing axes without skipping lines."""
    if image.width != target[0]:
        method = Image.Resampling.BOX if target[0] < image.width else Image.Resampling.BICUBIC
        image = image.resize((target[0], image.height), method)
    if image.height != target[1]:
        method = Image.Resampling.BOX if target[1] < image.height else Image.Resampling.BICUBIC
        image = image.resize((image.width, target[1]), method)
    return image


def load_pixels(image_path: str | Path, config: ConversionConfig) -> np.ndarray:
    validate_config(config)
    with Image.open(image_path) as opened:
        source = ImageOps.exif_transpose(opened)
        source.load()
        is_native_gray = source.mode in ("1", "L", "I", "I;16", "F")
        if is_native_gray:
            image = source.convert("L")
            target = _target_size(image, config)
            if config.mode == "binary":
                luminance = _line_art_luminance(image, target)
            else:
                luminance = np.asarray(_resize_photo(image, target), dtype=np.uint8)
        else:
            image = _flatten_to_rgb(source)
            target = _target_size(image, config)
            if config.mode == "binary":
                luminance = _line_art_luminance(image, target)
            else:
                # Resize before allocating floating-point color channels for
                # large photos. Neutral RGB uses the same sampling as L.
                luminance = _color_aware_luminance(_resize_photo(image, target))

        # Grid alignment belongs to storage, not image processing. Keep all
        # source pixels (including incomplete rightmost/bottommost cells).
        return luminance


_BAYER_8 = np.array([
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
], dtype=np.float64) / 64.0


def calculate_otsu_threshold(luminance: np.ndarray) -> int:
    values = luminance.astype(np.uint8, copy=False).ravel()
    if values.size == 0:
        return 128
    unique = np.unique(values)
    if unique.size == 1:
        value = int(unique[0])
        return value + 1 if value < 128 else value

    histogram = np.bincount(values, minlength=256).astype(np.float64)
    total = float(values.size)
    weighted_sum = float(np.dot(np.arange(256), histogram))
    background_weight = 0.0
    background_sum = 0.0
    best_variance = -1.0
    best_threshold = 128
    for level in range(256):
        background_weight += histogram[level]
        if background_weight == 0:
            continue
        foreground_weight = total - background_weight
        if foreground_weight == 0:
            break
        background_sum += level * histogram[level]
        background_mean = background_sum / background_weight
        foreground_mean = (weighted_sum - background_sum) / foreground_weight
        variance = (
            background_weight
            * foreground_weight
            * (background_mean - foreground_mean) ** 2
        )
        if variance > best_variance:
            best_variance = variance
            best_threshold = level
    # The binary comparison uses "<", while Otsu's split includes the threshold.
    return min(255, best_threshold + 1)


def enhance_local_contrast(luminance: np.ndarray, radius: int = 2,
                           edge_threshold: float = 14.0,
                           dark_gain: float = 0.62,
                           bright_gain: float = 0.18) -> np.ndarray:
    """Strengthen fine strokes against their local background."""
    source = luminance.astype(np.float64, copy=False)
    height, width = source.shape
    if height <= 2 or width <= 2:
        return luminance.astype(np.uint8, copy=True)

    integral = np.pad(source, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    ys = np.arange(height)
    xs = np.arange(width)
    y0 = np.maximum(ys - radius, 0)
    y1 = np.minimum(ys + radius + 1, height)
    x0 = np.maximum(xs - radius, 0)
    x1 = np.minimum(xs + radius + 1, width)
    sums = (
        integral[y1[:, None], x1[None, :]]
        - integral[y0[:, None], x1[None, :]]
        - integral[y1[:, None], x0[None, :]]
        + integral[y0[:, None], x0[None, :]]
    )
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    difference = sums / area - source
    result = source.copy()
    dark_mask = difference > edge_threshold
    bright_mask = difference < -edge_threshold
    result[dark_mask] -= (difference[dark_mask] - edge_threshold) * dark_gain
    result[bright_mask] += (-difference[bright_mask] - edge_threshold) * bright_gain
    return np.rint(result).clip(0, 255).astype(np.uint8)


def _quantize_luminance_levels(luminance: np.ndarray, levels: int) -> np.ndarray:
    max_index = max(1, levels - 1)
    indices = np.rint(luminance.astype(np.float64) * max_index / 255.0)
    return np.rint(indices * 255.0 / max_index).clip(0, 255).astype(np.uint8)


def _effective_threshold(luminance: np.ndarray, threshold: int,
                         auto_threshold: bool, black_boost: int) -> int:
    base = calculate_otsu_threshold(luminance) if auto_threshold else threshold
    return int(np.clip(base + black_boost, 0, 255))


def _dither_binary(luminance: np.ndarray, threshold: int, dither: str,
                   full_error: bool = False) -> np.ndarray:
    if dither == "none":
        return (luminance < threshold).astype(np.uint8)
    if dither == "bayer":
        rows, cols = np.indices(luminance.shape)
        matrix = _BAYER_8[rows % 8, cols % 8]
        threshold_map = np.clip(
            threshold + (matrix - 0.5) * 255.0 * 0.58,
            0,
            255,
        )
        return (luminance.astype(np.float64) < threshold_map).astype(np.uint8)

    work = luminance.astype(np.float64, copy=True)
    result = np.zeros(work.shape, dtype=np.uint8)
    height, width = work.shape
    diffusion_strength = 1.0 if full_error else 0.78
    base_offsets = {
        "floyd": ((1, 0, 7 / 16), (-1, 1, 3 / 16), (0, 1, 5 / 16), (1, 1, 1 / 16)),
        "atkinson": ((1, 0, 1 / 8), (2, 0, 1 / 8), (-1, 1, 1 / 8),
                     (0, 1, 1 / 8), (1, 1, 1 / 8), (0, 2, 1 / 8)),
    }[dither]
    for y in range(height):
        left_to_right = y % 2 == 0
        x_values = range(width) if left_to_right else range(width - 1, -1, -1)
        direction = 1 if left_to_right else -1
        for x in x_values:
            old_value = float(work[y, x])
            if not full_error:
                old_value = min(255.0, max(0.0, old_value))
            new_value = 0.0 if old_value < threshold else 255.0
            result[y, x] = 1 if new_value == 0 else 0
            error = (old_value - new_value) * diffusion_strength
            for dx, dy, weight in base_offsets:
                nx, ny = x + dx * direction, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    work[ny, nx] += error * weight
    return result


def _photo_floyd(luminance: np.ndarray, threshold: int,
                 auto_threshold: bool, black_boost: int) -> np.ndarray:
    """Tone adjustment followed by full-precision, full-error Floyd diffusion."""
    base = threshold
    if auto_threshold:
        # A photo is not foreground/background segmentation. Limit Otsu's
        # influence, and don't turn a near-uniform patch into middle gray.
        low, high = np.percentile(luminance, (5, 95))
        base = (int(np.clip(calculate_otsu_threshold(luminance), 112, 144))
                if high - low >= 32 else 128)
    tone = int(np.clip(base + black_boost, 0, 255))
    # Moving only the diffusion decision threshold barely changes average
    # density when error is conserved. Adjust tones instead, keeping pure
    # white/black endpoints intact. Manual 128 + boost 0 leaves the tone
    # curve unchanged, apart from the near-black floor below.
    gamma = 2.0 ** ((tone - 128) / 128.0)
    # Near-black flat fills (e.g. RGB 1,1,1) otherwise acquire isolated white
    # dots merely to reproduce a <1.2% brightness difference. Snap only 0..3
    # before diffusion; don't erase white output dots or genuine highlights.
    # Do this after choosing the tone curve so background exposure is stable.
    normalized = luminance.astype(np.float64) / 255.0
    normalized[luminance <= 3] = 0.0
    work = 255.0 * np.power(normalized, gamma)
    return _dither_binary(work, 128, "floyd", full_error=True)


def _continuous_dark_strokes(luminance: np.ndarray) -> np.ndarray:
    """Find narrow dark ridges with support along their tangent direction."""
    values = luminance.astype(np.int16)
    height, width = values.shape
    padded = np.pad(values, 2, mode="edge")
    strokes = np.zeros(values.shape, dtype=bool)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        ridge = np.zeros(values.shape, dtype=bool)
        adjacent_a = padded[2 + dy:2 + dy + height, 2 + dx:2 + dx + width]
        adjacent_b = padded[2 - dy:2 - dy + height, 2 - dx:2 - dx + width]
        local_minimum = (values <= adjacent_a) & (values <= adjacent_b)
        for radius in (1, 2):
            x, y = dx * radius, dy * radius
            side_a = padded[2 + y:2 + y + height, 2 + x:2 + x + width]
            side_b = padded[2 - y:2 - y + height, 2 - x:2 - x + width]
            background = np.minimum(side_a, side_b)
            contrast = np.maximum(24, background // 7)
            ridge |= local_minimum & (values <= background - contrast)
        # Require support with the same normal; a side pixel beside a dark
        # contour cannot borrow support from that contour to grow an edge.
        neighbors = np.pad(ridge, 1)
        tx, ty = -dy, dx
        forward = neighbors[1 + ty:1 + ty + height, 1 + tx:1 + tx + width]
        backward = neighbors[1 - ty:1 - ty + height, 1 - tx:1 - tx + width]
        next_value = padded[2 + ty:2 + ty + height, 2 + tx:2 + tx + width]
        previous_value = padded[2 - ty:2 - ty + height, 2 - tx:2 - tx + width]
        # A lone gray side pixel cannot attach to a much darker endpoint.
        # A gap supported at both ends may have a larger brightness change.
        support = ((forward & backward)
                   | (forward & (np.abs(values - next_value) <= 32))
                   | (backward & (np.abs(values - previous_value) <= 32)))
        strokes |= ridge & support
    return strokes


def binarize_line_art(luminance: np.ndarray, threshold: int,
                      auto_threshold: bool = False,
                      clean_noise: bool = False) -> np.ndarray:
    """Keep manual thresholds exact; recover supported thin strokes in auto mode."""
    base = luminance < threshold
    if luminance.shape[0] < 3 or luminance.shape[1] < 3:
        return base.astype(np.uint8)

    height, width = luminance.shape
    result = base | _continuous_dark_strokes(luminance) if auto_threshold else base.copy()
    if not clean_noise:
        return result.astype(np.uint8)

    padded_result = np.pad(result, 1)
    neighbors = np.zeros(result.shape, dtype=np.uint8)
    for dy in range(3):
        for dx in range(3):
            if dx == 1 and dy == 1:
                continue
            neighbors += padded_result[dy:dy + height, dx:dx + width]
    strong_threshold = max(1, threshold - 24)
    weak_isolated = result & (neighbors == 0) & (luminance >= strong_threshold)
    result[weak_isolated] = False
    return result.astype(np.uint8)


def quantize_pixels(luminance: np.ndarray, config: ConversionConfig) -> np.ndarray:
    """Return printer darkness levels, where 0 is white and max is black."""
    if config.mode == "original":
        return luminance.copy()
    working_luminance = (
        enhance_local_contrast(luminance)
        if config.enhance_details
        else luminance
    )
    if config.mode == "binary":
        if config.dither != "none":
            working_luminance = _quantize_luminance_levels(
                working_luminance,
                levels=12,
            )
        threshold = _effective_threshold(
            working_luminance,
            config.threshold,
            config.auto_threshold,
            config.black_boost,
        )
        if config.dither == "none":
            return binarize_line_art(
                working_luminance, threshold, config.auto_threshold, config.clean_line_noise,
            )
        return _dither_binary(working_luminance, threshold, config.dither)
    raise ValueError(f"unsupported mode: {config.mode}")


def pack_pixels(pixels: np.ndarray, char_width: int, char_height: int,
                bits_per_pixel: int) -> bytes:
    """Pack MSB-first cells, padding incomplete edge cells with white."""
    if pixels.ndim != 2:
        raise ValueError("pixels must be a two-dimensional array")
    if bits_per_pixel not in (1, 8):
        raise ValueError("bits_per_pixel must be 1 or 8")
    if char_width < 1 or char_height < 1:
        raise ValueError("character dimensions must be positive")
    height, width = pixels.shape
    max_level = (1 << bits_per_pixel) - 1
    if pixels.size and int(pixels.max()) > max_level:
        raise ValueError("pixel value exceeds the selected bit depth")

    packed = bytearray()
    for cell_y in range(0, height, char_height):
        for cell_x in range(0, width, char_width):
            cell = pixels[cell_y:cell_y + char_height, cell_x:cell_x + char_width]
            if cell.shape != (char_height, char_width):
                cell = np.pad(
                    cell,
                    ((0, char_height - cell.shape[0]), (0, char_width - cell.shape[1])),
                    constant_values=255 if bits_per_pixel == 8 else 0,
                )
            for row in cell:
                value = 0
                used = 0
                for level in row:
                    value = (value << bits_per_pixel) | int(level)
                    used += bits_per_pixel
                    if used == 8:
                        packed.append(value)
                        value = 0
                        used = 0
                if used:
                    packed.append(value << (8 - used))
    return bytes(packed)


def convert_image(image_path: str | Path, config: ConversionConfig) -> ConversionResult:
    luminance = load_pixels(image_path, config)
    pixels = quantize_pixels(luminance, config)
    height, width = pixels.shape
    direct = config.mode == "original"
    char_width = width if direct else config.char_width
    char_height = height if direct else config.char_height
    data = pack_pixels(pixels, char_width, char_height, config.bits_per_pixel)
    return ConversionResult(
        pixels=pixels,
        data=data,
        width=width,
        height=height,
        cols=(width + char_width - 1) // char_width,
        rows=(height + char_height - 1) // char_height,
        bits_per_pixel=config.bits_per_pixel,
        mode=config.mode,
        char_width=char_width,
        char_height=char_height,
        luminance=luminance,
        clean_line_noise=config.clean_line_noise,
    )


def preview_image(result: ConversionResult) -> Image.Image:
    if result.mode == "original":
        return Image.fromarray(result.pixels.astype(np.uint8))
    max_level = (1 << result.bits_per_pixel) - 1
    luminance = 255 - np.rint(result.pixels.astype(np.float64) * 255 / max_level)
    return Image.fromarray(luminance.astype(np.uint8))


def binary_pixels_for_print(result: ConversionResult, threshold: int = 128,
                            dither: str = "none", auto_threshold: bool = False,
                            enhance_details: bool = False,
                            black_boost: int = 0) -> np.ndarray:
    """Return the exact 1-bit pixels used by the printer raster export."""
    if not 0 <= threshold <= 255:
        raise ValueError("print threshold must be between 0 and 255")
    if dither not in DITHER_METHODS:
        raise ValueError(f"unsupported dither method: {dither}")
    if black_boost < -255 or black_boost > 255:
        raise ValueError("black_boost must be between -255 and 255")
    if result.luminance is not None:
        luminance = result.luminance.astype(np.uint8, copy=False)
    elif result.mode == "original":
        luminance = result.pixels.astype(np.uint8, copy=False)
    elif result.mode == "binary":
        luminance = (255 - result.pixels * 255).astype(np.uint8)
    else:
        raise ValueError(f"unsupported mode: {result.mode}")
    if enhance_details:
        luminance = enhance_local_contrast(luminance)
    if result.mode == "original" and dither == "floyd":
        return _photo_floyd(luminance, threshold, auto_threshold, black_boost)
    if result.mode != "original" and dither != "none":
        luminance = _quantize_luminance_levels(luminance, levels=12)
    effective_threshold = _effective_threshold(
        luminance,
        threshold,
        auto_threshold,
        black_boost,
    )
    if result.mode == "binary" and dither == "none":
        return binarize_line_art(
            luminance, effective_threshold, auto_threshold, result.clean_line_noise,
        )
    return _dither_binary(luminance, effective_threshold, dither)


def binarized_result_for_export(result: ConversionResult, threshold: int = 128,
                                 dither: str = "none",
                                 auto_threshold: bool = False,
                                 enhance_details: bool = False,
                                 black_boost: int = 0) -> ConversionResult:
    """Create a 1-bit result with byte-padded rows and unchanged pixel size."""
    binary = binary_pixels_for_print(
        result,
        threshold,
        dither,
        auto_threshold,
        enhance_details,
        black_boost,
    )
    height, width = binary.shape
    return ConversionResult(
        pixels=binary,
        data=pack_pixels(binary, width, 1, 1),
        width=width,
        height=height,
        cols=1,
        rows=height,
        bits_per_pixel=1,
        mode="binary",
        char_width=width,
        char_height=1,
    )


def print_preview_image(result: ConversionResult, threshold: int = 128,
                        dither: str = "none", auto_threshold: bool = False,
                        enhance_details: bool = False,
                        black_boost: int = 0) -> Image.Image:
    binary = binary_pixels_for_print(
        result,
        threshold,
        dither,
        auto_threshold,
        enhance_details,
        black_boost,
    )
    luminance = 255 - binary * 255
    return Image.fromarray(luminance.astype(np.uint8))


def validate_print_chunk_height(chunk_height: int) -> None:
    if (not isinstance(chunk_height, int) or isinstance(chunk_height, bool)
            or not 1 <= chunk_height <= PRINT_MAX_ROWS):
        raise ValueError("每包高度必须为1~255像素的整数")


def validate_grayscale_chunk_height(chunk_height: int) -> None:
    if (not isinstance(chunk_height, int) or isinstance(chunk_height, bool)
            or not 1 <= chunk_height <= GRAY_MAX_ROWS):
        raise ValueError("灰阶每包高度必须为1~65535像素的整数")


def grayscale_pixels_for_print(result: ConversionResult, gray_levels: int = 16,
                               enhance_details: bool = False) -> np.ndarray:
    """Return packed-level indices: 0 is black and levels - 1 is white."""
    if (not isinstance(gray_levels, int) or isinstance(gray_levels, bool)
            or gray_levels not in GRAY_LEVEL_BITS):
        raise ValueError("灰阶等级必须为2、4、16或256")
    if result.mode != "original":
        raise ValueError("灰阶输出仅用于彩图模式")
    luminance = result.luminance if result.luminance is not None else result.pixels
    if enhance_details:
        luminance = enhance_local_contrast(luminance)
    return np.rint(luminance.astype(np.float64) * (gray_levels - 1) / 255.0).astype(np.uint8)


def print_output_image(result: ConversionResult, threshold: int = 128, dither: str = "none",
                       auto_threshold: bool = False, enhance_details: bool = False,
                       black_boost: int = 0, output_type: str = "binary",
                       gray_levels: int = 16) -> Image.Image:
    if output_type == "grayscale":
        pixels = grayscale_pixels_for_print(result, gray_levels, enhance_details)
        return Image.fromarray(np.rint(pixels.astype(np.float64) * 255 / (gray_levels - 1)).astype(np.uint8))
    if output_type != "binary":
        raise ValueError("输出类型必须为二值或灰阶")
    return print_preview_image(result, threshold, dither, auto_threshold, enhance_details, black_boost)


def build_dc2_star_data(result: ConversionResult, threshold: int = 128, dither: str = "none",
                      auto_threshold: bool = False,
                      enhance_details: bool = False,
                      black_boost: int = 0,
                      chunk_height: int = PRINT_MAX_ROWS,
                      output_type: str = "binary", gray_levels: int = 16) -> bytes:
    """Build binary DC2 * or experimental packed-grayscale chunks."""
    if result.height < 1:
        raise ValueError("打印数据高度必须大于0")
    height = result.height
    if output_type == "binary":
        validate_print_chunk_height(chunk_height)
        if not 1 <= result.width <= PRINT_MAX_ROW_BYTES * 8:
            raise ValueError("打印数据宽度必须为1~384像素(每行最多48字节)")
        row_bytes = (result.width + 7) // 8
        pixels = binary_pixels_for_print(
            result, threshold, dither, auto_threshold, enhance_details, black_boost,
        )
        raster = np.packbits(pixels, axis=1, bitorder="big").tobytes()
    elif output_type == "grayscale":
        validate_grayscale_chunk_height(chunk_height)
        pixels = grayscale_pixels_for_print(result, gray_levels, enhance_details)
        bits = GRAY_LEVEL_BITS[gray_levels]
        row_bytes = (result.width * bits + 7) // 8
        if result.width < 1 or row_bytes > GRAY_MAX_ROW_BYTES:
            max_width = GRAY_MAX_ROW_BYTES * 8 // bits
            raise ValueError(f"{gray_levels}级灰阶宽度必须为1~{max_width}像素(每行最多65535字节)")
        per_byte = 8 // bits
        padded = np.pad(pixels, ((0, 0), (0, (-result.width) % per_byte)),
                        constant_values=gray_levels - 1)
        packed = np.zeros((height, row_bytes), dtype=np.uint8)
        for slot in range(per_byte):
            packed |= padded[:, slot::per_byte] << (8 - bits * (slot + 1))
        raster = packed.tobytes()
    else:
        raise ValueError("输出类型必须为二值或灰阶")
    if pixels.shape != (height, result.width):
        raise ValueError("pixel dimensions do not match the print image dimensions")
    expected_size = row_bytes * height
    if len(raster) != expected_size:
        raise ValueError("packed print data has an unexpected size")
    chunks = bytearray()
    for row in range(0, height, chunk_height):
        chunk_rows = min(chunk_height, height - row)
        if output_type == "grayscale":
            chunks.extend((0x12, 0x2A, chunk_rows & 0xFF, chunk_rows >> 8,
                           row_bytes & 0xFF, row_bytes >> 8))
        else:
            chunks.extend((0x12, 0x2A, chunk_rows, row_bytes))
        chunks.extend(raster[row * row_bytes:(row + chunk_rows) * row_bytes])
    return bytes(chunks)


def validate_gs_v0_mode(mode: int) -> None:
    if not isinstance(mode, int) or isinstance(mode, bool) or mode not in GS_V0_MODES:
        raise ValueError("GS v 0 模式必须为0~3或48~51")


def build_gs_v0_data(result: ConversionResult, threshold: int = 128, dither: str = "none",
                     auto_threshold: bool = False, enhance_details: bool = False,
                     black_boost: int = 0, mode: int = 0) -> bytes:
    """Build one ESC/POS GS v 0 raster command for the whole image."""
    validate_gs_v0_mode(mode)
    if not 1 <= result.width:
        raise ValueError("GS v 0图像宽度必须大于0")
    if not 1 <= result.height <= GS_V0_MAX_FIELD:
        raise ValueError("GS v 0图像高度必须为1~65535像素")
    row_bytes = (result.width + 7) // 8
    if row_bytes > GS_V0_MAX_FIELD:
        raise ValueError("GS v 0每行字节数必须为1~65535")
    pixels = binary_pixels_for_print(
        result, threshold, dither, auto_threshold, enhance_details, black_boost,
    )
    if pixels.shape != (result.height, result.width):
        raise ValueError("pixel dimensions do not match the GS v 0 image dimensions")
    raster = np.packbits(pixels, axis=1, bitorder="big").tobytes()
    expected_size = row_bytes * result.height
    if len(raster) != expected_size or expected_size == 0:
        raise ValueError("GS v 0 raster data has an unexpected size")
    header = bytes((
        0x1D, 0x76, 0x30, mode,
        row_bytes & 0xFF, row_bytes >> 8,
        result.height & 0xFF, result.height >> 8,
    ))
    return header + raster

def format_dc2_star_text(result: ConversionResult, threshold: int = 128, dither: str = "none",
                       auto_threshold: bool = False,
                       enhance_details: bool = False,
                       black_boost: int = 0,
                       chunk_height: int = PRINT_MAX_ROWS,
                       output_type: str = "binary", gray_levels: int = 16) -> str:
    """Format each chunk header followed by its raster rows."""
    data = build_dc2_star_data(
        result,
        threshold=threshold,
        dither=dither,
        auto_threshold=auto_threshold,
        enhance_details=enhance_details,
        black_boost=black_boost,
        chunk_height=chunk_height,
        output_type=output_type,
        gray_levels=gray_levels,
    )
    return _format_dc2_star_bytes(data, grayscale=output_type == "grayscale")


def _format_dc2_star_bytes(data: bytes, grayscale: bool = False) -> str:
    lines = []
    offset = 0
    while offset < len(data):
        header_size = 6 if grayscale else 4
        header = data[offset:offset + header_size]
        if len(header) != header_size or header[:2] != b"\x12\x2a":
            raise ValueError("invalid DC2 * header")
        if grayscale:
            rows = int.from_bytes(header[2:4], "little")
            row_bytes = int.from_bytes(header[4:6], "little")
            max_rows = GRAY_MAX_ROWS
        else:
            rows, row_bytes = header[2:]
            max_rows = PRINT_MAX_ROWS
        max_row_bytes = GRAY_MAX_ROW_BYTES if grayscale else PRINT_MAX_ROW_BYTES
        if not 1 <= rows <= max_rows or not 1 <= row_bytes <= max_row_bytes:
            raise ValueError("invalid DC2 * dimensions")
        end = offset + header_size + rows * row_bytes
        if end > len(data):
            raise ValueError("truncated DC2 * raster data")
        lines.append(" ".join(f"{byte:02X}" for byte in header))
        for row_offset in range(offset + header_size, end, row_bytes):
            row = data[row_offset:row_offset + row_bytes]
            lines.append(" ".join(f"{byte:02X}" for byte in row))
        offset = end
    return "\n".join(lines) + "\n"


def _format_gs_v0_bytes(data: bytes) -> str:
    if len(data) < 8 or data[:3] != b"\x1d\x76\x30":
        raise ValueError("invalid GS v 0 header")
    validate_gs_v0_mode(data[3])
    row_bytes = int.from_bytes(data[4:6], "little")
    rows = int.from_bytes(data[6:8], "little")
    if not 1 <= row_bytes <= GS_V0_MAX_FIELD or not 1 <= rows <= GS_V0_MAX_FIELD:
        raise ValueError("invalid GS v 0 dimensions")
    if len(data) != 8 + row_bytes * rows:
        raise ValueError("invalid GS v 0 raster data length")
    lines = [" ".join(f"{byte:02X}" for byte in data[:8])]
    for offset in range(8, len(data), row_bytes):
        lines.append(" ".join(f"{byte:02X}" for byte in data[offset:offset + row_bytes]))
    return "\n".join(lines) + "\n"

def write_print_data_text(result: ConversionResult, font_name: str,
                          output_dir: str | Path, threshold: int = 128,
                          dither: str = "none", auto_threshold: bool = False,
                          enhance_details: bool = False,
                          black_boost: int = 0,
                          chunk_height: int = PRINT_MAX_ROWS,
                          output_type: str = "binary", gray_levels: int = 16,
                          protocol: str = "dc2_star", gs_v0_mode: int = 0) -> Path:
    text_path, _ = write_print_data_files(
        result,
        font_name,
        output_dir,
        threshold=threshold,
        dither=dither,
        auto_threshold=auto_threshold,
        enhance_details=enhance_details,
        black_boost=black_boost,
        chunk_height=chunk_height,
        output_type=output_type,
        gray_levels=gray_levels,
        protocol=protocol,
        gs_v0_mode=gs_v0_mode,
    )
    return text_path


def write_print_data_files(result: ConversionResult, font_name: str,
                           output_dir: str | Path, threshold: int = 128,
                           dither: str = "none", auto_threshold: bool = False,
                           enhance_details: bool = False,
                           black_boost: int = 0,
                           chunk_height: int = PRINT_MAX_ROWS,
                           output_type: str = "binary", gray_levels: int = 16,
                           protocol: str = "dc2_star", gs_v0_mode: int = 0) -> tuple[Path, Path]:
    """Write matching readable TXT and raw BIN print-command files."""
    font_name = validate_print_file_name(font_name)
    output_text = str(output_dir).strip()
    if not output_text:
        raise ValueError("output directory is required")
    output_path = Path(output_text).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)
    if protocol == "dc2_star":
        data = build_dc2_star_data(
            result,
            threshold=threshold,
            dither=dither,
            auto_threshold=auto_threshold,
            enhance_details=enhance_details,
            black_boost=black_boost,
            chunk_height=chunk_height,
            output_type=output_type,
            gray_levels=gray_levels,
        )
        text_data = _format_dc2_star_bytes(data, grayscale=output_type == "grayscale")
    elif protocol == "gs_v0":
        if output_type != "binary":
            raise ValueError("GS v 0仅支持二值光栅输出")
        data = build_gs_v0_data(
            result,
            threshold=threshold,
            dither=dither,
            auto_threshold=auto_threshold,
            enhance_details=enhance_details,
            black_boost=black_boost,
            mode=gs_v0_mode,
        )
        text_data = _format_gs_v0_bytes(data)
    else:
        raise ValueError("打印协议必须为dc2_star或gs_v0")
    text_path = output_path / f"{font_name}.txt"
    binary_path = output_path / f"{font_name}.bin"
    text_path.write_text(text_data, encoding="ascii", newline="\n")
    binary_path.write_bytes(data)
    return text_path, binary_path

def validate_print_file_name(name: str) -> str:
    """Validate a Windows file stem without imposing C identifier rules."""
    name = name.strip()
    if not name:
        raise ValueError("文件名称不能为空")
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith("."):
        raise ValueError('文件名称不能包含 <>:"/\\|?*、控制字符或以句点结尾')
    device_name = name.split(".", 1)[0].rstrip().upper()
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]", device_name):
        raise ValueError("文件名称不能使用 Windows 保留名称")
    return name


def validate_c_identifier(name: str) -> str:
    name = name.strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("font name must be a valid C identifier")
    return name


def write_c_files(result: ConversionResult, font_name: str,
                  output_dir: str | Path, threshold: int = 128,
                  binarize: bool = False, dither: str = "none",
                  auto_threshold: bool = False,
                  enhance_details: bool = False,
                  black_boost: int = 0) -> tuple[Path, Path]:
    if binarize:
        result = binarized_result_for_export(
            result,
            threshold,
            dither,
            auto_threshold,
            enhance_details,
            black_boost,
        )
    font_name = validate_c_identifier(font_name)
    output_text = str(output_dir).strip()
    if not output_text:
        raise ValueError("output directory is required")
    output_path = Path(output_text).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)

    prefix = font_name.upper()
    guard = f"{prefix}_H"
    mode_name = {
        "original": "ORIGINAL",
        "binary": "BINARY",
    }[result.mode]
    mode_macro = {
        "original": "MODE_ORIGINAL",
        "binary": "MODE_BINARY",
    }[result.mode]
    h_path = output_path / f"{font_name}.h"
    c_path = output_path / f"{font_name}.c"
    # noinspection SpellCheckingInspection
    header = f"""#ifndef {guard}
#define {guard}

#include <stdint.h>

#define {prefix}_MODE_BINARY   1u
#define {prefix}_MODE_ORIGINAL 8u

#define {prefix}_MODE             {prefix}_{mode_macro}
#define {prefix}_WIDTH            {result.char_width}u
#define {prefix}_HEIGHT           {result.char_height}u
#define {prefix}_IMAGE_WIDTH      {result.width}u
#define {prefix}_IMAGE_HEIGHT     {result.height}u
#define {prefix}_ROWS             {result.rows}u
#define {prefix}_COLS             {result.cols}u
#define {prefix}_TOTAL_CHARS      {result.total_chars}u
#define {prefix}_BITS_PER_PIXEL   {result.bits_per_pixel}u
#define {prefix}_BYTES_PER_CHAR   {result.bytes_per_char}u
#define {prefix}_TOTAL_BYTES      {len(result.data)}u

extern const uint8_t {font_name}[{prefix}_TOTAL_BYTES];

#endif /* {guard} */
"""
    # Keep generated C source ASCII-only so embedded toolchains do not depend on locale.
    rows = [result.data[index:index + 12] for index in range(0, len(result.data), 12)]
    body = "\n".join("    " + ", ".join(f"0x{byte:02X}" for byte in row) + "," for row in rows)
    quote = chr(34)
    value_desc = "black=0, white=255" if result.mode == "original" else "black=max value, white=0"
    source = f'''#include {quote}{font_name}.h{quote}

/* Generated by Image Transcoding Tool at {time.strftime('%Y-%m-%d %H:%M:%S')}.
 * Format: {mode_name}, {value_desc}, MSB first, row-major cells.
 */
const uint8_t {font_name}[{prefix}_TOTAL_BYTES] = {{
{body}
}};
'''
    h_path.write_text(header, encoding="ascii", newline="\n")
    c_path.write_text(source, encoding="ascii", newline="\n")
    return h_path, c_path
