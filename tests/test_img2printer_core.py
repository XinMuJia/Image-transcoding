import re
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from img2printer_core import (
    ConversionConfig,
    binarize_line_art,
    binarized_result_for_export,
    binary_pixels_for_print,
    build_dc2_star_data,
    build_gs_v0_data,
    calculate_otsu_threshold,
    convert_image,
    enhance_local_contrast,
    format_dc2_star_text,
    grayscale_pixels_for_print,
    pack_pixels,
    print_output_image,
    print_preview_image,
    quantize_pixels,
    write_c_files,
    write_print_data_files,
    write_print_data_text,
)


class PackingTests(unittest.TestCase):
    def test_binary_is_msb_first_and_padded_per_row(self):
        pixels = np.array([[1, 0, 1]], dtype=np.uint8)
        self.assertEqual(pack_pixels(pixels, 3, 1, 1), bytes([0xA0]))

    def test_eight_bit_pixels_are_written_directly(self):
        pixels = np.array([[0, 127, 255]], dtype=np.uint8)
        self.assertEqual(pack_pixels(pixels, 3, 1, 8), bytes([0x00, 0x7F, 0xFF]))

    def test_each_character_starts_at_a_new_byte(self):
        pixels = np.array([[1, 0, 1, 0, 1, 1]], dtype=np.uint8)
        self.assertEqual(pack_pixels(pixels, 3, 1, 1), bytes([0xA0, 0x60]))

    def test_partial_edge_cells_are_padded_white_without_mutating_pixels(self):
        binary = np.ones((3, 5), dtype=np.uint8)
        self.assertEqual(
            pack_pixels(binary, 4, 2, 1),
            bytes([0xF0, 0xF0, 0x80, 0x80, 0xF0, 0, 0x80, 0]),
        )
        np.testing.assert_array_equal(binary, np.ones((3, 5), dtype=np.uint8))
        self.assertEqual(pack_pixels(np.array([[0]], dtype=np.uint8), 2, 2, 8),
                         bytes([0, 255, 255, 255]))


class GsV0Tests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.image_path = Path(self.temp_dir.name) / "source.png"

    def test_normal_mode_header_and_txt_bin_match(self):
        Image.new("L", (384, 200), 0).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            mode="original", resize_width=None, resize_height=None,
        ))
        expected_header = bytes.fromhex("1D 76 30 00 30 00 C8 00")
        data = build_gs_v0_data(result)
        self.assertEqual(data[:8], expected_header)
        self.assertEqual(len(data), 8 + 48 * 200)
        self.assertEqual(data[8:], b"\xff" * (48 * 200))

        text_path, binary_path = write_print_data_files(
            result, "gs_v0", self.temp_dir.name, protocol="gs_v0",
        )
        self.assertEqual(binary_path.read_bytes(), data)
        text = text_path.read_text(encoding="ascii")
        self.assertEqual(text.splitlines()[0], "1D 76 30 00 30 00 C8 00")
        self.assertEqual(bytes.fromhex(text), data)

    def test_sixteen_bit_height_and_mode_aliases(self):
        Image.new("L", (9, 258), 0).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            mode="original", resize_width=None, resize_height=None,
        ))
        expected_header = bytes.fromhex("1D 76 30 33 02 00 02 01")
        data = build_gs_v0_data(result, mode=51)
        self.assertEqual(data[:8], expected_header)
        self.assertEqual(data[8:], bytes((0xFF, 0x80)) * 258)
        for mode in (0, 1, 2, 3, 48, 49, 50, 51):
            with self.subTest(mode=mode):
                self.assertEqual(build_gs_v0_data(result, mode=mode)[3], mode)
        for mode in (-1, 4, 47, 52, True):
            with self.subTest(invalid_mode=mode), self.assertRaises(ValueError):
                build_gs_v0_data(result, mode=mode)


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.image_path = Path(self.temp_dir.name) / "source.png"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_black_is_one_in_binary_mode(self):
        Image.fromarray(np.array([[0, 255, 0, 255]], dtype=np.uint8)).save(self.image_path)
        config = ConversionConfig(char_width=4, char_height=1, resize_width=None, resize_height=None)
        result = convert_image(self.image_path, config)
        self.assertEqual(result.data, bytes([0xA0]))
        np.testing.assert_array_equal(result.pixels, [[1, 0, 1, 0]])

    def test_original_preserves_all_gray_levels(self):
        pixels = np.array([
            [0, 64, 255],
            [255, 128, 1],
        ], dtype=np.uint8)
        Image.fromarray(pixels).save(self.image_path)
        config = ConversionConfig(mode="original", resize_width=None, resize_height=None)
        result = convert_image(self.image_path, config)
        self.assertEqual((result.width, result.height), (3, 2))
        self.assertEqual((result.cols, result.rows, result.total_chars), (1, 1, 1))
        self.assertEqual((result.char_width, result.char_height), (3, 2))
        self.assertEqual(result.bits_per_pixel, 8)
        self.assertEqual(result.data, bytes([0, 64, 255, 255, 128, 1]))

    def test_exif_orientation_is_applied_before_binarization(self):
        pixels = np.full((24, 40), 255, dtype=np.uint8)
        pixels[2:8, 2:14] = 0
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise for display.
        image_path = Path(self.temp_dir.name) / "oriented.jpg"
        Image.fromarray(pixels).save(image_path, quality=100, exif=exif)

        result = convert_image(image_path, ConversionConfig(
            mode="binary", char_width=24, char_height=1,
            resize_width=None, resize_height=None,
        ))

        self.assertEqual((result.width, result.height), (24, 40))
        self.assertEqual(int(result.pixels[5, 18]), 1)
        self.assertEqual(int(result.pixels[30, 3]), 0)

    def test_original_enlargement_interpolates_gray_levels(self):
        pixels = np.array([[0, 96], [160, 255]], dtype=np.uint8)
        Image.fromarray(pixels).save(self.image_path)
        config = ConversionConfig(
            mode="original",
            resize_width=4,
            resize_height=4,
            preserve_aspect=False,
        )
        result = convert_image(self.image_path, config)
        self.assertEqual((result.width, result.height), (4, 4))
        self.assertEqual(len(result.data), 16)
        self.assertGreater(len(np.unique(result.pixels)), 4)
        self.assertEqual(int(result.pixels[0, 0]), 0)
        self.assertEqual(int(result.pixels[-1, -1]), 255)

    def test_photo_gray_and_neutral_rgb_match_at_all_sizes(self):
        pixels = np.tile(np.arange(256, dtype=np.uint8), (16, 1))
        for size in ((None, None), (113, 7), (300, 24), (113, 24)):
            results = []
            for image in (Image.fromarray(pixels), Image.fromarray(pixels).convert("RGB")):
                image.save(self.image_path)
                results.append(convert_image(self.image_path, ConversionConfig(
                    mode="original", resize_width=size[0], resize_height=size[1],
                )))
            with self.subTest(size=size):
                np.testing.assert_array_equal(results[0].pixels, results[1].pixels)
                np.testing.assert_array_equal(
                    binary_pixels_for_print(results[0], dither="floyd", auto_threshold=True,
                                            enhance_details=True, black_boost=12),
                    binary_pixels_for_print(results[1], dither="floyd", auto_threshold=True,
                                            enhance_details=True, black_boost=12),
                )

    def test_photo_shrinking_keeps_thin_stripe_coverage(self):
        stripes = np.tile(np.array([0, 255], dtype=np.uint8), (16, 384))
        for pixels, target in ((stripes, (384, 16)), (stripes.T, (16, 384)),
                               (stripes, (384, 32))):
            with self.subTest(target=target):
                Image.fromarray(pixels).save(self.image_path)
                result = convert_image(self.image_path, ConversionConfig(
                    mode="original", resize_width=target[0], resize_height=target[1],
                ))
                self.assertEqual((result.width, result.height), target)
                self.assertAlmostEqual(float(result.pixels.mean()), 128, delta=1)
                binary = binary_pixels_for_print(result, dither="floyd")
                self.assertAlmostEqual(float(binary.mean()), 0.5, delta=0.02)

    def test_photo_floyd_preserves_patch_density_and_endpoints(self):
        for gray in (0, 16, 32, 64, 128, 192, 224, 240, 255):
            Image.new("L", (96, 64), gray).save(self.image_path)
            result = convert_image(self.image_path, ConversionConfig(
                mode="original", resize_width=None, resize_height=None,
            ))
            for auto in (False, True):
                with self.subTest(gray=gray, auto=auto):
                    binary = binary_pixels_for_print(result, dither="floyd", auto_threshold=auto)
                    self.assertAlmostEqual(float(binary.mean()), (255 - gray) / 255, delta=0.015)
                    if gray in (0, 255):
                        for boost in (-64, 12, 64):
                            adjusted = binary_pixels_for_print(
                                result, dither="floyd", auto_threshold=auto,
                                enhance_details=True, black_boost=boost,
                            )
                            self.assertTrue(np.all(adjusted == (1 if gray == 0 else 0)))

    def test_photo_floyd_preserves_nearby_gray_levels(self):
        densities = []
        for gray in (120, 124, 128, 132):
            Image.new("L", (96, 64), gray).save(self.image_path)
            result = convert_image(self.image_path, ConversionConfig(
                mode="original", resize_width=None, resize_height=None,
            ))
            densities.append(float(binary_pixels_for_print(result, dither="floyd").mean()))
        self.assertTrue(all(a > b for a, b in pairwise(densities)))

    def test_photo_floyd_near_black_fills_have_no_white_speckles(self):
        for gray in (0, 1, 2, 3):
            Image.new("L", (96, 64), gray).save(self.image_path)
            result = convert_image(self.image_path, ConversionConfig(
                mode="original", resize_width=None, resize_height=None,
            ))
            luminance = result.luminance
            if luminance is None:
                self.fail("Conversion must retain source luminance")
            original = luminance.copy()
            for auto in (False, True):
                for boost in (-12, 0, 12):
                    with self.subTest(gray=gray, auto=auto, boost=boost):
                        binary = binary_pixels_for_print(
                            result, dither="floyd", auto_threshold=auto,
                            enhance_details=True, black_boost=boost,
                        )
                        self.assertTrue(np.all(binary == 1))
            np.testing.assert_array_equal(result.luminance, original)
            np.testing.assert_array_equal(result.pixels, original)

    def test_photo_floyd_keeps_gray_highlights_and_white_details(self):
        pixels = np.ones((96, 96), dtype=np.uint8)
        pixels[24:48, 24:72] = 48
        pixels[56:72, 24:72] = 96
        pixels[80, 48] = 255
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            mode="original", resize_width=None, resize_height=None,
        ))
        for enhance in (False, True):
            binary = binary_pixels_for_print(
                result, dither="floyd", auto_threshold=True,
                enhance_details=enhance, black_boost=12,
            )
            self.assertEqual(int(binary[80, 48]), 0)
            self.assertGreater(float(binary[24:48, 24:72].mean()), 0.6)
            self.assertLess(float(binary[24:48, 24:72].mean()), 0.95)
            self.assertLess(float(binary[56:72, 24:72].mean()), 0.8)

    def test_photo_near_black_floor_does_not_change_manual_no_dither(self):
        pixels = np.array([[0, 1, 2, 3, 4, 5, 16, 255]], dtype=np.uint8)
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            mode="original", resize_width=None, resize_height=None,
        ))
        np.testing.assert_array_equal(
            binary_pixels_for_print(result, threshold=2, dither="none"),
            (pixels < 2).astype(np.uint8),
        )

    def test_photo_floyd_tone_controls_remain_effective(self):
        Image.new("L", (96, 64), 160).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            mode="original", resize_width=None, resize_height=None,
        ))
        thresholds = [int(binary_pixels_for_print(result, dither="floyd", threshold=t).sum())
                      for t in (64, 128, 192)]
        self.assertLess(thresholds[0], thresholds[1])
        self.assertLess(thresholds[1], thresholds[2])
        for auto in (False, True):
            densities = [int(binary_pixels_for_print(
                result, dither="floyd", auto_threshold=auto, black_boost=b,
            ).sum()) for b in (-12, 0, 12)]
            self.assertLess(densities[0], densities[1])
            self.assertLess(densities[1], densities[2])

    def test_color_input_uses_lab_aware_grayscale(self):
        pixels = np.array([[[255, 0, 0], [0, 255, 255], [0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(
            self.image_path,
            ConversionConfig(mode="original", resize_width=None, resize_height=None),
        )
        self.assertLess(int(result.pixels[0, 0]), 76)
        self.assertGreater(int(result.pixels[0, 1]), 220)
        self.assertEqual(int(result.pixels[0, 2]), 0)
        self.assertEqual(int(result.pixels[0, 3]), 255)

    def test_transparent_pixels_are_flattened_on_white(self):
        pixels = np.array([[[0, 0, 0, 0], [0, 0, 0, 255]]], dtype=np.uint8)
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(
            self.image_path,
            ConversionConfig(mode="original", resize_width=None, resize_height=None),
        )
        np.testing.assert_array_equal(result.pixels, [[255, 0]])

    def test_otsu_threshold_handles_black_and_white_extremes(self):
        luminance = np.array([[0, 0, 255, 255]], dtype=np.uint8)
        self.assertEqual(calculate_otsu_threshold(luminance), 1)

    def test_local_contrast_darkens_fine_stroke(self):
        luminance = np.full((7, 7), 190, dtype=np.uint8)
        luminance[3, 3] = 130
        enhanced = enhance_local_contrast(luminance)
        self.assertLess(int(enhanced[3, 3]), 130)
        self.assertEqual(enhanced.dtype, np.uint8)

    def test_image_keeps_partial_edge_cells(self):
        Image.new("L", (11, 7), 0).save(self.image_path)
        config = ConversionConfig(char_width=4, char_height=3, resize_width=None, resize_height=None)
        result = convert_image(self.image_path, config)
        self.assertEqual((result.width, result.height), (11, 7))
        self.assertEqual((result.cols, result.rows), (3, 3))
        np.testing.assert_array_equal(result.pixels, np.ones((7, 11), dtype=np.uint8))
        self.assertEqual(len(result.data), result.total_chars * result.bytes_per_char)
        self.assertEqual(result.data[-3:], bytes([0xE0, 0, 0]))

    def test_image_smaller_than_cell_is_preserved(self):
        Image.new("L", (1, 1), 0).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            char_width=8, char_height=3, resize_width=None, resize_height=None,
        ))
        self.assertEqual((result.width, result.height), (1, 1))
        self.assertEqual((result.cols, result.rows), (1, 1))
        self.assertEqual(result.data, bytes([0x80, 0, 0]))

    def test_odd_width_preview_and_c_export_keep_right_and_bottom_edges(self):
        pixels = np.full((7, 341), 255, dtype=np.uint8)
        pixels[:, -5:] = 0
        pixels[-1, :] = 0
        Image.fromarray(pixels).save(self.image_path)
        for mode in ("binary", "original"):
            for resize in (False, True):
                with self.subTest(mode=mode, resize=resize):
                    result = convert_image(self.image_path, ConversionConfig(
                        mode=mode, char_width=8, char_height=3,
                        resize_width=341 if resize else None,
                        resize_height=7 if resize else None,
                    ))
                    self.assertEqual((result.width, result.height), (341, 7))
                    np.testing.assert_array_equal(np.asarray(print_preview_image(result)), pixels)
                    exported = binarized_result_for_export(result)
                    self.assertEqual(exported.bytes_per_char, 43)
                    self.assertEqual(len(exported.data), 43 * 7)
                    rows = np.frombuffer(exported.data, dtype=np.uint8).reshape(7, 43)
                    decoded = np.unpackbits(rows, axis=1, bitorder="big")
                    np.testing.assert_array_equal(decoded[:, :341], np.equal(pixels, 0).astype(np.uint8))
                    np.testing.assert_array_equal(decoded[:, 341:], np.zeros((7, 3), dtype=np.uint8))
                    h_path, c_path = write_c_files(result, "odd_width", self.temp_dir.name, binarize=True)
                    header = h_path.read_text(encoding="ascii")
                    self.assertIn("ODD_WIDTH_IMAGE_WIDTH      341u", header)
                    self.assertIn("ODD_WIDTH_IMAGE_HEIGHT     7u", header)
                    self.assertIn("ODD_WIDTH_BYTES_PER_CHAR   43u", header)
                    data = bytes(int(value, 16) for value in re.findall(
                        r"0x([0-9A-F]{2})", c_path.read_text(encoding="ascii"),
                    ))
                    self.assertEqual(data, exported.data)
                    command = build_dc2_star_data(result)
                    self.assertEqual(command[:4], bytes([0x12, 0x2A, 7, 43]))
                    self.assertEqual(command[4:], exported.data)

    def test_resize_to_odd_dimensions_is_not_trimmed_to_grid(self):
        Image.new("L", (100, 50), 0).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            char_width=8, char_height=3, resize_width=341, resize_height=103,
        ))
        self.assertEqual((result.width, result.height), (341, 103))
        self.assertEqual(np.asarray(print_preview_image(result)).shape, (103, 341))

    def test_print_exports_keep_all_rows_with_partial_grid_cells(self):
        pixels = np.full((7, 384), 255, dtype=np.uint8)
        pixels[:, -1] = 0
        pixels[-1, :] = 0
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            char_width=7, char_height=3, resize_width=None, resize_height=None,
        ))
        self.assertEqual((result.width, result.height), (384, 7))
        txt_path, bin_path = write_print_data_files(result, "full_edges", self.temp_dir.name)
        command = bin_path.read_bytes()
        self.assertEqual(bytes.fromhex(txt_path.read_text(encoding="ascii")), command)
        self.assertEqual(command[:4], bytes([0x12, 0x2A, 7, 48]))
        self.assertEqual(len(command), 4 + 48 * 7)
        self.assertEqual(command[4:], binarized_result_for_export(result).data)
        decoded = np.unpackbits(np.frombuffer(command[4:], dtype=np.uint8)).reshape(7, 384)
        np.testing.assert_array_equal(decoded, np.equal(pixels, 0).astype(np.uint8))

    def test_preserve_aspect_uses_resize_box(self):
        Image.new("L", (100, 50), 255).save(self.image_path)
        config = ConversionConfig(char_width=1, char_height=1, resize_width=40,
                                  resize_height=40, preserve_aspect=True)
        result = convert_image(self.image_path, config)
        self.assertEqual((result.width, result.height), (40, 20))

    def test_resize_does_not_preserve_aspect_by_default(self):
        Image.new("L", (100, 50), 255).save(self.image_path)
        config = ConversionConfig(
            char_width=1,
            char_height=1,
            resize_width=40,
            resize_height=40,
        )
        result = convert_image(self.image_path, config)
        self.assertFalse(config.preserve_aspect)
        self.assertEqual((result.width, result.height), (40, 40))

    def test_all_dither_methods_stay_in_binary_range(self):
        source = np.tile(np.arange(0, 256, 16, dtype=np.uint8), (8, 1))
        for method in ("none", "floyd", "bayer", "atkinson"):
            with self.subTest(method=method):
                config = ConversionConfig(mode="binary", dither=method)
                result = quantize_pixels(source, config)
                self.assertGreaterEqual(int(result.min()), 0)
                self.assertLessEqual(int(result.max()), 1)

    def test_removed_gray_modes_are_rejected(self):
        for mode in ("gray2bit", "gray4bit"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "unsupported mode"):
                convert_image(self.image_path, ConversionConfig(mode=mode))

    def test_line_art_downscale_preserves_a_continuous_one_pixel_stroke(self):
        pixels = np.full((8, 768), 255, dtype=np.uint8)
        pixels[:, 200] = 0
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(
            self.image_path,
            ConversionConfig(
                mode="binary",
                char_width=1,
                char_height=1,
                threshold=100,
                auto_threshold=True,
                resize_width=384,
                resize_height=8,
            ),
        )
        self.assertEqual(int(result.pixels.sum(axis=0).max()), 8)

    def test_line_art_downscale_does_not_expand_a_solid_edge(self):
        pixels = np.full((8, 768), 255, dtype=np.uint8)
        pixels[:, :201] = 0
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(
            self.image_path,
            ConversionConfig(
                mode="binary",
                char_width=1,
                char_height=1,
                threshold=100,
                resize_width=384,
                resize_height=8,
            ),
        )
        self.assertTrue(np.all(result.pixels[:, :100] == 1))
        self.assertTrue(np.all(result.pixels[:, 100:] == 0))

    def test_line_art_cleanup_removes_weak_isolated_pixels_only(self):
        pixels = np.full((5, 384), 255, dtype=np.uint8)
        pixels[2, 20] = 120
        pixels[2, 30] = 0
        pixels[1:4, 100] = 0
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(
            self.image_path,
            ConversionConfig(
                mode="binary",
                clean_line_noise=True,
                char_width=1,
                char_height=1,
                resize_width=None,
                resize_height=None,
            ),
        )
        self.assertEqual(int(result.pixels[2, 20]), 0)
        self.assertEqual(int(result.pixels[2, 30]), 1)
        np.testing.assert_array_equal(result.pixels[1:4, 100], np.ones(3, dtype=np.uint8))
        self.assertEqual(int(result.pixels[:, 99].sum()), 0)
        self.assertEqual(int(result.pixels[:, 101].sum()), 0)

    def test_line_art_auto_recovers_shallow_gap_without_growing_side(self):
        pixels = np.full((5, 384), 255, dtype=np.uint8)
        pixels[2, 100:105] = np.array([0, 0, 138, 0, 0], dtype=np.uint8)
        pixels[1, 101] = 138
        # Isolate the local recovery step from Otsu's choice of global threshold.
        result = binarize_line_art(pixels, 128, auto_threshold=True)
        np.testing.assert_array_equal(result[2, 100:105], np.ones(5, dtype=np.uint8))
        self.assertEqual(int(result[1, 101]), 0)

    def test_line_art_manual_threshold_is_exact_and_cleanup_is_optional(self):
        pixels = np.full((8, 384), 255, dtype=np.uint8)
        pixels[2, 20] = 120
        pixels[4, 100:105] = [0, 0, 138, 0, 0]
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            mode="binary", resize_width=None, resize_height=None, threshold=128,
        ))
        np.testing.assert_array_equal(result.pixels, pixels < 128)

    def test_line_art_rgb_and_gray_match_across_sizes_and_threshold_modes(self):
        pixels = np.full((64, 384), 255, dtype=np.uint8)
        pixels[10:30, 20:60] = 0
        pixels[5:55, 200] = 120
        rgb_path = self.image_path.with_name("rgb.png")
        Image.fromarray(pixels).save(self.image_path)
        Image.fromarray(pixels).convert("RGB").save(rgb_path)
        for width in (384, 380, 192, 400):
            for auto in (False, True):
                with self.subTest(width=width, auto=auto):
                    config = ConversionConfig(char_width=1, resize_width=width,
                                              resize_height=64, auto_threshold=auto)
                    gray = convert_image(self.image_path, config)
                    rgb = convert_image(rgb_path, config)
                    np.testing.assert_array_equal(gray.luminance, rgb.luminance)
                    np.testing.assert_array_equal(gray.pixels, rgb.pixels)

    def test_auto_preserves_faint_stroke_next_to_large_dark_block_across_sizes(self):
        pixels = np.full((64, 384), 255, dtype=np.uint8)
        pixels[10:30, 20:60] = 0
        pixels[5:55, 200] = 170
        Image.fromarray(pixels).save(self.image_path)
        for width in (384, 380, 192, 400):
            with self.subTest(width=width):
                result = convert_image(self.image_path, ConversionConfig(
                    char_width=1, resize_width=width, resize_height=64, auto_threshold=True,
                ))
                center = round(200 * width / 384)
                line = result.pixels[5:55, center - 2:center + 3]
                self.assertTrue(np.all(np.any(line, axis=1)))
                self.assertLessEqual(int(line.sum(axis=1).max()), 2)
                np.testing.assert_array_equal(result.pixels, binary_pixels_for_print(
                    result, auto_threshold=True,
                ))

    def test_auto_does_not_thicken_a_dark_contour_with_gray_fringe(self):
        pixels = np.full((32, 384), 255, dtype=np.uint8)
        pixels[:, :100] = 0
        pixels[:, 100] = 170
        Image.fromarray(pixels).save(self.image_path)
        result = convert_image(self.image_path, ConversionConfig(
            resize_width=None, resize_height=None, auto_threshold=True,
        ))
        self.assertTrue(np.all(result.pixels[:, :100] == 1))
        self.assertTrue(np.all(result.pixels[:, 100:] == 0))


class COutputTests(unittest.TestCase):
    def test_generated_files_are_ascii_and_self_contained(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            Image.fromarray(np.array([[0, 255, 0, 255]], dtype=np.uint8)).save(source)
            result = convert_image(
                source,
                ConversionConfig(char_width=4, char_height=1, resize_width=None, resize_height=None),
            )
            h_path, c_path = write_c_files(result, "sample_font", temp_dir)
            header = h_path.read_text(encoding="ascii")
            c_source = c_path.read_text(encoding="ascii")
            self.assertIn("#define SAMPLE_FONT_MODE", header)
            self.assertIn("#define SAMPLE_FONT_TOTAL_BYTES      1u", header)
            self.assertIn('#include "sample_font.h"', c_source)
            self.assertIn("0xA0", c_source)

    def test_invalid_c_identifier_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            Image.new("L", (1, 1), 0).save(source)
            result = convert_image(
                source,
                ConversionConfig(char_width=1, char_height=1, resize_width=None, resize_height=None),
            )
            with self.assertRaises(ValueError):
                write_c_files(result, "bad-name", temp_dir)

    def test_original_mode_is_declared_in_header(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).save(source)
            result = convert_image(source, ConversionConfig(mode="original"))
            h_path, _ = write_c_files(result, "bitmap", temp_dir)
            header = h_path.read_text(encoding="ascii")
            self.assertIn("#define BITMAP_MODE_ORIGINAL 8u", header)
            self.assertIn("#define BITMAP_MODE             BITMAP_MODE_ORIGINAL", header)
            self.assertIn("#define BITMAP_BITS_PER_PIXEL   8u", header)

    def test_supported_modes_generate_one_bit_c_arrays_when_requested(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "gray.png"
            pixels = np.tile(np.arange(256, dtype=np.uint8), (200, 2))[:, :384]
            Image.fromarray(pixels).save(source)
            for mode in ("original", "binary"):
                with self.subTest(mode=mode):
                    result = convert_image(
                        source,
                        ConversionConfig(
                            mode=mode,
                            char_width=8,
                            char_height=1,
                            resize_width=None,
                            resize_height=None,
                        ),
                    )
                    binary = binarized_result_for_export(result, threshold=128)
                    h_path, c_path = write_c_files(
                        result,
                        f"font_{mode}",
                        temp_dir,
                        threshold=128,
                        binarize=True,
                    )
                    header = h_path.read_text(encoding="ascii")
                    source_text = c_path.read_text(encoding="ascii")
                    self.assertEqual(len(binary.data), 9600)
                    self.assertIn(f"#define FONT_{mode.upper()}_BITS_PER_PIXEL   1u", header)
                    self.assertIn(f"#define FONT_{mode.upper()}_ROWS             200u", header)
                    self.assertIn(f"#define FONT_{mode.upper()}_BYTES_PER_CHAR   48u", header)
                    self.assertIn(f"#define FONT_{mode.upper()}_TOTAL_BYTES      9600u", header)
                    self.assertEqual(source_text.count("0x"), 9600)


class PrintDataTests(unittest.TestCase):
    def test_gray_levels_pack_left_to_right_and_pad_each_row_white(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            pixels = np.array([[0, 85, 170, 255, 0], [255, 170, 85, 0, 255]], dtype=np.uint8)
            Image.fromarray(pixels).save(source)
            result = convert_image(source, ConversionConfig(
                mode="original", resize_width=None, resize_height=None,
            ))
            for levels, expected in (
                (2, bytes.fromhex("37 CF")),
                (4, bytes.fromhex("1B 3F E4 FF")),
                (16, bytes.fromhex("05 AF 0F FA 50 FF")),
                (256, pixels.tobytes()),
            ):
                with self.subTest(levels=levels):
                    command = build_dc2_star_data(result, output_type="grayscale", gray_levels=levels)
                    row_bytes = len(expected) // 2
                    self.assertEqual(command[:6], bytes((0x12, 0x2a, 2, 0, row_bytes, 0)))
                    self.assertEqual(command[6:], expected)
                    expected_image = np.rint(
                        pixels.astype(np.float64) * (levels - 1) / 255.0,
                    ) * 255.0 / (levels - 1)
                    np.testing.assert_array_equal(
                        np.asarray(print_output_image(result, output_type="grayscale", gray_levels=levels)),
                        expected_image.astype(np.uint8),
                    )

    def test_gray_wider_rows_chunks_and_txt_bin_are_equivalent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            for levels, bits, width in ((4, 2, 384), (16, 4, 384), (256, 8, 384),
                                        (4, 2, 1020), (16, 4, 510), (256, 8, 255)):
                with self.subTest(levels=levels, width=width):
                    height = 401
                    pixels = np.random.default_rng(levels).integers(0, 256, (height, width), dtype=np.uint8)
                    Image.fromarray(pixels).save(source)
                    result = convert_image(source, ConversionConfig(
                        mode="original", resize_width=None, resize_height=None,
                    ))
                    options = {"output_type": "grayscale", "gray_levels": levels, "chunk_height": 100}
                    text_path, bin_path = write_print_data_files(result, "gray", temp_dir, **options)
                    command = bin_path.read_bytes()
                    text = text_path.read_text(encoding="ascii")
                    self.assertEqual(bytes.fromhex(text), command)
                    self.assertEqual(format_dc2_star_text(result, **options), text)
                    self.assertEqual(write_print_data_text(result, "gray", temp_dir, **options), text_path)
                    stride = (width * bits + 7) // 8
                    self.assertGreater(stride, 48)
                    offset = 0
                    payload = bytearray()
                    for rows in (100, 100, 100, 100, 1):
                        expected_header = bytes((0x12, 0x2a, rows & 0xFF, rows >> 8,
                                                 stride & 0xFF, stride >> 8))
                        self.assertEqual(command[offset:offset + 6], expected_header)
                        payload.extend(command[offset + 6:offset + 6 + rows * stride])
                        offset += 6 + rows * stride
                    self.assertEqual(offset, len(command))
                    self.assertEqual(len(command), height * stride + 6 * 5)
                    raw = np.frombuffer(payload, dtype=np.uint8).reshape(height, stride)
                    decoded = np.empty((height, stride * 8 // bits), dtype=np.uint8)
                    for slot in range(8 // bits):
                        decoded[:, slot::8 // bits] = (raw >> (8 - bits * (slot + 1))) & (levels - 1)
                    expected = np.rint(pixels.astype(np.float64) * (levels - 1) / 255).astype(np.uint8)
                    np.testing.assert_array_equal(decoded[:, :width], expected)
                    self.assertEqual([len(line.split()) for line in text.splitlines()].count(6), 5)

    def test_gray_two_byte_dimensions_and_tail_chunks_are_little_endian(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            for width, height, chunk_height, expected_heights in (
                (384, 601, 300, (300, 300, 1)),
                (1, 65536, 65535, (65535, 1)),
            ):
                with self.subTest(width=width, height=height):
                    pixels = np.random.default_rng(height).integers(0, 256, (height, width), dtype=np.uint8)
                    Image.fromarray(pixels).save(source)
                    result = convert_image(source, ConversionConfig(
                        mode="original", resize_width=None, resize_height=None,
                    ))
                    options = {"output_type": "grayscale", "gray_levels": 256, "chunk_height": chunk_height}
                    text_path, bin_path = write_print_data_files(result, "wide", temp_dir, **options)
                    command = bin_path.read_bytes()
                    text = text_path.read_text(encoding="ascii")
                    self.assertEqual(bytes.fromhex(text), command)
                    self.assertEqual(format_dc2_star_text(result, **options), text)
                    offset = start_row = 0
                    lines = iter(text.splitlines())
                    for rows in expected_heights:
                        header = b"\x12\x2a" + rows.to_bytes(2, "little") + width.to_bytes(2, "little")
                        self.assertEqual(command[offset:offset + 6], header)
                        self.assertEqual(bytes.fromhex(next(lines)), header)
                        end = offset + 6 + rows * width
                        self.assertEqual(command[offset + 6:end], pixels[start_row:start_row + rows].tobytes())
                        for row in pixels[start_row:start_row + rows]:
                            self.assertEqual(bytes.fromhex(next(lines)), row.tobytes())
                        offset = end
                        start_row += rows
                    self.assertEqual(offset, len(command))
                    self.assertEqual(list(lines), [])

    def test_gray_row_byte_limit_uses_full_unsigned_two_byte_range(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            for levels, bits in ((2, 1), (4, 2), (16, 4), (256, 8)):
                width = 65535 * 8 // bits
                with self.subTest(levels=levels):
                    Image.new("L", (width, 1), 255).save(source)
                    result = convert_image(source, ConversionConfig(
                        mode="original", resize_width=None, resize_height=None,
                    ))
                    options = {"output_type": "grayscale", "gray_levels": levels}
                    command = build_dc2_star_data(result, **options)
                    self.assertEqual(command, bytes.fromhex("12 2A 01 00 FF FF") + b"\xff" * 65535)
                    self.assertEqual(bytes.fromhex(format_dc2_star_text(result, **options)), command)
                    Image.new("L", (width + 1, 1), 255).save(source)
                    result = convert_image(source, ConversionConfig(
                        mode="original", resize_width=None, resize_height=None,
                    ))
                    with self.assertRaisesRegex(ValueError, "每行最多65535字节"):
                        build_dc2_star_data(result, **options)

    def test_gray_invalid_chunk_heights_preserve_existing_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            Image.new("L", (8, 1), 0).save(source)
            result = convert_image(source, ConversionConfig(mode="original"))
            text_path = Path(temp_dir) / "keep.txt"
            bin_path = Path(temp_dir) / "keep.bin"
            text_path.write_text("keep", encoding="ascii")
            bin_path.write_bytes(b"keep")
            invalid_heights: tuple[Any, ...] = (0, -1, 65536, 300.5, True)
            for height in invalid_heights:
                with self.subTest(height=height), self.assertRaisesRegex(ValueError, "1~65535"):
                    write_print_data_files(result, "keep", temp_dir, output_type="grayscale", chunk_height=height)
                self.assertEqual(text_path.read_text(encoding="ascii"), "keep")
                self.assertEqual(bin_path.read_bytes(), b"keep")

    def test_gray_output_ignores_binary_options_and_uses_source_luminance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            pixels = np.tile(np.arange(256, dtype=np.uint8), (4, 1))
            Image.fromarray(pixels).save(source)
            result = convert_image(source, ConversionConfig(
                mode="original", resize_width=None, resize_height=None,
            ))
            for levels in (4, 16, 256):
                with self.subTest(levels=levels):
                    options = {"output_type": "grayscale", "gray_levels": levels}
                    expected = np.asarray(print_output_image(result, **options))
                    for threshold, dither, auto, boost in ((0, "none", False, 0),
                                                          (255, "floyd", True, 12)):
                        np.testing.assert_array_equal(np.asarray(print_output_image(
                            result, threshold=threshold, dither=dither, auto_threshold=auto,
                            black_boost=boost, **options,
                        )), expected)
                    result.pixels.fill(0)
                    np.testing.assert_array_equal(np.asarray(print_output_image(result, **options)), expected)
                    self.assertEqual(np.unique(expected).size, levels)
                    self.assertEqual(int(expected.min()), 0)
                    self.assertEqual(int(expected.max()), 255)

            two_level = np.asarray(print_output_image(result, output_type="grayscale", gray_levels=2))
            binary = binary_pixels_for_print(result, dither="none")
            np.testing.assert_array_equal(two_level, 255 - binary * 255)

    def test_gray_invalid_width_levels_and_mode_preserve_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            text_path = Path(temp_dir) / "keep.txt"
            bin_path = Path(temp_dir) / "keep.bin"
            text_path.write_text("keep", encoding="ascii")
            bin_path.write_bytes(b"keep")
            cases = ((256, 65536, "original"),
                     (8, 8, "original"), (True, 8, "original"), (16, 8, "binary"))
            for levels, width, mode in cases:
                with self.subTest(levels=levels, width=width, mode=mode):
                    Image.new("L", (width, 1), 128).save(source)
                    result = convert_image(source, ConversionConfig(
                        mode=mode, resize_width=None, resize_height=None,
                    ))
                    with self.assertRaises(ValueError):
                        write_print_data_files(result, "keep", temp_dir, output_type="grayscale", gray_levels=levels)
                    self.assertEqual(text_path.read_text(encoding="ascii"), "keep")
                    self.assertEqual(bin_path.read_bytes(), b"keep")

    def test_gray_enhancement_is_applied_before_quantization(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            pixels = np.full((12, 12), 220, dtype=np.uint8)
            pixels[:, 5] = 120
            Image.fromarray(pixels).save(source)
            result = convert_image(source, ConversionConfig(mode="original", resize_width=None, resize_height=None))
            expected = enhance_local_contrast(pixels)
            np.testing.assert_array_equal(grayscale_pixels_for_print(result, 256, enhance_details=True), expected)
            self.assertFalse(np.array_equal(expected, pixels))

    def test_print_file_names_do_not_require_c_identifiers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            Image.new("L", (8, 1), 0).save(source)
            result = convert_image(source, ConversionConfig(resize_width=None, resize_height=None))
            for name in ("123", "my-font", "打印 数据.01"):
                with self.subTest(name=name):
                    text_path, binary_path = write_print_data_files(result, name, temp_dir)
                    self.assertEqual(text_path.name, f"{name}.txt")
                    self.assertEqual(binary_path.name, f"{name}.bin")
                    self.assertEqual(binary_path.read_bytes(), b"\x12\x2a\x01\x01\xff")
                    self.assertEqual(bytes.fromhex(text_path.read_text(encoding="ascii")), binary_path.read_bytes())
                    self.assertEqual(write_print_data_text(result, name, temp_dir), text_path)
                    with self.assertRaisesRegex(ValueError, "valid C identifier"):
                        write_c_files(result, name, temp_dir)
                    self.assertFalse(text_path.with_suffix(".h").exists())
                    self.assertFalse(text_path.with_suffix(".c").exists())

    def test_invalid_print_file_names_are_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            Image.new("L", (8, 1), 0).save(source)
            result = convert_image(source, ConversionConfig(resize_width=None, resize_height=None))
            output_dir = Path(temp_dir) / "output"
            for name in ("", " ", "../other", r"folder\other", "bad:name", "bad?name", "bad\x00name",
                         "trailing.", "CON", "nul.data", "LPT1", "COM¹"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "文件名称"):
                    write_print_data_files(result, name, output_dir)
                self.assertFalse(output_dir.exists())

    def test_custom_chunk_height_preserves_full_image_dither_and_txt_bin_equivalence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "custom.png"
            cases = (
                (9, 99, 100), (9, 100, 100), (9, 101, 100),
                (9, 400, 100), (9, 401, 100), (9, 3, 1),
                (341, 400, 100), (384, 400, 100), (9, 511, 255),
            )
            for width, height, chunk_height in cases:
                with self.subTest(width=width, height=height, chunk_height=chunk_height):
                    pixels = np.random.default_rng(height).integers(
                        0, 256, size=(height, width), dtype=np.uint8,
                    )
                    Image.fromarray(pixels).save(source)
                    result = convert_image(source, ConversionConfig(
                        mode="original", resize_width=None, resize_height=None,
                    ))
                    options = {"dither": "floyd", "black_boost": 12}
                    expected = binarized_result_for_export(result, **options).data
                    txt_path, bin_path = write_print_data_files(
                        result, "custom", temp_dir, chunk_height=chunk_height, **options,
                    )
                    command = bin_path.read_bytes()
                    text = txt_path.read_text(encoding="ascii")
                    self.assertEqual(bytes.fromhex(text), command)
                    self.assertEqual(format_dc2_star_text(
                        result, chunk_height=chunk_height, **options,
                    ), text)
                    row_bytes = (width + 7) // 8
                    offset = line = 0
                    raster = bytearray()
                    heights = []
                    lines = text.splitlines()
                    while offset < len(command):
                        header = command[offset:offset + 4]
                        self.assertEqual(header[:2], b"\x12\x2a")
                        rows, stride = header[2:]
                        self.assertEqual(stride, row_bytes)
                        self.assertEqual(bytes.fromhex(lines[line]), header)
                        self.assertTrue(all(
                            len(value.split()) == stride for value in lines[line + 1:line + rows + 1]
                        ))
                        end = offset + 4 + rows * stride
                        raster.extend(command[offset + 4:end])
                        heights.append(rows)
                        offset = end
                        line += rows + 1
                    full, remainder = divmod(height, chunk_height)
                    self.assertEqual(heights, [chunk_height] * full + ([remainder] if remainder else []))
                    self.assertEqual(bytes(raster), expected)
                    self.assertEqual(line, len(lines))
                    self.assertEqual(len(command), height * row_bytes + 4 * len(heights))
                    if chunk_height == 255:
                        self.assertEqual(build_dc2_star_data(result, **options), command)
                    wrapper_path = write_print_data_text(
                        result, "wrapper", temp_dir, chunk_height=chunk_height, **options,
                    )
                    self.assertEqual(wrapper_path.read_text(encoding="ascii"), text)
                    self.assertEqual(wrapper_path.with_suffix(".bin").read_bytes(), command)

    def test_invalid_chunk_height_rejects_before_overwriting_print_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.png"
            Image.new("L", (8, 3), 0).save(source)
            result = convert_image(source, ConversionConfig(resize_width=None, resize_height=None))
            text_path = Path(temp_dir) / "keep.txt"
            binary_path = Path(temp_dir) / "keep.bin"
            text_path.write_text("keep text", encoding="ascii")
            binary_path.write_bytes(b"keep binary")
            invalid_heights: tuple[Any, ...] = (0, -1, 256, 100.5, True)
            for chunk_height in invalid_heights:
                with self.subTest(chunk_height=chunk_height), self.assertRaisesRegex(
                    ValueError, "每包高度必须为1~255像素的整数",
                ):
                    write_print_data_files(result, "keep", temp_dir, chunk_height=chunk_height)
                self.assertEqual(text_path.read_text(encoding="ascii"), "keep text")
                self.assertEqual(binary_path.read_bytes(), b"keep binary")

    def test_line_art_preview_and_all_exports_share_cleanup_and_auto_rules(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "line.png"
            pixels = np.full((64, 384), 255, dtype=np.uint8)
            pixels[10:30, 20:60] = 0
            pixels[5:55, 200] = 170
            pixels[40, 300] = 120
            Image.fromarray(pixels).save(source)
            for auto in (False, True):
                for cleanup in (False, True):
                    with self.subTest(auto=auto, cleanup=cleanup):
                        result = convert_image(source, ConversionConfig(
                            char_width=1, resize_width=None, resize_height=None,
                            auto_threshold=auto, clean_line_noise=cleanup,
                        ))
                        expected = np.packbits(result.pixels, axis=1, bitorder="big").tobytes()
                        command = build_dc2_star_data(result, auto_threshold=auto)
                        self.assertEqual(command[4:], expected)
                        np.testing.assert_array_equal(
                            np.asarray(print_preview_image(result, auto_threshold=auto)),
                            255 - result.pixels * 255,
                        )
                        text_path = write_print_data_text(result, "line", temp_dir,
                                                          auto_threshold=auto)
                        self.assertEqual(bytes.fromhex(text_path.read_text(encoding="ascii")), command)
                        self.assertEqual(text_path.with_suffix(".bin").read_bytes(), command)
                        _, c_path = write_c_files(result, "line", temp_dir,
                                                 binarize=True, auto_threshold=auto)
                        c_data = bytes(int(value, 16) for value in re.findall(
                            r"0x([0-9A-F]{2})", c_path.read_text(encoding="ascii"),
                        ))
                        self.assertEqual(c_data, expected)

    def test_dc2_star_text_has_48_hex_bytes_per_row(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "black.png"
            Image.new("L", (384, 2), 0).save(source)
            result = convert_image(
                source,
                ConversionConfig(
                    mode="binary",
                    char_width=8,
                    char_height=1,
                    resize_width=None,
                    resize_height=None,
                ),
            )
            data = build_dc2_star_data(result)
            self.assertEqual(data[:4], bytes((0x12, 0x2A, 0x02, 0x30)))
            self.assertEqual(data[4:], bytes((0xFF,)) * 96)
            self.assertEqual(len(data), 4 + 48 * 2)

            file_path = write_print_data_text(result, "black_raster", temp_dir)
            self.assertEqual(file_path.name, "black_raster.txt")
            lines = file_path.read_text(encoding="ascii").splitlines()
            self.assertEqual(lines[0], "12 2A 02 30")
            self.assertEqual(lines[1], " ".join(["FF"] * 48))
            self.assertEqual(lines[2], " ".join(["FF"] * 48))
            self.assertEqual(len(lines), 3)
            binary_path = Path(temp_dir) / "black_raster.bin"
            self.assertEqual(binary_path.read_bytes(), data)
            text_bytes = bytes(
                int(token, 16)
                for line in lines
                for token in line.split()
            )
            self.assertEqual(text_bytes, binary_path.read_bytes())
            self.assertEqual(file_path.read_text(encoding="ascii"), format_dc2_star_text(result))

    def test_print_header_uses_dynamic_height_first_and_keeps_final_image_bytes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "dynamic.png"
            for height in (1, 200, 255):
                with self.subTest(height=height):
                    pixels = np.full((height, 384), 255, dtype=np.uint8)
                    # These are valid image bytes, even when they happen to
                    # equal the removed control trailer.
                    ending = bytes.fromhex("0D 0A 0C")
                    bits = np.unpackbits(np.frombuffer(ending, dtype=np.uint8))
                    pixels[-1, -24:] = 255 - bits * 255
                    Image.fromarray(pixels).save(source)
                    result = convert_image(source, ConversionConfig(
                        mode="original", resize_width=None, resize_height=None,
                    ))
                    txt_path, bin_path = write_print_data_files(result, "dynamic", temp_dir)
                    data = bin_path.read_bytes()
                    expected_header = bytes([0x12, 0x2A, height, 48])
                    self.assertEqual(data[:4], expected_header)
                    expected_raster = np.packbits(pixels < 128, axis=1).tobytes()
                    self.assertEqual(data[4:], expected_raster)
                    self.assertEqual(len(data), 4 + 48 * height)
                    self.assertEqual(data[-3:], ending)
                    lines = txt_path.read_text(encoding="ascii").splitlines()
                    self.assertEqual(len(lines), height + 1)
                    self.assertTrue(all(len(line.split()) == 48 for line in lines[1:]))
                    self.assertEqual(bytes.fromhex("\n".join(lines)), data)

    def test_print_data_accepts_variable_width_with_white_byte_padding(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "width.png"
            for width in (1, 7, 8, 9, 192, 341, 383, 384):
                for mode in ("binary", "original"):
                    with self.subTest(width=width, mode=mode):
                        pixels = np.full((3, width), 255, dtype=np.uint8)
                        pixels[0, 0] = 0
                        pixels[1, -1] = 0
                        pixels[2, :] = 0
                        Image.fromarray(pixels).save(source)
                        result = convert_image(source, ConversionConfig(
                            mode=mode, resize_width=None, resize_height=None,
                        ))
                        txt_path, bin_path = write_print_data_files(result, "width", temp_dir)
                        command = bin_path.read_bytes()
                        row_bytes = (width + 7) // 8
                        self.assertEqual(command[:4], bytes([0x12, 0x2A, 3, row_bytes]))
                        self.assertEqual(len(command), 4 + 3 * row_bytes)
                        rows = np.frombuffer(command[4:], dtype=np.uint8).reshape(3, row_bytes)
                        bits = np.unpackbits(rows, axis=1, bitorder="big")
                        np.testing.assert_array_equal(bits[:, :width], pixels == 0)
                        self.assertFalse(np.any(bits[:, width:]))
                        self.assertEqual(command[4:], binarized_result_for_export(result).data)
                        lines = txt_path.read_text(encoding="ascii").splitlines()
                        self.assertEqual(len(lines), 4)
                        self.assertTrue(all(len(line.split()) == row_bytes for line in lines[1:]))
                        self.assertEqual(bytes.fromhex("\n".join(lines)), command)

    def test_print_width_limits_reject_without_overwriting_existing_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "limits.png"
            txt_path = Path(temp_dir) / "limits.txt"
            bin_path = Path(temp_dir) / "limits.bin"
            txt_path.write_text("existing text", encoding="ascii")
            bin_path.write_bytes(b"existing binary")
            for width, height in ((385, 200), (392, 504)):
                with self.subTest(width=width, height=height):
                    Image.new("L", (width, height), 0).save(source)
                    result = convert_image(source, ConversionConfig(
                        mode="original", resize_width=None, resize_height=None,
                    ))
                    with self.assertRaises(ValueError) as error:
                        write_print_data_files(result, "limits", temp_dir)
                    self.assertEqual(str(error.exception),
                                     "打印数据宽度必须为1~384像素(每行最多48字节)")
                    self.assertEqual(txt_path.read_text(encoding="ascii"), "existing text")
                    self.assertEqual(bin_path.read_bytes(), b"existing binary")

    def test_tall_print_chunks_preserve_raster_order_padding_and_export_consistency(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "tall.png"
            for height in (254, 255, 256, 504, 510, 511, 1024):
                for width in (341, 384):
                    with self.subTest(height=height, width=width):
                        rng = np.random.default_rng(height)
                        pixels = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
                        # Include command-looking bytes inside the image so
                        # parsing must use dimensions, not search for markers.
                        ending = bytes.fromhex("12 2A FF 2B 0D 0A 0C")
                        pixels[-1, :56] = 255 - np.unpackbits(
                            np.frombuffer(ending, dtype=np.uint8),
                        ) * 255
                        Image.fromarray(pixels).save(source)
                        result = convert_image(source, ConversionConfig(
                            mode="original", resize_width=None, resize_height=None,
                        ))
                        options = {"dither": "floyd", "auto_threshold": True,
                                   "enhance_details": True, "black_boost": 12}
                        binary = binary_pixels_for_print(result, **options)
                        expected = np.packbits(binary, axis=1).tobytes()
                        txt_path, bin_path = write_print_data_files(
                            result, "tall", temp_dir, **options,
                        )
                        command = bin_path.read_bytes()
                        text = txt_path.read_text(encoding="ascii")
                        self.assertEqual(bytes.fromhex(text), command)
                        self.assertEqual(format_dc2_star_text(result, **options), text)
                        row_bytes = (width + 7) // 8
                        chunk_heights = []
                        raster = bytearray()
                        offset = text_line = 0
                        lines = text.splitlines()
                        while offset < len(command):
                            header = command[offset:offset + 4]
                            self.assertEqual(header[:2], bytes.fromhex("12 2A"))
                            rows, stride = header[2:]
                            self.assertEqual(stride, row_bytes)
                            self.assertGreater(rows, 0)
                            chunk_heights.append(rows)
                            self.assertEqual(bytes.fromhex(lines[text_line]), header)
                            block_lines = lines[text_line + 1:text_line + 1 + rows]
                            self.assertEqual(len(block_lines), rows)
                            self.assertTrue(all(len(line.split()) == stride for line in block_lines))
                            end = offset + 4 + rows * stride
                            raster.extend(command[offset + 4:end])
                            offset = end
                            text_line += 1 + rows
                        full_chunks, remainder = divmod(height, 255)
                        expected_heights = [255] * full_chunks + ([remainder] if remainder else [])
                        self.assertEqual(chunk_heights, expected_heights)
                        self.assertEqual(offset, len(command))
                        self.assertEqual(text_line, len(lines))
                        self.assertEqual(len(command), row_bytes * height + 4 * len(chunk_heights))
                        self.assertEqual(bytes(raster), expected)
                        self.assertEqual(bytes(raster), binarized_result_for_export(result, **options).data)
                        decoded = np.unpackbits(
                            np.frombuffer(raster, dtype=np.uint8).reshape(height, row_bytes), axis=1,
                        )
                        np.testing.assert_array_equal(decoded[:, :width], binary)
                        self.assertFalse(np.any(decoded[:, width:]))

    def test_original_gray_is_binarized_with_print_threshold(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "gray.png"
            pixels = np.full((1, 384), 255, dtype=np.uint8)
            pixels[0, :8] = np.array([0, 63, 127, 128, 129, 191, 254, 255], dtype=np.uint8)
            Image.fromarray(pixels).save(source)
            result = convert_image(
                source,
                ConversionConfig(mode="original", resize_width=None, resize_height=None),
            )
            data = build_dc2_star_data(result, threshold=128)
            self.assertEqual(data[4], 0xE0)
            self.assertEqual(data[5:], bytes(47))

    def test_print_preview_matches_file_payload_for_supported_modes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "gradient.png"
            pixels = np.tile(np.arange(256, dtype=np.uint8), (1, 2))[:, :384]
            Image.fromarray(pixels).save(source)
            for mode in ("original", "binary"):
                with self.subTest(mode=mode):
                    result = convert_image(
                        source,
                        ConversionConfig(
                            mode=mode,
                            char_width=8,
                            char_height=1,
                            resize_width=None,
                            resize_height=None,
                        ),
                    )
                    expected = binary_pixels_for_print(result, threshold=128)
                    preview = np.asarray(print_preview_image(result, threshold=128))
                    data = build_dc2_star_data(result, threshold=128)
                    payload_pixels = np.unpackbits(
                        np.frombuffer(data[4:], dtype=np.uint8), bitorder="big"
                    ).reshape(result.height, result.width)
                    np.testing.assert_array_equal(preview, 255 - expected * 255)
                    np.testing.assert_array_equal(payload_pixels, expected)

    def test_original_dither_matches_preview_c_file_and_print_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "gradient.png"
            pixels = np.tile(np.arange(256, dtype=np.uint8), (8, 2))[:, :384]
            Image.fromarray(pixels).save(source)
            result = convert_image(
                source,
                ConversionConfig(mode="original", resize_width=None, resize_height=None),
            )

            options = {
                "threshold": 128,
                "dither": "bayer",
                "auto_threshold": True,
                "enhance_details": True,
                "black_boost": 12,
            }
            plain = binary_pixels_for_print(result, threshold=128, dither="none")
            dithered = binary_pixels_for_print(result, **options)
            self.assertFalse(np.array_equal(plain, dithered))

            preview = np.asarray(print_preview_image(result, **options))
            command = build_dc2_star_data(result, **options)
            exported = binarized_result_for_export(result, **options)
            payload_pixels = np.unpackbits(
                np.frombuffer(command[4:], dtype=np.uint8), bitorder="big"
            ).reshape(result.height, result.width)
            np.testing.assert_array_equal(preview, 255 - dithered * 255)
            np.testing.assert_array_equal(payload_pixels, dithered)
            self.assertEqual(exported.data, command[4:])

            text_path = write_print_data_text(
                result,
                "dithered_print",
                temp_dir,
                **options,
            )
            text = text_path.read_text(encoding="ascii")
            text_bytes = bytes(
                int(token, 16)
                for line in text.splitlines()[1:]
                for token in line.split()
            )
            self.assertEqual(text_bytes, exported.data)

            _, c_path = write_c_files(
                result,
                "dithered_c",
                temp_dir,
                binarize=True,
                **options,
            )
            c_bytes = bytes(
                int(value, 16)
                for value in re.findall(r"0x([0-9A-F]{2})", c_path.read_text(encoding="ascii"))
            )
            self.assertEqual(c_bytes, exported.data)

    def test_photo_floyd_all_exports_match_with_default_and_manual_options(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "photo.png"
            values = np.tile(np.arange(384, dtype=np.uint16) * 255 // 383, (17, 1)).astype(np.uint8)
            rgb = np.stack((values, np.roll(values, 50, axis=1), 255 - values), axis=2)
            Image.fromarray(rgb).save(source)
            result = convert_image(source, ConversionConfig(
                mode="original", resize_width=None, resize_height=None,
            ))
            for auto, threshold, boost, enhance in ((True, 128, 12, True), (False, 160, -5, False)):
                with self.subTest(auto=auto):
                    options = {"dither": "floyd", "auto_threshold": auto, "threshold": threshold,
                               "black_boost": boost, "enhance_details": enhance}
                    binary = binary_pixels_for_print(result, **options)
                    preview = np.asarray(print_preview_image(result, **options))
                    np.testing.assert_array_equal(preview, 255 - binary * 255)
                    expected = np.packbits(binary, axis=1, bitorder="big").tobytes()
                    txt_path, bin_path = write_print_data_files(result, "photo", temp_dir, **options)
                    command = bin_path.read_bytes()
                    self.assertEqual(command, bytes.fromhex(txt_path.read_text(encoding="ascii")))
                    self.assertEqual(command[4:], expected)
                    self.assertEqual(len(command), 4 + 48 * 17)
                    _, c_path = write_c_files(result, "photo", temp_dir, binarize=True, **options)
                    c_bytes = bytes(int(v, 16) for v in re.findall(
                        r"0x([0-9A-F]{2})", c_path.read_text(encoding="ascii"),
                    ))
                    self.assertEqual(c_bytes, expected)

    def test_threshold_changes_bayer_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "middle-gray.png"
            Image.new("L", (384, 8), 128).save(source)
            result = convert_image(
                source,
                ConversionConfig(mode="original", resize_width=None, resize_height=None),
            )
            light = binary_pixels_for_print(result, threshold=80, dither="bayer")
            dark = binary_pixels_for_print(result, threshold=180, dither="bayer")
            self.assertGreater(int(dark.sum()), int(light.sum()))

    def test_final_output_uses_source_luminance_not_preview_pixels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "gradient.png"
            pixels = np.tile(np.arange(256, dtype=np.uint8), (8, 2))[:, :384]
            Image.fromarray(pixels).save(source)
            result = convert_image(
                source,
                ConversionConfig(
                    mode="original",
                    dither="floyd",
                    char_width=8,
                    char_height=1,
                    resize_width=None,
                    resize_height=None,
                ),
            )
            before = binary_pixels_for_print(result, threshold=128, dither="floyd")
            self.assertGreater(int(before.sum()), 0)
            self.assertLess(int(before.sum()), before.size)
            result.pixels.fill(0)
            after = binary_pixels_for_print(result, threshold=128, dither="floyd")
            np.testing.assert_array_equal(after, before)

    def test_print_threshold_is_validated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "gray.png"
            Image.new("L", (384, 1), 128).save(source)
            result = convert_image(
                source,
                ConversionConfig(mode="original", resize_width=None, resize_height=None),
            )
            with self.assertRaisesRegex(ValueError, "between 0 and 255"):
                build_dc2_star_data(result, threshold=256)


if __name__ == "__main__":
    unittest.main()
