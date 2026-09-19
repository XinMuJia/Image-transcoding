import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from img2printer_core import (
    PRINT_DATA_TAIL,
    ConversionConfig,
    binarize_line_art,
    binarized_result_for_export,
    binary_pixels_for_print,
    build_gs_v_0_data,
    calculate_otsu_threshold,
    convert_image,
    enhance_local_contrast,
    format_gs_v_0_text,
    pack_pixels,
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

    def test_original_resize_does_not_create_new_gray_levels(self):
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
        self.assertEqual(set(np.unique(result.pixels)), {0, 96, 160, 255})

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
                    np.testing.assert_array_equal(decoded[:, :341], (pixels == 0).astype(np.uint8))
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
                    with self.assertRaisesRegex(ValueError, "exactly 384"):
                        build_gs_v_0_data(result)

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
        self.assertEqual(command[:8], bytes([0x1D, 0x76, 0x30, 0, 48, 0, 7, 0]))
        self.assertEqual(command[-3:], PRINT_DATA_TAIL)
        self.assertEqual(len(command), 8 + 48 * 7 + 3)
        self.assertEqual(command[8:-3], binarized_result_for_export(result).data)
        decoded = np.unpackbits(np.frombuffer(command[8:-3], dtype=np.uint8)).reshape(7, 384)
        np.testing.assert_array_equal(decoded, (pixels == 0).astype(np.uint8))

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
                        command = build_gs_v_0_data(result, auto_threshold=auto)
                        self.assertEqual(command[8:-3], expected)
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

    def test_gs_v_0_text_has_48_hex_bytes_per_row(self):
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
            data = build_gs_v_0_data(result)
            self.assertEqual(data[:8], bytes((0x1D, 0x76, 0x30, 0x00, 0x30, 0x00, 0x02, 0x00)))
            self.assertEqual(data[8:-3], bytes((0xFF,)) * 96)
            self.assertEqual(data[-3:], PRINT_DATA_TAIL)
            self.assertEqual(len(data), 8 + 48 * 2 + 3)

            file_path = write_print_data_text(result, "black_raster", temp_dir)
            self.assertEqual(file_path.name, "black_raster.txt")
            lines = file_path.read_text(encoding="ascii").splitlines()
            self.assertEqual(lines[0], "1D 76 30 00 30 00 02 00")
            self.assertEqual(lines[1], " ".join(["FF"] * 48))
            self.assertEqual(lines[2], " ".join(["FF"] * 48))
            self.assertEqual(lines[3], "0D 0A 0C")
            self.assertEqual(len(lines), 4)
            binary_path = Path(temp_dir) / "black_raster.bin"
            self.assertEqual(binary_path.read_bytes(), data)
            text_bytes = bytes(
                int(token, 16)
                for line in lines
                for token in line.split()
            )
            self.assertEqual(text_bytes, binary_path.read_bytes())
            self.assertEqual(file_path.read_text(encoding="ascii"), format_gs_v_0_text(result))

    def test_print_data_rejects_non_384_width(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "narrow.png"
            Image.new("L", (383, 1), 0).save(source)
            result = convert_image(
                source,
                ConversionConfig(
                    mode="binary",
                    char_width=1,
                    char_height=1,
                    resize_width=None,
                    resize_height=None,
                ),
            )
            with self.assertRaisesRegex(ValueError, "exactly 384"):
                build_gs_v_0_data(result)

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
            data = build_gs_v_0_data(result, threshold=128)
            self.assertEqual(data[8], 0xE0)
            self.assertEqual(data[9:-3], bytes(47))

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
                    data = build_gs_v_0_data(result, threshold=128)
                    payload_pixels = np.unpackbits(
                        np.frombuffer(data[8:-3], dtype=np.uint8), bitorder="big"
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
            command = build_gs_v_0_data(result, **options)
            exported = binarized_result_for_export(result, **options)
            payload_pixels = np.unpackbits(
                np.frombuffer(command[8:-3], dtype=np.uint8), bitorder="big"
            ).reshape(result.height, result.width)
            np.testing.assert_array_equal(preview, 255 - dithered * 255)
            np.testing.assert_array_equal(payload_pixels, dithered)
            self.assertEqual(exported.data, command[8:-3])

            text_path = write_print_data_text(
                result,
                "dithered_print",
                temp_dir,
                **options,
            )
            text = text_path.read_text(encoding="ascii")
            text_bytes = bytes(
                int(token, 16)
                for line in text.splitlines()[1:-1]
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
                build_gs_v_0_data(result, threshold=256)


if __name__ == "__main__":
    unittest.main()
