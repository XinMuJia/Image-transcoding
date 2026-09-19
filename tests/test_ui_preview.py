import tempfile
import tkinter as tk
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from test2 import PREVIEW_MAX_SIZE, Img2PrinterApp, load_original_preview


class ActualPixelViewTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = Img2PrinterApp(self.root)

    def tearDown(self):
        self.app._close()

    def test_zoom_preserves_displayed_binary_pixels_and_scroll_extent(self):
        pixels = np.full((600, 768), 255, dtype=np.uint8)
        pixels[:, 1] = 0
        self.app.actual_pixels.set(True)
        self.app._display_image(Image.fromarray(pixels), force_nearest=True)
        self.root.update_idletasks()
        self.assertEqual(self.app._scrollbars_visible, (True, True))
        self.assertEqual((self.app.preview_photo.width(), self.app.preview_photo.height()), (768, 600))
        self.assertEqual(self.app.preview_canvas.bbox("all"), (0, 0, 768, 600))
        self.app.preview_canvas.xview_moveto(1)
        self.assertGreater(self.app.preview_canvas.xview()[0], 0)
        self.app.actual_pixels.set(False)
        self.app._change_preview_scale()
        self.app.actual_pixels.set(True)
        self.app._change_preview_scale()
        self.assertTrue(self.app._preview_nearest)
        np.testing.assert_array_equal(np.asarray(self.app._preview_image)[:, :, 0], pixels)

    def test_fitting_preview_hides_scrollbars_when_content_fits(self):
        self.app.actual_pixels.set(False)
        self.app._display_image(Image.new("L", (384, 200), 255))
        self.root.update_idletasks()
        self.assertEqual(self.app._scrollbars_visible, (False, False))
        self.assertEqual(self.app.preview_horizontal.winfo_manager(), "")
        self.assertEqual(self.app.preview_vertical.winfo_manager(), "")

    def test_scrollbars_follow_overflow_and_window_resize(self):
        self.root.attributes("-alpha", 0)
        self.root.deiconify()
        self.root.update()
        width = self.app.preview_viewport.winfo_width()
        height = self.app.preview_viewport.winfo_height()
        self.app.actual_pixels.set(True)
        for size, expected in (
            ((100, 100), (False, False)),
            ((width + 100, 100), (True, False)),
            ((100, height + 100), (False, True)),
            ((width + 100, height + 100), (True, True)),
            # A horizontal bar reduces height enough to require a vertical bar.
            ((width + 100, height), (True, True)),
            ((100, 100), (False, False)),
        ):
            with self.subTest(size=size):
                self.app._display_image(Image.new("L", size, 255))
                self.root.update_idletasks()
                self.assertEqual(self.app._scrollbars_visible, expected)
                self.assertEqual(bool(self.app.preview_horizontal.winfo_ismapped()), expected[0])
                self.assertEqual(bool(self.app.preview_vertical.winfo_ismapped()), expected[1])
        self.app._display_image(Image.new("L", (width + 100, height + 100), 255))
        self.root.update_idletasks()
        self.assertEqual(self.app._scrollbars_visible, (True, True))
        self.root.geometry(f"{self.root.winfo_width() + 200}x{self.root.winfo_height() + 200}")
        self.root.update()
        self.assertEqual(self.app._scrollbars_visible, (False, False))
        self.root.geometry("940x720")
        self.root.update()
        self.assertEqual(self.app._scrollbars_visible, (True, True))
        self.app.actual_pixels.set(False)
        self.app._change_preview_scale()
        self.root.update_idletasks()
        self.assertEqual(self.app._scrollbars_visible, (False, False))

    def test_cleanup_option_is_line_art_only_and_off_by_default(self):
        self.assertFalse(self.app._config().clean_line_noise)
        self.app.clean_line_noise.set(True)
        self.assertTrue(self.app._config().clean_line_noise)
        self.app.mode.set("original")
        self.assertFalse(self.app._config().clean_line_noise)
        self.assertEqual(str(self.app.clean_noise_check.cget("state")), "disabled")
        self.app.mode.set("binary")
        self.assertTrue(self.app._config().clean_line_noise)
        self.assertEqual(self.app._config().dither, "none")

    def test_mode_switch_applies_defaults_without_locking_color_controls(self):
        self.assertEqual(self.app._config().dither, "none")
        self.assertFalse(self.app.enhance_details.get())
        self.assertEqual(self.app._config().black_boost, 0)
        for _ in range(2):
            self.app.mode.set("original")
            self.assertTrue(self.app.enhance_details.get())
            self.assertEqual(self.app._config().black_boost, 12)
            self.assertEqual(self.app._config().dither, "floyd")
            self.assertEqual(str(self.app.dither_box.cget("state")), "readonly")
            self.assertEqual(str(self.app.enhance_details_check.cget("state")), "normal")
            self.assertEqual(str(self.app.black_boost_entry.cget("state")), "normal")

            # Manual changes survive other control updates and reselecting
            # the already active mode; only a real mode switch resets them.
            self.app.enhance_details_check.invoke()
            self.app.black_boost.set("7")
            self.app.dither_label.set("Atkinson")
            self.app.auto_threshold_check.invoke()
            self.app.resize_check.invoke()
            self.app.mode.set("original")
            self.app._update_controls()
            self.assertFalse(self.app.enhance_details.get())
            self.assertEqual(self.app._config().black_boost, 7)
            self.assertEqual(self.app._config().dither, "atkinson")
            self.assertEqual(self.app._binary_options()["black_boost"], 7)
            self.assertEqual(self.app._binary_options()["dither"], "atkinson")

            self.app.mode.set("binary")
            self.assertFalse(self.app.enhance_details.get())
            self.assertEqual(self.app._config().black_boost, 0)
            self.assertEqual(self.app._config().dither, "none")
            self.assertEqual(str(self.app.dither_box.cget("state")), "disabled")
            self.assertEqual(str(self.app.enhance_details_check.cget("state")), "disabled")
            self.assertEqual(str(self.app.black_boost_entry.cget("state")), "disabled")


class PreviewLoadingTests(unittest.TestCase):
    def test_actual_pixel_preview_keeps_native_size_and_single_pixel_line(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "line.png"
            pixels = np.full((64, 768), 255, dtype=np.uint8)
            pixels[:, 1] = 0
            Image.fromarray(pixels).save(path)
            image, size = load_original_preview(path, actual_pixels=True)
            self.assertEqual(image.size, size)
            np.testing.assert_array_equal(np.asarray(image)[:, :, 0], pixels)

    def test_large_jpeg_is_loaded_as_bounded_preview(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "large.jpg"
            Image.new("RGB", (1600, 1200), (40, 120, 220)).save(
                image_path,
                quality=90,
            )

            preview, original_size = load_original_preview(image_path)

            self.assertEqual(original_size, (1600, 1200))
            self.assertLessEqual(preview.width, PREVIEW_MAX_SIZE[0])
            self.assertLessEqual(preview.height, PREVIEW_MAX_SIZE[1])
            self.assertEqual(preview.mode, "RGB")

    def test_transparent_preview_is_flattened_on_white(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "transparent.png"
            pixels = np.array([[[0, 0, 0, 0], [0, 0, 0, 255]]], dtype=np.uint8)
            Image.fromarray(pixels).save(image_path)

            preview, original_size = load_original_preview(image_path)

            self.assertEqual(original_size, (2, 1))
            np.testing.assert_array_equal(np.asarray(preview), [[[255, 255, 255], [0, 0, 0]]])


if __name__ == "__main__":
    unittest.main()
