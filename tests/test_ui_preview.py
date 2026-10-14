import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
from PIL import Image

from test2 import (
    PREVIEW_MAX_SIZE,
    Img2PrinterApp,
    call_without_args,
    load_original_preview,
    load_output_directory,
    save_output_directory,
)


class ActualPixelViewTests(unittest.TestCase):
    def setUp(self):
        self.settings_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.settings_dir.cleanup)
        self.root = tk.Tk()
        self.root.withdraw()
        self.settings_path = Path(self.settings_dir.name) / "settings.json"
        self.app = Img2PrinterApp(self.root, settings_path=self.settings_path)

    def tearDown(self):
        self.app._close()
        self.app._settings_executor.shutdown(wait=True)

    def test_output_selection_survives_restart_and_cancel_keeps_selection(self):
        directory = str(Path(self.settings_dir.name) / "中文输出")
        with patch("test2.filedialog.askdirectory", return_value=directory) as dialog:
            self.app.browse_output_dir()
        self.assertIs(dialog.call_args.kwargs["parent"], self.root)
        future = self.app._settings_future
        if future is None:
            self.fail("Selecting a directory must save preferences")
        self.assertIsNone(future.result(timeout=5))
        self.assertEqual(load_output_directory(self.settings_path), directory)
        with patch("test2.filedialog.askdirectory", return_value=""):
            self.app.browse_output_dir()
        self.assertEqual(self.app.output_dir.get(), directory)
        self.app._close()
        self.app._settings_executor.shutdown(wait=True)
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = Img2PrinterApp(self.root, settings_path=self.settings_path)
        self.assertEqual(self.app.output_dir.get(), directory)

    def test_manual_output_directory_is_saved_even_when_closing_immediately(self):
        directory = str(Path(self.settings_dir.name) / "manual")
        self.app.output_dir.set(directory)
        self.app._close()
        self.app._settings_executor.shutdown(wait=True)
        self.assertEqual(load_output_directory(self.settings_path), directory)

    def test_slow_preference_write_does_not_block_gui_or_drop_latest_directory(self):
        entered = Event()
        release = Event()
        heartbeat = []
        first_directory = str(Path(self.settings_dir.name) / "first")
        last_directory = str(Path(self.settings_dir.name) / "last")

        def slow_save(path, directory):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Test did not release preference writer")
            return save_output_directory(path, directory)

        with patch("test2.save_output_directory", side_effect=slow_save):
            try:
                self.app.output_dir.set(first_directory)
                self.app._remember_output_directory()
                self.assertTrue(entered.wait(timeout=5))
                self.app.output_dir.set(last_directory)
                self.app._remember_output_directory()
                future = self.app._settings_future
                if future is None:
                    self.fail("Directory selection must schedule a save")
                self.root.after_idle(call_without_args, lambda: heartbeat.append(True))
                self.root.update()
                self.assertEqual(heartbeat, [True])
                self.assertFalse(future.done())
            finally:
                release.set()
                self.app._settings_executor.shutdown(wait=True)
        self.assertEqual(load_output_directory(self.settings_path), last_directory)

    def test_duplicate_preview_resize_does_not_rebuild_photo(self):
        self.app.actual_pixels.set(True)
        self.app._display_image(Image.new("L", (768, 600), 255))
        self.root.update_idletasks()
        photo = self.app.preview_photo
        self.app._refresh_preview()
        self.app._refresh_preview()
        self.assertIs(self.app.preview_photo, photo)
        self.app.actual_pixels.set(False)
        self.app._change_preview_scale()
        self.assertIsNot(self.app.preview_photo, photo)

    def test_chunk_height_only_affects_txt_bin_exports(self):
        self.assertEqual(self.app.print_chunk_height.get(), "255")
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (8, 400), 0).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.app.print_chunk_height.set("100")

        def complete(_status, worker, success):
            success(worker())

        with patch.object(self.app, "_run_background", side_effect=complete), patch("test2.messagebox.showinfo"):
            self.app.save_print_data()
        command = (Path(self.settings_dir.name) / "my_font.bin").read_bytes()
        self.assertEqual(command, (b"\x12\x2a\x64\x01" + b"\xff" * 100) * 4)
        self.assertEqual(bytes.fromhex(
            (Path(self.settings_dir.name) / "my_font.txt").read_text(encoding="ascii"),
        ), command)
        self.app.print_chunk_height.set("invalid")
        with patch.object(self.app, "_run_background", side_effect=complete), patch("test2.messagebox.showinfo"):
            self.app.generate_files()
            self.app.preview_print_binary()
        header = (Path(self.settings_dir.name) / "my_font.h").read_text(encoding="ascii")
        self.assertIn("#define MY_FONT_TOTAL_BYTES      400u", header)
        with patch.object(self.app, "_show_error") as error, patch.object(self.app, "_run_background") as run:
            self.app.save_print_data()
            error.assert_called_once()
            run.assert_not_called()
        self.assertEqual((Path(self.settings_dir.name) / "my_font.bin").read_bytes(), command)

    def test_print_export_accepts_a_normal_file_name(self):
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (8, 1), 0).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.app.font_name.set("2026 打印-图像")

        def complete(_status, worker, success):
            success(worker())

        with patch.object(self.app, "_run_background", side_effect=complete), patch("test2.messagebox.showinfo"):
            self.app.save_print_data()
        text_path = Path(self.settings_dir.name) / "2026 打印-图像.txt"
        binary_path = text_path.with_suffix(".bin")
        self.assertEqual(binary_path.read_bytes(), b"\x12\x2a\x01\x01\xff")
        self.assertEqual(bytes.fromhex(text_path.read_text(encoding="ascii")), binary_path.read_bytes())
        with patch.object(self.app, "_run_background", side_effect=complete), self.assertRaisesRegex(
            ValueError, "valid C identifier",
        ):
            self.app.generate_files()
        self.assertFalse(text_path.with_suffix(".c").exists())
        self.assertFalse(text_path.with_suffix(".h").exists())

    def test_chunk_height_rejects_out_of_range_gui_values(self):
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (8, 8), 0).save(source)
        self.app.image_path.set(str(source))
        for value in ("0", "256", "100.5", ""):
            with self.subTest(value=value), patch.object(self.app, "_show_error") as error:
                self.app.print_chunk_height.set(value)
                self.app.save_print_data()
                error.assert_called_once()
        self.assertFalse((Path(self.settings_dir.name) / "my_font.bin").exists())

    def test_zoom_preserves_displayed_binary_pixels_and_scroll_extent(self):
        pixels = np.full((600, 768), 255, dtype=np.uint8)
        pixels[:, 1] = 0
        self.app.actual_pixels.set(True)
        self.app._display_image(Image.fromarray(pixels), force_nearest=True)
        self.root.update_idletasks()
        self.assertEqual(self.app._scrollbars_visible, (True, True))
        photo = self.app.preview_photo
        if photo is None:
            self.fail("Displaying an image must create a preview photo")
        self.assertEqual((photo.width(), photo.height()), (768, 600))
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

            # Manual changes survive other control updates and selecting
            # the active mode again; only a real mode switch resets them.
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


class OutputSettingsTests(unittest.TestCase):
    def test_missing_or_malformed_settings_fall_back_to_working_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "settings.json"
            self.assertEqual(load_output_directory(path), str(Path.cwd()))
            for text in ("{", "[]", "null", '{"output_dir": 3}', '{"output_dir": " "}'):
                # subTest is inherited from unittest.TestCase.
                # noinspection PyUnresolvedReferences
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    self.assertEqual(load_output_directory(path), str(Path.cwd()))

    def test_unicode_path_and_inaccessible_output_drive_are_remembered(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "preferences" / "settings.json"
            directory = "Z:/离线输出/图片"
            self.assertIsNone(save_output_directory(path, directory))
            self.assertEqual(load_output_directory(path), directory)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_unwritable_settings_location_reports_error_and_preserves_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            parent = Path(temp_dir) / "not_a_directory"
            parent.write_text("keep", encoding="utf-8")
            self.assertIsNotNone(save_output_directory(parent / "settings.json", "C:/output"))
            self.assertEqual(parent.read_text(encoding="utf-8"), "keep")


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
