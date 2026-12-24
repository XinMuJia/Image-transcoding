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
    load_image_directory,
    load_original_preview,
    load_output_directory,
    save_image_directory,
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
        self.initial_protocol = self.app.print_protocol.get()
        self.app.print_protocol.set("特供 12 2A")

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
        self.initial_protocol = self.app.print_protocol.get()
        self.app.print_protocol.set("特供 12 2A")
        self.assertEqual(self.app.output_dir.get(), directory)

    def test_manual_output_directory_is_saved_even_when_closing_immediately(self):
        directory = str(Path(self.settings_dir.name) / "manual")
        self.app.output_dir.set(directory)
        self.app._close()
        self.app._settings_executor.shutdown(wait=True)
        self.assertEqual(load_output_directory(self.settings_path), directory)

    def test_image_directory_survives_restart_and_cancel_preserves_both_directories(self):
        folder = Path(self.settings_dir.name) / "中文图片"
        folder.mkdir()
        source = folder / "photo.png"
        Image.new("RGB", (8, 1), "white").save(source)
        output = str(Path(self.settings_dir.name) / "output")
        self.app.output_dir.set(output)
        with patch("test2.filedialog.askopenfilename", return_value=str(source)), \
                patch.object(self.app, "preview_original"):
            self.app.browse_image()
        self.app._close()
        self.app._settings_executor.shutdown(wait=True)
        self.assertEqual(load_image_directory(self.settings_path), str(folder))
        self.assertEqual(load_output_directory(self.settings_path), output)
        before = self.settings_path.read_bytes()
        self.root = tk.Tk()
        self.root.withdraw()
        self.app = Img2PrinterApp(self.root, settings_path=self.settings_path)
        self.initial_protocol = self.app.print_protocol.get()
        self.app.print_protocol.set("特供 12 2A")
        self.assertEqual(self.app.image_path.get(), "")
        with patch("test2.filedialog.askopenfilename", return_value="") as dialog:
            self.app.browse_image()
        self.assertEqual(dialog.call_args.kwargs["initialdir"], str(folder))
        self.assertEqual(self.settings_path.read_bytes(), before)
        self.assertEqual(self.app.output_dir.get(), output)

    def test_selected_image_sets_default_name_until_user_edits_it(self):
        first = Path(self.settings_dir.name) / "测试 图片.png"
        second = Path(self.settings_dir.name) / "another.jpg"
        for path in (first, second):
            Image.new("L", (2, 2), 128).save(path)
        with patch("test2.filedialog.askopenfilename", return_value=str(first)), \
                patch.object(self.app, "preview_original"):
            self.app.browse_image()
        self.assertEqual(self.app.font_name.get(), "测试 图片")
        with patch("test2.filedialog.askopenfilename", return_value=str(second)), \
                patch.object(self.app, "preview_original"):
            self.app.browse_image()
        self.assertEqual(self.app.font_name.get(), "another")

        self.app.font_name.set("我的输出")
        third = Path(self.settings_dir.name) / "third.png"
        Image.new("L", (2, 2), 128).save(third)
        with patch("test2.filedialog.askopenfilename", return_value=str(third)), \
                patch.object(self.app, "preview_original"):
            self.app.browse_image()
        self.assertEqual(self.app.font_name.get(), "我的输出")

    def test_existing_print_or_c_files_ask_before_overwriting_and_cancel_safely(self):
        source = Path(self.settings_dir.name) / "selected.png"
        Image.new("L", (8, 1), 0).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.app.font_name.set("selected")

        existing_txt = Path(self.settings_dir.name) / "selected.txt"
        existing_txt.write_text("keep existing print file", encoding="ascii")
        with patch("test2.messagebox.askyesno", return_value=False) as question, \
                patch.object(self.app, "_run_background") as run:
            self.app.save_print_data()
            question.assert_called_once()
            self.assertIn(str(existing_txt), question.call_args.args[1])
            self.assertIs(question.call_args.kwargs["parent"], self.root)
            self.assertEqual(question.call_args.kwargs["default"], "no")
            run.assert_not_called()
        self.assertEqual(existing_txt.read_text(encoding="ascii"), "keep existing print file")

        existing_h = Path(self.settings_dir.name) / "selected.h"
        existing_h.write_text("keep existing header", encoding="ascii")
        with patch("test2.messagebox.askyesno", return_value=False) as question, \
                patch.object(self.app, "_run_background") as run:
            self.app.generate_files()
            question.assert_called_once()
            self.assertIn(str(existing_h), question.call_args.args[1])
            run.assert_not_called()
        self.assertEqual(existing_h.read_text(encoding="ascii"), "keep existing header")

    def test_confirmed_overwrite_regenerates_print_and_c_pairs(self):
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (8, 1), 0).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        paths = [Path(self.settings_dir.name) / f"my_font{suffix}" for suffix in (".txt", ".bin", ".h", ".c")]
        for path in paths:
            path.write_bytes(b"old file")

        def complete(_status, worker, success, **_options):
            success(worker())

        with patch("test2.messagebox.askyesno", return_value=True) as question, \
                patch.object(self.app, "_run_background", side_effect=complete), \
                patch("test2.messagebox.showinfo"):
            self.app.save_print_data()
            self.app.generate_files()
        self.assertEqual(question.call_count, 2)
        self.assertEqual(paths[1].read_bytes(), b"\x12\x2a\x01\x01\xff")
        self.assertEqual(bytes.fromhex(paths[0].read_text(encoding="ascii")), paths[1].read_bytes())
        self.assertIn("#define MY_FONT_TOTAL_BYTES      1u", paths[2].read_text(encoding="ascii"))
        self.assertIn("0xFF", paths[3].read_text(encoding="ascii"))

    def test_image_dialog_uses_previous_directory_and_skips_preview_repaints(self):
        source = Path(self.settings_dir.name) / "previous.png"
        Image.new("L", (8, 1), 0).save(source)
        self.app.image_path.set(str(source))
        self.app._display_image(Image.new("RGB", (500, 380), "white"))
        photo = self.app.preview_photo

        def cancel_dialog(**options):
            self.assertIs(options["parent"], self.root)
            self.assertEqual(options["initialdir"], str(source.parent))
            self.assertEqual(options["initialfile"], "")
            self.app._preview_render_key = None
            self.app._refresh_preview()
            self.app.browse_image()
            self.assertIs(self.app.preview_photo, photo)
            return ""

        with patch("test2.filedialog.askopenfilename", side_effect=cancel_dialog) as dialog:
            self.app.browse_image()
        dialog.assert_called_once()
        self.assertFalse(self.app._image_dialog_open)
        self.assertEqual(self.app.image_path.get(), str(source))
        self.assertIsNot(self.app.preview_photo, photo)

    def test_selecting_new_image_keeps_gui_responsive_during_slow_decode(self):
        source = Path(self.settings_dir.name) / "new.png"
        Image.new("L", (8, 1), 0).save(source)
        self.app._display_image(Image.new("RGB", (8, 1), "white"), original=True)
        photo = self.app.preview_photo
        entered = Event()
        release = Event()
        heartbeat = []

        def slow_load(_path, _actual_pixels):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Test did not release image decoder")
            return Image.new("RGB", (8, 1), "black"), (8, 1)

        with patch("test2.filedialog.askopenfilename", return_value=str(source)), \
                patch("test2.load_original_preview", side_effect=slow_load):
            try:
                self.app.browse_image()
                self.assertTrue(entered.wait(timeout=5))
                self.root.after_idle(call_without_args, lambda: heartbeat.append(True))
                self.root.update()
                self.assertEqual(heartbeat, [True])
                self.assertIs(self.app.preview_photo, photo)
                future = self.app._active_future
                if future is None:
                    self.fail("Selecting an image must schedule background decoding")
                self.assertFalse(future.done())
            finally:
                release.set()
                self.app._executor.shutdown(wait=True)
            self.root.after(50, call_without_args, self.root.quit)
            self.root.mainloop()
        self.assertEqual(self.app.original_preview_path, source)
        self.assertFalse(self.app._busy)
        np.testing.assert_array_equal(np.asarray(self.app._preview_image), np.zeros((1, 8, 3), dtype=np.uint8))

    def test_new_selection_finishes_before_old_preview_and_ignores_old_failure(self):
        first_entered = Event()
        first_release = Event()
        old_success = []
        source = Path(self.settings_dir.name) / "latest.png"
        Image.new("RGB", (8, 1), "black").save(source)

        def old_worker():
            first_entered.set()
            if not first_release.wait(timeout=5):
                raise TimeoutError("Test did not release old preview")
            raise ValueError("Old image failed")

        with patch.object(self.app, "_show_error") as error:
            try:
                self.app._run_background("old preview", old_worker, old_success.append, preview=True)
                self.assertTrue(first_entered.wait(timeout=5))
                self.assertEqual(str(self.app.select_image_button.cget("state")), "normal")
                old_future = self.app._active_future
                with patch("test2.filedialog.askopenfilename", return_value=str(source)):
                    self.app.browse_image()
                new_future = self.app._active_future
                if old_future is None or new_future is None:
                    self.fail("Both requests must have futures")
                self.assertIsNot(old_future, new_future)
                new_future.result(timeout=5)
                self.root.after(50, call_without_args, self.root.quit)
                self.root.mainloop()
                self.assertEqual(self.app.original_preview_path, source)
                self.assertFalse(old_future.done())
                self.assertFalse(self.app._busy)
            finally:
                first_release.set()
                self.app._executor.shutdown(wait=True)
            self.root.update()
            self.assertEqual(old_success, [])
            error.assert_not_called()
            self.assertEqual(self.app.original_preview_path, source)

    def test_export_cannot_be_replaced_by_image_selection(self):
        release = Event()
        completed = []

        def worker():
            if not release.wait(timeout=5):
                raise TimeoutError("Test did not release export")
            return "saved"

        try:
            self.app._run_background("export", worker, completed.append)
            with patch("test2.filedialog.askopenfilename") as dialog:
                self.app.browse_image()
                dialog.assert_not_called()
            self.assertEqual(str(self.app.select_image_button.cget("state")), "disabled")
            self.app.preview_original()
        finally:
            release.set()
            self.app._executor.shutdown(wait=True)
        self.root.after(50, call_without_args, self.root.quit)
        self.root.mainloop()
        self.assertEqual(completed, ["saved"])

    def test_large_actual_pixel_preview_renders_only_visible_pixels_when_scrolling(self):
        from PIL import ImageTk

        self.root.attributes("-alpha", 0)
        self.root.deiconify()
        self.root.update()
        self.app.actual_pixels.set(True)
        pixels = np.zeros((1200, 1600, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(1600, dtype=np.uint16) % 256
        pixels[:, :, 1] = (np.arange(1200, dtype=np.uint16) % 256)[:, None]
        self.app._display_image(Image.fromarray(pixels), original=True)
        for end in (0, 1):
            self.app.preview_canvas.xview_moveto(end)
            self.app.preview_canvas.yview_moveto(end)
            self.root.update_idletasks()
            photo = self.app.preview_photo
            if photo is None:
                self.fail("Preview must be displayed")
            self.assertLessEqual(photo.width(), self.app.preview_canvas.winfo_width() + 1)
            self.assertLessEqual(photo.height(), self.app.preview_canvas.winfo_height() + 1)
            item = self.app.preview_canvas.find_all()[0]
            x, y = (int(value) for value in self.app.preview_canvas.coords(item))
            np.testing.assert_array_equal(np.asarray(ImageTk.getimage(photo))[:, :, :3],
                                          pixels[y:y + photo.height(), x:x + photo.width()])
            self.assertEqual(tuple(map(int, self.app.preview_canvas.cget("scrollregion").split())),
                             (0, 0, 1600, 1200))
        self.assertGreater(x, 0)
        self.assertGreater(y, 0)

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

    def test_gs_v0_is_the_default_protocol(self):
        self.assertEqual(self.initial_protocol, "通用 GS v 0")
        self.app.print_protocol.set(self.initial_protocol)
        self.app.mode.set("original")
        self.assertEqual(str(self.app.print_gray_radio.cget("state")), "disabled")
        self.assertEqual(str(self.app.gs_v0_mode_box.cget("state")), "readonly")
        self.assertEqual(str(self.app.chunk_height_entry.cget("state")), "disabled")
        self.assertEqual(self.app.chunk_height_entry.winfo_manager(), "")
        self.assertEqual(self.app.chunk_height_label.cget("text"), "高度")
        self.assertEqual(
            self.app.chunk_height_unit_label.cget("text"),
            "由图片高度自动填入（整图单条命令）",
        )

    def test_protocol_switch_hides_and_restores_chunk_height_input(self):
        self.assertEqual(self.app.chunk_height_entry.winfo_manager(), "grid")
        self.app.print_protocol.set("通用 GS v 0")
        self.assertEqual(self.app.chunk_height_entry.winfo_manager(), "")
        self.app.print_protocol.set("特供 12 2A")
        self.assertEqual(self.app.chunk_height_entry.winfo_manager(), "grid")
        self.assertEqual(str(self.app.chunk_height_entry.cget("state")), "normal")
        self.assertEqual(self.app.chunk_height_label.cget("text"), "每包高度")
        self.assertEqual(self.app.chunk_height_unit_label.cget("text"), "像素（仅 TXT/BIN）")

    def test_gs_v0_protocol_exports_one_full_image_command(self):
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (9, 258), 0).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.app.mode.set("original")
        self.app.print_protocol.set("通用 GS v 0")
        self.app.print_output_type.set("grayscale")
        self.app.gs_v0_mode.set("倍宽、倍高 (m=3)")
        self.app.print_chunk_height.set("invalid")

        self.assertEqual(self.app.print_output_type.get(), "binary")
        self.assertEqual(str(self.app.print_gray_radio.cget("state")), "disabled")
        self.assertEqual(str(self.app.gs_v0_mode_box.cget("state")), "readonly")
        self.assertEqual(str(self.app.chunk_height_entry.cget("state")), "disabled")

        def complete(_status, worker, success, **_options):
            success(worker())

        with patch.object(self.app, "_run_background", side_effect=complete), \
                patch("test2.messagebox.showinfo"):
            self.app.save_print_data()

        binary_path = Path(self.settings_dir.name) / "my_font.bin"
        text_path = binary_path.with_suffix(".txt")
        expected = bytes.fromhex("1D 76 30 03 02 00 02 01") + bytes((0xFF, 0x80)) * 258
        self.assertEqual(binary_path.read_bytes(), expected)
        self.assertEqual(bytes.fromhex(text_path.read_text(encoding="ascii")), expected)
        self.assertIn("单条命令", str(self.app.summary.cget("text")))

    def test_chunk_height_only_affects_txt_bin_exports(self):
        self.assertEqual(self.app.print_chunk_height.get(), "255")
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (8, 400), 0).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.app.print_chunk_height.set("100")

        def complete(_status, worker, success, **_options):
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

    def test_grayscale_export_preview_controls_and_c_output_are_separate(self):
        source = Path(self.settings_dir.name) / "source.png"
        pixels = np.tile(np.array([0, 85, 170, 255], dtype=np.uint8), (3, 50))
        Image.fromarray(pixels).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.app.mode.set("original")
        self.app.enhance_details.set(False)
        self.app.print_output_type.set("grayscale")
        self.assertEqual(self.app.gray_levels_box.cget("values"), ("2", "4", "16", "256"))
        self.app.gray_levels.set("4")
        self.app.print_chunk_height.set("2")
        self.assertEqual(str(self.app.print_gray_radio.cget("state")), "normal")
        for control in (self.app.threshold_scale, self.app.auto_threshold_check,
                        self.app.dither_box, self.app.black_boost_entry):
            self.assertEqual(str(control.cget("state")), "disabled")
        self.assertEqual(str(self.app.gray_levels_box.cget("state")), "readonly")
        self.assertEqual(str(self.app.binary_preview_button.cget("text")), "灰阶输出预览")

        def complete(_status, worker, success, **_options):
            success(worker())

        # Disabled binary-only inputs must not block grayscale output.
        self.app.black_boost.set("invalid")
        with patch.object(self.app, "_run_background", side_effect=complete), patch("test2.messagebox.showinfo"):
            self.app.save_print_data()
            self.app.preview_print_binary()
        command = (Path(self.settings_dir.name) / "my_font.bin").read_bytes()
        self.assertEqual(command, b"\x12\x2a\x02\x00\x32\x00" + b"\x1b" * 100
                         + b"\x12\x2a\x01\x00\x32\x00" + b"\x1b" * 50)
        self.assertEqual(bytes.fromhex(
            (Path(self.settings_dir.name) / "my_font.txt").read_text(encoding="ascii"),
        ), command)
        np.testing.assert_array_equal(np.asarray(self.app._preview_image)[:, :, 0], pixels)
        self.assertIn("4 级", str(self.app.summary.cget("text")))

        self.app.black_boost.set("0")
        with patch.object(self.app, "_run_background", side_effect=complete), patch("test2.messagebox.showinfo"):
            self.app.generate_files()
        header = (Path(self.settings_dir.name) / "my_font.h").read_text(encoding="ascii")
        self.assertIn("#define MY_FONT_BITS_PER_PIXEL   1u", header)
        self.assertIn("#define MY_FONT_TOTAL_BYTES      75u", header)
        self.app.print_output_type.set("binary")
        self.assertEqual(str(self.app.dither_box.cget("state")), "readonly")
        self.assertEqual(self.app.dither_label.get(), "Floyd-Steinberg")
        self.assertEqual(str(self.app.gray_levels_box.cget("state")), "disabled")
        self.app.print_output_type.set("grayscale")
        self.app.mode.set("binary")
        self.assertEqual(self.app.print_output_type.get(), "binary")
        self.assertEqual(str(self.app.print_gray_radio.cget("state")), "disabled")
        self.assertEqual(str(self.app.auto_threshold_check.cget("state")), "normal")
        self.assertEqual(self.app.dither_label.get(), "无抖动")

    def test_gray_large_chunk_height_does_not_extend_binary_limits(self):
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (384, 301), 128).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.assertEqual(int(float(str(self.app.chunk_height_entry.cget("to")))), 255)
        self.app.mode.set("original")
        self.app.print_output_type.set("grayscale")
        self.app.gray_levels.set("256")
        self.app.enhance_details.set(False)
        self.app.print_chunk_height.set("300")
        self.assertEqual(int(float(str(self.app.chunk_height_entry.cget("to")))), 65535)

        def complete(_status, worker, success, **_options):
            success(worker())

        with patch.object(self.app, "_run_background", side_effect=complete), patch("test2.messagebox.showinfo"):
            self.app.save_print_data()
        command = (Path(self.settings_dir.name) / "my_font.bin").read_bytes()
        self.assertEqual(command, bytes.fromhex("12 2A 2C 01 80 01") + b"\x80" * (300 * 384)
                         + bytes.fromhex("12 2A 01 00 80 01") + b"\x80" * 384)
        self.app.print_output_type.set("binary")
        self.assertEqual(int(float(str(self.app.chunk_height_entry.cget("to")))), 255)
        with patch.object(self.app, "_show_error") as error, patch.object(self.app, "_run_background") as run:
            self.app.save_print_data()
            error.assert_called_once()
            self.assertIn("1~255", str(error.call_args.args[0]))
            run.assert_not_called()
        self.assertEqual((Path(self.settings_dir.name) / "my_font.bin").read_bytes(), command)

    def test_gray_controls_fit_default_and_minimum_window_sizes(self):
        self.root.deiconify()
        self.app.mode.set("original")
        self.app.print_output_type.set("grayscale")
        self.app.settings_notebook.select(0)
        for width, height in ((940, 720), (840, 640)):
            with self.subTest(size=(width, height)):
                self.root.geometry(f"{width}x{height}")
                self.root.update()
                for control in (self.app.print_binary_radio, self.app.print_gray_radio,
                                self.app.gray_levels_box, self.app.height_entry):
                    self.assertTrue(control.winfo_ismapped())
                    self.assertGreaterEqual(control.winfo_rootx(), self.root.winfo_rootx())
                    self.assertGreaterEqual(control.winfo_rooty(), self.root.winfo_rooty())
                    self.assertLessEqual(control.winfo_rootx() + control.winfo_width(),
                                         self.root.winfo_rootx() + self.root.winfo_width())
                    self.assertLessEqual(control.winfo_rooty() + control.winfo_height(),
                                         self.app.binary_preview_button.winfo_rooty())
                self.assertGreaterEqual(self.app.print_gray_radio.winfo_rooty(),
                                        self.app.color_mode_radio.winfo_rooty() + self.app.color_mode_radio.winfo_height())
                self.assertLessEqual(self.app.gray_levels_box.winfo_rooty() + self.app.gray_levels_box.winfo_height(),
                                     self.app.line_mode_radio.winfo_rooty())

    def test_invalid_gray_level_does_not_block_c_or_binary_export(self):
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (8, 1), 0).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.app.mode.set("original")
        self.app.print_output_type.set("grayscale")
        self.app.gray_levels.set("8")
        with patch.object(self.app, "_show_error") as error, patch.object(self.app, "_run_background") as run:
            self.app.save_print_data()
            error.assert_called_once()
            run.assert_not_called()

        def complete(_status, worker, success, **_options):
            success(worker())

        with patch.object(self.app, "_run_background", side_effect=complete), patch("test2.messagebox.showinfo"):
            self.app.generate_files()
            self.app.print_output_type.set("binary")
            self.app.save_print_data()
        self.assertTrue((Path(self.settings_dir.name) / "my_font.h").exists())
        self.assertEqual((Path(self.settings_dir.name) / "my_font.bin").read_bytes(), b"\x12\x2a\x01\x01\xff")

    def test_print_export_accepts_a_normal_file_name(self):
        source = Path(self.settings_dir.name) / "source.png"
        Image.new("L", (8, 1), 0).save(source)
        self.app.image_path.set(str(source))
        self.app.output_dir.set(self.settings_dir.name)
        self.app.enable_resize.set(False)
        self.app.font_name.set("2026 打印-图像")

        def complete(_status, worker, success, **_options):
            success(worker())

        with patch.object(self.app, "_run_background", side_effect=complete), patch("test2.messagebox.showinfo"):
            self.app.save_print_data()
        text_path = Path(self.settings_dir.name) / "2026 打印-图像.txt"
        binary_path = text_path.with_suffix(".bin")
        self.assertEqual(binary_path.read_bytes(), b"\x12\x2a\x01\x01\xff")
        self.assertEqual(bytes.fromhex(text_path.read_text(encoding="ascii")), binary_path.read_bytes())
        with patch.object(self.app, "_run_background", side_effect=complete), \
                patch.object(self.app, "_show_error") as error:
            self.app.generate_files()
            error.assert_called_once()
            self.assertIn("valid C identifier", str(error.call_args.args[0]))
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
    def test_directory_settings_preserve_each_other_and_unknown_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text('{"extra": 123, "output_dir": "D:/output"}', encoding="utf-8")
            self.assertEqual(load_image_directory(path), str(Path.cwd()))
            self.assertIsNone(save_image_directory(path, "Z:/离线图片"))
            self.assertIsNone(save_output_directory(path, "D:/新输出"))
            self.assertEqual(load_image_directory(path), "Z:/离线图片")
            self.assertEqual(load_output_directory(path), "D:/新输出")
            self.assertIn('"extra": 123', path.read_text(encoding="utf-8"))
            for text in ('{', '[]', '{"image_dir": 3}', '{"image_dir": " "}'):
                path.write_text(text, encoding="utf-8")
                self.assertEqual(load_image_directory(path), str(Path.cwd()))
                self.assertIsNone(save_image_directory(path, "D:/pictures"))
                self.assertEqual(load_image_directory(path), "D:/pictures")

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
