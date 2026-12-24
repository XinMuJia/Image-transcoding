"""Desktop UI for the Image Transcoding Tool."""

import json
import os
import tempfile
import tkinter as tk
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, TypedDict, TypeVar

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk

from img2printer_core import (
    GRAY_LEVEL_BITS,
    GRAY_MAX_ROWS,
    PRINT_MAX_ROWS,
    ConversionConfig,
    ConversionResult,
    binarized_result_for_export,
    convert_image,
    preview_image,
    print_output_image,
    validate_c_identifier,
    validate_grayscale_chunk_height,
    validate_gs_v0_mode,
    validate_print_chunk_height,
    validate_print_file_name,
    write_c_files,
    write_print_data_files,
)

APP_TITLE = "图片转码工具"

MODE_LABELS = {
    "original": "照片模式",
    "binary": "黑白线稿模式",
}
# Development build: enable the experimental grayscale workflow.
GRAYSCALE_UI_ENABLED = True
PRINT_PROTOCOL_LABELS = {"dc2_star": "特供 12 2A", "gs_v0": "通用 GS v 0"}
GS_V0_MODE_LABELS = {
    "正常 (m=0)": 0,
    "倍宽 (m=1)": 1,
    "倍高 (m=2)": 2,
    "倍宽、倍高 (m=3)": 3,
    "正常 (m=48)": 48,
    "倍宽 (m=49)": 49,
    "倍高 (m=50)": 50,
    "倍宽、倍高 (m=51)": 51,
}
DITHER_LABELS = {
    "无抖动": "none",
    "Floyd-Steinberg": "floyd",
    "Bayer 8x8": "bayer",
    "Atkinson": "atkinson",
}
PREVIEW_MAX_SIZE = (500, 380)
T = TypeVar("T")


class BinaryOptions(TypedDict):
    threshold: int
    dither: str
    auto_threshold: bool
    enhance_details: bool
    black_boost: int


class PrintOptions(BinaryOptions):
    output_type: str
    gray_levels: int


def call_without_args(callback: Callable[[], T]) -> T:
    return callback()


def output_settings_path() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home() / "AppData" / "Local") / "Img2Printer" / "settings.json"


def _load_directory_setting(settings_path: Path, key: str) -> str:
    """Read a directory preference without probing its drive."""
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        directory = settings.get(key) if isinstance(settings, dict) else None
        if isinstance(directory, str) and directory.strip():
            return directory.strip()
    except (OSError, ValueError):
        pass
    return str(Path.cwd())


def load_output_directory(settings_path: Path) -> str:
    return _load_directory_setting(settings_path, "output_dir")


def load_image_directory(settings_path: Path) -> str:
    return _load_directory_setting(settings_path, "image_dir")


def _save_directory_setting(settings_path: Path, key: str, directory: str) -> str | None:
    """Update one preference atomically, preserving other settings."""
    temporary_path: Path | None = None
    try:
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            settings = {}
        if not isinstance(settings, dict):
            settings = {}
        settings[key] = directory
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=settings_path.parent, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(settings, temporary, ensure_ascii=False, indent=2)
        temporary_path.replace(settings_path)
    except OSError as exc:
        return str(exc)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
    return None


def save_output_directory(settings_path: Path, directory: str) -> str | None:
    return _save_directory_setting(settings_path, "output_dir", directory)


def save_image_directory(settings_path: Path, directory: str) -> str | None:
    return _save_directory_setting(settings_path, "image_dir", directory)


def load_original_preview(image_path: Path,
                          actual_pixels: bool = False) -> tuple[Image.Image, tuple[int, int]]:
    """Decode a bounded preview or full resolution for actual-pixel inspection."""
    with Image.open(image_path) as source:
        original_size = source.size
        orientation = source.getexif().get(274)
        if orientation in (5, 6, 7, 8):
            original_size = (original_size[1], original_size[0])
        if not actual_pixels:
            source.draft("RGB", PREVIEW_MAX_SIZE)
        preview = ImageOps.exif_transpose(source)
        if not actual_pixels:
            preview.thumbnail(PREVIEW_MAX_SIZE, Image.Resampling.LANCZOS)
        if preview.mode in ("RGBA", "LA") or "transparency" in preview.info:
            rgba = preview.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = preview.convert("RGB")
        return image.copy(), original_size


class Img2PrinterApp:
    def __init__(self, root: tk.Tk, settings_path: Path | None = None) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("940x720")
        self.root.minsize(840, 640)

        self.image_path = tk.StringVar()
        self._settings_path = settings_path if settings_path is not None else output_settings_path()
        self._last_output_dir = load_output_directory(self._settings_path)
        self._image_directory = load_image_directory(self._settings_path)
        self._last_image_dir = self._image_directory
        self.output_dir = tk.StringVar(value=self._last_output_dir)
        self.font_name = tk.StringVar(value="my_font")
        self._font_name_is_auto = True
        self._updating_font_name = False
        self.print_chunk_height = tk.StringVar(value=str(PRINT_MAX_ROWS))
        self.print_output_type = tk.StringVar(value="binary")
        self.print_protocol = tk.StringVar(value=PRINT_PROTOCOL_LABELS["gs_v0"])
        self.gs_v0_mode = tk.StringVar(value="正常 (m=0)")
        self.gray_levels = tk.StringVar(value="16")
        self.mode = tk.StringVar(value="binary")
        self._last_mode = self.mode.get()
        self.dither_label = tk.StringVar(value="Floyd-Steinberg")
        self.threshold = tk.IntVar(value=128)
        self.auto_threshold = tk.BooleanVar(value=True)
        self.enhance_details = tk.BooleanVar(value=True)
        self.black_boost = tk.StringVar(value="12")
        self.char_width = tk.StringVar(value="8")
        self.char_height = tk.StringVar(value="1")
        self.enable_resize = tk.BooleanVar(value=True)
        self.resize_width = tk.StringVar(value="384")
        self.resize_height = tk.StringVar(value="200")
        self.preserve_aspect = tk.BooleanVar(value=False)
        self.show_grid = tk.BooleanVar(value=False)
        self.clean_line_noise = tk.BooleanVar(value=False)
        self.actual_pixels = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="请选择一张图片")

        self.result: ConversionResult | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.original_preview: Image.Image | None = None
        self.original_preview_path: Path | None = None
        self.original_size: tuple[int, int] | None = None
        self.original_preview_actual = False
        self._preview_image: Image.Image | None = None
        self._preview_result: ConversionResult | None = None
        self._preview_nearest = False
        self._preview_is_original = False
        self._preview_render_key: tuple[object, ...] | None = None
        self._preview_render_timer: str | None = None
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="image-converter")
        self._settings_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="output-settings")
        self._settings_future: Future[str | None] | None = None
        self._settings_timer: str | None = None
        self._settings_poll_timer: str | None = None
        self._active_future: Future[Any] | None = None
        self._active_is_preview = False
        self._task_poll_timer: str | None = None
        self._busy = False
        self._closed = False
        self._image_dialog_open = False
        self._action_buttons: list[ttk.Button] = []
        self._configure_style()
        self._build_ui()
        self._bind_events()
        self._update_controls()

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 14, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("Settings.TNotebook.Tab", padding=(28, 3))
        # Use explicit scrollbar elements so the Windows theme cannot hide
        # the thumb or ignore its contrast colors.
        self._scrollbar_arrow_images: list[tk.PhotoImage] = []
        # Tk uses compass initials for fill directions.
        # noinspection SpellCheckingInspection
        scrollbar_sticky = "nswe"
        for direction, first_arrow, last_arrow in (
            ("Horizontal", "left_arrow", "right_arrow"),
            ("Vertical", "up_arrow", "down_arrow"),
        ):
            base = f"{direction}.Scrollbar"
            element = f"Preview.{base}"
            for part in ("trough", "thumb", first_arrow, last_arrow):
                name = f"{element}.{part}"
                if name not in style.element_names():
                    if part in ("trough", "thumb"):
                        style.element_create(name, "from", "clam", f"{base}.{part}")
                    else:
                        arrow = tk.PhotoImage(width=14, height=14)
                        white_row = "{" + " ".join(["white"] * 14) + "}"
                        arrow.put(" ".join([white_row] * 14))
                        for depth in range(4):
                            for offset in range(-depth, depth + 1):
                                axis = 4 + depth if part in ("left_arrow", "up_arrow") else 9 - depth
                                x, y = ((axis, 7 + offset) if direction == "Horizontal"
                                        else (7 + offset, axis))
                                arrow.put("black", to=(x, y))
                        self._scrollbar_arrow_images.append(arrow)
                        style.element_create(name, "image", str(arrow))
            horizontal = direction == "Horizontal"
            style_name = f"Preview.{direction}.TScrollbar"
            style.layout(style_name, [(f"{element}.trough", {
                "sticky": scrollbar_sticky, "children": [
                    (f"{element}.{first_arrow}", {
                        "side": "left" if horizontal else "top", "sticky": scrollbar_sticky,
                    }),
                    (f"{element}.{last_arrow}", {
                        "side": "right" if horizontal else "bottom", "sticky": scrollbar_sticky,
                    }),
                    (f"{element}.thumb", {"sticky": scrollbar_sticky}),
                ],
            })])
            style.configure(style_name, background="#000000", troughcolor="#ffffff",
                            bordercolor="#ffffff", lightcolor="#000000", darkcolor="#000000",
                            arrowcolor="#ffffff", arrowsize=14, width=14)
            style.map(style_name, background=[("pressed", "#000000"), ("active", "#000000")])

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = ttk.Frame(self.root, padding=(12, 8, 12, 6))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="图片转码工具", style="Title.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 16))
        ttk.Entry(header, textvariable=self.image_path).grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.select_image_button = ttk.Button(header, text="选择图片", command=self.browse_image)
        self.select_image_button.grid(row=0, column=2)

        content = ttk.Panedwindow(self.root, orient="horizontal")
        content.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 8))

        controls = ttk.Frame(content, padding=(0, 0, 8, 0), width=350)
        preview_area = ttk.Frame(content)
        content.add(controls, weight=0)
        content.add(preview_area, weight=1)
        controls.columnconfigure(0, weight=1)
        controls.rowconfigure(0, weight=1)
        preview_area.columnconfigure(0, weight=1)
        preview_area.rowconfigure(0, weight=1)

        self.settings_notebook = ttk.Notebook(controls, style="Settings.TNotebook")
        self.settings_notebook.grid(row=0, column=0, sticky="nsew")
        convert_tab = ttk.Frame(self.settings_notebook, padding=(8, 6))
        output_tab = ttk.Frame(self.settings_notebook, padding=(8, 6))
        convert_tab.columnconfigure(0, weight=1)
        output_tab.columnconfigure(0, weight=1)
        self.settings_notebook.add(convert_tab, text="转换")
        self.settings_notebook.add(output_tab, text="输出")

        self._build_mode_section(convert_tab, row=0)
        self._build_resize_section(convert_tab, row=1)
        self._build_cell_section(output_tab, row=0)
        self._build_output_section(output_tab, row=1)
        self._build_preview(preview_area)

        footer = ttk.Frame(self.root, padding=(12, 0, 12, 8))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status).grid(row=0, column=0, sticky="w")
        self.original_button = ttk.Button(footer, text="原图", command=self.preview_original)
        self.original_button.grid(row=0, column=1, padx=3)
        self.binary_preview_button = ttk.Button(
            footer,
            text="二值预览",
            command=self.preview_print_binary,
        )
        self.binary_preview_button.grid(row=0, column=2, padx=3)
        self.print_data_button = ttk.Button(footer, text="保存 TXT/BIN", command=self.save_print_data)
        self.print_data_button.grid(row=0, column=3, padx=3)
        self.generate_button = ttk.Button(
            footer,
            text="生成 C/H",
            command=self.generate_files,
        )
        self.generate_button.grid(row=0, column=4, padx=(6, 0))
        for button in (self.original_button, self.binary_preview_button,
                       self.print_data_button, self.generate_button):
            button.configure(width=12)
        self._action_buttons = [
            self.select_image_button,
            self.original_button,
            self.binary_preview_button,
            self.print_data_button,
            self.generate_button,
        ]

    def _build_mode_section(self, parent: ttk.Frame, row: int = 0) -> None:
        frame = ttk.LabelFrame(parent, text="输出模式", padding=8, style="Section.TLabelframe")
        frame.grid(row=row, column=0, sticky="ew", pady=(0, 6))
        self.color_mode_radio = ttk.Radiobutton(
            frame, text=MODE_LABELS["original"], variable=self.mode, value="original",
        )
        self.color_mode_radio.grid(row=0, column=0, columnspan=3, sticky="w", pady=2)
        color_options = ttk.Frame(frame)
        color_options.grid(row=1, column=0, columnspan=3, sticky="w", padx=(24, 0), pady=(2, 6))
        ttk.Label(color_options, text="输出类型").grid(row=0, column=0, sticky="w")
        type_row = ttk.Frame(color_options)
        type_row.grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.print_binary_radio = ttk.Radiobutton(
            type_row, text="二值", variable=self.print_output_type, value="binary",
        )
        self.print_binary_radio.grid(row=0, column=0, sticky="w")
        self.print_gray_radio = ttk.Radiobutton(
            type_row, text="灰阶", variable=self.print_output_type, value="grayscale",
        )
        self.print_gray_radio.grid(row=0, column=1, sticky="w", padx=(12, 0))
        ttk.Label(color_options, text="灰阶等级").grid(row=1, column=0, sticky="w", pady=(4, 0))
        levels_row = ttk.Frame(color_options)
        levels_row.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(4, 0))
        self.gray_levels_box = ttk.Combobox(
            levels_row, textvariable=self.gray_levels, values=[str(level) for level in GRAY_LEVEL_BITS],
            width=6, state="readonly",
        )
        self.gray_levels_box.grid(row=0, column=0)
        ttk.Label(levels_row, text="级").grid(row=0, column=1, padx=(6, 0))
        ttk.Label(frame, text="抖动算法").grid(row=2, column=0, sticky="w", pady=(8, 2))
        self.dither_box = ttk.Combobox(frame, textvariable=self.dither_label,
                                      values=list(DITHER_LABELS), state="readonly", width=20)
        self.dither_box.grid(row=2, column=1, sticky="ew", pady=(8, 2))
        self.line_mode_radio = ttk.Radiobutton(
            frame, text=MODE_LABELS["binary"], variable=self.mode, value="binary",
        )
        self.line_mode_radio.grid(row=3, column=0, columnspan=3, sticky="w", pady=2)
        settings_row = 4
        ttk.Label(frame, text="二值阈值").grid(row=settings_row + 1, column=0, sticky="w", pady=(8, 0))
        self.threshold_scale = ttk.Scale(frame, from_=0, to=255, variable=self.threshold,
                                         orient="horizontal", command=self._threshold_changed)
        self.threshold_scale.grid(row=settings_row + 1, column=1, sticky="ew", pady=(8, 0))
        self.threshold_value = ttk.Label(frame, text="128", width=4, anchor="e")
        self.threshold_value.grid(row=settings_row + 1, column=2, padx=(6, 0), pady=(8, 0))
        self.auto_threshold_check = ttk.Checkbutton(
            frame,
            text="自动阈值（线稿含浅线保护）",
            variable=self.auto_threshold,
            command=self._update_controls,
        )
        self.auto_threshold_check.grid(
            row=settings_row + 2,
            column=0,
            columnspan=3,
            sticky="w",
            pady=(8, 0),
        )
        self.enhance_details_check = ttk.Checkbutton(
            frame,
            text="细线与局部对比度增强",
            variable=self.enhance_details,
        )
        self.enhance_details_check.grid(
            row=settings_row + 3,
            column=0,
            columnspan=3,
            sticky="w",
            pady=(6, 0),
        )
        ttk.Label(frame, text="黑度补偿").grid(
            row=settings_row + 4,
            column=0,
            sticky="w",
            pady=(6, 0),
        )
        self.black_boost_entry = ttk.Spinbox(
            frame,
            from_=-64,
            to=64,
            textvariable=self.black_boost,
            width=8,
        )
        self.black_boost_entry.grid(
            row=settings_row + 4,
            column=1,
            sticky="w",
            pady=(6, 0),
        )
        self.clean_noise_check = ttk.Checkbutton(
            frame, text="清理浅灰孤点（可能丢失小点）",
            variable=self.clean_line_noise,
        )
        self.clean_noise_check.grid(row=settings_row + 5, column=0, columnspan=3,
                                    sticky="w", pady=(6, 0))
        frame.columnconfigure(1, weight=1)

    def _build_cell_section(self, parent: ttk.Frame, row: int = 0) -> None:
        frame = ttk.LabelFrame(parent, text="字符网格", padding=8, style="Section.TLabelframe")
        frame.grid(row=row, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(frame, text="字符宽度").grid(row=0, column=0, sticky="w")
        self.char_width_entry = ttk.Spinbox(frame, from_=1, to=2048, textvariable=self.char_width, width=8)
        self.char_width_entry.grid(row=0, column=1, sticky="w")
        ttk.Label(frame, text="字符高度").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.char_height_entry = ttk.Spinbox(frame, from_=1, to=2048, textvariable=self.char_height, width=8)
        self.char_height_entry.grid(row=1, column=1, sticky="w", pady=(6, 0))
        self.grid_check = ttk.Checkbutton(frame, text="预览时显示网格", variable=self.show_grid,
                                          command=self._refresh_preview)
        self.grid_check.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _build_resize_section(self, parent: ttk.Frame, row: int = 0) -> None:
        frame = ttk.LabelFrame(parent, text="图像尺寸", padding=8, style="Section.TLabelframe")
        frame.grid(row=row, column=0, sticky="ew", pady=(0, 6))
        options_row = ttk.Frame(frame)
        options_row.grid(row=0, column=0, columnspan=2, sticky="w")
        self.resize_check = ttk.Checkbutton(options_row, text="调整尺寸", variable=self.enable_resize,
                                            command=self._update_controls)
        self.resize_check.grid(row=0, column=0, sticky="w")
        self.aspect_check = ttk.Checkbutton(options_row, text="保持原始比例", variable=self.preserve_aspect)
        self.aspect_check.grid(row=0, column=1, sticky="w", padx=(12, 0))
        ttk.Label(frame, text="最大宽度").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.width_entry = ttk.Spinbox(frame, from_=1, to=16384, textvariable=self.resize_width, width=10)
        self.width_entry.grid(row=1, column=1, sticky="w", pady=(6, 0))
        ttk.Label(frame, text="最大高度").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.height_entry = ttk.Spinbox(frame, from_=1, to=16384, textvariable=self.resize_height, width=10)
        self.height_entry.grid(row=2, column=1, sticky="w", pady=(6, 0))

    def _build_output_section(self, parent: ttk.Frame, row: int = 0) -> None:
        frame = ttk.LabelFrame(parent, text="文件参数", padding=8, style="Section.TLabelframe")
        frame.grid(row=row, column=0, sticky="ew", pady=(0, 6))
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text="文件名称").grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.font_name).grid(row=0, column=1, sticky="ew", padx=(8, 0))
        ttk.Label(frame, text="输出目录").grid(row=1, column=0, sticky="w", pady=(8, 0))
        path_row = ttk.Frame(frame)
        path_row.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(8, 0))
        path_row.columnconfigure(0, weight=1)
        # Fixed requested width prevents long paths from resizing the preview.
        ttk.Entry(path_row, textvariable=self.output_dir, width=24).grid(row=0, column=0, sticky="ew")
        ttk.Button(path_row, text="...", width=3, command=self.browse_output_dir).grid(row=0, column=1, padx=(4, 0))
        ttk.Label(frame, text="打印协议").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.protocol_box = ttk.Combobox(
            frame, textvariable=self.print_protocol,
            values=tuple(PRINT_PROTOCOL_LABELS.values()), state="readonly", width=18,
        )
        self.protocol_box.grid(row=2, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
        ttk.Label(frame, text="GS v 0 模式").grid(row=3, column=0, sticky="w", pady=(8, 0))
        self.gs_v0_mode_box = ttk.Combobox(
            frame, textvariable=self.gs_v0_mode,
            values=tuple(GS_V0_MODE_LABELS), state="disabled", width=18,
        )
        self.gs_v0_mode_box.grid(row=3, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
        self.chunk_height_label = ttk.Label(frame, text="每包高度")
        self.chunk_height_label.grid(row=4, column=0, sticky="w", pady=(8, 0))
        packet_row = ttk.Frame(frame)
        packet_row.grid(row=4, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
        self.chunk_height_entry = ttk.Spinbox(
            packet_row, from_=1, to=PRINT_MAX_ROWS, textvariable=self.print_chunk_height, width=6,
        )
        self.chunk_height_entry.grid(row=0, column=0, sticky="w")
        self.chunk_height_unit_label = ttk.Label(packet_row, text="像素（仅 TXT/BIN）")
        self.chunk_height_unit_label.grid(row=0, column=1, padx=(6, 0))

    def _build_preview(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="预览", padding=8, style="Section.TLabelframe")
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(frame)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.pixel_check = ttk.Checkbutton(
            toolbar, text="100% 实际像素", variable=self.actual_pixels,
            command=self._change_preview_scale,
        )
        self.pixel_check.pack(side="left")
        self.preview_scale_info = ttk.Label(toolbar, text="适应窗口")
        self.preview_scale_info.pack(side="right")
        viewport = ttk.Frame(frame)
        viewport.grid(row=1, column=0, sticky="nsew")
        viewport.rowconfigure(0, weight=1)
        viewport.columnconfigure(0, weight=1)
        self.preview_canvas = tk.Canvas(viewport, background="white", highlightthickness=0,
                                        width=500, height=380)
        self.preview_canvas.grid(row=0, column=0, sticky="nsew")
        self.preview_horizontal = ttk.Scrollbar(
            viewport, orient="horizontal", command=self.preview_canvas.xview,
            style="Preview.Horizontal.TScrollbar",
        )
        self.preview_vertical = ttk.Scrollbar(
            viewport, orient="vertical", command=self.preview_canvas.yview,
            style="Preview.Vertical.TScrollbar",
        )
        self.preview_canvas.configure(xscrollcommand=self._preview_horizontal_scroll,
                                      yscrollcommand=self._preview_vertical_scroll)
        self.preview_viewport = viewport
        self._scrollbars_visible = (False, False)
        self._bind_scrollbar_drag(self.preview_horizontal, horizontal=True)
        self._bind_scrollbar_drag(self.preview_vertical, horizontal=False)
        self.preview_canvas.bind("<Configure>", self._on_preview_resize)
        self.summary = ttk.Label(frame, text="", anchor="w", justify="left")
        self.summary.grid(row=2, column=0, sticky="ew", pady=(10, 0))

    def _bind_scrollbar_drag(self, bar: ttk.Scrollbar, horizontal: bool) -> None:
        drag: tuple[int, int, float] | None = None

        def press(event: tk.Event) -> str | None:
            nonlocal drag
            if "thumb" not in bar.identify(event.x, event.y):
                return None
            view = self.preview_canvas.xview() if horizontal else self.preview_canvas.yview()
            drag = (event.x_root, event.y_root, view[0])
            return "break"

        def move(event: tk.Event) -> str | None:
            if drag is None:
                return None
            start_x, start_y, start_fraction = drag
            fraction = start_fraction + bar.delta(event.x_root - start_x, event.y_root - start_y)
            if horizontal:
                self.preview_canvas.xview_moveto(fraction)
                bar.set(*self.preview_canvas.xview())
            else:
                self.preview_canvas.yview_moveto(fraction)
                bar.set(*self.preview_canvas.yview())
            return "break"

        def release(_event: tk.Event) -> str | None:
            nonlocal drag
            if drag is None:
                return None
            drag = None
            return "break"

        bar.bind("<ButtonPress-1>", press)
        bar.bind("<B1-Motion>", move)
        bar.bind("<ButtonRelease-1>", release)

    def _bind_events(self) -> None:
        self.root.bind("<Control-o>", lambda _event: self.browse_image())
        self.root.bind("<Control-g>", lambda _event: self.generate_files())
        self.root.bind("<Escape>", lambda _event: self._close())
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.mode.trace_add("write", self._mode_changed)
        self.dither_label.trace_add("write", self._setting_changed)
        self.output_dir.trace_add("write", self._output_directory_changed)
        self.font_name.trace_add("write", self._font_name_changed)
        self.print_output_type.trace_add("write", self._setting_changed)
        self.print_protocol.trace_add("write", self._setting_changed)
        self.gs_v0_mode.trace_add("write", self._setting_changed)
        self.gray_levels.trace_add("write", self._setting_changed)

    def _mode_changed(self, _name: str, _index: str, _operation: str) -> object:
        mode = self.mode.get()
        if mode != self._last_mode:
            self._last_mode = mode
            if mode == "original":
                # Apply defaults only when entering color mode. Ordinary
                # control updates must not overwrite the user's adjustments.
                self.enhance_details.set(True)
                self.black_boost.set("12")
                self.dither_label.set("Floyd-Steinberg")
            else:
                self.print_output_type.set("binary")
        self._update_controls()
        return None

    def _setting_changed(self, _name: str, _index: str, _operation: str) -> object:
        self._update_controls()
        return None

    def _font_name_changed(self, _name: str, _index: str, _operation: str) -> None:
        if not self._updating_font_name:
            self._font_name_is_auto = False

    def _set_default_font_name(self, image_path: Path) -> None:
        if not self._font_name_is_auto:
            return
        self._updating_font_name = True
        try:
            self.font_name.set(image_path.stem)
        finally:
            self._updating_font_name = False

    @staticmethod
    def _output_paths(output_dir: str, font_name: str, suffixes: tuple[str, ...]) -> tuple[Path, ...]:
        output_text = output_dir.strip()
        if not output_text:
            raise ValueError("output directory is required")
        output_path = Path(output_text).expanduser()
        return tuple(output_path / f"{font_name}{suffix}" for suffix in suffixes)

    def _check_output_paths(self, output_dir: str, font_name: str,
                            suffixes: tuple[str, ...], c_identifier: bool = False) -> bool:
        name = validate_c_identifier(font_name) if c_identifier else validate_print_file_name(font_name)
        paths = self._output_paths(output_dir, name, suffixes)
        existing = tuple(path for path in paths if path.exists())
        if not existing:
            return True
        listed = "\n".join(str(path) for path in existing)
        overwrite = messagebox.askyesno(
            "确认覆盖", f"以下文件已经存在：\n{listed}\n\n是否覆盖并生成？",
            parent=self.root, default=messagebox.NO, icon=messagebox.WARNING,
        )
        if not overwrite:
            self.status.set("已取消生成，原文件保留")
        return overwrite

    def _close(self) -> None:
        if self._closed:
            return
        self._remember_output_directory()
        self._remember_image_directory(self._image_directory)
        self._closed = True
        if self._settings_timer is not None:
            self.root.after_cancel(self._settings_timer)
        if self._settings_poll_timer is not None:
            self.root.after_cancel(self._settings_poll_timer)
        if self._task_poll_timer is not None:
            self.root.after_cancel(self._task_poll_timer)
        if self._preview_render_timer is not None:
            self.root.after_cancel(self._preview_render_timer)
        self._settings_executor.shutdown(wait=False, cancel_futures=False)
        if self._active_future is not None:
            self._active_future.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        for button in self._action_buttons:
            button.config(state=state)
        if busy and self._active_is_preview:
            self.select_image_button.config(state="normal")
        self.pixel_check.config(state=state)

    def _run_background(
        self,
        status_text: str,
        worker: Callable[[], T],
        on_success: Callable[[T], None],
        *,
        preview: bool = False,
    ) -> None:
        if self._active_future is not None:
            if not (preview and self._active_is_preview):
                self.status.set("当前任务尚未完成")
                return
            # Cancel queued work; running work may finish but cannot update the UI.
            self._active_future.cancel()
            if self._task_poll_timer is not None:
                self.root.after_cancel(self._task_poll_timer)
                self._task_poll_timer = None
        self._active_is_preview = preview
        self.status.set(status_text)
        self._set_busy(True)
        future = self._executor.submit(call_without_args, worker)
        self._active_future = future

        def poll() -> None:
            if self._closed or self._active_future is not future:
                return
            self._task_poll_timer = None
            if self._image_dialog_open or not future.done():
                self._task_poll_timer = self.root.after(25, call_without_args, poll)
                return
            self._active_future = None
            self._active_is_preview = False
            self._set_busy(False)
            try:
                value = future.result()
            except Exception as exc:  # noqa: BLE001 - surface worker failures in the GUI.
                self._show_error(exc)
                return
            try:
                on_success(value)
            except Exception as exc:  # noqa: BLE001 - keep the Tk event loop alive.
                self._show_error(exc)

        self._task_poll_timer = self.root.after(25, call_without_args, poll)

    @staticmethod
    def _positive_int(value: str, label: str) -> int:
        try:
            number = int(value)
        except ValueError as exc:
            raise ValueError(f"{label}必须是整数") from exc
        if number < 1:
            raise ValueError(f"{label}必须大于 0")
        return number

    @staticmethod
    def _integer(value: str, label: str) -> int:
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f"{label}必须是整数") from exc

    def _binary_options(self) -> BinaryOptions:
        return {
            "threshold": int(self.threshold.get()),
            "dither": DITHER_LABELS[self.dither_label.get()],
            "auto_threshold": self.auto_threshold.get(),
            "enhance_details": self.enhance_details.get(),
            "black_boost": self._integer(self.black_boost.get(), "黑度补偿"),
        }

    def _protocol_code(self) -> str:
        selected = self.print_protocol.get()
        for code, label in PRINT_PROTOCOL_LABELS.items():
            if selected == label:
                return code
        raise ValueError("请选择有效的打印协议")

    def _selected_gs_v0_mode(self) -> int:
        try:
            return GS_V0_MODE_LABELS[self.gs_v0_mode.get()]
        except KeyError as exc:
            raise ValueError("请选择有效的GS v 0模式") from exc

    def _is_grayscale_output(self) -> bool:
        return (GRAYSCALE_UI_ENABLED and self._protocol_code() == "dc2_star"
                and self.mode.get() == "original" and self.print_output_type.get() == "grayscale")

    def _print_options(self) -> PrintOptions:
        grayscale = self._is_grayscale_output()
        options: BinaryOptions = ({
            "threshold": 128, "dither": "none", "auto_threshold": False,
            "enhance_details": self.enhance_details.get(), "black_boost": 0,
        } if grayscale else self._binary_options())
        levels = self._integer(self.gray_levels.get(), "灰阶等级") if grayscale else 16
        if levels not in GRAY_LEVEL_BITS:
            raise ValueError("灰阶等级必须为2、4、16或256")
        return {
            "threshold": options["threshold"],
            "dither": options["dither"],
            "auto_threshold": options["auto_threshold"],
            "enhance_details": options["enhance_details"],
            "black_boost": options["black_boost"],
            "output_type": "grayscale" if grayscale else "binary",
            "gray_levels": levels,
        }

    def _config(self, grayscale: bool = False) -> ConversionConfig:
        grayscale = grayscale and GRAYSCALE_UI_ENABLED
        direct = self.mode.get() == "original"
        resize = self.enable_resize.get()
        return ConversionConfig(
            char_width=1 if direct else self._positive_int(self.char_width.get(), "字符宽度"),
            char_height=1 if direct else self._positive_int(self.char_height.get(), "字符高度"),
            mode=self.mode.get(),
            threshold=128 if grayscale else int(self.threshold.get()),
            dither="none" if grayscale else DITHER_LABELS[self.dither_label.get()],
            resize_width=self._positive_int(self.resize_width.get(), "调整宽度") if resize else None,
            resize_height=self._positive_int(self.resize_height.get(), "调整高度") if resize else None,
            preserve_aspect=self.preserve_aspect.get(),
            clean_line_noise=self.clean_line_noise.get() if not direct else False,
            auto_threshold=False if grayscale else self.auto_threshold.get(),
            enhance_details=self.enhance_details.get(),
            black_boost=0 if grayscale else self._integer(self.black_boost.get(), "黑度补偿"),
        )

    def _image_file(self) -> Path:
        path = Path(self.image_path.get().strip())
        if not path.is_file():
            raise ValueError("请选择有效的图片文件")
        return path

    def browse_image(self) -> None:
        if self._busy and not self._active_is_preview:
            self.status.set("当前任务尚未完成")
            return
        if self._image_dialog_open:
            return
        previous_path = self.image_path.get().strip()
        initial_dir = str(Path(previous_path).parent) if previous_path else self._image_directory
        self._image_dialog_open = True
        try:
            filename = filedialog.askopenfilename(
                parent=self.root, title="选择图片", initialdir=initial_dir, initialfile="",
                filetypes=(("图片文件", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff"), ("所有文件", "*.*")),
            )
        finally:
            self._image_dialog_open = False
        if not filename:
            self._refresh_preview()
            return
        image_path = Path(filename)
        self._remember_image_directory(str(image_path.parent))
        self._set_default_font_name(image_path)
        self.image_path.set(filename)
        self.result = None
        self.original_preview = None
        self.original_preview_path = None
        self.original_size = None
        self.preview_original()

    def browse_output_dir(self) -> None:
        directory = filedialog.askdirectory(
            parent=self.root, title="选择输出目录",
            initialdir=self.output_dir.get().strip() or str(Path.cwd()), mustexist=True,
        )
        if directory:
            self.output_dir.set(directory)
            self._remember_output_directory()

    def _output_directory_changed(self, _name: str, _index: str, _operation: str) -> None:
        if self._settings_timer is not None:
            self.root.after_cancel(self._settings_timer)
        self._settings_timer = self.root.after(300, call_without_args, self._remember_output_directory)

    def _remember_output_directory(self) -> None:
        if self._settings_timer is not None:
            self.root.after_cancel(self._settings_timer)
            self._settings_timer = None
        directory = self.output_dir.get().strip()
        if not directory or directory == self._last_output_dir:
            return
        self._last_output_dir = directory
        self._queue_directory_save(directory, image_directory=False)

    def _remember_image_directory(self, directory: str) -> None:
        self._image_directory = directory
        if directory == self._last_image_dir:
            return
        self._last_image_dir = directory
        self._queue_directory_save(directory, image_directory=True)

    def _queue_directory_save(self, directory: str, *, image_directory: bool) -> None:
        if self._settings_poll_timer is not None:
            self.root.after_cancel(self._settings_poll_timer)
            self._settings_poll_timer = None
        save = save_image_directory if image_directory else save_output_directory
        future = self._settings_executor.submit(save, self._settings_path, directory)
        self._settings_future = future

        def poll() -> None:
            self._settings_poll_timer = None
            if self._closed or self._settings_future is not future:
                return
            if not future.done():
                self._settings_poll_timer = self.root.after(50, call_without_args, poll)
                return
            error = future.result()
            if error is not None:
                if image_directory:
                    self._last_image_dir = ""
                else:
                    self._last_output_dir = ""
                label = "图片目录" if image_directory else "输出目录"
                self.status.set(f"{label}可继续使用，但未能保存设置：{error}")

        self._settings_poll_timer = self.root.after(50, call_without_args, poll)

    def _threshold_changed(self, _value: str = "") -> None:
        self.threshold_value.config(text=str(round(self.threshold.get())))
        self.result = None

    def _update_controls(self) -> None:
        direct = self.mode.get() == "original"
        if not GRAYSCALE_UI_ENABLED and self.print_output_type.get() != "binary":
            self.print_output_type.set("binary")
        gs_v0 = self._protocol_code() == "gs_v0"
        if gs_v0 and self.print_output_type.get() != "binary":
            self.print_output_type.set("binary")
        grayscale = self._is_grayscale_output()
        self.chunk_height_entry.configure(
            to=GRAY_MAX_ROWS if grayscale else PRINT_MAX_ROWS,
            state="disabled" if gs_v0 else "normal",
        )
        self.gs_v0_mode_box.configure(state="readonly" if gs_v0 else "disabled")
        self.chunk_height_label.configure(text="每包高度" if not gs_v0 else "高度")
        if gs_v0:
            self.chunk_height_entry.grid_remove()
            self.chunk_height_unit_label.configure(text="由图片高度自动填入（整图单条命令）")
            self.chunk_height_unit_label.grid_configure(column=0, padx=0)
        else:
            self.chunk_height_entry.grid()
            self.chunk_height_unit_label.configure(text="像素（仅 TXT/BIN）")
            self.chunk_height_unit_label.grid_configure(column=1, padx=(6, 0))
        if not direct:
            if self.dither_label.get() != "无抖动":
                self.dither_label.set("无抖动")
            self.enhance_details.set(False)
            self.black_boost.set("0")
        resize_state = "normal" if self.enable_resize.get() else "disabled"
        self.width_entry.config(state=resize_state)
        self.height_entry.config(state=resize_state)
        self.aspect_check.config(state=resize_state)
        self.resize_check.config(state="normal")
        cell_state = "disabled" if direct else "normal"
        self.char_width_entry.config(state=cell_state)
        self.char_height_entry.config(state=cell_state)
        self.grid_check.config(state=cell_state)
        self.dither_box.config(state="readonly" if direct and not grayscale else "disabled")
        self.print_binary_radio.config(state="normal" if direct else "disabled")
        self.print_gray_radio.config(
            state="normal" if direct and GRAYSCALE_UI_ENABLED and not gs_v0 else "disabled"
        )
        self.gray_levels_box.config(
            state="readonly" if grayscale else "disabled"
        )
        self.binary_preview_button.config(text="灰阶输出预览" if grayscale else "二值预览")
        self.print_data_button.config(state="disabled" if self._busy else "normal")
        self.threshold_scale.config(
            state="disabled" if grayscale or self.auto_threshold.get() else "normal"
        )
        self.auto_threshold_check.config(state="disabled" if grayscale else "normal")
        detail_state = "normal" if direct else "disabled"
        self.enhance_details_check.config(state=detail_state)
        self.black_boost_entry.config(state="disabled" if grayscale else detail_state)
        self.clean_noise_check.config(state="disabled" if direct else "normal")
        if gs_v0:
            self.status.set("通用 GS v 0：按整图尺寸生成二值光栅命令")
        elif grayscale:
            self.status.set("彩图灰阶：TXT/BIN 保留所选灰阶，C/H 仍生成二值点阵")
        elif direct:
            self.status.set("照片模式：保留灰度层次，所选抖动用于最终二值输出")
        else:
            self.status.set("黑白线稿模式：自动阈值可保留连续浅线，100% 预览可查看实际点阵")
        self.result = None

    def preview_original(self) -> None:
        if self._busy and not self._active_is_preview:
            self.status.set("当前任务尚未完成")
            return
        image_text = self.image_path.get().strip()
        if not image_text:
            self._show_error(ValueError("请选择有效的图片文件"))
            return
        # Opening and checking the selected file belong to the background loader.
        image_path = Path(image_text)

        actual_pixels = self.actual_pixels.get()
        if (
            not self._busy
            and self.original_preview is not None
            and self.original_preview_path == image_path
            and self.original_size is not None
            and self.original_preview_actual == actual_pixels
        ):
            self._display_image(self.original_preview, original=True)
            self.summary.config(
                text=f"原图：{self.original_size[0]} × {self.original_size[1]} 像素"
            )
            self.status.set("正在显示原始图片")
            return

        def success(value: tuple[Image.Image, tuple[int, int]]) -> None:
            image, original_size = value
            if Path(self.image_path.get().strip()) != image_path:
                return
            self.original_preview = image
            self.original_preview_path = image_path
            self.original_size = original_size
            self.original_preview_actual = actual_pixels
            self._display_image(image, original=True)
            self.summary.config(
                text=f"原图：{original_size[0]} × {original_size[1]} 像素"
            )
            self.status.set(
                f"已载入 {image_path.name}，{original_size[0]} × {original_size[1]} 像素"
            )

        self._run_background(
            "正在加载预览...",
            lambda: load_original_preview(image_path, actual_pixels),
            success,
            preview=True,
        )

    def _display_image(self, image: Image.Image, result: ConversionResult | None = None,
                       force_nearest: bool = False, original: bool = False) -> None:
        self._preview_image = image if image.mode == "RGB" else image.convert("RGB")
        self._preview_result = result
        self._preview_nearest = force_nearest or (result is not None and result.mode != "original")
        self._preview_is_original = original
        self._preview_render_key = None
        self.preview_canvas.xview_moveto(0)
        self.preview_canvas.yview_moveto(0)
        self._refresh_preview()

    def _change_preview_scale(self) -> None:
        if self._preview_is_original:
            self.preview_original()
        else:
            self._refresh_preview()

    def _on_preview_resize(self, _event: tk.Event) -> None:
        if self.actual_pixels.get() and not self._uses_preview_tiles():
            self._update_preview_scrollbars()
        else:
            self._refresh_preview()

    def _uses_preview_tiles(self) -> bool:
        image = self._preview_image
        return (image is not None and self._preview_is_original and self.actual_pixels.get()
                and image.width * image.height > 1_000_000)

    def _preview_horizontal_scroll(self, first: str | float, last: str | float) -> None:
        self.preview_horizontal.set(first, last)
        self._schedule_visible_preview()

    def _preview_vertical_scroll(self, first: str | float, last: str | float) -> None:
        self.preview_vertical.set(first, last)
        self._schedule_visible_preview()

    def _schedule_visible_preview(self) -> None:
        if self._closed or not self._uses_preview_tiles() or self._preview_render_timer is not None:
            return

        def redraw() -> None:
            self._preview_render_timer = None
            if not self._closed:
                self._refresh_preview()

        self._preview_render_timer = self.root.after_idle(call_without_args, redraw)

    def _update_preview_scrollbars(self) -> None:
        if self._preview_image is None or not self.actual_pixels.get():
            self._set_scrollbar_visibility(False, False)
            return
        # Start with the whole viewport, so bars can disappear again after a
        # resize. Each bar consumes space and may make the other necessary.
        width = max(1, self.preview_viewport.winfo_width())
        height = max(1, self.preview_viewport.winfo_height())
        horizontal = vertical = False
        for _ in range(3):
            horizontal = self._preview_image.width > max(
                1, width - (self.preview_vertical.winfo_reqwidth() if vertical else 0)
            )
            vertical = self._preview_image.height > max(
                1, height - (self.preview_horizontal.winfo_reqheight() if horizontal else 0)
            )
        self._set_scrollbar_visibility(horizontal, vertical)

    def _set_scrollbar_visibility(self, show_horizontal: bool, show_vertical: bool) -> None:
        visible = (show_horizontal, show_vertical)
        if visible == self._scrollbars_visible:
            return
        if show_horizontal:
            self.preview_horizontal.grid(row=1, column=0, sticky="ew")
        else:
            self.preview_horizontal.grid_remove()
        if show_vertical:
            self.preview_vertical.grid(row=0, column=1, sticky="ns")
        else:
            self.preview_vertical.grid_remove()
        self._scrollbars_visible = visible

    def _refresh_preview(self) -> None:
        if self._image_dialog_open:
            return
        self._update_preview_scrollbars()
        if self._preview_image is None:
            return
        result = self._preview_result
        actual_pixels = self.actual_pixels.get()
        available = (max(1, self.preview_canvas.winfo_width()),
                     max(1, self.preview_canvas.winfo_height()))
        tiled = self._uses_preview_tiles()
        origin: tuple[int, int] = (min(self._preview_image.width - 1, max(0, int(self.preview_canvas.canvasx(0)))),
                  min(self._preview_image.height - 1, max(0, int(self.preview_canvas.canvasy(0))))) if tiled else (0, 0)
        render_key = (
            id(self._preview_image), actual_pixels, None if actual_pixels else available,
            self._preview_nearest, self.show_grid.get(),
            (result.width, result.height, result.char_width, result.char_height) if result else None,
            (origin, available) if tiled else None,
        )
        if render_key == self._preview_render_key:
            return
        if tiled:
            right = min(self._preview_image.width, origin[0] + available[0] + 1)
            bottom = min(self._preview_image.height, origin[1] + available[1] + 1)
            image = self._preview_image.crop((origin[0], origin[1], right, bottom))
        else:
            image = (self._preview_image if actual_pixels and not (result and self.show_grid.get())
                     else self._preview_image.copy())
        preview_resampling = (
            Image.Resampling.BOX if self._preview_nearest else Image.Resampling.LANCZOS
        )
        if not actual_pixels:
            image.thumbnail(available, preview_resampling)
        scale = image.width / self._preview_image.width
        self.preview_scale_info.config(
            text="100% · 可滚动查看" if self.actual_pixels.get()
            else f"适应窗口 · {scale:.0%}",
        )
        if result and self.show_grid.get():
            draw = ImageDraw.Draw(image)
            x_scale = image.width / result.width
            y_scale = image.height / result.height
            for x in range(result.char_width, result.width, result.char_width):
                px = round(x * x_scale)
                draw.line((px, 0, px, image.height), fill=(70, 130, 180))
            for y in range(result.char_height, result.height, result.char_height):
                py = round(y * y_scale)
                draw.line((0, py, image.width, py), fill=(70, 130, 180))
        self.preview_photo = ImageTk.PhotoImage(image)
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(*origin, anchor="nw", image=str(self.preview_photo))
        scroll_width = self._preview_image.width if tiled else image.width
        scroll_height = self._preview_image.height if tiled else image.height
        self.preview_canvas.configure(scrollregion=(0, 0, scroll_width, scroll_height))
        self._preview_render_key = render_key

    def preview_print_binary(self) -> None:
        try:
            image_path = self._image_file()
            grayscale = self._is_grayscale_output()
            config = self._config(grayscale=grayscale)
            options = self._print_options()
            threshold_text = (
                "" if grayscale else "自动（线稿含浅线保护）"
                if self.auto_threshold.get()
                else str(self.threshold.get())
            )
        except (KeyError, ValueError, tk.TclError) as exc:
            self._show_error(exc)
            return

        def worker() -> tuple[ConversionResult, Image.Image]:
            result = convert_image(image_path, config)
            return result, print_output_image(result, **options)

        def success(value: tuple[ConversionResult, Image.Image]) -> None:
            result, image = value
            self.result = result
            self._display_image(image, force_nearest=True)
            if grayscale:
                self.summary.config(text=(
                    f"灰阶输出预览：{result.width} × {result.height} 像素   "
                    f"{options['gray_levels']} 级，{GRAY_LEVEL_BITS[options['gray_levels']]} 位/像素"
                ))
                self.status.set("正在显示最终写入 TXT/BIN 的灰阶数据")
                return
            pixels = np.asarray(image)
            black_pixels = int(np.count_nonzero(np.equal(pixels, 0)))
            total_pixels = pixels.size
            self.summary.config(text=(
                f"打印二值预览：{result.width} × {result.height} 像素   "
                f"阈值：{threshold_text}   "
                f"黑点：{black_pixels:,}/{total_pixels:,}"
            ))
            self.status.set("正在显示最终写入打印数据的 1-bit 点阵")

        self._run_background("正在生成输出预览...", worker, success, preview=True)

    def save_print_data(self) -> None:
        try:
            image_path = self._image_file()
            grayscale = self._is_grayscale_output()
            config = self._config(grayscale=grayscale)
            options = self._print_options()
            protocol = self._protocol_code()
            gs_v0_mode = self._selected_gs_v0_mode() if self._protocol_code() == "gs_v0" else 0
            chunk_height = PRINT_MAX_ROWS
            if protocol == "dc2_star":
                chunk_height = self._integer(self.print_chunk_height.get(), "每包高度")
                if grayscale:
                    validate_grayscale_chunk_height(chunk_height)
                else:
                    validate_print_chunk_height(chunk_height)
            else:
                validate_gs_v0_mode(gs_v0_mode)
            font_name = self.font_name.get()
            output_dir = self.output_dir.get()
            if not self._check_output_paths(output_dir, font_name, (".txt", ".bin")):
                return
        except (KeyError, ValueError, tk.TclError) as exc:
            self._show_error(exc)
            return

        def worker() -> tuple[ConversionResult, Path, Path, Image.Image]:
            result = convert_image(image_path, config)
            text_path, binary_path = write_print_data_files(
                result,
                font_name,
                output_dir,
                chunk_height=chunk_height,
                protocol=protocol,
                gs_v0_mode=gs_v0_mode,
                **options,
            )
            image = print_output_image(result, **options)
            return result, text_path, binary_path, image

        def success(value: tuple[ConversionResult, Path, Path, Image.Image]) -> None:
            result, text_path, binary_path, image = value
            self.result = result
            self._display_image(image, force_nearest=True)
            output_description = f"{options['gray_levels']}级灰阶" if grayscale else "二值"
            bits = GRAY_LEVEL_BITS[options["gray_levels"]] if grayscale else 1
            if protocol == "gs_v0":
                summary = (
                    f"GS v 0文件：{result.width} × {result.height} 像素   "
                    f"每行 {(result.width + 7) // 8} 字节   m={gs_v0_mode}，单条命令"
                )
            else:
                summary = (
                    f"{output_description}文件：{result.width} × {result.height} 像素   "
                    f"每行 {(result.width * bits + 7) // 8} 字节   "
                    f"每包最多 {chunk_height} 行，共 {(result.height + chunk_height - 1) // chunk_height} 包"
                )
            self.summary.config(text=summary)
            self.status.set(f"已生成 {text_path.name} 和 {binary_path.name}")
            messagebox.showinfo(
                "保存完成",
                f"已生成打印数据文件：\n{text_path}\n{binary_path}",
            )

        self._run_background("正在生成 TXT/BIN...", worker, success)

    def generate_files(self) -> None:
        try:
            image_path = self._image_file()
            config = self._config()
            options = self._binary_options()
            font_name = self.font_name.get()
            output_dir = self.output_dir.get()
            if not self._check_output_paths(output_dir, font_name, (".h", ".c"), c_identifier=True):
                return
        except (KeyError, ValueError, tk.TclError) as exc:
            self._show_error(exc)
            return

        def worker() -> tuple[ConversionResult, Path, Path, int]:
            result = convert_image(image_path, config)
            h_path, c_path = write_c_files(
                result,
                font_name,
                output_dir,
                binarize=True,
                **options,
            )
            binary_bytes = len(binarized_result_for_export(result, **options).data)
            return result, h_path, c_path, binary_bytes

        def success(value: tuple[ConversionResult, Path, Path, int]) -> None:
            result, h_path, c_path, binary_bytes = value
            self.result = result
            self._display_image(preview_image(result), result)
            self.summary.config(text=(
                f"C/H 已保存最终二值数据   {result.width} × {result.height} 像素   "
                f"1 位/像素，{binary_bytes:,} 字节"
            ))
            self.status.set(f"已生成 {h_path.name} 和 {c_path.name}")
            messagebox.showinfo("生成完成", f"已生成：\n{h_path}\n{c_path}")

        self._run_background("正在生成 C/H 文件...", worker, success)

    def _show_error(self, error: Exception) -> None:
        message = str(error) or error.__class__.__name__
        self.status.set(f"错误：{message}")
        messagebox.showerror("操作失败", message)


FontGeneratorGUI = Img2PrinterApp


def main() -> None:
    root = tk.Tk()
    Img2PrinterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
