import customtkinter as ctk
import subprocess
import threading
import json
import os
import sys
from pathlib import Path
from tkinter import filedialog, messagebox
from datetime import datetime

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

COLORS = {
    "bg": "#0f0f0f",
    "surface": "#1a1a1a",
    "surface2": "#242424",
    "border": "#333333",
    "accent": "#e8c547",
    "accent_hover": "#f0d46a",
    "text": "#f0ece4",
    "text_muted": "#888880",
    "green": "#4ade80",
    "red": "#f87171",
    "blue": "#60a5fa",
}

PARAMS = {
    "model_path": {
        "label": "模型文件", "type": "file", "flag": "-m",
        "default": "", "desc": "GGUF 模型文件路径",
    },
    "ctx_size": {
        "label": "上下文长度", "type": "entry", "flag": "-c",
        "default": "4096", "desc": "模型处理的最大 token 数",
    },
    "gpu_layers": {
        "label": "GPU 层数", "type": "slider", "flag": "-ngl",
        "default": 99, "min": 0, "max": 100, "step": 1,
        "desc": "卸载到 GPU 的层数，99 = 全部",
    },
    "threads": {
        "label": "CPU 线程数", "type": "slider", "flag": "-t",
        "default": 8, "min": 1, "max": 32, "step": 1,
        "desc": "推理使用的 CPU 线程数",
    },
    "port": {
        "label": "端口", "type": "entry", "flag": "--port",
        "default": "8080", "desc": "API 监听端口",
    },
    "host": {
        "label": "监听地址", "type": "entry", "flag": "--host",
        "default": "127.0.0.1", "desc": "绑定地址，0.0.0.0 允许局域网访问",
    },
    "n_predict": {
        "label": "最大生成长度", "type": "entry", "flag": "-n",
        "default": "512", "desc": "单次回复最大 token 数",
    },
    "temperature": {
        "label": "温度", "type": "slider", "flag": "--temp",
        "default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05,
        "desc": "低 = 确定性，高 = 创造性",
    },
    "repeat_penalty": {
        "label": "重复惩罚", "type": "slider", "flag": "--repeat-penalty",
        "default": 1.1, "min": 1.0, "max": 2.0, "step": 0.05,
        "desc": "抑制重复内容，1.0 = 关闭",
    },
    "top_p": {
        "label": "Top-P", "type": "slider", "flag": "--top-p",
        "default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01,
        "desc": "核采样阈值",
    },
    "top_k": {
        "label": "Top-K", "type": "slider", "flag": "--top-k",
        "default": 40, "min": 1, "max": 200, "step": 1,
        "desc": "保留最高概率的 K 个 token",
    },
    "batch_size": {
        "label": "批处理大小", "type": "slider", "flag": "-b",
        "default": 512, "min": 32, "max": 2048, "step": 32,
        "desc": "prompt 处理的批大小",
    },
    "ubatch_size": {
        "label": "微批处理大小", "type": "slider", "flag": "-ub",
        "default": 512, "min": 32, "max": 2048, "step": 32,
        "desc": "物理批处理大小",
    },
    "mmap": {
        "label": "内存映射 (mmap)", "type": "switch", "flag": "--mmap",
        "default": True, "desc": "使用内存映射加载模型",
    },
    "mlock": {
        "label": "内存锁定 (mlock)", "type": "switch", "flag": "--mlock",
        "default": False, "desc": "锁定模型在内存中防止换页",
    },
    "flash_attn": {
        "label": "Flash Attention", "type": "switch", "flag": "-fa",
        "default": False, "desc": "启用 Flash Attention 加速",
    },
    "no_mmap": {
        "label": "禁用 mmap", "type": "switch", "flag": "--no-mmap",
        "default": False, "desc": "完全加载模型到内存",
    },
}

DEFAULT_PRESETS = {
    "通用对话": {
        "ctx_size": "4096", "gpu_layers": 99, "threads": 8,
        "n_predict": "512", "temperature": 0.7, "repeat_penalty": 1.1,
        "top_p": 0.95, "top_k": 40, "batch_size": 512,
    },
    "编程助手": {
        "ctx_size": "8192", "gpu_layers": 99, "threads": 8,
        "n_predict": "2048", "temperature": 0.1, "repeat_penalty": 1.15,
        "top_p": 0.9, "top_k": 20, "batch_size": 512,
    },
    "创意写作": {
        "ctx_size": "4096", "gpu_layers": 99, "threads": 8,
        "n_predict": "4096", "temperature": 1.2, "repeat_penalty": 1.05,
        "top_p": 0.98, "top_k": 80, "batch_size": 512,
    },
    "长文本处理": {
        "ctx_size": "32768", "gpu_layers": 99, "threads": 8,
        "n_predict": "4096", "temperature": 0.5, "repeat_penalty": 1.1,
        "top_p": 0.95, "top_k": 40, "batch_size": 1024,
    },
    "CPU 推理": {
        "ctx_size": "2048", "gpu_layers": 0, "threads": 12,
        "n_predict": "256", "temperature": 0.7, "repeat_penalty": 1.1,
        "top_p": 0.95, "top_k": 40, "batch_size": 256,
    },
}

BUILTIN_PRESET_NAMES = set(DEFAULT_PRESETS.keys())


def format_number(value, step):
    if step >= 1:
        return str(int(value))
    if step >= 0.1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def get_config_dir():
    d = Path.home() / ".llama-launcher"
    d.mkdir(exist_ok=True)
    return d


def get_presets_path():
    return get_config_dir() / "presets.json"


def get_settings_path():
    return get_config_dir() / "settings.json"


def console_log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    try:
        print(f"[{ts}] {msg}", flush=True)
    except OSError:
        pass


class LlamaLauncher(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Llama Server Launcher")
        self.geometry("700x860")
        self.minsize(640, 780)
        self.configure(fg_color=COLORS["bg"])

        # 设置窗口图标
        icon_path = self._get_icon_path()
        if icon_path and os.path.exists(icon_path):
            try:
                self.iconbitmap(icon_path)
            except Exception:
                pass

        self.llama_process = None
        self.values = {}
        self.widgets = {}
        self.server_running = False
        self.model_dir = ""
        self.last_model_path = ""
        self.llama_server_path = ""
        self.last_preset_name = "通用对话"

        self._load_settings()
        self._load_presets()
        self._build_ui()
        self._restore_last_preset()
        self._update_command_preview()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        console_log("Llama Launcher 已启动")

    @staticmethod
    def _get_icon_path():
        if getattr(sys, 'frozen', False):
            base = sys._MEIPASS
        else:
            base = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base, "icon.ico")

    # ── 持久化 ────────────────────────────────────────────
    def _load_settings(self):
        path = get_settings_path()
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.model_dir = data.get("model_dir", "")
                self.last_model_path = data.get("last_model_path", "")
                self.llama_server_path = data.get("llama_server_path", "")
                self.last_preset_name = data.get("last_preset_name", "通用对话")
                return
            except Exception:
                pass
        self.model_dir = ""
        self.last_model_path = ""
        self.llama_server_path = ""
        self.last_preset_name = "通用对话"

    def _load_presets(self):
        path = get_presets_path()
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                for name, vals in saved.items():
                    DEFAULT_PRESETS[name] = vals
            except Exception:
                pass

    def _save_settings(self):
        data = {
            "model_dir": self.model_dir,
            "last_model_path": self.last_model_path,
            "llama_server_path": self.llama_server_path,
            "last_preset_name": self.last_preset_name,
        }
        get_settings_path().write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ── 恢复上次预设 ──────────────────────────────────────
    def _restore_last_preset(self):
        name = self.last_preset_name
        # 如果上次的预设已被删除，回退到第一个
        all_names = list(DEFAULT_PRESETS.keys())
        if name not in all_names:
            name = all_names[0]
        self.preset_var.set(name)
        self._apply_preset(name)

    # ── UI 构建 ───────────────────────────────────────────
    def _build_ui(self):
        self._build_header()

        main = ctk.CTkFrame(self, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        main.grid_rowconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=0)
        main.grid_columnconfigure(0, weight=1)

        self.param_scroll = ctk.CTkScrollableFrame(
            main, fg_color=COLORS["surface"], corner_radius=12,
            scrollbar_button_color=COLORS["border"],
            scrollbar_button_hover_color=COLORS["accent"],
        )
        self.param_scroll.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        self._build_param_sections()

        self._build_command_preview(main)
        self._build_footer()

    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color=COLORS["surface"], corner_radius=0, height=60)
        header.pack(fill="x")
        header.pack_propagate(False)

        inner = ctk.CTkFrame(header, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=20, pady=10)

        ctk.CTkLabel(
            inner, text="Llama Server Launcher",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=COLORS["accent"],
        ).pack(side="left")

        preset_frame = ctk.CTkFrame(inner, fg_color="transparent")
        preset_frame.pack(side="right")

        ctk.CTkLabel(
            preset_frame, text="预设方案", text_color=COLORS["text_muted"],
            font=ctk.CTkFont(size=13),
        ).pack(side="left", padx=(0, 8))

        self.preset_var = ctk.StringVar(value="通用对话")
        self.preset_menu = ctk.CTkOptionMenu(
            preset_frame, variable=self.preset_var,
            values=list(DEFAULT_PRESETS.keys()),
            width=140, height=32,
            fg_color=COLORS["surface2"], button_color=COLORS["border"],
            button_hover_color=COLORS["accent"],
            dropdown_fg_color=COLORS["surface2"],
            dropdown_hover_color=COLORS["border"],
            font=ctk.CTkFont(size=13), command=self._apply_preset,
        )
        self.preset_menu.pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            preset_frame, text="保存", width=54, height=32,
            fg_color=COLORS["border"], hover_color=COLORS["surface2"],
            font=ctk.CTkFont(size=12), command=self._save_preset,
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            preset_frame, text="删除", width=54, height=32,
            fg_color="#5a2020", hover_color=COLORS["red"],
            font=ctk.CTkFont(size=12), command=self._delete_preset,
        ).pack(side="left")

    def _build_param_sections(self):
        # ── 模型选择 ──
        self._build_section_header("模型", "[M]")
        model_frame = ctk.CTkFrame(self.param_scroll, fg_color="transparent")
        model_frame.pack(fill="x", padx=4, pady=(0, 4))
        model_frame.grid_columnconfigure(0, weight=1)

        self.model_entry = ctk.CTkEntry(
            model_frame, placeholder_text="选择 GGUF 模型文件...",
            height=38, fg_color=COLORS["surface2"],
            border_color=COLORS["border"], text_color=COLORS["text"],
            font=ctk.CTkFont(size=13),
        )
        self.model_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        if self.last_model_path:
            self.model_entry.insert(0, self.last_model_path)
            self.values["model_path"] = self.last_model_path
        else:
            self.values["model_path"] = ""

        ctk.CTkButton(
            model_frame, text="浏览", width=64, height=38,
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
            text_color="#000000", font=ctk.CTkFont(size=13, weight="bold"),
            command=self._browse_model,
        ).grid(row=0, column=1)

        # ── 硬件 ──
        self._build_section_header("硬件", "[H]")
        self._build_slider("gpu_layers")
        self._build_slider("threads")
        self._build_slider("batch_size")
        self._build_slider("ubatch_size")

        # ── 上下文与生成 ──
        self._build_section_header("上下文与生成", "[C]")
        self._build_entry_field("ctx_size")
        self._build_entry_field("n_predict")

        # ── 采样参数 ──
        self._build_section_header("采样参数", "[S]")
        self._build_slider("temperature")
        self._build_slider("repeat_penalty")
        self._build_slider("top_p")
        self._build_slider("top_k")

        # ── 网络 ──
        self._build_section_header("网络", "[N]")
        net_frame = ctk.CTkFrame(self.param_scroll, fg_color="transparent")
        net_frame.pack(fill="x", padx=4, pady=(0, 4))
        net_frame.grid_columnconfigure((0, 1), weight=1)

        for i, key in enumerate(["host", "port"]):
            p = PARAMS[key]
            f = ctk.CTkFrame(net_frame, fg_color="transparent")
            f.grid(row=0, column=i, sticky="ew", padx=4)

            ctk.CTkLabel(
                f, text=p["label"], text_color=COLORS["text_muted"],
                font=ctk.CTkFont(size=12),
            ).pack(anchor="w", pady=(0, 2))

            entry = ctk.CTkEntry(
                f, height=34, fg_color=COLORS["surface2"],
                border_color=COLORS["border"], text_color=COLORS["text"],
                font=ctk.CTkFont(size=13),
            )
            entry.insert(0, p["default"])
            entry.pack(fill="x")
            entry.bind("<KeyRelease>", lambda e: self._on_value_change())
            self.widgets[key] = entry
            self.values[key] = p["default"]

        # ── 高级 ──
        self._build_section_header("高级", "[A]")
        for key in ["flash_attn", "mmap", "mlock", "no_mmap"]:
            self._build_switch(key)

    def _build_section_header(self, title, icon):
        frame = ctk.CTkFrame(self.param_scroll, fg_color="transparent")
        frame.pack(fill="x", padx=4, pady=(16, 6))

        ctk.CTkLabel(
            frame, text=f"{icon}  {title}",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=COLORS["text"],
        ).pack(side="left")

        ctk.CTkFrame(frame, fg_color=COLORS["border"], height=1).pack(
            side="left", fill="x", expand=True, padx=(12, 0)
        )

    def _build_entry_field(self, key):
        p = PARAMS[key]
        frame = ctk.CTkFrame(self.param_scroll, fg_color="transparent")
        frame.pack(fill="x", padx=4, pady=3)

        top = ctk.CTkFrame(frame, fg_color="transparent")
        top.pack(fill="x")

        ctk.CTkLabel(
            top, text=p["label"], text_color=COLORS["text"],
            font=ctk.CTkFont(size=13),
        ).pack(side="left")

        ctk.CTkLabel(
            frame, text=p["desc"], text_color=COLORS["text_muted"],
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(0, 4))

        entry = ctk.CTkEntry(
            frame, height=34, fg_color=COLORS["surface2"],
            border_color=COLORS["border"], text_color=COLORS["accent"],
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        entry.insert(0, str(p["default"]))
        entry.pack(fill="x")
        entry.bind("<KeyRelease>", lambda e: self._on_value_change())

        self.widgets[key] = entry
        self.values[key] = p["default"]

    def _build_slider(self, key):
        p = PARAMS[key]
        frame = ctk.CTkFrame(self.param_scroll, fg_color="transparent")
        frame.pack(fill="x", padx=4, pady=3)

        top = ctk.CTkFrame(frame, fg_color="transparent")
        top.pack(fill="x")

        ctk.CTkLabel(
            top, text=p["label"], text_color=COLORS["text"],
            font=ctk.CTkFont(size=13),
        ).pack(side="left")

        val_label = ctk.CTkLabel(
            top, text=format_number(p["default"], p["step"]),
            text_color=COLORS["accent"],
            font=ctk.CTkFont(size=13, weight="bold"), width=80,
        )
        val_label.pack(side="right")

        ctk.CTkLabel(
            frame, text=p["desc"], text_color=COLORS["text_muted"],
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(0, 4))

        slider = ctk.CTkSlider(
            frame, from_=p["min"], to=p["max"],
            number_of_steps=max(1, int((p["max"] - p["min"]) / p["step"])),
            height=16, fg_color=COLORS["surface2"],
            progress_color=COLORS["accent"],
            button_color=COLORS["text"],
            button_hover_color=COLORS["accent_hover"],
            command=lambda v, k=key, lbl=val_label: self._on_slider(k, v, lbl),
        )
        slider.set(p["default"])
        slider.pack(fill="x")

        self.widgets[key] = slider
        self.values[key] = p["default"]

    def _build_switch(self, key):
        p = PARAMS[key]
        frame = ctk.CTkFrame(self.param_scroll, fg_color="transparent")
        frame.pack(fill="x", padx=4, pady=3)

        var = ctk.BooleanVar(value=p["default"])
        switch = ctk.CTkSwitch(
            frame, text=p["label"], variable=var,
            font=ctk.CTkFont(size=13), text_color=COLORS["text"],
            progress_color=COLORS["accent"],
            button_color=COLORS["text"],
            button_hover_color=COLORS["accent_hover"],
            command=lambda k=key, v=var: self._on_switch(k, v),
        )
        switch.pack(side="left")

        ctk.CTkLabel(
            frame, text=p["desc"], text_color=COLORS["text_muted"],
            font=ctk.CTkFont(size=11),
        ).pack(side="right")

        self.widgets[key] = switch
        self.values[key] = p["default"]

    def _build_command_preview(self, parent):
        frame = ctk.CTkFrame(parent, fg_color=COLORS["surface"], corner_radius=12, height=120)
        frame.grid(row=1, column=0, sticky="ew")
        frame.grid_propagate(False)
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            frame, text="命令预览",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLORS["text"],
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(8, 2))

        self.cmd_text = ctk.CTkTextbox(
            frame, fg_color=COLORS["bg"],
            text_color=COLORS["green"],
            font=ctk.CTkFont(family="Consolas", size=11),
            border_color=COLORS["border"], border_width=1,
            corner_radius=8, wrap="word",
        )
        self.cmd_text.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

    def _build_footer(self):
        footer = ctk.CTkFrame(self, fg_color=COLORS["surface"], corner_radius=0, height=90)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)

        inner = ctk.CTkFrame(footer, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=20, pady=10)

        path_frame = ctk.CTkFrame(inner, fg_color="transparent")
        path_frame.pack(side="left", fill="x", expand=True)
        path_frame.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            path_frame, text="llama-server 路径",
            text_color=COLORS["text_muted"],
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(0, 2))

        path_row = ctk.CTkFrame(path_frame, fg_color="transparent")
        path_row.pack(fill="x")
        path_row.grid_columnconfigure(0, weight=1)

        self.llama_path_entry = ctk.CTkEntry(
            path_row,
            placeholder_text="llama-server (默认从 PATH 查找)",
            height=34, fg_color=COLORS["surface2"],
            border_color=COLORS["border"], text_color=COLORS["text"],
            font=ctk.CTkFont(size=12),
        )
        self.llama_path_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        if self.llama_server_path:
            self.llama_path_entry.insert(0, self.llama_server_path)
        self.llama_path_entry.bind("<KeyRelease>", lambda e: self._on_value_change())

        ctk.CTkButton(
            path_row, text="浏览", width=64, height=34,
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
            text_color="#000000", font=ctk.CTkFont(size=13, weight="bold"),
            command=self._browse_llama_server,
        ).grid(row=0, column=1)

        btn_frame = ctk.CTkFrame(inner, fg_color="transparent")
        btn_frame.pack(side="right", padx=(16, 0))

        self.start_btn = ctk.CTkButton(
            btn_frame, text=">> 启动服务", width=140, height=42,
            fg_color=COLORS["accent"], hover_color=COLORS["accent_hover"],
            text_color="#000000", font=ctk.CTkFont(size=15, weight="bold"),
            corner_radius=8, command=self._toggle_server,
        )
        self.start_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_frame, text="复制命令", width=90, height=42,
            fg_color=COLORS["border"], hover_color=COLORS["surface2"],
            font=ctk.CTkFont(size=13), corner_radius=8,
            command=self._copy_command,
        ).pack(side="left")

    # ── 事件处理 ───────────────────────────────────────────
    def _on_slider(self, key, value, label):
        p = PARAMS[key]
        self.values[key] = value
        label.configure(text=format_number(value, p["step"]))
        self._update_command_preview()

    def _on_switch(self, key, var):
        self.values[key] = var.get()
        self._update_command_preview()

    def _on_value_change(self):
        for key in ["host", "port", "ctx_size", "n_predict"]:
            if key in self.widgets:
                self.values[key] = self.widgets[key].get()
        self._update_command_preview()

    def _browse_model(self):
        init_dir = self.model_dir or str(Path.home())
        path = filedialog.askopenfilename(
            title="选择 GGUF 模型文件",
            initialdir=init_dir,
            filetypes=[("GGUF 模型", "*.gguf"), ("所有文件", "*.*")],
        )
        if path:
            self.model_entry.delete(0, "end")
            self.model_entry.insert(0, path)
            self.values["model_path"] = path
            self.model_dir = str(Path(path).parent)
            self.last_model_path = path
            self._save_settings()
            self._update_command_preview()

    def _browse_llama_server(self):
        path = filedialog.askopenfilename(
            title="选择 llama-server 可执行文件",
            initialdir=str(Path.home()),
            filetypes=[("可执行文件", "*.exe"), ("所有文件", "*.*")],
        )
        if path:
            self.llama_path_entry.delete(0, "end")
            self.llama_path_entry.insert(0, path)
            self.llama_server_path = path
            self._save_settings()
            self._update_command_preview()

    def _apply_preset(self, name):
        preset = DEFAULT_PRESETS.get(name, {})
        for key, val in preset.items():
            if key in self.widgets:
                w = self.widgets[key]
                if isinstance(w, ctk.CTkSlider):
                    w.set(val)
                    self.values[key] = val
                elif isinstance(w, ctk.CTkSwitch):
                    if val != self.values.get(key):
                        w.toggle()
                    self.values[key] = val
                elif isinstance(w, ctk.CTkEntry):
                    w.delete(0, "end")
                    w.insert(0, str(val))
                    self.values[key] = str(val)
        # 记录并保存当前预设名称
        self.last_preset_name = name
        self._save_settings()
        self._update_command_preview()

    def _save_preset(self):
        dialog = ctk.CTkInputDialog(text="输入预设名称:", title="保存预设")
        name = dialog.get_input()
        if not name:
            return

        current = {}
        for key, p in PARAMS.items():
            if key == "model_path":
                continue
            current[key] = self.values.get(key, p["default"])

        DEFAULT_PRESETS[name] = current
        self.preset_menu.configure(values=list(DEFAULT_PRESETS.keys()))

        # 切换到新保存的预设
        self.preset_var.set(name)
        self.last_preset_name = name
        self._save_settings()

        path = get_presets_path()
        try:
            existing = {}
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
            existing[name] = current
            path.write_text(
                json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            console_log(f"预设 [{name}] 已保存")
        except Exception as e:
            messagebox.showerror("错误", f"保存预设失败: {e}")

    def _delete_preset(self):
        name = self.preset_var.get()

        if name in BUILTIN_PRESET_NAMES:
            messagebox.showinfo("提示", f"[{name}] 是内置预设，无法删除")
            return

        if not messagebox.askyesno("确认删除", f"确定要删除预设 [{name}] 吗？"):
            return

        if name in DEFAULT_PRESETS:
            del DEFAULT_PRESETS[name]

        all_names = list(DEFAULT_PRESETS.keys())
        self.preset_menu.configure(values=all_names)

        # 切换到第一个预设
        new_name = all_names[0]
        self.preset_var.set(new_name)
        self.last_preset_name = new_name
        self._save_settings()
        self._apply_preset(new_name)

        path = get_presets_path()
        try:
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                if name in existing:
                    del existing[name]
                path.write_text(
                    json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            console_log(f"预设 [{name}] 已删除")
        except Exception as e:
            messagebox.showerror("错误", f"删除预设失败: {e}")

    # ── 命令构建 ───────────────────────────────────────────
    def _build_command(self):
        llama_path = self.llama_path_entry.get().strip() or "llama-server"
        model = self.values.get("model_path", "").strip()

        if not model:
            return None, "请选择模型文件"

        cmd = [llama_path, "-m", model]

        for key, p in PARAMS.items():
            if key == "model_path":
                continue
            val = self.values.get(key, p["default"])

            if p["type"] == "slider":
                if val != p["default"]:
                    if isinstance(val, float):
                        cmd.extend([p["flag"], format_number(val, p["step"])])
                    else:
                        cmd.extend([p["flag"], str(int(val))])

            elif p["type"] == "entry":
                str_val = str(val).strip()
                str_default = str(p["default"]).strip()
                if str_val and str_val != str_default:
                    cmd.extend([p["flag"], str_val])

            elif p["type"] == "switch":
                if val and val != p["default"]:
                    cmd.append(p["flag"])
                elif not val and p["default"] is True:
                    if key == "mmap":
                        cmd.append("--no-mmap")

        return cmd, None

    def _update_command_preview(self):
        cmd, err = self._build_command()
        self.cmd_text.configure(state="normal")
        self.cmd_text.delete("1.0", "end")
        if err:
            self.cmd_text.insert("1.0", f"[!] {err}")
        else:
            self.cmd_text.insert("1.0", " \\\n  ".join(cmd))
        self.cmd_text.configure(state="disabled")

    def _copy_command(self):
        cmd, err = self._build_command()
        if err:
            messagebox.showwarning("提示", err)
            return
        self.clipboard_clear()
        self.clipboard_append(" ".join(cmd))
        messagebox.showinfo("已复制", "命令已复制到剪贴板")

    # ── 服务器控制 ─────────────────────────────────────────
    def _toggle_server(self):
        if self.server_running:
            self._stop_server()
        else:
            self._start_server()

    def _start_server(self):
        cmd, err = self._build_command()
        if err:
            messagebox.showwarning("提示", err)
            return

        console_log("启动服务...")
        console_log(f"命令: {' '.join(cmd)}")
        console_log("-" * 60)

        try:
            self.llama_process = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
        except FileNotFoundError:
            console_log("[错误] 找不到 llama-server，请检查路径")
            return
        except Exception as e:
            console_log(f"[错误] 启动失败: {e}")
            return

        self.server_running = True
        self.start_btn.configure(text="[] 停止服务", fg_color=COLORS["red"])
        threading.Thread(target=self._read_output, daemon=True).start()

    def _stop_server(self):
        if self.llama_process:
            self.llama_process.terminate()
            try:
                self.llama_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.llama_process.kill()
            self.llama_process = None

        self.server_running = False
        self.start_btn.configure(text=">> 启动服务", fg_color=COLORS["accent"])
        console_log("服务已停止")

    def _read_output(self):
        try:
            for line in self.llama_process.stdout:
                line = line.rstrip()
                if line:
                    console_log(line)
        except Exception:
            pass
        finally:
            if self.server_running:
                self.after(0, self._on_server_exit)

    def _on_server_exit(self):
        self.server_running = False
        self.llama_process = None
        self.start_btn.configure(text=">> 启动服务", fg_color=COLORS["accent"])
        console_log("进程已退出")

    def _on_close(self):
        if self.server_running:
            if messagebox.askyesno("确认", "服务正在运行，确定要退出吗？"):
                self._stop_server()
                self.destroy()
        else:
            self.destroy()


if __name__ == "__main__":
    app = LlamaLauncher()
    app.mainloop()
