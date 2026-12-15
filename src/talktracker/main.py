"""Desktop GUI for TalkTracker's local sequential audio pipeline."""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import sys
import time
import tkinter as tk
from queue import Empty, Queue
from threading import Event, Thread
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from tkinter import filedialog, messagebox, ttk

from .core.llm_client import LocalLLMError, LocalLLMHTTPError, LocalLLMModel, LocalLLMResponseError
from .core.refinement import (
    AIRefinementRequest,
    AIRefinementResult,
    ResultSelection,
    SpeakerGuide,
    merge_ai_refinement_results,
    render_refined_conversation,
    render_result_documents,
    render_result_summary,
)
from .core.workflow import AIRefinementBusyError, AIRefinementManager, LocalLLMConnectionManager
from .core.models import (
    WHISPER_PROFILES,
    WhisperProfile,
    cuda_available,
    get_cuda_runtime_status,
    get_whisper_profile,
    get_whisper_runtime,
    missing_whisper_runtime_files,
)

if TYPE_CHECKING:
    from .core import AnalysisResult


WINDOW_TITLE = "TalkTracker"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")
USES_NATIVE_NEMOTRON = IS_MACOS or IS_LINUX
SETUP_PLATFORM_NAME = "Windows" if IS_WINDOWS else "macOS" if IS_MACOS else "Linux" if IS_LINUX else sys.platform
SETUP_SCRIPT_PLATFORM = "windows" if IS_WINDOWS else "macos" if IS_MACOS else "linux" if IS_LINUX else None
SETUP_SCRIPT_DIRECTORY = PROJECT_ROOT / "scripts" / (SETUP_SCRIPT_PLATFORM or "unsupported")
DOWNLOAD_SCRIPT = SETUP_SCRIPT_DIRECTORY / ("Download-Models.ps1" if IS_WINDOWS else "Download-Models.sh")
PREPARE_WHISPER_SCRIPT = SETUP_SCRIPT_DIRECTORY / (
    "Prepare-FasterWhisper.ps1" if IS_WINDOWS else "Prepare-FasterWhisper.sh"
)
INSTALL_SCRIPT = SETUP_SCRIPT_DIRECTORY / ("Install-Dependencies.ps1" if IS_WINDOWS else "Install-Dependencies.sh")
HUGGING_FACE_CLI = PROJECT_ROOT / ".venv" / ("Scripts/hf.exe" if IS_WINDOWS else "bin/hf")
NEMO_SPEECH_CLI = PROJECT_ROOT / ".tools" / "nemo-speech" / "bin" / "nemo-speech"
MACOS_NEMOTRON_GGUF = "Nemotron-3-Diarization.q8_0.gguf"
SUPPORTED_FILE_TYPES = [
    ("지원되는 음성 파일", "*.m4a *.mp3 *.wav *.flac *.aac *.ogg"),
    ("모든 파일", "*.*"),
]


def _llm_operation_error_message(operation: str, error: LocalLLMError) -> str:
    """Turn a safe client error into a concrete next step for the GUI."""

    operation_label = "모델 목록을 불러오지 못했습니다" if operation == "models" else "연결을 확인하지 못했습니다"
    if isinstance(error, LocalLLMHTTPError):
        if error.status_code in {401, 403}:
            return (
                f"{operation_label}: API 키가 거부되었습니다. "
                "API 키 표시를 눌러 공백·누락 없이 입력했는지 확인하고, 서버에서 발급한 키인지 확인해 주세요."
            )
        if error.status_code == 404:
            endpoint = "/v1/models" if operation == "models" else "/v1/chat/completions"
            return f"{operation_label}: 서버에 {endpoint} 경로가 없습니다. 서버 주소와 OpenAI 호환 API 설정을 확인해 주세요."
        if error.status_code == 429:
            return f"{operation_label}: 서버가 현재 요청을 제한하거나 처리 중입니다. 잠시 후 다시 시도해 주세요."
        if error.status_code >= 500:
            return f"{operation_label}: 서버 내부 오류(HTTP {error.status_code})입니다. 서버 로그와 모델 로드 상태를 확인해 주세요."
    if isinstance(error, LocalLLMResponseError) and operation == "models":
        return (
            "모델 목록 응답을 읽지 못했습니다. 이 서버가 OpenAI 호환 /v1/models 형식을 제공하는지 확인하세요. "
            "모델 ID를 알고 있다면 직접 입력한 뒤 연결 확인을 할 수 있습니다."
        )
    return f"{operation_label}: {error}"


def _unexpected_llm_operation_error_message(operation: str, error: Exception) -> str:
    """Expose a non-sensitive diagnostic code when an unexpected failure occurs."""

    operation_label = "모델 목록을 불러오는 중" if operation == "models" else "연결을 확인하는 중"
    return (
        f"{operation_label} 앱에서 처리하지 못한 오류가 발생했습니다 (오류 코드: {type(error).__name__}). "
        "서버 주소와 API 키를 다시 확인한 뒤 재시도하세요. 계속되면 이 오류 코드를 알려 주세요."
    )


class TalkTrackerApp(tk.Tk):
    """Small native desktop shell used to verify the primary UI flow."""

    NAVY = "#102F38"
    TEAL = "#147D7E"
    TEAL_DARK = "#0B6263"
    MINT = "#E2F4EE"
    PAPER = "#FFFFFF"
    GROUND = "#F4F7F6"
    LINE = "#DCE7E5"
    INK = "#1E3038"
    MUTED = "#65757B"
    SUCCESS = "#28745E"
    ORANGE = "#E6A761"
    PURPLE = "#958FDD"

    def __init__(self) -> None:
        super().__init__()
        self.title(WINDOW_TITLE)
        self.geometry("1180x780")
        self.minsize(980, 680)
        self.configure(bg=self.GROUND)

        self.audio_path: Path | None = None
        self.analysis_ready = False
        self.analysis_running = False
        self.current_result: AnalysisResult | None = None
        self.preview_speaker_segments: list[Any] = []
        self.preview_duration = 0.0
        self.analysis_events: Queue[tuple[str, Any]] = Queue()
        self.cancel_event = Event()
        self.missing_models: list[str] = []
        self.nemotron_runtime_missing = False
        self.model_setup_in_progress = False
        self.model_setup_events: Queue[tuple[str, Any]] = Queue()
        self.model_setup_process: subprocess.Popen[str] | None = None
        self.model_setup_progress_dialog: tk.Toplevel | None = None
        self.model_setup_stage = tk.StringVar()
        self.model_setup_log: tk.Text | None = None
        self.model_setup_progress: ttk.Progressbar | None = None
        self.llm_connection_manager = LocalLLMConnectionManager()
        self.ai_refinement_manager = AIRefinementManager(self.llm_connection_manager)
        self.ai_refinement_result: AIRefinementResult | None = None
        self.ai_refinement_running = False
        self.llm_connection_events: Queue[tuple[str, Any]] = Queue()
        self.llm_connection_operation_active = False
        self.llm_connection_dialog: tk.Toplevel | None = None
        self.whisper_profile_key = tk.StringVar(value="turbo")

        self.file_name = tk.StringVar(value="아직 선택한 파일이 없습니다")
        self.file_detail = tk.StringVar(value="M4A, MP3, WAV, FLAC, AAC, OGG 파일을 선택할 수 있습니다.")
        self.status_text = tk.StringVar(value="파일을 선택하면 동작 확인을 시작할 수 있습니다.")
        self.elapsed_text = tk.StringVar(value="")
        self.progress_value = tk.DoubleVar(value=0)
        self.ai_include_refined = tk.BooleanVar(value=False)
        self.ai_include_summary = tk.BooleanVar(value=False)
        self.ai_reasoning_effort = tk.StringVar(value="기본 (서버 설정)")
        self.ai_reasoning_mode = tk.StringVar(value="일반 방식")
        self.ai_status_text = tk.StringVar(value="분석 전에도 만들 결과와 안내를 미리 선택할 수 있습니다.")
        self.ai_elapsed_text = tk.StringVar(value="")
        self.result_view_key = tk.StringVar(value="")
        self.result_view_status = tk.StringVar(value="")
        self.result_view_description = tk.StringVar(value="")
        self.save_result_hint = tk.StringVar(value="저장할 문서: 분석이 끝난 뒤 표시됩니다.")
        self.ai_speaker_names: dict[str, tk.StringVar] = {}
        self.ai_speaker_guides: dict[str, tk.StringVar] = {}
        self._stage_message = self.status_text.get()
        self._stage_is_animated = False
        self._analysis_started_at: float | None = None
        self._pulse_step = 0
        self._ai_stage_message = self.ai_status_text.get()
        self._ai_stage_is_animated = False
        self._ai_refinement_started_at: float | None = None
        self._ai_pulse_step = 0

        self._configure_styles()
        self._build_layout()
        self.refresh_model_status()
        self.refresh_llm_connection_status()
        self._draw_timeline(empty=True)

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Talk.Horizontal.TProgressbar",
            troughcolor="#E9F0EE",
            background=self.TEAL,
            bordercolor="#E9F0EE",
            lightcolor=self.TEAL,
            darkcolor=self.TEAL,
            thickness=8,
        )

    def _card(self, parent: tk.Misc, **kwargs: object) -> tk.Frame:
        options: dict[str, object] = {
            "bg": self.PAPER,
            "highlightbackground": self.LINE,
            "highlightthickness": 1,
            "bd": 0,
        }
        options.update(kwargs)
        return tk.Frame(parent, **options)

    def _label(self, parent: tk.Misc, text: str | None = None, **kwargs: object) -> tk.Label:
        options: dict[str, object] = {
            "bg": self.PAPER,
            "fg": self.INK,
            "font": ("Segoe UI", 10),
            "anchor": "w",
        }
        if text is not None:
            options["text"] = text
        options.update(kwargs)
        return tk.Label(parent, **options)

    def _button(
        self,
        parent: tk.Misc,
        text: str,
        command: object,
        *,
        primary: bool = False,
        width: int | None = None,
    ) -> tk.Button:
        # Native Aqua buttons ignore a custom background but retain the custom
        # foreground.  A white primary label consequently becomes invisible on
        # macOS, so use a dark label with a light teal fill there.
        macos_primary = IS_MACOS and primary
        background = "#DDF1EC" if macos_primary else self.TEAL if primary else self.PAPER
        foreground = self.TEAL_DARK if macos_primary else self.PAPER if primary else self.NAVY
        border = self.TEAL if primary else "#C9DAD7"
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=background,
            fg=foreground,
            activebackground="#CBE7E0" if macos_primary else self.TEAL_DARK if primary else "#EDF5F3",
            activeforeground=self.NAVY if macos_primary else self.PAPER if primary else self.NAVY,
            disabledforeground="#526D68",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=border,
            padx=16,
            pady=10,
            cursor="hand2",
            width=width,
        )

    def _build_layout(self) -> None:
        viewport = tk.Frame(self, bg=self.GROUND)
        viewport.pack(fill="both", expand=True)
        viewport.grid_columnconfigure(0, weight=1)
        viewport.grid_rowconfigure(0, weight=1)

        self.content_canvas = tk.Canvas(viewport, bg=self.GROUND, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(viewport, orient="vertical", command=self.content_canvas.yview)
        self.content_canvas.configure(yscrollcommand=scrollbar.set)
        self.content_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        outer = tk.Frame(self.content_canvas, bg=self.GROUND, padx=26, pady=18)
        self.content_window = self.content_canvas.create_window((0, 0), window=outer, anchor="nw")
        outer.bind("<Configure>", self._update_scroll_region)
        self.content_canvas.bind("<Configure>", self._resize_content)
        self.bind_all("<MouseWheel>", self._scroll_content, add="+")

        outer.grid_columnconfigure(0, weight=1)

        self._build_header(outer)
        self._build_hero(outer)
        self._build_input_area(outer)
        self._build_result_area(outer)

    def _update_scroll_region(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        self.content_canvas.configure(scrollregion=self.content_canvas.bbox("all"))

    def _resize_content(self, event: tk.Event[tk.Misc]) -> None:
        self.content_canvas.itemconfigure(self.content_window, width=event.width)

    def _scroll_content(self, event: tk.Event[tk.Misc]) -> None:
        if event.delta:
            self.content_canvas.yview_scroll(int(-event.delta / 120), "units")

    def _center_dialog_over_app(self, dialog: tk.Toplevel, width: int, height: int) -> None:
        """Open a helper window over TalkTracker, even on a multi-monitor desktop."""
        self.update_idletasks()
        x = self.winfo_rootx() + max(0, (self.winfo_width() - width) // 2)
        y = self.winfo_rooty() + max(0, (self.winfo_height() - height) // 2)
        dialog.geometry(f"{width}x{height}+{x}+{y}")

    def _build_header(self, parent: tk.Misc) -> None:
        header = tk.Frame(parent, bg=self.GROUND)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.grid_columnconfigure(0, weight=1)

        brand = tk.Frame(header, bg=self.GROUND)
        brand.grid(row=0, column=0, sticky="w")
        tk.Label(
            brand,
            text="◔",
            bg=self.TEAL,
            fg=self.PAPER,
            font=("Segoe UI Symbol", 16, "bold"),
            width=2,
            height=1,
        ).pack(side="left", padx=(0, 9))
        tk.Label(
            brand,
            text="TalkTracker",
            bg=self.GROUND,
            fg=self.NAVY,
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")

        status_actions = tk.Frame(header, bg=self.GROUND)
        status_actions.grid(row=0, column=1, sticky="e")

        self.llm_status_button = tk.Button(
            status_actions,
            text="●  로컬 AI 연결 필요",
            command=self.open_llm_connection_manager,
            bg="#FFF1E4",
            fg="#99601C",
            font=("Segoe UI", 9, "bold"),
            padx=11,
            pady=6,
            relief="flat",
            bd=0,
            cursor="hand2",
            activebackground="#FFE5CA",
            activeforeground="#99601C",
        )
        self.llm_status_button.pack(side="left", padx=(0, 8))

        self.model_status_button = tk.Button(
            status_actions,
            text="●  로컬 모델 확인 중",
            command=self.open_model_manager,
            bg="#E8F6F0",
            fg=self.SUCCESS,
            font=("Segoe UI", 9, "bold"),
            padx=11,
            pady=6,
            relief="flat",
            bd=0,
            cursor="hand2",
            activebackground="#DDF1E8",
            activeforeground=self.SUCCESS,
        )
        self.model_status_button.pack(side="left")

    @property
    def selected_whisper_profile(self) -> WhisperProfile:
        return get_whisper_profile(self.whisper_profile_key.get())

    def _whisper_model_label(self) -> str:
        profile = self.selected_whisper_profile
        runtime = get_whisper_runtime(profile)
        runtime_label = runtime.label if runtime else "CUDA GPU 필요"
        return f"{profile.short_label} Whisper 전사 · {runtime_label}"

    def _model_locations(self) -> dict[str, tuple[Path, str]]:
        profile = self.selected_whisper_profile
        runtime = get_whisper_runtime(profile)
        runtime_folder = runtime.folder if runtime else profile.cuda_runtime_folder
        return {
            self._whisper_model_label(): (PROJECT_ROOT / "models" / runtime_folder, "model.bin"),
            "Nemotron 화자 분리": (
                PROJECT_ROOT / "models" / "nemotron-3-diarization",
                MACOS_NEMOTRON_GGUF if USES_NATIVE_NEMOTRON else "model.safetensors",
            ),
        }

    @staticmethod
    def _native_nemotron_runtime_available() -> bool:
        """The platform setup script keeps the native runtime in this project."""

        return bool(USES_NATIVE_NEMOTRON and (NEMO_SPEECH_CLI.is_file() or shutil.which("nemo-speech")))

    @staticmethod
    def _gpu_available() -> bool:
        return cuda_available()

    def refresh_model_status(self) -> None:
        """Reflect whether the selected local transcription profile is ready to load."""
        profile = self.selected_whisper_profile
        whisper_label = self._whisper_model_label()
        self.missing_models = [
            label
            for label, (location, weight_file) in self._model_locations().items()
            if (
                bool(missing_whisper_runtime_files(location, profile))
                if label == whisper_label
                else not (location / weight_file).is_file()
            )
        ]
        self.nemotron_runtime_missing = USES_NATIVE_NEMOTRON and not self._native_nemotron_runtime_available()
        connection_count = len(self.missing_models) + int(self.nemotron_runtime_missing)
        if connection_count:
            self.model_status_button.configure(
                text=f"●  모델 연결 필요 ({connection_count})",
                bg="#FFF1E4",
                fg="#99601C",
                activebackground="#FFE5CA",
                activeforeground="#99601C",
            )
            return

        self.model_status_button.configure(
            text="●  로컬 모델 연결됨",
            bg="#E8F6F0",
            fg=self.SUCCESS,
            activebackground="#DDF1E8",
            activeforeground=self.SUCCESS,
        )

    def refresh_llm_connection_status(self) -> None:
        """Reflect the non-secret local LLM state without probing the server."""

        state = self.llm_connection_manager.snapshot()
        if state.connected:
            self.llm_status_button.configure(
                text=f"●  로컬 AI 연결됨 · {state.settings.model}",
                bg="#E8F6F0",
                fg=self.SUCCESS,
                activebackground="#DDF1E8",
                activeforeground=self.SUCCESS,
            )
            return
        if state.settings.is_configured:
            self.llm_status_button.configure(
                text=f"●  로컬 AI 확인 필요 · {state.settings.model}",
                bg="#FFF1E4",
                fg="#99601C",
                activebackground="#FFE5CA",
                activeforeground="#99601C",
            )
            return
        self.llm_status_button.configure(
            text="●  로컬 AI 연결 필요",
            bg="#F0F3F3",
            fg=self.MUTED,
            activebackground="#E3EBE9",
            activeforeground=self.MUTED,
        )

    def open_llm_connection_manager(self) -> None:
        """Configure and verify a loopback OpenAI-compatible local LLM server."""

        existing = self.llm_connection_dialog
        if existing is not None and existing.winfo_exists():
            existing.deiconify()
            existing.lift()
            existing.focus_force()
            return

        saved = self.llm_connection_manager.snapshot().settings
        dialog = tk.Toplevel(self)
        self.llm_connection_dialog = dialog
        dialog.title("로컬 AI 연결")
        dialog.resizable(False, False)
        dialog.configure(bg=self.GROUND)
        dialog.transient(self)
        self._center_dialog_over_app(dialog, 610, 600)

        url_value = tk.StringVar(value=saved.base_url or "http://127.0.0.1:8000")
        api_key_value = tk.StringVar()
        model_value = tk.StringVar(value=saved.model)
        status_value = tk.StringVar(
            value=(
                "같은 PC 또는 신뢰하는 사설망에서 실행 중인 OpenAI 호환 LLM 서버에 연결합니다."
                if not saved.is_configured
                else "저장된 주소와 모델을 불러왔습니다. 연결 확인을 눌러 현재 상태를 점검하세요."
            )
        )

        header = tk.Frame(dialog, bg=self.GROUND)
        header.pack(fill="x", padx=24, pady=(22, 10))
        tk.Label(header, text="로컬 AI 연결", bg=self.GROUND, fg=self.NAVY, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(
            header,
            text=(
                "같은 PC 또는 신뢰하는 사설망에서 실행 중인 OpenAI 호환 LLM 서버에 연결합니다. "
                "AI 정리 기능을 사용할 때 전사문은 선택한 서버로 전달됩니다. API 키는 이번 실행 중에만 사용합니다."
            ),
            bg=self.GROUND,
            fg=self.MUTED,
            font=("Segoe UI", 9),
            justify="left",
            wraplength=555,
        ).pack(anchor="w", pady=(5, 0))

        form = self._card(dialog)
        form.pack(fill="x", padx=24, pady=(0, 12))
        form.grid_columnconfigure(1, weight=1)

        focus_value = tk.StringVar(value="현재 입력 위치: 서버 주소 · Tab 키로 다음 항목으로 이동할 수 있습니다.")

        def show_focus(label: str) -> None:
            focus_value.set(f"현재 입력 위치: {label} · Tab 키로 다음 항목으로 이동할 수 있습니다.")

        def add_entry_field(parent: tk.Misc, variable: tk.StringVar, label: str) -> tk.Entry:
            """Create a native text entry with a high-contrast insertion cursor."""

            entry = tk.Entry(
                parent,
                textvariable=variable,
                width=55,
                bg=self.PAPER,
                fg=self.INK,
                insertbackground=self.TEAL_DARK,
                insertwidth=3,
                selectbackground="#BFE5DB",
                selectforeground=self.INK,
                relief="solid",
                bd=1,
                highlightthickness=2,
                highlightbackground="#B8CCC7",
                highlightcolor=self.TEAL,
                font=("Segoe UI", 10),
            )
            entry.bind("<FocusIn>", lambda _event: show_focus(label), add="+")
            return entry

        def add_selectable_entry(
            row: int,
            label: str,
            variable: tk.StringVar,
            options: Callable[[], tuple[str, ...] | list[str]],
        ) -> tuple[tk.Entry, tk.Button]:
            tk.Label(form, text=label, bg=self.PAPER, fg=self.INK, font=("Segoe UI", 9, "bold")).grid(
                row=row, column=0, sticky="w", padx=(16, 12), pady=8
            )
            area = tk.Frame(form, bg=self.PAPER)
            area.grid(row=row, column=1, sticky="ew", padx=(0, 16), pady=8)
            area.grid_columnconfigure(0, weight=1)
            entry = add_entry_field(area, variable, label)
            entry.grid(row=0, column=0, sticky="ew")

            def show_options() -> None:
                menu = tk.Menu(dialog, tearoff=False, font=("Segoe UI", 10))
                values = tuple(options())
                if values:
                    for value in values:
                        menu.add_command(label=value, command=lambda selected=value: (variable.set(selected), entry.focus_set()))
                else:
                    menu.add_command(label="선택할 항목이 없습니다", state="disabled")
                try:
                    menu.tk_popup(button.winfo_rootx(), button.winfo_rooty() + button.winfo_height())
                finally:
                    menu.grab_release()

            button = tk.Button(
                area,
                text="▼",
                command=show_options,
                bg="#EDF5F3",
                fg=self.TEAL_DARK,
                activebackground="#DDF1EC",
                activeforeground=self.TEAL_DARK,
                font=("Segoe UI", 8, "bold"),
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground="#B8CCC7",
                padx=8,
                pady=5,
                cursor="hand2",
            )
            button.grid(row=0, column=1, sticky="ns", padx=(5, 0))
            return entry, button

        url_entry, url_options_button = add_selectable_entry(
            0,
            "서버 주소 (최근 성공 목록)",
            url_value,
            lambda: self.llm_connection_manager.snapshot().settings.recent_base_urls,
        )

        tk.Label(form, text="API 키 (선택)", bg=self.PAPER, fg=self.INK, font=("Segoe UI", 9, "bold")).grid(
            row=1, column=0, sticky="w", padx=(16, 12), pady=8
        )
        api_key_area = tk.Frame(form, bg=self.PAPER)
        api_key_area.grid(row=1, column=1, sticky="ew", padx=(0, 16), pady=8)
        api_key_area.grid_columnconfigure(0, weight=1)
        api_key_entry = add_entry_field(api_key_area, api_key_value, "API 키")
        api_key_entry.configure(show="•")
        api_key_entry.grid(row=0, column=0, sticky="ew")
        api_key_entry.bind("<FocusIn>", lambda _event: show_focus("API 키"), add="+")
        api_key_length = tk.StringVar(value="0자")
        tk.Label(api_key_area, textvariable=api_key_length, bg=self.PAPER, fg=self.MUTED, font=("Segoe UI", 8), width=5).grid(
            row=0, column=1, padx=(7, 5)
        )
        api_key_visible = tk.BooleanVar(value=False)

        def toggle_api_key_visibility() -> None:
            visible = not api_key_visible.get()
            api_key_visible.set(visible)
            api_key_entry.configure(show="" if visible else "•")
            api_key_toggle.configure(text="숨기기" if visible else "표시")
            show_focus("API 키")
            api_key_entry.focus_set()

        api_key_toggle = tk.Button(
            api_key_area,
            text="표시",
            command=toggle_api_key_visibility,
            bg="#EDF5F3",
            fg=self.TEAL_DARK,
            activebackground="#DDF1EC",
            activeforeground=self.TEAL_DARK,
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground="#B8CCC7",
            padx=9,
            pady=4,
            cursor="hand2",
        )
        api_key_toggle.grid(row=0, column=2, sticky="e")
        api_key_value.trace_add("write", lambda *_args: api_key_length.set(f"{len(api_key_value.get())}자"))
        model_options: list[str] = []
        model_entry, model_options_button = add_selectable_entry(2, "모델", model_value, lambda: model_options)
        tk.Label(
            form,
            text="모델 목록을 제공하지 않는 서버는 모델 ID를 직접 입력할 수 있습니다.",
            bg=self.PAPER,
            fg=self.MUTED,
            font=("Segoe UI", 8),
        ).grid(row=3, column=1, sticky="w", padx=(0, 16), pady=(0, 12))
        tk.Label(
            form,
            textvariable=focus_value,
            bg=self.PAPER,
            fg=self.TEAL_DARK,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).grid(row=4, column=1, sticky="w", padx=(0, 16), pady=(0, 12))

        status_label = tk.Label(
            dialog,
            textvariable=status_value,
            bg="#E8F6F0",
            fg=self.TEAL_DARK,
            font=("Segoe UI", 9),
            justify="left",
            anchor="w",
            padx=14,
            pady=10,
            wraplength=555,
        )
        status_label.pack(fill="x", padx=24, pady=(0, 12))

        actions = tk.Frame(dialog, bg=self.GROUND)
        actions.pack(fill="x", padx=24, pady=(0, 22))
        actions.grid_columnconfigure(0, weight=1)
        buttons = tk.Frame(actions, bg=self.GROUND)
        buttons.grid(row=0, column=1, sticky="e")

        load_button = self._button(buttons, "모델 불러오기", lambda: None, width=13)
        load_button.pack(side="left", padx=(0, 8))
        test_button = self._button(buttons, "연결 확인", lambda: None, primary=True, width=11)
        test_button.pack(side="left", padx=(0, 8))
        self._button(buttons, "닫기", dialog.destroy, width=8).pack(side="left")

        def set_busy(value: bool) -> None:
            state = "disabled" if value else "normal"
            load_button.configure(state=state)
            test_button.configure(state=state)
            url_entry.configure(state=state)
            url_options_button.configure(state=state)
            api_key_entry.configure(state=state)
            api_key_toggle.configure(state=state)
            model_entry.configure(state=state)
            model_options_button.configure(state=state)

        def start_operation(operation: str) -> None:
            if self.llm_connection_operation_active:
                return
            base_url = url_value.get()
            api_key = api_key_value.get()
            model = model_value.get().strip()
            if operation == "test" and not model:
                status_value.set("연결을 확인할 모델 ID를 선택하거나 직접 입력해 주세요.")
                status_label.configure(bg="#FFF1E4", fg="#99601C")
                return
            self.llm_connection_operation_active = True
            set_busy(True)
            status_value.set("모델 목록을 읽고 있습니다…" if operation == "models" else "선택한 모델에 짧은 연결 요청을 보내고 있습니다…")
            status_label.configure(bg="#E8F6F0", fg=self.TEAL_DARK)

            def worker() -> None:
                try:
                    if operation == "models":
                        self.llm_connection_events.put(("models", dialog, self.llm_connection_manager.list_models(base_url, api_key)))
                    else:
                        self.llm_connection_events.put(
                            ("verified", dialog, self.llm_connection_manager.verify(base_url, api_key, model))
                        )
                except LocalLLMError as error:
                    self.llm_connection_events.put(("error", dialog, _llm_operation_error_message(operation, error)))
                except Exception as error:
                    self.llm_connection_events.put(("error", dialog, _unexpected_llm_operation_error_message(operation, error)))

            Thread(target=worker, name="talktracker-local-llm-check", daemon=True).start()
            self.after(80, poll_events)

        def poll_events() -> None:
            processed = False
            while True:
                try:
                    event, target_dialog, payload = self.llm_connection_events.get_nowait()
                except Empty:
                    break
                processed = True
                self.llm_connection_operation_active = False
                if target_dialog.winfo_exists():
                    set_busy(False)
                    if event == "models":
                        models = payload
                        assert isinstance(models, list)
                        model_ids = [item.id for item in models if isinstance(item, LocalLLMModel)]
                        model_options[:] = model_ids
                        if model_ids and model_value.get().strip() not in model_ids:
                            model_value.set(model_ids[0])
                        status_value.set(
                            f"모델 {len(model_ids)}개를 불러왔습니다. 사용할 모델을 고른 뒤 연결 확인을 눌러 주세요."
                            if model_ids
                            else "서버가 모델 목록을 비워서 반환했습니다. 모델 ID를 직접 입력한 뒤 연결 확인을 눌러 주세요."
                        )
                        status_label.configure(bg="#E8F6F0", fg=self.TEAL_DARK)
                    elif event == "verified":
                        preview = getattr(payload, "response_preview", "")
                        suffix = f" 응답: {preview}" if preview else ""
                        status_value.set(
                            f"연결되었습니다. 선택한 모델이 짧은 요청을 처리했습니다. "
                            f"결과 만들기에서 이번 요청의 추론 강도를 선택할 수 있습니다.{suffix}"
                        )
                        status_label.configure(bg="#E8F6F0", fg=self.SUCCESS)
                        self.refresh_llm_connection_status()
                    else:
                        self.llm_connection_manager.mark_disconnected()
                        status_value.set(str(payload))
                        status_label.configure(bg="#FFF1E4", fg="#99601C")
                        self.refresh_llm_connection_status()
            if self.llm_connection_operation_active:
                self.after(80, poll_events)
            elif processed:
                self.update_idletasks()

        load_button.configure(command=lambda: start_operation("models"))
        test_button.configure(command=lambda: start_operation("test"))
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.after_idle(url_entry.focus_set)

    def open_model_manager(self) -> None:
        """Show local model state and offer the existing setup scripts."""
        self.refresh_model_status()
        dialog = tk.Toplevel(self)
        dialog.title("로컬 모델 관리")
        dialog.resizable(False, False)
        dialog.configure(bg=self.GROUND)
        dialog.transient(self)
        self._center_dialog_over_app(dialog, 500, 390)

        header = tk.Frame(dialog, bg=self.GROUND)
        header.pack(fill="x", padx=24, pady=(22, 10))
        tk.Label(header, text="로컬 모델 관리", bg=self.GROUND, fg=self.NAVY, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        explanation = (
            "TalkTracker는 프로젝트 안의 models 폴더에서만 모델을 찾습니다.\n"
            f"모델이 없으면 아래 버튼으로 {SETUP_PLATFORM_NAME} 다운로드 스크립트를 실행할 수 있습니다."
        )
        tk.Label(header, text=explanation, bg=self.GROUND, fg=self.MUTED, font=("Segoe UI", 9), justify="left").pack(anchor="w", pady=(5, 0))

        state_card = self._card(dialog, padx=16, pady=11)
        state_card.pack(fill="x", padx=24, pady=(0, 13))
        source_model_ready = (PROJECT_ROOT / "models" / self.selected_whisper_profile.source_folder / "model.safetensors").is_file()
        whisper_label = self._whisper_model_label()
        for label, (location, weight_file) in self._model_locations().items():
            nemotron_runtime_needed = label == "Nemotron 화자 분리" and self.nemotron_runtime_missing
            ready = label not in self.missing_models and not nemotron_runtime_needed
            row = tk.Frame(state_card, bg=self.PAPER)
            row.pack(fill="x", pady=5)
            symbol = "●" if ready else "!"
            color = self.SUCCESS if ready else "#A8631A"
            if ready:
                description = "준비됨"
            elif nemotron_runtime_needed:
                description = "실행기 설치 필요"
            elif label == whisper_label and source_model_ready:
                description = "실행용 변환 필요"
            else:
                description = "다운로드 필요"
            tk.Label(row, text=symbol, bg=self.PAPER, fg=color, font=("Segoe UI", 10, "bold"), width=2).pack(side="left")
            tk.Label(row, text=label, bg=self.PAPER, fg=self.NAVY, font=("Segoe UI", 10, "bold"), anchor="w").pack(side="left")
            tk.Label(row, text=description, bg=self.PAPER, fg=color, font=("Segoe UI", 9, "bold"), anchor="e").pack(side="right")

        info = tk.Label(
            dialog,
            text=f"저장 위치: {PROJECT_ROOT / 'models'}",
            bg=self.GROUND,
            fg=self.MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        )
        info.pack(fill="x", padx=24)

        actions = tk.Frame(dialog, bg=self.GROUND)
        actions.pack(fill="x", padx=24, pady=(18, 24))
        self._button(actions, "상태 새로고침", lambda: self._reload_model_manager(dialog), width=12).pack(side="left")

        if self.missing_models or self.nemotron_runtime_missing:
            profile = self.selected_whisper_profile
            cuda_status = get_cuda_runtime_status()
            source_model_dir = PROJECT_ROOT / "models" / profile.source_folder
            source_models_missing = not (source_model_dir / "model.safetensors").is_file()
            nemotron_missing = "Nemotron 화자 분리" in self.missing_models
            whisper_runtime_missing = self._whisper_model_label() in self.missing_models
            if not HUGGING_FACE_CLI.is_file() or self.nemotron_runtime_missing:
                self._button(
                    actions,
                    "패키지 준비 시작",
                    lambda: self.start_package_install(dialog),
                    primary=True,
                ).pack(side="right")
            elif profile.requires_gpu and not cuda_status.available:
                tk.Label(
                    actions,
                    text=f"Large-v3는 CUDA GPU가 필요합니다.\n{cuda_status.message}",
                    bg=self.GROUND,
                    fg="#99601C",
                    font=("Segoe UI", 9, "bold"),
                    justify="right",
                ).pack(side="right")
            elif source_models_missing or nemotron_missing:
                self._button(
                    actions,
                    "모델 다운로드 시작",
                    lambda: self.start_model_download(dialog),
                    primary=True,
                ).pack(side="right")
            elif whisper_runtime_missing:
                self._button(
                    actions,
                    "선택 모델 준비",
                    lambda: self.start_whisper_prepare(dialog),
                    primary=True,
                ).pack(side="right")
        else:
            self._button(actions, "닫기", dialog.destroy, width=8).pack(side="right")

    def _reload_model_manager(self, dialog: tk.Toplevel) -> None:
        if self.model_setup_in_progress:
            messagebox.showinfo(
                WINDOW_TITLE,
                "모델 준비가 진행 중입니다.\n진행 창에서 완료 또는 실패 상태를 확인해 주세요.",
            )
            return
        dialog.destroy()
        self.refresh_model_status()
        self.open_model_manager()

    def _start_setup_script(
        self,
        script: Path,
        description: str,
        arguments: list[str] | None = None,
        manager_dialog: tk.Toplevel | None = None,
    ) -> bool:
        if self.model_setup_in_progress:
            messagebox.showinfo(WINDOW_TITLE, "모델 준비 작업이 이미 실행 중입니다.\n완료된 뒤 ‘상태 새로고침’을 눌러 주세요.")
            return False
        if not script.is_file():
            messagebox.showerror(WINDOW_TITLE, f"실행 스크립트를 찾지 못했습니다.\n\n{script}")
            return False
        if IS_MACOS:
            return self._start_macos_setup_script(script, description, arguments, manager_dialog)
        if IS_WINDOWS:
            command = ["powershell.exe", "-NoExit", "-ExecutionPolicy", "Bypass", "-File", str(script)]
            if arguments:
                command.extend(arguments)
        elif IS_LINUX:
            shell_command = " ".join(shlex.quote(part) for part in ["bash", str(script), *(arguments or [])])
            terminal_command = (
                f"cd {shlex.quote(str(PROJECT_ROOT))}; {shell_command}; status=$?; "
                'printf "\\nTalkTracker setup finished with exit code: %s\\n" "$status"; '
                'exec "${SHELL:-/bin/bash}" -l'
            )
            command = self._linux_terminal_command(terminal_command)
            if not command:
                messagebox.showerror(
                    WINDOW_TITLE,
                    "Linux 터미널 프로그램을 찾지 못했습니다.\n\n"
                    f"터미널에서 다음 명령을 직접 실행해 주세요.\n\n{shell_command}",
                )
                return False
        else:
            messagebox.showerror(
                WINDOW_TITLE,
                f"{SETUP_PLATFORM_NAME}에서는 아직 모델 준비 스크립트를 지원하지 않습니다.",
            )
            return False

        try:
            subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
            )
        except OSError as error:
            messagebox.showerror(WINDOW_TITLE, f"스크립트를 시작하지 못했습니다.\n\n{error}")
            return False

        # macOS streams the child process into the progress dialog, so it can
        # be tracked precisely.  Linux and Windows intentionally leave a
        # terminal open after the script finishes so the user can read its
        # result.  Its launcher process therefore cannot tell whether the
        # setup script itself has finished.  Do not leave the UI permanently
        # locked in those environments.
        self.model_setup_in_progress = False
        messagebox.showinfo(
            WINDOW_TITLE,
            f"{description} {SETUP_PLATFORM_NAME} 터미널 창을 열었습니다.\n\n"
            "별도로 열린 창에 완료 메시지가 나올 때까지 기다려 주세요.\n"
            "완료 메시지를 확인한 뒤 이 창에서 ‘상태 새로고침’을 눌러 주세요.",
        )
        return True

    def _start_macos_setup_script(
        self,
        script: Path,
        description: str,
        arguments: list[str] | None,
        manager_dialog: tk.Toplevel | None,
    ) -> bool:
        """Run macOS setup in the app so users can follow its progress."""

        command = ["bash", str(script), *(arguments or [])]
        try:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as error:
            messagebox.showerror(WINDOW_TITLE, f"스크립트를 시작하지 못했습니다.\n\n{error}")
            return False

        self.model_setup_in_progress = True
        self.model_setup_process = process
        self._show_model_setup_progress(description)
        Thread(
            target=self._read_model_setup_output,
            args=(process, manager_dialog),
            daemon=True,
        ).start()
        self.after(80, self._poll_model_setup_events)
        return True

    def _show_model_setup_progress(self, description: str) -> None:
        dialog = self.model_setup_progress_dialog
        if dialog is not None and dialog.winfo_exists():
            dialog.deiconify()
            dialog.lift()
            return

        dialog = tk.Toplevel(self)
        dialog.title("모델 준비 진행")
        dialog.resizable(False, False)
        dialog.configure(bg=self.GROUND)
        dialog.transient(self)
        self._center_dialog_over_app(dialog, 610, 470)
        dialog.protocol("WM_DELETE_WINDOW", dialog.withdraw)
        self.model_setup_progress_dialog = dialog

        header = tk.Frame(dialog, bg=self.GROUND)
        header.pack(fill="x", padx=24, pady=(22, 8))
        tk.Label(header, text="모델 준비 중", bg=self.GROUND, fg=self.NAVY, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        tk.Label(
            header,
            text=f"{description} 작업을 이 창에서 계속 확인할 수 있습니다.",
            bg=self.GROUND,
            fg=self.MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(5, 0))

        status_card = self._card(dialog, padx=14, pady=12)
        status_card.pack(fill="x", padx=24, pady=(5, 10))
        self.model_setup_stage.set("작업을 시작하고 있습니다…")
        tk.Label(
            status_card,
            textvariable=self.model_setup_stage,
            bg=self.PAPER,
            fg=self.TEAL_DARK,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
            justify="left",
            wraplength=530,
        ).pack(fill="x")
        tk.Label(
            status_card,
            text="모델 크기와 인터넷 속도에 따라 몇 분 걸릴 수 있습니다.",
            bg=self.PAPER,
            fg=self.MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        self.model_setup_progress = ttk.Progressbar(
            dialog,
            mode="indeterminate",
            style="Talk.Horizontal.TProgressbar",
        )
        self.model_setup_progress.pack(fill="x", padx=24, pady=(0, 10))
        self.model_setup_progress.start(12)

        log_frame = tk.Frame(dialog, bg=self.GROUND)
        log_frame.pack(fill="both", expand=True, padx=24)
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical")
        log = tk.Text(
            log_frame,
            height=12,
            bg="#10242B",
            fg="#D8EEE8",
            insertbackground="#D8EEE8",
            font=("Menlo", 9),
            relief="flat",
            wrap="word",
            padx=10,
            pady=8,
            yscrollcommand=scrollbar.set,
            state="disabled",
        )
        scrollbar.configure(command=log.yview)
        log.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.model_setup_log = log

        footer = tk.Frame(dialog, bg=self.GROUND)
        footer.pack(fill="x", padx=24, pady=(12, 20))
        tk.Label(
            footer,
            text="창을 닫아도 준비 작업은 계속됩니다.",
            bg=self.GROUND,
            fg=self.MUTED,
            font=("Segoe UI", 8),
        ).pack(side="left")
        self._button(footer, "백그라운드로 계속", dialog.withdraw, width=15).pack(side="right")

    @staticmethod
    def _clean_setup_output(line: str) -> str:
        """Keep streamed shell output readable in a Tk text widget."""

        return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).replace("\r", "").strip()

    @staticmethod
    def _setup_stage_from_output(line: str) -> str | None:
        lowered = line.lower()
        if any(word in lowered for word in ("downloading", "fetching", "download")):
            return "모델 파일을 내려받고 있습니다…"
        if any(word in lowered for word in ("preparing", "converting", "converter")):
            return "Whisper를 이 PC에서 실행할 형식으로 변환하고 있습니다…"
        if "already ready" in lowered:
            return "필요한 모델이 이미 준비되어 있는지 확인하고 있습니다…"
        if lowered.startswith("done.") or "setup finished" in lowered:
            return "마무리 확인을 하고 있습니다…"
        return None

    def _read_model_setup_output(self, process: subprocess.Popen[str], manager_dialog: tk.Toplevel | None) -> None:
        if process.stdout is not None:
            for output_line in process.stdout:
                self.model_setup_events.put(("output", output_line))
        self.model_setup_events.put(("finished", (process.wait(), manager_dialog)))

    def _append_model_setup_log(self, line: str) -> None:
        log = self.model_setup_log
        if log is None or not log.winfo_exists():
            return
        log.configure(state="normal")
        log.insert("end", f"{line}\n")
        # Retain enough context for troubleshooting without growing forever.
        if int(log.index("end-1c").split(".")[0]) > 450:
            log.delete("1.0", "150.0")
        log.see("end")
        log.configure(state="disabled")

    def _poll_model_setup_events(self) -> None:
        while True:
            try:
                event, payload = self.model_setup_events.get_nowait()
            except Empty:
                break
            if event == "output":
                line = self._clean_setup_output(payload)
                if line:
                    self._append_model_setup_log(line)
                    stage = self._setup_stage_from_output(line)
                    if stage:
                        self.model_setup_stage.set(stage)
            elif event == "finished":
                return_code, manager_dialog = payload
                self._finish_model_setup(return_code, manager_dialog)
                return
        if self.model_setup_in_progress:
            self.after(80, self._poll_model_setup_events)

    def _finish_model_setup(self, return_code: int, manager_dialog: tk.Toplevel | None) -> None:
        self.model_setup_in_progress = False
        self.model_setup_process = None
        self.refresh_model_status()
        ready = not self.missing_models and not self.nemotron_runtime_missing

        if self.model_setup_progress is not None and self.model_setup_progress.winfo_exists():
            self.model_setup_progress.stop()
        dialog = self.model_setup_progress_dialog
        if dialog is not None and dialog.winfo_exists():
            dialog.deiconify()
            dialog.lift()

        if return_code == 0 and ready:
            self.model_setup_stage.set("모델 준비가 완료되었습니다. 이제 분석을 시작할 수 있습니다.")
            self._append_model_setup_log("\n완료: 필요한 모델을 모두 확인했습니다.")
        elif return_code == 0:
            missing = ", ".join(self.missing_models)
            if self.nemotron_runtime_missing:
                missing = ", ".join(filter(None, (missing, "화자 분리 실행기")))
            self.model_setup_stage.set(f"스크립트는 끝났지만 아직 필요한 모델이 있습니다: {missing}")
            self._append_model_setup_log(f"\n확인 필요: {missing}")
        else:
            self.model_setup_stage.set("모델 준비를 완료하지 못했습니다. 아래 마지막 로그를 확인해 주세요.")
            self._append_model_setup_log(f"\n실패: 준비 스크립트가 종료 코드 {return_code}로 끝났습니다.")

        if manager_dialog is not None and manager_dialog.winfo_exists():
            manager_dialog.destroy()
            self.open_model_manager()

    @staticmethod
    def _linux_terminal_command(command: str) -> list[str] | None:
        """Return a command for a common Linux desktop terminal, if one is installed."""

        terminal_variants = (
            ("gnome-terminal", ["--", "bash", "-lc", command]),
            ("kgx", ["--", "bash", "-lc", command]),
            ("konsole", ["-e", "bash", "-lc", command]),
            ("xterm", ["-e", "bash", "-lc", command]),
            ("x-terminal-emulator", ["-e", "bash", "-lc", command]),
        )
        for executable, arguments in terminal_variants:
            path = shutil.which(executable)
            if path:
                return [path, *arguments]
        return None

    def start_model_download(self, dialog: tk.Toplevel) -> None:
        profile = self.selected_whisper_profile
        nemotron_weights = PROJECT_ROOT / "models" / "nemotron-3-diarization" / (
            MACOS_NEMOTRON_GGUF if USES_NATIVE_NEMOTRON else "model.safetensors"
        )
        download_message = f"{profile.label} 모델을 다운로드한 뒤, TalkTracker 실행용으로 준비합니다."
        if not nemotron_weights.is_file():
            download_message += "\nNemotron 화자 분리 모델도 함께 다운로드합니다."
        if not messagebox.askyesno(
            WINDOW_TITLE,
            f"{download_message}\n저장 공간과 인터넷 연결이 필요하며, 몇 분 정도 걸릴 수 있습니다.\n\n계속할까요?",
        ):
            return
        arguments = ["-WhisperProfile", profile.key, "-PrepareForLocalUse"] if IS_WINDOWS else [
            "--whisper-profile",
            profile.key,
            "--prepare-for-local-use",
        ]
        if nemotron_weights.is_file():
            arguments.append("-SkipDiarization" if IS_WINDOWS else "--skip-diarization")
        self._start_setup_script(
            DOWNLOAD_SCRIPT,
            "모델 다운로드 및 준비",
            arguments,
            manager_dialog=dialog,
        )

    def start_package_install(self, dialog: tk.Toplevel) -> None:
        self._start_setup_script(INSTALL_SCRIPT, "앱 패키지 준비", manager_dialog=dialog)

    def start_whisper_prepare(self, dialog: tk.Toplevel) -> None:
        profile = self.selected_whisper_profile
        if not messagebox.askyesno(
            WINDOW_TITLE,
            f"이미 내려받은 {profile.label} 모델을 이 PC의 로컬 실행용 형식으로 변환합니다.\n"
            "새 모델을 다시 다운로드하지는 않으며, 추가 저장 공간과 몇 분의 시간이 필요합니다.\n\n"
            "다음 창에서 변환 진행 상황과 로그를 확인할 수 있습니다.\n\n계속할까요?",
        ):
            return
        arguments = ["-WhisperProfile", profile.key] if IS_WINDOWS else ["--whisper-profile", profile.key]
        self._start_setup_script(
            PREPARE_WHISPER_SCRIPT,
            "선택 모델 준비",
            arguments,
            manager_dialog=dialog,
        )

    def _build_hero(self, parent: tk.Misc) -> None:
        hero = tk.Frame(parent, bg=self.NAVY, padx=32, pady=25)
        hero.grid(row=1, column=0, sticky="ew", pady=(0, 18))
        hero.grid_columnconfigure(0, weight=1)

        tk.Label(
            hero,
            text="LOCAL SPEAKER DIARIZATION",
            bg=self.NAVY,
            fg="#9EE1D3",
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            hero,
            text="대화의 흐름을 한눈에 정리하세요.",
            bg=self.NAVY,
            fg=self.PAPER,
            font=("Segoe UI", 25, "bold"),
        ).grid(row=1, column=0, sticky="w", pady=(7, 6))
        tk.Label(
            hero,
            text="음성 파일을 선택하면 TalkTracker가 화자 구간과 대화 내용을 순서대로 정리합니다.\n파일과 모델 처리는 이 PC 안에서만 이뤄집니다.",
            bg=self.NAVY,
            fg="#CAE5DF",
            font=("Segoe UI", 10),
            justify="left",
        ).grid(row=2, column=0, sticky="w")

    def _build_input_area(self, parent: tk.Misc) -> None:
        content = tk.Frame(parent, bg=self.GROUND)
        content.grid(row=2, column=0, sticky="ew", pady=(0, 20))
        content.grid_columnconfigure(0, weight=7)
        content.grid_columnconfigure(1, weight=3)

        select_card = self._card(content, padx=22, pady=20)
        select_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self._label(select_card, "새 녹음 정리", font=("Segoe UI", 14, "bold"), fg=self.NAVY).pack(anchor="w")
        self._label(
            select_card,
            "파일 하나만 선택하세요. 나머지 흐름은 TalkTracker가 안내합니다.",
            fg=self.MUTED,
        ).pack(anchor="w", pady=(4, 16))

        profile_row = tk.Frame(select_card, bg=self.PAPER)
        profile_row.pack(fill="x", pady=(0, 12))
        self._label(profile_row, "전사 품질", font=("Segoe UI", 9, "bold"), fg=self.NAVY).grid(
            row=0,
            column=0,
            sticky="w",
        )
        tk.Label(
            profile_row,
            text="용도에 맞는 품질을 바로 고르세요.",
            bg=self.PAPER,
            fg=self.MUTED,
            font=("Segoe UI", 8),
        ).grid(row=0, column=1, sticky="e")
        profile_choices = tk.Frame(profile_row, bg=self.PAPER)
        profile_choices.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        profile_choices.grid_columnconfigure(1, weight=1)
        self.whisper_profile_buttons: list[tk.Radiobutton] = []
        for index, profile in enumerate(WHISPER_PROFILES):
            button = tk.Radiobutton(
                profile_choices,
                text=profile.label,
                variable=self.whisper_profile_key,
                value=profile.key,
                command=self._on_whisper_profile_changed,
                bg=self.PAPER,
                fg=self.INK,
                activebackground=self.PAPER,
                activeforeground=self.NAVY,
                selectcolor="#DDF1EC",
                font=("Segoe UI", 9, "bold"),
                anchor="w",
                cursor="hand2",
            )
            button.grid(row=index, column=0, sticky="w", padx=(0, 12), pady=2)
            self.whisper_profile_buttons.append(button)
            self._label(
                profile_choices,
                profile.description,
                fg=self.MUTED,
                font=("Segoe UI", 8),
            ).grid(row=index, column=1, sticky="w", pady=2)
        profile_row.grid_columnconfigure(0, weight=1)

        chooser = tk.Frame(select_card, bg="#F3FAF8", highlightbackground="#A7C8C1", highlightthickness=1, padx=17, pady=15)
        chooser.pack(fill="x")
        chooser.grid_columnconfigure(0, weight=1)
        self._label(chooser, textvariable=self.file_name, bg="#F3FAF8", font=("Segoe UI", 10, "bold"), fg=self.NAVY).grid(row=0, column=0, sticky="w")
        self._label(chooser, textvariable=self.file_detail, bg="#F3FAF8", fg=self.MUTED, wraplength=440).grid(row=1, column=0, sticky="w", pady=(3, 0))
        self.choose_button = self._button(chooser, "파일 선택", self.choose_file, width=10)
        self.choose_button.grid(row=0, column=1, rowspan=2, padx=(16, 0))

        actions = tk.Frame(select_card, bg=self.PAPER)
        actions.pack(fill="x", pady=(14, 0))
        self.start_button = self._button(actions, "분석 시작", self.start_analysis, primary=True)
        self.start_button.pack(side="left")
        self.clear_button = self._button(actions, "선택 취소", self.clear_file)
        self.clear_button.pack(side="left", padx=(8, 0))
        self.cancel_button = self._button(actions, "중단", self.cancel_analysis)
        self.cancel_button.pack(side="left", padx=(8, 0))
        self.cancel_button.configure(state="disabled", cursor="arrow")

        guide_card = self._card(content, padx=20, pady=18)
        guide_card.grid(row=0, column=1, sticky="nsew")
        self._label(guide_card, "사용 방법", font=("Segoe UI", 13, "bold"), fg=self.NAVY).pack(anchor="w", pady=(0, 10))
        for number, title, detail in (
            ("1", "녹음 파일 선택", "아이폰 음성 메모도 바로 넣을 수 있어요."),
            ("2", "분석 시작", "화자 분리와 전사를 순서대로 처리합니다."),
            ("3", "결과 저장", "대화 기록을 Markdown 문서로 저장합니다."),
        ):
            row = tk.Frame(guide_card, bg=self.PAPER)
            row.pack(fill="x", pady=5)
            tk.Label(row, text=number, bg=self.MINT, fg=self.TEAL_DARK, font=("Segoe UI", 9, "bold"), width=3, pady=4).pack(side="left", padx=(0, 8))
            text = tk.Frame(row, bg=self.PAPER)
            text.pack(side="left", fill="x", expand=True)
            self._label(text, title, font=("Segoe UI", 9, "bold"), fg=self.NAVY).pack(anchor="w")
            self._label(text, detail, font=("Segoe UI", 8), fg=self.MUTED, wraplength=205).pack(anchor="w")

    def _on_whisper_profile_changed(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        profile = self.selected_whisper_profile
        self.refresh_model_status()
        if profile.requires_gpu and not self._gpu_available():
            self._set_status(f"최고 정확도 모델은 CUDA GPU가 필요합니다. {get_cuda_runtime_status().message}")
        elif self.missing_models or self.nemotron_runtime_missing:
            self._set_status(f"{profile.short_label} 전사 모델을 준비한 뒤 분석할 수 있습니다.")
        else:
            self._set_status(f"{profile.short_label} 전사 모델을 사용할 준비가 됐습니다.")

    def _set_whisper_profile_selection_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        cursor = "hand2" if enabled else "arrow"
        for button in self.whisper_profile_buttons:
            button.configure(state=state, cursor=cursor)

    def _build_result_area(self, parent: tk.Misc) -> None:
        card = self._card(parent, padx=22, pady=20)
        card.grid(row=3, column=0, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(5, weight=1)

        heading = tk.Frame(card, bg=self.PAPER)
        heading.grid(row=0, column=0, sticky="ew")
        heading.grid_columnconfigure(0, weight=1)
        self._label(heading, "대화 기록", font=("Segoe UI", 15, "bold"), fg=self.NAVY).grid(row=0, column=0, sticky="w")
        self.save_result_button = self._button(heading, "문서 저장", self.save_result, width=14)
        self.save_result_button.grid(row=0, column=1, sticky="e")
        tk.Label(
            heading,
            textvariable=self.save_result_hint,
            bg=self.PAPER,
            fg=self.MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        status = tk.Frame(card, bg="#EDF9F5", padx=13, pady=9)
        status.grid(row=1, column=0, sticky="ew", pady=(12, 8))
        tk.Label(status, text="●", bg="#EDF9F5", fg="#50AE8C", font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 7))
        tk.Label(status, textvariable=self.elapsed_text, bg="#EDF9F5", fg="#47746A", font=("Consolas", 9, "bold"), anchor="e").pack(side="right")
        tk.Label(status, textvariable=self.status_text, bg="#EDF9F5", fg=self.SUCCESS, font=("Segoe UI", 9, "bold"), anchor="w").pack(side="left", fill="x", expand=True)

        self.progress = ttk.Progressbar(card, variable=self.progress_value, maximum=100, style="Talk.Horizontal.TProgressbar")
        self.progress.grid(row=2, column=0, sticky="ew", pady=(0, 14))

        self.timeline_canvas = tk.Canvas(card, height=94, bg="#F9FBFA", highlightthickness=1, highlightbackground=self.LINE)
        self.timeline_canvas.grid(row=3, column=0, sticky="ew", pady=(0, 13))
        self.timeline_canvas.bind("<Configure>", lambda _event: self._draw_timeline(empty=not self._has_timeline()))

        self.result_view_frame = tk.Frame(card, bg="#F7FBF9", highlightbackground=self.LINE, highlightthickness=1, padx=13, pady=9)
        self.result_view_frame.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        self.result_view_frame.grid_columnconfigure(0, weight=1)
        tk.Label(
            self.result_view_frame,
            textvariable=self.result_view_status,
            bg="#F7FBF9",
            fg=self.NAVY,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.result_view_choices = tk.Frame(self.result_view_frame, bg="#F7FBF9")
        self.result_view_choices.grid(row=1, column=0, sticky="w", pady=(5, 2))
        tk.Label(
            self.result_view_frame,
            textvariable=self.result_view_description,
            bg="#F7FBF9",
            fg=self.MUTED,
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
        ).grid(row=2, column=0, sticky="w")
        self.result_view_frame.grid_remove()

        self.transcript = tk.Text(
            card,
            height=8,
            wrap="word",
            bg=self.PAPER,
            fg=self.INK,
            font=("Segoe UI", 10),
            relief="flat",
            highlightthickness=1,
            highlightbackground=self.LINE,
            padx=15,
            pady=12,
            state="disabled",
        )
        self.transcript.grid(row=5, column=0, sticky="nsew")
        self._set_transcript(
            "음성 파일을 선택한 뒤 ‘분석 시작’을 누르면 결과가 표시됩니다.\n\n"
            "처리 순서: 음성 정규화 → Nemotron 화자 분리 → Whisper 전사 → 시간 기준 결합"
        )

        self.ai_refinement_frame = tk.Frame(card, bg="#F7FBF9", highlightbackground=self.LINE, highlightthickness=1, padx=15, pady=13)
        self.ai_refinement_frame.grid(row=6, column=0, sticky="ew", pady=(14, 0))
        self.ai_refinement_frame.grid_columnconfigure(0, weight=1)
        tk.Label(
            self.ai_refinement_frame,
            text="결과 만들기",
            bg="#F7FBF9",
            fg=self.NAVY,
            font=("Segoe UI", 11, "bold"),
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            self.ai_refinement_frame,
            text="원본 전사는 자동 보존됩니다. 전사문은 Agent Chat 방식으로 첨부해 별도 대화·요약 문서를 만듭니다.",
            bg="#F7FBF9",
            fg=self.MUTED,
            font=("Segoe UI", 8),
            justify="left",
            wraplength=720,
        ).grid(row=1, column=0, sticky="w", pady=(4, 8))
        choices = tk.Frame(self.ai_refinement_frame, bg="#F7FBF9")
        choices.grid(row=2, column=0, sticky="ew")
        choices.grid_columnconfigure(1, weight=1)
        self.ai_choice_buttons: list[tk.Checkbutton] = []
        for row, (label, description, variable) in enumerate(
            (
                ("다듬은 대화", "AI가 말투와 오탈자를 다듬어 읽기 쉬운 대화로 만듭니다. 요약과 함께 선택할 수 있습니다.", self.ai_include_refined),
                ("요약", "AI가 핵심 내용, 결정 사항, 할 일을 짧게 정리합니다. 다듬은 대화와 함께 선택할 수 있습니다.", self.ai_include_summary),
            )
        ):
            choice = tk.Checkbutton(
                choices,
                text=label,
                variable=variable,
                command=self._on_ai_selection_changed,
                bg="#F7FBF9",
                fg=self.INK,
                activebackground="#F7FBF9",
                activeforeground=self.INK,
                selectcolor=self.PAPER,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            choice.grid(row=row, column=0, sticky="w", padx=(0, 12), pady=1)
            self.ai_choice_buttons.append(choice)
            tk.Label(
                choices,
                text=description,
                bg="#F7FBF9",
                fg=self.MUTED,
                font=("Segoe UI", 8),
                anchor="w",
                justify="left",
            ).grid(row=row, column=1, sticky="ew", pady=1)

        reasoning = tk.Frame(self.ai_refinement_frame, bg="#F7FBF9")
        reasoning.grid(row=3, column=0, sticky="ew", pady=(9, 0))
        reasoning_controls = tk.Frame(reasoning, bg="#F7FBF9")
        reasoning_controls.pack(fill="x")
        tk.Label(
            reasoning_controls,
            text="추론 강도",
            bg="#F7FBF9",
            fg=self.INK,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 9))
        self.ai_reasoning_selector = ttk.Combobox(
            reasoning_controls,
            textvariable=self.ai_reasoning_effort,
            values=("기본 (서버 설정)", "high", "medium", "low", "minimal", "none", "off"),
            state="readonly",
            width=18,
        )
        self.ai_reasoning_selector.pack(side="left")
        self.ai_reasoning_mode_selector = ttk.Combobox(reasoning_controls, textvariable=self.ai_reasoning_mode, values=("일반 방식", "모델 설정 방식"), state="readonly", width=16)
        self.ai_reasoning_mode_selector.pack(side="left", padx=(8, 0))
        self.ai_reasoning_test_button = ttk.Button(reasoning_controls, text="요청 확인", command=self.test_ai_reasoning)
        self.ai_reasoning_test_button.pack(side="left", padx=(8, 0))
        tk.Label(
            reasoning,
            text="모델과 서버에 따라 지원하는 설정이 다릅니다.",
            bg="#F7FBF9", fg=self.MUTED, font=("Segoe UI", 8), anchor="w", justify="left", wraplength=720,
        ).pack(fill="x", pady=(5, 0))
        for selector in (self.ai_reasoning_selector, self.ai_reasoning_mode_selector):
            selector.bind("<<ComboboxSelected>>", lambda _event: self.ai_status_text.set("설정을 바꿨습니다. 요청 확인을 다시 눌러 주세요."))

        self.ai_context_frame = tk.Frame(self.ai_refinement_frame, bg="#F7FBF9")
        self.ai_context_frame.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.ai_context_frame.grid_columnconfigure(0, weight=1)
        tk.Label(
            self.ai_context_frame,
            text="대화의 목적·배경 안내 (선택)",
            bg="#F7FBF9",
            fg=self.INK,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")
        self.ai_background_input = tk.Text(
            self.ai_context_frame,
            height=3,
            wrap="word",
            bg=self.PAPER,
            fg=self.INK,
            font=("Segoe UI", 9),
            relief="solid",
            bd=1,
            highlightthickness=1,
            highlightbackground="#B8CCC7",
            highlightcolor=self.TEAL,
            insertbackground=self.TEAL_DARK,
            insertwidth=2,
            insertontime=600,
            insertofftime=300,
            padx=8,
            pady=6,
        )
        self.ai_background_input.grid(row=1, column=0, sticky="ew", pady=(4, 3))
        # Do not bind raw keyboard events here.  macOS Korean IME sends
        # provisional composition events through <KeyPress>; intercepting
        # them can place a committed syllable at an earlier cursor position.
        # The widget's normal/disabled state already prevents edits while an
        # AI request is running.
        tk.Label(
            self.ai_context_frame,
            text="회의 목적, 참여자 역할, 프로젝트명, 약어·고유명사를 자세히 적으면 전사 보정과 요약이 더 정확해집니다. 이 입력도 로컬 AI 서버에만 전달됩니다.",
            bg="#F7FBF9",
            fg=self.MUTED,
            font=("Segoe UI", 8),
            justify="left",
            wraplength=720,
        ).grid(row=2, column=0, sticky="w")
        self.ai_speaker_guide_frame = tk.Frame(self.ai_context_frame, bg="#F7FBF9")
        self.ai_speaker_guide_frame.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.ai_speaker_guide_frame.grid_columnconfigure(1, weight=1)

        ai_actions = tk.Frame(self.ai_refinement_frame, bg="#F7FBF9")
        ai_actions.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        ai_actions.grid_columnconfigure(0, weight=1)
        ai_status = tk.Frame(ai_actions, bg="#EDF9F5", padx=11, pady=7)
        ai_status.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 7))
        tk.Label(ai_status, text="●", bg="#EDF9F5", fg="#50AE8C", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 6))
        tk.Label(
            ai_status,
            textvariable=self.ai_elapsed_text,
            bg="#EDF9F5",
            fg="#47746A",
            font=("Consolas", 8, "bold"),
            anchor="e",
        ).pack(side="right")
        tk.Label(
            ai_status,
            textvariable=self.ai_status_text,
            bg="#EDF9F5",
            fg=self.TEAL_DARK,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)
        self.ai_progress = ttk.Progressbar(ai_actions, mode="indeterminate", style="Talk.Horizontal.TProgressbar")
        self.ai_progress.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(0, 8))
        self.ai_progress.grid_remove()
        self.ai_run_button = self._button(ai_actions, "선택한 결과 만들기", self.start_ai_refinement, primary=True, width=16)
        self.ai_run_button.grid(row=2, column=1, padx=(10, 8))
        self.ai_cancel_button = self._button(ai_actions, "AI 정리 중단", self.cancel_ai_refinement, width=12)
        self.ai_cancel_button.grid(row=2, column=2)
        self._set_ai_controls_enabled(False)
        self._toggle_ai_context()
        self._update_result_document_ui()

    def _toggle_ai_context(self) -> None:
        needs_ai = self.ai_include_refined.get() or self.ai_include_summary.get()
        if needs_ai:
            self.ai_context_frame.grid()
        else:
            self.ai_context_frame.grid_remove()

    def _has_ai_selection(self) -> bool:
        return self.ai_include_refined.get() or self.ai_include_summary.get()

    def _on_ai_selection_changed(self) -> None:
        self._toggle_ai_context()
        self._set_ai_controls_enabled(self.current_result is not None and self.analysis_ready)
        if not self._has_ai_selection():
            self.ai_status_text.set("다듬은 대화 또는 요약을 하나 이상 체크해 주세요.")
        elif self.analysis_ready:
            self.ai_status_text.set("체크한 AI 결과를 만듭니다. 원본 전사는 그대로 유지됩니다.")
        else:
            self.ai_status_text.set("분석 전에도 만들 결과와 안내를 미리 선택할 수 있습니다.")

    def _set_ai_controls_enabled(self, enabled: bool) -> None:
        # Aqua renders disabled checkbutton captions close to white.  Keep the
        # result choices and optional guidance readable (and configurable)
        # before analysis finishes; only the action itself requires a result.
        input_state = "disabled" if self.ai_refinement_running else "normal"
        for button in getattr(self, "ai_choice_buttons", []):
            button.configure(state=input_state)
        self.ai_reasoning_selector.configure(state="disabled" if self.ai_refinement_running else "readonly")
        self.ai_reasoning_mode_selector.configure(state="disabled" if self.ai_refinement_running else "readonly")
        self.ai_reasoning_test_button.configure(state="disabled" if self.ai_refinement_running else "normal")
        self.ai_background_input.configure(
            state=input_state,
            takefocus=not self.ai_refinement_running,
            cursor="arrow" if self.ai_refinement_running else "",
            bg="#E8EFED" if self.ai_refinement_running else self.PAPER,
        )
        for child in self.ai_speaker_guide_frame.winfo_children():
            if isinstance(child, tk.Entry):
                child.configure(
                    state=input_state,
                    takefocus=not self.ai_refinement_running,
                    cursor="arrow" if self.ai_refinement_running else "",
                    bg="#E8EFED" if self.ai_refinement_running else self.PAPER,
                )
        can_run = enabled and self._has_ai_selection()
        self.ai_run_button.configure(state="normal" if can_run else "disabled", cursor="hand2" if can_run else "arrow")
        self.ai_cancel_button.configure(state="disabled", cursor="arrow")

    def _rebuild_ai_speaker_guides(self, result: "AnalysisResult") -> None:
        for child in self.ai_speaker_guide_frame.winfo_children():
            child.destroy()
        self.ai_speaker_names.clear()
        self.ai_speaker_guides.clear()
        speakers = list(dict.fromkeys([*result.speakers, *(utterance.speaker for utterance in result.utterances)]))
        if not speakers:
            tk.Label(
                self.ai_speaker_guide_frame,
                text="화자 구간이 없어서 화자 이름·역할을 추가할 수 없습니다.",
                bg="#F7FBF9",
                fg=self.MUTED,
                font=("Segoe UI", 8),
            ).grid(row=0, column=0, sticky="w")
            return
        tk.Label(
            self.ai_speaker_guide_frame,
            text="화자 이름·역할 (선택)",
            bg="#F7FBF9",
            fg=self.INK,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 3))
        tk.Label(
            self.ai_speaker_guide_frame,
            text="표시 이름",
            bg="#F7FBF9",
            fg=self.MUTED,
            font=("Segoe UI", 8, "bold"),
        ).grid(row=0, column=1, sticky="w", pady=(0, 3))
        tk.Label(
            self.ai_speaker_guide_frame,
            text="역할·안내",
            bg="#F7FBF9",
            fg=self.MUTED,
            font=("Segoe UI", 8, "bold"),
        ).grid(row=0, column=2, sticky="w", padx=(8, 0), pady=(0, 3))
        self.ai_speaker_guide_frame.grid_columnconfigure(1, weight=1)
        self.ai_speaker_guide_frame.grid_columnconfigure(2, weight=1)
        for index, speaker in enumerate(speakers, start=1):
            name_variable = tk.StringVar()
            guidance_variable = tk.StringVar()
            self.ai_speaker_names[speaker] = name_variable
            self.ai_speaker_guides[speaker] = guidance_variable
            tk.Label(
                self.ai_speaker_guide_frame,
                text=speaker,
                bg="#F7FBF9",
                fg=self.MUTED,
                font=("Segoe UI", 8, "bold"),
                width=10,
                anchor="w",
            ).grid(row=index, column=0, sticky="w", padx=(0, 8), pady=2)
            tk.Entry(
                self.ai_speaker_guide_frame,
                textvariable=name_variable,
                bg=self.PAPER,
                fg=self.INK,
                insertbackground=self.TEAL_DARK,
                insertwidth=2,
                relief="solid",
                bd=1,
                highlightthickness=1,
                highlightbackground="#B8CCC7",
                highlightcolor=self.TEAL,
                font=("Segoe UI", 9),
            ).grid(row=index, column=1, sticky="ew", pady=2)
            tk.Entry(
                self.ai_speaker_guide_frame,
                textvariable=guidance_variable,
                bg=self.PAPER,
                fg=self.INK,
                insertbackground=self.TEAL_DARK,
                insertwidth=2,
                relief="solid",
                bd=1,
                highlightthickness=1,
                highlightbackground="#B8CCC7",
                highlightcolor=self.TEAL,
                font=("Segoe UI", 9),
            ).grid(row=index, column=2, sticky="ew", padx=(8, 0), pady=2)

    def _reset_ai_refinement(self) -> None:
        self.ai_refinement_result = None
        self.ai_refinement_running = False
        self._ai_refinement_started_at = None
        self._ai_stage_is_animated = False
        self._ai_pulse_step = 0
        self.ai_elapsed_text.set("")
        self.ai_progress.stop()
        self.ai_progress.grid_remove()
        self.ai_include_refined.set(False)
        self.ai_include_summary.set(False)
        self.ai_reasoning_effort.set("기본 (서버 설정)")
        self.ai_background_input.configure(state="normal")
        self.ai_background_input.delete("1.0", "end")
        self.ai_status_text.set("분석 전에도 만들 결과와 안내를 미리 선택할 수 있습니다.")
        self._rebuild_ai_speaker_guides_placeholder()
        self._set_ai_controls_enabled(False)
        self._toggle_ai_context()
        self._refresh_result_views()

    def _rebuild_ai_speaker_guides_placeholder(self) -> None:
        for child in self.ai_speaker_guide_frame.winfo_children():
            child.destroy()
        self.ai_speaker_names.clear()
        self.ai_speaker_guides.clear()

    def test_ai_reasoning(self) -> None:
        try:
            client = self.llm_connection_manager.active_client()
            model = self.llm_connection_manager.snapshot().settings.model
        except LocalLLMError as error:
            messagebox.showwarning(WINDOW_TITLE, str(error))
            return
        effort = self.ai_reasoning_effort.get()
        effort = "default" if effort == "기본 (서버 설정)" else effort
        mode = "chat_template_kwargs" if self.ai_reasoning_mode.get() == "모델 설정 방식" else "top_level"
        self.ai_reasoning_test_button.configure(state="disabled")
        self.ai_status_text.set("선택한 추론 설정으로 짧은 요청을 보내고 있습니다…")

        def worker() -> None:
            try:
                client.test_reasoning_effort(model, effort, mode)
                if effort == "default":
                    message = "서버가 요청에 응답했습니다. 추론 강도는 서버 기본 설정을 따릅니다."
                else:
                    message = "서버가 요청에 응답했습니다. 선택한 강도가 실제 적용됐는지는 확인할 수 없습니다."
            except LocalLLMError as error:
                message = str(error)
            self.after(0, lambda: finish(message))

        def finish(message: str) -> None:
            self.ai_reasoning_test_button.configure(state="normal" if not self.ai_refinement_running else "disabled")
            current_effort = self.ai_reasoning_effort.get()
            current_effort = "default" if current_effort == "기본 (서버 설정)" else current_effort
            current_mode = "chat_template_kwargs" if self.ai_reasoning_mode.get() == "모델 설정 방식" else "top_level"
            if (current_effort, current_mode) != (effort, mode):
                message = "설정을 바꿨습니다. 요청 확인을 다시 눌러 주세요."
            self.ai_status_text.set(message)

        Thread(target=worker, daemon=True).start()

    def start_ai_refinement(self) -> None:
        if not self.current_result or not self.analysis_ready:
            messagebox.showinfo(WINDOW_TITLE, "음성 분석이 끝난 뒤 AI로 결과를 만들 수 있습니다.")
            return
        selection = ResultSelection(
            refined=self.ai_include_refined.get(),
            summary=self.ai_include_summary.get(),
        )
        if not (selection.refined or selection.summary):
            messagebox.showwarning(WINDOW_TITLE, "다듬은 대화 또는 요약을 하나 이상 선택해 주세요.")
            return
        if selection.needs_ai and not self.llm_connection_manager.snapshot().connected:
            messagebox.showwarning(
                WINDOW_TITLE,
                "다듬은 대화 또는 요약을 만들려면 로컬 AI 연결을 먼저 확인해야 합니다.",
            )
            self.open_llm_connection_manager()
            return
        request = AIRefinementRequest(
            selection=selection,
            reasoning_effort="default" if self.ai_reasoning_effort.get() == "기본 (서버 설정)" else self.ai_reasoning_effort.get(),
            reasoning_effort_mode="chat_template_kwargs" if self.ai_reasoning_mode.get() == "모델 설정 방식" else "top_level",
            background=self.ai_background_input.get("1.0", "end-1c"),
            speaker_guides=tuple(
                SpeakerGuide(
                    speaker=speaker,
                    display_name=self.ai_speaker_names[speaker].get(),
                    guidance=guidance_variable.get(),
                )
                for speaker, guidance_variable in self.ai_speaker_guides.items()
            ),
        )
        try:
            prior_refined_document = (
                render_refined_conversation(self.current_result, self.ai_refinement_result)
                if self.ai_refinement_result and self.ai_refinement_result.selection.refined
                else ""
            )
            self.ai_refinement_manager.start(
                self.current_result,
                request,
                prior_refined_document=prior_refined_document,
            )
        except AIRefinementBusyError as error:
            messagebox.showwarning(WINDOW_TITLE, str(error))
            return
        self.ai_refinement_running = True
        self._refresh_result_views()
        self._ai_refinement_started_at = time.monotonic()
        self._ai_pulse_step = 0
        self._set_ai_status("AI 정리 작업을 시작하고 있습니다", animate=True)
        self.ai_progress.grid()
        self.ai_progress.start(12)
        self._update_ai_activity_indicator()
        self._set_ai_controls_enabled(False)
        self.ai_cancel_button.configure(state="normal", cursor="hand2")
        self.start_button.configure(state="disabled", cursor="arrow")
        self.choose_button.configure(state="disabled", cursor="arrow")
        self.clear_button.configure(state="disabled", cursor="arrow")
        self._set_whisper_profile_selection_enabled(False)
        self.after(100, self._poll_ai_refinement)

    def cancel_ai_refinement(self) -> None:
        if not self.ai_refinement_running:
            return
        self.ai_refinement_manager.cancel()
        self.ai_cancel_button.configure(state="disabled", cursor="arrow")
        self._set_ai_status("AI 정리 중단 요청을 처리하고 있습니다", animate=True)

    def _poll_ai_refinement(self) -> None:
        state = self.ai_refinement_manager.snapshot()
        self._set_ai_status(state.message, animate=state.active)
        if state.active:
            self.after(100, self._poll_ai_refinement)
            return
        if not self.ai_refinement_running:
            return
        elapsed = self._ai_elapsed_seconds()
        self.ai_refinement_running = False
        self._ai_stage_is_animated = False
        self.ai_progress.stop()
        self.ai_progress.grid_remove()
        self.ai_elapsed_text.set(f"총 {_format_elapsed(elapsed)}")
        self._set_ai_controls_enabled(self.current_result is not None and self.analysis_ready)
        self.start_button.configure(state="normal", cursor="hand2")
        self.choose_button.configure(state="normal", cursor="hand2")
        self.clear_button.configure(state="normal", cursor="hand2")
        self._set_whisper_profile_selection_enabled(True)
        if state.state == "completed" and state.result and self.current_result:
            self.ai_refinement_result = merge_ai_refinement_results(self.ai_refinement_result, state.result)
            self._set_ai_status("AI 정리 결과를 추가했습니다. 기존 결과와 원본 전사는 유지됩니다.")
            preferred = "refined" if state.result.selection.refined else "summary"
            self._show_ai_refinement_result(self.current_result, self.ai_refinement_result, preferred=preferred)
        elif self.current_result:
            self._show_analysis_result(self.current_result)
            if state.state == "failed":
                self._set_ai_status(f"AI 정리를 완료하지 못했습니다. {state.message}")
            else:
                self._set_ai_status("AI 정리를 중단했습니다. 원본 전사문은 그대로 유지됩니다.")

    def _show_ai_refinement_result(
        self,
        analysis: "AnalysisResult",
        result: AIRefinementResult,
        *,
        preferred: str | None = None,
    ) -> None:
        preferred = preferred or ("refined" if result.selection.refined else "summary")
        self._refresh_result_views(preferred=preferred)

    def choose_file(self) -> None:
        selected = filedialog.askopenfilename(title="음성 파일 선택", filetypes=SUPPORTED_FILE_TYPES)
        if not selected:
            return

        self.audio_path = Path(selected)
        try:
            size_mb = self.audio_path.stat().st_size / (1024 * 1024)
            detail = f"{self.audio_path.suffix.removeprefix('.').upper()} · {size_mb:.1f} MB · 로컬 처리 준비 완료"
        except OSError:
            detail = "파일 정보를 읽지 못했지만, 선택 상태는 유지합니다."

        self.file_name.set(self.audio_path.name)
        self.file_detail.set(detail)
        self.analysis_ready = False
        self.current_result = None
        self._reset_ai_refinement()
        self.preview_speaker_segments = []
        self.preview_duration = 0.0
        self.progress_value.set(0)
        self.elapsed_text.set("")
        self._set_status("파일을 선택했습니다. ‘분석 시작’을 누르면 로컬 분석을 시작합니다.")
        self._draw_timeline(empty=True)

    def clear_file(self) -> None:
        self.audio_path = None
        self.analysis_ready = False
        self.current_result = None
        self._reset_ai_refinement()
        self.preview_speaker_segments = []
        self.preview_duration = 0.0
        self.progress_value.set(0)
        self.elapsed_text.set("")
        self.file_name.set("아직 선택한 파일이 없습니다")
        self.file_detail.set("M4A, MP3, WAV, FLAC, AAC, OGG 파일을 선택할 수 있습니다.")
        self._set_status("파일을 선택하면 동작 확인을 시작할 수 있습니다.")
        self._set_transcript(
            "음성 파일을 선택한 뒤 ‘분석 시작’을 누르면 결과가 표시됩니다.\n\n"
            "처리 순서: 음성 정규화 → Nemotron 화자 분리 → Whisper 전사 → 시간 기준 결합"
        )
        self._draw_timeline(empty=True)

    def start_analysis(self) -> None:
        if self.ai_refinement_running:
            messagebox.showinfo(WINDOW_TITLE, "AI 정리가 끝나거나 중단된 뒤 새 분석을 시작할 수 있습니다.")
            return
        if not self.audio_path:
            messagebox.showinfo(WINDOW_TITLE, "먼저 확인할 음성 파일을 선택해 주세요.")
            return
        profile = self.selected_whisper_profile
        if profile.requires_gpu and not self._gpu_available():
            cuda_status = get_cuda_runtime_status()
            messagebox.showwarning(
                WINDOW_TITLE,
                "‘최고 정확도’ 모델은 호환 CUDA GPU가 필요합니다.\n\n"
                f"확인 결과: {cuda_status.message}\n\n"
                "NVIDIA 드라이버, CUDA 12.x 런타임, cuDNN 9 또는 GPU 전달 설정을 확인한 뒤 다시 시도해 주세요.",
            )
            return
        self.refresh_model_status()
        if self.missing_models or self.nemotron_runtime_missing:
            messagebox.showwarning(WINDOW_TITLE, "로컬 모델을 준비한 뒤 분석할 수 있습니다.")
            self.open_model_manager()
            return

        self.analysis_ready = False
        self.analysis_running = True
        self.current_result = None
        self._reset_ai_refinement()
        self.preview_speaker_segments = []
        self.preview_duration = 0.0
        self.analysis_events = Queue()
        self.cancel_event = Event()
        self.progress_value.set(0)
        self.start_button.configure(state="disabled", cursor="arrow")
        self.choose_button.configure(state="disabled", cursor="arrow")
        self.clear_button.configure(state="disabled", cursor="arrow")
        self.cancel_button.configure(state="normal", cursor="hand2")
        self._set_whisper_profile_selection_enabled(False)
        self._analysis_started_at = time.monotonic()
        self._pulse_step = 0
        self._set_status("로컬 분석을 시작하고 있습니다", animate=True)
        self._draw_timeline(empty=True)
        self._update_activity_indicator()
        source = self.audio_path
        Thread(target=self._analysis_worker, args=(source, profile.key), daemon=True).start()
        self.after(100, self._poll_analysis_events)

    def _analysis_worker(self, source: Path, whisper_profile: str) -> None:
        try:
            from .core import AnalysisEngine

            engine = AnalysisEngine(PROJECT_ROOT, whisper_profile=whisper_profile)
            result = engine.analyze(
                source,
                progress=self._queue_progress,
                on_diarization=self._queue_diarization,
                should_cancel=self.cancel_event.is_set,
            )
        except Exception as error:  # Converted to a readable dialog on the GUI thread.
            self.analysis_events.put(("error", error))
            return
        self.analysis_events.put(("partial" if result.is_partial else "result", result))

    def _queue_progress(self, value: int, message: str) -> None:
        self.analysis_events.put(("progress", (value, message)))

    def _queue_diarization(self, segments: list[Any], duration: float) -> None:
        self.analysis_events.put(("diarization", (segments, duration)))

    def _poll_analysis_events(self) -> None:
        while True:
            try:
                event, payload = self.analysis_events.get_nowait()
            except Empty:
                break
            if event == "progress":
                value, message = payload
                self.progress_value.set(value)
                self._set_status(message, animate=True)
            elif event == "diarization":
                self.preview_speaker_segments, self.preview_duration = payload
                self._draw_timeline(empty=False)
            elif event == "result":
                self._analysis_succeeded(payload)
                return
            elif event == "partial":
                self._analysis_cancelled(payload)
                return
            elif event == "error":
                self._analysis_failed(payload)
                return
        if self.analysis_running:
            self.after(100, self._poll_analysis_events)

    def _analysis_succeeded(self, result: AnalysisResult) -> None:
        elapsed = self._elapsed_seconds()
        self.analysis_running = False
        self.analysis_ready = True
        self.current_result = result
        self.preview_speaker_segments = []
        self.preview_duration = 0.0
        self.progress_value.set(100)
        self.elapsed_text.set(f"총 {_format_elapsed(elapsed)}")
        self._set_status(f"분석 완료 · 화자 {len(result.speakers)}명의 대화 기록을 만들었습니다.")
        self.start_button.configure(state="normal", cursor="hand2")
        self.choose_button.configure(state="normal", cursor="hand2")
        self.clear_button.configure(state="normal", cursor="hand2")
        self.cancel_button.configure(state="disabled", cursor="arrow")
        self._set_whisper_profile_selection_enabled(True)
        self._draw_timeline(empty=False)
        self._show_analysis_result(result)
        self._rebuild_ai_speaker_guides(result)
        self._set_ai_controls_enabled(True)
        self.ai_status_text.set("원본 전사는 준비되었습니다. 다듬은 대화 또는 요약을 선택해 만들 수 있습니다.")

    def _analysis_failed(self, error: Exception) -> None:
        elapsed = self._elapsed_seconds()
        self.analysis_running = False
        self.progress_value.set(0)
        self.elapsed_text.set(f"총 {_format_elapsed(elapsed)}")
        self._set_status("분석을 완료하지 못했습니다.")
        self.start_button.configure(state="normal", cursor="hand2")
        self.choose_button.configure(state="normal", cursor="hand2")
        self.clear_button.configure(state="normal", cursor="hand2")
        self.cancel_button.configure(state="disabled", cursor="arrow")
        self._set_whisper_profile_selection_enabled(True)
        messagebox.showerror(WINDOW_TITLE, f"음성 파일을 처리하지 못했습니다.\n\n{error}")

    def cancel_analysis(self) -> None:
        if not self.analysis_running:
            return
        self.cancel_event.set()
        self.cancel_button.configure(state="disabled", cursor="arrow")
        self._set_status("중단 요청을 처리하고 있습니다", animate=True)

    def _analysis_cancelled(self, result: AnalysisResult) -> None:
        elapsed = self._elapsed_seconds()
        self.analysis_running = False
        self.analysis_ready = bool(result.speaker_segments or result.utterances)
        self.current_result = result
        self.preview_speaker_segments = []
        self.preview_duration = 0.0
        self.elapsed_text.set(f"총 {_format_elapsed(elapsed)}")
        if result.utterances:
            message = "중단됨 · 전사된 부분까지의 대화 기록을 표시했습니다."
        elif result.speaker_segments:
            message = "중단됨 · 완료된 화자 타임라인을 표시했습니다."
        else:
            message = "중단됨 · 완료된 분석 결과가 아직 없습니다."
        self._set_status(message)
        self.start_button.configure(state="normal", cursor="hand2")
        self.choose_button.configure(state="normal", cursor="hand2")
        self.clear_button.configure(state="normal", cursor="hand2")
        self.cancel_button.configure(state="disabled", cursor="arrow")
        self._set_whisper_profile_selection_enabled(True)
        self._draw_timeline(empty=not bool(result.speaker_segments))
        self._show_analysis_result(result)
        self._rebuild_ai_speaker_guides(result)
        self._set_ai_controls_enabled(self.analysis_ready)
        if self.analysis_ready:
            self.ai_status_text.set("중단 시점까지의 전사문으로 AI 결과를 만들 수 있습니다.")

    def _draw_timeline(self, *, empty: bool) -> None:
        canvas = self.timeline_canvas
        canvas.delete("all")
        result = self.current_result
        segments = result.speaker_segments if result else self.preview_speaker_segments
        duration = result.duration if result else self.preview_duration
        if empty or not segments:
            canvas.configure(height=94)
            canvas.create_text(18, 18, text="화자 타임라인", fill=self.NAVY, anchor="w", font=("Segoe UI", 10, "bold"))
            canvas.create_text(18, 55, text="분석을 시작하면 화자별 발화 구간이 이곳에 표시됩니다.", fill=self.MUTED, anchor="w", font=("Segoe UI", 9))
            return

        width = max(canvas.winfo_width(), 700)
        speakers = list(dict.fromkeys(segment.speaker for segment in segments))
        colors = ("#66B9AA", self.ORANGE, self.PURPLE, "#6BAAC0", "#D68799", "#9CB568", "#B293CE", "#C59D67")
        canvas.configure(height=max(94, 38 + len(speakers) * 22))
        canvas.create_text(18, 13, text="화자 타임라인", fill=self.NAVY, anchor="w", font=("Segoe UI", 9, "bold"))
        track_x, track_width = 86, width - 110
        duration = max(duration, 0.1)
        row_index = {speaker: index for index, speaker in enumerate(speakers)}
        for speaker, index in row_index.items():
            y = 34 + index * 18
            canvas.create_text(18, y + 5, text=speaker, fill=self.MUTED, anchor="w", font=("Segoe UI", 8, "bold"))
            canvas.create_rectangle(track_x, y, track_x + track_width, y + 10, fill="#EAF0EF", outline="")
        for segment in segments:
            index = row_index[segment.speaker]
            y = 34 + index * 18
            color = colors[index % len(colors)]
            start = track_x + track_width * (segment.start / duration)
            end = track_x + track_width * (min(segment.end, duration) / duration)
            canvas.create_rectangle(start, y, max(start + 2, end), y + 10, fill=color, outline="")

    def _has_timeline(self) -> bool:
        return bool(self.current_result or self.preview_speaker_segments)

    def _set_status(self, message: str, *, animate: bool = False) -> None:
        self._stage_message = message.rstrip(".… ")
        self._stage_is_animated = animate and self.analysis_running
        if self._stage_is_animated:
            self.status_text.set(f"{self._stage_message}{'.' * (self._pulse_step % 3 + 1)}")
        else:
            self.status_text.set(message)

    def _update_activity_indicator(self) -> None:
        if not self.analysis_running:
            return
        self.elapsed_text.set(f"경과 {_format_elapsed(self._elapsed_seconds())}")
        if self._stage_is_animated:
            self.status_text.set(f"{self._stage_message}{'.' * (self._pulse_step % 3 + 1)}")
            self._pulse_step = (self._pulse_step + 1) % 3
        self.after(1_000, self._update_activity_indicator)

    def _elapsed_seconds(self) -> int:
        if self._analysis_started_at is None:
            return 0
        return int(time.monotonic() - self._analysis_started_at)

    def _set_ai_status(self, message: str, *, animate: bool = False) -> None:
        self._ai_stage_message = message.rstrip(".… ")
        self._ai_stage_is_animated = animate and self.ai_refinement_running
        if self._ai_stage_is_animated:
            self.ai_status_text.set(f"{self._ai_stage_message}{'.' * (self._ai_pulse_step % 3 + 1)}")
        else:
            self.ai_status_text.set(message)

    def _update_ai_activity_indicator(self) -> None:
        if not self.ai_refinement_running:
            return
        self.ai_elapsed_text.set(f"경과 {_format_elapsed(self._ai_elapsed_seconds())}")
        if self._ai_stage_is_animated:
            self.ai_status_text.set(f"{self._ai_stage_message}{'.' * (self._ai_pulse_step % 3 + 1)}")
            self._ai_pulse_step = (self._ai_pulse_step + 1) % 3
        self.after(1_000, self._update_ai_activity_indicator)

    def _ai_elapsed_seconds(self) -> int:
        if self._ai_refinement_started_at is None:
            return 0
        return int(time.monotonic() - self._ai_refinement_started_at)

    def _available_result_views(self) -> tuple[tuple[str, str, str], ...]:
        """Return the independently viewable documents currently available."""

        if not self.current_result:
            return ()
        views: list[tuple[str, str, str]] = [
            ("original", "원본 전사", "AI가 바꾸지 않은 분석 결과입니다."),
        ]
        result = self.ai_refinement_result
        attachment_note = (
            f" 모델에 전달한 전사문: {result.attachment_selection_summary}."
            if result and result.attachment_selection_summary
            else ""
        )
        if result and result.selection.refined:
            views.append(("refined", "다듬은 대화", "AI가 다듬어 만든 별도 결과입니다. 원본 전사는 그대로 보존됩니다." + attachment_note))
        if result and result.selection.summary and (result.summary or result.summary_document):
            views.append(("summary", "요약", "AI가 핵심 내용, 결정 사항, 할 일을 정리한 별도 결과입니다." + attachment_note))
        return tuple(views)

    def _refresh_result_views(self, *, preferred: str | None = None) -> None:
        """Synchronize the result switcher and save hint with the stored results."""

        if not hasattr(self, "result_view_frame"):
            return
        views = self._available_result_views()
        for child in self.result_view_choices.winfo_children():
            child.destroy()
        if not views:
            self.result_view_key.set("")
            self.result_view_status.set("")
            self.result_view_description.set("")
            self.result_view_frame.grid_remove()
            self._update_result_document_ui()
            return

        available_keys = {key for key, _label, _description in views}
        selected = preferred if preferred in available_keys else self.result_view_key.get()
        if selected not in available_keys:
            selected = "original"
        self.result_view_key.set(selected)
        for index, (key, label, _description) in enumerate(views):
            tk.Radiobutton(
                self.result_view_choices,
                text=label,
                value=key,
                variable=self.result_view_key,
                command=self._show_selected_result_view,
                bg="#F7FBF9",
                fg=self.INK,
                activebackground="#F7FBF9",
                activeforeground=self.INK,
                selectcolor=self.PAPER,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            ).grid(row=0, column=index, sticky="w", padx=(0, 16))
        self.result_view_frame.grid()
        self._show_selected_result_view()
        self._update_result_document_ui()

    def _show_selected_result_view(self) -> None:
        """Render only the document chosen in the result switcher."""

        result = self.current_result
        if not result:
            return
        views = {key: (label, description) for key, label, description in self._available_result_views()}
        selected = self.result_view_key.get()
        if selected not in views:
            selected = "original"
            self.result_view_key.set(selected)
        label, description = views[selected]
        self.result_view_status.set(f"현재 화면: {label}")
        self.result_view_description.set(description)
        if selected == "original":
            text = self._original_transcript_text(result)
        elif selected == "refined" and self.ai_refinement_result:
            text = "\n\n".join(
                [
                    f"{result.source_name} · 다듬은 대화",
                    "[다듬은 대화]",
                    render_refined_conversation(result, self.ai_refinement_result),
                ]
            )
        elif selected == "summary" and self.ai_refinement_result:
            text = "\n\n".join(
                [
                    f"{result.source_name} · 요약",
                    "[요약]",
                    render_result_summary(self.ai_refinement_result),
                ]
            )
        else:
            text = self._original_transcript_text(result)
        if selected != "original" and self.ai_refinement_result and self.ai_refinement_result.warnings:
            text = "\n".join([text, "", "[AI 처리 참고]", *(f"- {warning}" for warning in self.ai_refinement_result.warnings)])
        self._set_transcript(text)

    def _original_transcript_text(self, result: "AnalysisResult") -> str:
        completion_label = "중단 시점까지의 결과" if result.is_partial else "분석 완료"
        lines = [f"{result.source_name} · 원본 전사 · 화자 {len(result.speakers)}명 · {_format_time(result.duration)} · {completion_label}", ""]
        if not result.utterances:
            if result.is_partial:
                lines.append("중단 시점까지 완료된 전사문이 없습니다. 화자 타임라인은 그대로 확인할 수 있습니다.")
            else:
                lines.append("전사문을 찾지 못했습니다. 음질 또는 녹음 내용을 확인해 주세요.")
        for utterance in result.utterances:
            lines.extend(
                [
                    f"{utterance.speaker}  |  {_format_time(utterance.start)} – {_format_time(utterance.end)}",
                    utterance.text,
                    "",
                ]
            )
        return "\n".join(lines).rstrip()

    def _show_analysis_result(self, result: AnalysisResult) -> None:
        self._refresh_result_views(preferred="original")

    def _update_result_document_ui(self) -> None:
        """Describe exactly what Save will write without changing stored results."""

        if not hasattr(self, "save_result_button"):
            return
        if not self.current_result or not self.analysis_ready:
            self.save_result_button.configure(text="문서 저장", state="disabled", cursor="arrow")
            self.save_result_hint.set("저장할 문서: 분석이 끝난 뒤 표시됩니다.")
            return
        labels = {"original": "원본 전사", "refined": "다듬은 대화", "summary": "요약"}
        documents = render_result_documents(self.current_result, self.ai_refinement_result)
        document_labels = [labels[kind] for kind in documents]
        count = len(document_labels)
        self.save_result_button.configure(text=f"문서 저장 ({count}개)", state="normal", cursor="hand2")
        self.save_result_hint.set(
            f"저장할 문서: {' · '.join(document_labels)} ({count}개, 각각 별도 Markdown 파일 · 기존 파일은 덮어쓰지 않음)"
        )

    def _set_transcript(self, text: str) -> None:
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.insert("1.0", text)
        self.transcript.configure(state="disabled")

    def save_result(self) -> None:
        if not self.analysis_ready:
            messagebox.showinfo(WINDOW_TITLE, "분석이 끝난 뒤 대화 기록을 저장할 수 있습니다.")
            return

        if not self.current_result:
            messagebox.showerror(WINDOW_TITLE, "저장할 분석 결과를 찾지 못했습니다.")
            return

        folder = filedialog.askdirectory(title="결과 문서를 저장할 폴더")
        if not folder:
            return
        source_name = self.audio_path.stem if self.audio_path else "talktracker-result"
        labels = {"original": "원본 전사", "refined": "다듬은 대화", "summary": "요약"}
        documents = render_result_documents(self.current_result, self.ai_refinement_result)
        output_folder = Path(folder)
        written: list[Path] = []
        try:
            for kind, content in documents.items():
                label = labels[kind]
                target = output_folder / f"{source_name}-{label}.md"
                suffix = 2
                while target.exists():
                    target = output_folder / f"{source_name}-{label} ({suffix}).md"
                    suffix += 1
                target.write_text(content, encoding="utf-8")
                written.append(target)
        except OSError as error:
            messagebox.showerror(WINDOW_TITLE, f"결과를 저장하지 못했습니다.\n\n{error}")
            return
        messagebox.showinfo(WINDOW_TITLE, f"결과 문서 {len(written)}개를 저장했습니다.\n\n" + "\n".join(str(path) for path in written))

def run() -> None:
    app = TalkTrackerApp()
    app.mainloop()


def _format_time(seconds: float) -> str:
    total_seconds = max(0, round(seconds))
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02}:{minutes:02}:{seconds:02}"
    return f"{minutes:02}:{seconds:02}"


def _format_elapsed(seconds: int) -> str:
    hours, remainder = divmod(max(0, seconds), 3_600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"
