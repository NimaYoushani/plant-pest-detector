"""
app.py — تشخیص‌دهنده آفات گیاهی (نسخه پایتون)
=================================================
همان مدل و همان منطق نسخه‌ی C#/WPF، این‌بار با رابط کاربری پایتون
(customtkinter) — چون نصب/اجرای WPF چند بار با مشکلاتی روبه‌رو شد که
امکان تست محلی‌شان برای من نبود، و این نسخه را می‌توانم واقعاً اجرا و
تست کنم.

اجرا (ساده‌ترین راه — نیازی به کامپایل/نصب‌کننده نیست):
    pip install -r requirements.txt
    python app.py

ساخت یک فایل exe مستقل (اختیاری):
    pip install pyinstaller
    pyinstaller --noconsole --onefile --icon assets/icon.ico app.py
    سپس پوشه‌ی assets/ و فایل‌های pest_model.onnx و pests.json را از این
    پوشه در کنار exe نهایی (داخل پوشه‌ی dist) کپی کنید — عمداً bundle نمی‌شوند
    (نه با --add-data) تا هم بدون rebuild قابل آپدیت باشند، هم چون
    PyInstaller با --add-data آن‌ها را به پوشه‌ی موقت _MEIPASS اکسترکت
    می‌کند نه کنار exe، و کد این‌جا انتظار دارد کنار exe باشند.
    (جزئیات کامل: README.md بخش «ساخت exe مستقل»)
"""
import ctypes
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
from tkinter import font as tkfont

import numpy as np
import onnxruntime as ort
from PIL import Image

import customtkinter as ctk

# ----------------------------------------------------------------------------
# ترتیب کلاس‌ها — باید دقیقاً همان ترتیب الفبایی پوشه‌های dataset/ باشد که
# training/train_cnn.py موقع آموزش استفاده کرد (Python sorted()).
# ----------------------------------------------------------------------------
CLASS_ORDER = [
    "ceroplastes_sinensis",
    "chrysomphalus",
    "icerya_purchasi",
    "lepidosaphes_beckii",
    "pulvinaria_auranti",
]

MODEL_INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

HIGH_CONF_THRESHOLD = 0.70
MEDIUM_CONF_THRESHOLD = 0.45
LOW_CONF_WARNING_THRESHOLD = 0.55

COLORS = {
    "bg": "#F3F6F4",
    "card": "#FFFFFF",
    "border": "#E3E9E5",
    "primary": "#2E7D4F",
    "primary_dark": "#245F3E",
    "primary_hover": "#276B45",
    "text_dark": "#1F3A2C",
    "text_muted": "#6B7A72",
    "text_faint": "#9AA69E",
    "warn_bg": "#FFF4E1",
    "warn_text": "#8A5A12",
    "good_bg": "#E9F6EE",
    "conf_high": "#2E7D4F",
    "conf_med": "#D97706",
    "conf_low": "#DC2626",
    "secondary_bg": "#EEF2F0",
    "dropzone_bg": "#FAFBFA",
    "dropzone_border": "#D7E0DA",
}


# ============================================================================
# مسیرها — چه از سورس اجرا شود چه از exe ساخته‌شده با PyInstaller
# ============================================================================
def app_dir() -> Path:
    """پوشه‌ای که app.py یا exe نهایی در آن قرار دارد — محل فایل‌های
    قابل‌ویرایش (pest_model.onnx، pests.json، Logs/)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def logs_dir() -> Path:
    """پوشه‌ی لاگ در محل قابل‌نوشتنِ کاربر (نه لزوماً کنار exe، چون اگر
    exe در Program Files نصب شده باشد نوشتن آنجا ممکن است خطای دسترسی بدهد).
    همان درسی که از نسخه‌ی WPF گرفتیم."""
    d = Path.home() / "PlantPestDetector" / "Logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ============================================================================
# فونت فارسی — بارگذاری موقت Vazirmatn بدون نیاز به نصب سیستمی (فقط ویندوز)
# ============================================================================
def try_load_private_font(font_path: Path) -> bool:
    if sys.platform != "win32":
        return False
    try:
        FR_PRIVATE = 0x10
        added = ctypes.windll.gdi32.AddFontResourceExW(str(font_path), FR_PRIVATE, 0)
        return added > 0
    except Exception:
        return False


def resolve_ui_font(root) -> str:
    """فونت Vazirmatn را (اگر ممکن بود) بارگذاری می‌کند، وگرنه به فونت‌های
    فارسی‌خوانِ استاندارد ویندوز برمی‌گردد."""
    font_dir = app_dir() / "assets" / "fonts"
    for fname in ("Vazirmatn-Regular.ttf", "Vazirmatn-Bold.ttf", "Vazirmatn-Medium.ttf"):
        fpath = font_dir / fname
        if fpath.exists():
            try_load_private_font(fpath)

    available = set(tkfont.families(root))
    if "Vazirmatn" in available:
        return "Vazirmatn"
    for fallback in ("Segoe UI", "Tahoma", "Arial"):
        if fallback in available:
            return fallback
    return "TkDefaultFont"


# ============================================================================
# منطق اصلی: پیش‌پردازش تصویر + اجرای مدل + خواندن اطلاعات آفت + لاگ
# ============================================================================
class PestDetector:
    def __init__(self):
        model_path = app_dir() / "pest_model.onnx"
        data_path = app_dir() / "pests.json"

        if not model_path.exists():
            raise FileNotFoundError(f"فایل مدل پیدا نشد: {model_path}")
        if not data_path.exists():
            raise FileNotFoundError(f"فایل اطلاعات آفات پیدا نشد: {data_path}")

        self.session = ort.InferenceSession(str(model_path))
        self.input_name = self.session.get_inputs()[0].name

        with open(data_path, encoding="utf-8") as f:
            pest_list = json.load(f)
        self.pests_by_id = {p["id"]: p for p in pest_list}

        self._log_path = logs_dir() / f"detections_{datetime.now():%Y-%m-%d}.csv"
        if not self._log_path.exists():
            with open(self._log_path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(
                    ["Timestamp", "ImagePath", "PestName", "ConfidencePercent", "ProcessingTimeMs"]
                )

    @staticmethod
    def preprocess(image_path: str) -> np.ndarray:
        """بارگذاری، Resize 224x224، نرمال‌سازی ImageNet، خروجی NCHW —
        دقیقاً هماهنگ با training/train_cnn.py."""
        img = Image.open(image_path).convert("RGB")
        img = img.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0        # HWC, 0..1
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD              # نرمال‌سازی ImageNet
        arr = arr.transpose(2, 0, 1)                            # HWC -> CHW
        arr = np.expand_dims(arr, axis=0)                       # -> NCHW
        return arr.astype(np.float32)

    def predict(self, image_path: str):
        start = time.perf_counter()
        tensor = self.preprocess(image_path)
        labels, probs = self.session.run(None, {self.input_name: tensor})
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        idx = int(labels[0])
        class_id = CLASS_ORDER[idx] if 0 <= idx < len(CLASS_ORDER) else "unknown"
        confidence = float(probs[0][idx]) if idx < len(probs[0]) else 0.0
        info = self.pests_by_id.get(class_id)

        self._log(image_path, info.get("nameFa", class_id) if info else class_id,
                   confidence * 100.0, elapsed_ms)

        return {
            "class_id": class_id,
            "confidence": confidence,
            "elapsed_ms": elapsed_ms,
            "info": info,
        }

    def _log(self, image_path, pest_name, confidence_percent, elapsed_ms):
        with open(self._log_path, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                image_path, pest_name, f"{confidence_percent:.2f}", elapsed_ms,
            ])


# ============================================================================
# رابط کاربری
# ============================================================================
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("light")

        self.title("تشخیص‌دهنده آفات گیاهی")
        self.geometry("1040x720")
        self.minsize(880, 600)
        self.configure(fg_color=COLORS["bg"])

        icon_path = app_dir() / "assets" / "icon.ico"
        if sys.platform == "win32" and icon_path.exists():
            try:
                self.iconbitmap(str(icon_path))
            except Exception:
                pass

        self.font_family = resolve_ui_font(self)
        self.selected_image_path = None

        try:
            self.detector = PestDetector()
        except Exception as ex:
            messagebox.showerror(
                "خطای راه‌اندازی",
                f"خطا در راه‌اندازی برنامه:\n{ex}\n\n"
                "بررسی کنید فایل‌های pest_model.onnx و pests.json کنار "
                "app.py (یا exe) موجود باشند.",
            )
            self.destroy()
            sys.exit(1)

        self._build_ui()

    # ------------------------------------------------------------------
    def f(self, size, weight="normal", slant="roman"):
        # Tk font sizes باید عدد صحیح باشند؛ اینجا coerce می‌کنیم تا هرجای
        # کد سایز اعشاری (مثل 11.5) داده بشه، خطای TclError نگیریم.
        return ctk.CTkFont(family=self.font_family, size=int(round(size)), weight=weight, slant=slant)

    def _build_ui(self):
        root_pad = ctk.CTkFrame(self, fg_color="transparent")
        root_pad.pack(fill="both", expand=True, padx=20, pady=20)

        self._build_header(root_pad)

        main = ctk.CTkFrame(root_pad, fg_color="transparent")
        main.pack(fill="both", expand=True, pady=(16, 16))
        main.grid_columnconfigure(0, weight=115)   # نتیجه (چپ)
        main.grid_columnconfigure(1, weight=100)   # عکس (راست)
        main.grid_rowconfigure(0, weight=1)

        self._build_result_panel(main).grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        self._build_image_panel(main).grid(row=0, column=1, sticky="nsew", padx=(9, 0))

        self._build_status_bar(root_pad)

    def _card(self, parent):
        return ctk.CTkFrame(parent, fg_color=COLORS["card"], corner_radius=14,
                             border_width=1, border_color=COLORS["border"])

    def _build_header(self, parent):
        header = ctk.CTkFrame(parent, fg_color="transparent")
        header.pack(fill="x")

        badge = ctk.CTkFrame(header, width=46, height=46, corner_radius=13, fg_color=COLORS["primary"])
        badge.pack(side="right")
        badge.pack_propagate(False)
        ctk.CTkLabel(badge, text="🌿", font=self.f(20), text_color="white").pack(expand=True)

        text_col = ctk.CTkFrame(header, fg_color="transparent")
        text_col.pack(side="right", padx=(0, 14))
        ctk.CTkLabel(text_col, text="تشخیص آفت گیاهی با هوش مصنوعی", font=self.f(20, "bold"),
                     text_color=COLORS["text_dark"]).pack(anchor="e")
        ctk.CTkLabel(text_col, text="نسخه آزمایشی — فاز ۱ (Proof of Concept)", font=self.f(12),
                     text_color=COLORS["text_muted"]).pack(anchor="e", pady=(3, 0))

    def _build_image_panel(self, parent):
        card = self._card(parent)
        card.grid_rowconfigure(0, weight=1)
        card.grid_columnconfigure(0, weight=1)

        self.dropzone = ctk.CTkFrame(card, fg_color=COLORS["dropzone_bg"], corner_radius=12,
                                      border_width=2, border_color=COLORS["dropzone_border"])
        self.dropzone.grid(row=0, column=0, sticky="nsew", padx=18, pady=(18, 12))
        self.dropzone.grid_propagate(False)
        self.dropzone.bind("<Button-1>", lambda e: self.select_image())

        self.placeholder_label = ctk.CTkLabel(
            self.dropzone,
            text="🍃\n\nبرای انتخاب عکس کلیک کنید\n\nJPG · JPEG · PNG",
            font=self.f(13), text_color=COLORS["text_faint"], justify="center",
        )
        self.placeholder_label.place(relx=0.5, rely=0.5, anchor="center")
        self.placeholder_label.bind("<Button-1>", lambda e: self.select_image())

        self.image_label = ctk.CTkLabel(self.dropzone, text="")
        # تصویر بعداً با place() نشان داده می‌شود

        self.filename_label = ctk.CTkLabel(card, text="", font=self.f(11),
                                            text_color=COLORS["text_muted"])
        self.filename_label.grid(row=1, column=0, sticky="e", padx=20)

        self.detect_button = ctk.CTkButton(
            card, text="تشخیص آفت", font=self.f(15, "bold"), height=46, corner_radius=10,
            fg_color=COLORS["primary"], hover_color=COLORS["primary_hover"],
            state="disabled", command=self.run_detection,
        )
        self.detect_button.grid(row=2, column=0, sticky="ew", padx=18, pady=(10, 18))
        return card

    def _build_result_panel(self, parent):
        card = self._card(parent)
        self.result_card = card

        self.empty_state = ctk.CTkLabel(
            card, text="🔎\n\nپس از انتخاب تصویر و لمس «تشخیص آفت»،\nنتیجه اینجا نمایش داده می‌شود.",
            font=self.f(13), text_color=COLORS["text_faint"], justify="center",
        )
        self.empty_state.place(relx=0.5, rely=0.5, anchor="center")

        self.result_scroll = ctk.CTkScrollableFrame(card, fg_color="transparent")
        # با place() بعد از اولین نتیجه نشان داده می‌شود

        self.warning_banner = ctk.CTkFrame(self.result_scroll, fg_color=COLORS["warn_bg"], corner_radius=10)
        self.warning_label = ctk.CTkLabel(
            self.warning_banner, text="", font=self.f(11.5), text_color=COLORS["warn_text"],
            wraplength=380, justify="right",
        )
        self.warning_label.pack(padx=12, pady=10, anchor="e")

        header_row = ctk.CTkFrame(self.result_scroll, fg_color="transparent")
        header_row.pack(fill="x", pady=(0, 4), padx=18)
        header_row.grid_columnconfigure(0, weight=1)
        self.header_row = header_row

        name_col = ctk.CTkFrame(header_row, fg_color="transparent")
        name_col.grid(row=0, column=0, sticky="e")
        ctk.CTkLabel(name_col, text="نتیجه تشخیص", font=self.f(11.5),
                     text_color=COLORS["text_faint"]).pack(anchor="e")
        self.pest_name_label = ctk.CTkLabel(name_col, text="", font=self.f(21, "bold"),
                                             text_color=COLORS["text_dark"], wraplength=380, justify="right")
        self.pest_name_label.pack(anchor="e", pady=(2, 0))
        self.sci_name_label = ctk.CTkLabel(name_col, text="", font=self.f(13, slant="italic"),
                                            text_color=COLORS["text_muted"])
        self.sci_name_label.pack(anchor="e")

        self.chip = ctk.CTkLabel(header_row, text="", font=self.f(11.5, "bold"), text_color="white",
                                  fg_color=COLORS["primary"], corner_radius=14, width=90, height=26)
        self.chip.grid(row=0, column=1, sticky="ne", padx=(0, 4))

        self.progress = ctk.CTkProgressBar(self.result_scroll, height=16, corner_radius=8,
                                            progress_color=COLORS["primary"], fg_color="#EEF1EF")
        self.progress.set(0)
        self.progress.pack(fill="x", pady=(16, 4), padx=18)
        self.progress_text = ctk.CTkLabel(self.result_scroll, text="", font=self.f(10.5, "bold"),
                                           text_color=COLORS["text_muted"])
        self.progress_text.pack(anchor="center", pady=(0, 14))

        desc_box = ctk.CTkFrame(self.result_scroll, fg_color=COLORS["dropzone_bg"], corner_radius=10)
        desc_box.pack(fill="x", pady=(0, 10), padx=18)
        ctk.CTkLabel(desc_box, text="توضیح", font=self.f(11.5, "bold"),
                     text_color=COLORS["text_muted"]).pack(anchor="e", padx=14, pady=(12, 4))
        self.description_label = ctk.CTkLabel(desc_box, text="", font=self.f(13), wraplength=380,
                                               justify="right", text_color=COLORS["text_dark"])
        self.description_label.pack(anchor="e", padx=14, pady=(0, 12))

        control_box = ctk.CTkFrame(self.result_scroll, fg_color=COLORS["good_bg"], corner_radius=10)
        control_box.pack(fill="x", pady=(0, 14), padx=18)
        ctk.CTkLabel(control_box, text="🛡 راهکار اولیه کنترل", font=self.f(11.5, "bold"),
                     text_color=COLORS["primary_dark"]).pack(anchor="e", padx=14, pady=(12, 4))
        self.control_label = ctk.CTkLabel(control_box, text="", font=self.f(13), wraplength=380,
                                          justify="right", text_color=COLORS["text_dark"])
        self.control_label.pack(anchor="e", padx=14, pady=(0, 12))

        self.processing_time_label = ctk.CTkLabel(self.result_scroll, text="", font=self.f(11),
                                                    text_color=COLORS["text_faint"])
        self.processing_time_label.pack(anchor="e", padx=18)

        return card

    def _build_status_bar(self, parent):
        bar = self._card(parent)
        bar.pack(fill="x")
        row = ctk.CTkFrame(bar, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=10)

        self.status_dot = ctk.CTkLabel(row, text="●", font=self.f(12), text_color=COLORS["primary"])
        self.status_dot.pack(side="right", padx=(8, 0))
        self.status_label = ctk.CTkLabel(row, text="آماده. یک تصویر انتخاب کنید.", font=self.f(12),
                                          text_color=COLORS["text_muted"])
        self.status_label.pack(side="right")

    # ------------------------------------------------------------------
    def select_image(self):
        path = filedialog.askopenfilename(
            title="انتخاب تصویر گیاه آسیب‌دیده",
            filetypes=[("تصاویر", "*.jpg *.jpeg *.png")],
        )
        if not path:
            return
        self._load_preview(path)

    def _load_preview(self, path: str):
        try:
            img = Image.open(path)
            dz_w = self.dropzone.winfo_width()
            dz_h = self.dropzone.winfo_height()
            max_w = (dz_w - 24) if dz_w > 60 else 380
            max_h = (dz_h - 24) if dz_h > 60 else 380
            img.thumbnail((max_w, max_h))
            ctk_img = ctk.CTkImage(light_image=img, size=img.size)
            self.image_label.configure(image=ctk_img, text="")
            self.image_label.image = ctk_img
            self.image_label.place(relx=0.5, rely=0.5, anchor="center")
            self.placeholder_label.place_forget()

            self.filename_label.configure(text="📎 " + os.path.basename(path))
            self.selected_image_path = path
            self.detect_button.configure(state="normal")

            self.result_scroll.place_forget()
            self.empty_state.place(relx=0.5, rely=0.5, anchor="center")
            self._set_status(f"تصویر انتخاب شد: {os.path.basename(path)}", error=False)
        except Exception as ex:
            self._set_status("خطا در بارگذاری تصویر.", error=True)
            messagebox.showwarning("خطا", f"این فایل به‌عنوان تصویر قابل نمایش نیست:\n{ex}")

    def run_detection(self):
        if not self.selected_image_path:
            return

        self._set_busy(True)
        self.update_idletasks()
        try:
            result = self.detector.predict(self.selected_image_path)
            self._display_result(result)
            self._set_status("تشخیص با موفقیت انجام شد و در لاگ ثبت گردید.", error=False)
        except Exception as ex:
            self._set_status("خطا در تشخیص.", error=True)
            messagebox.showerror("خطا", f"در فرآیند تشخیص خطایی رخ داد:\n{ex}")
        finally:
            self._set_busy(False)

    def _display_result(self, result):
        info = result["info"]
        confidence = result["confidence"]

        self.empty_state.place_forget()
        self.result_scroll.place(x=0, y=0, relwidth=1, relheight=1)

        name_fa = info.get("nameFa", result["class_id"]) if info else result["class_id"]
        sci = info.get("scientificName", "") if info else ""
        desc = (info.get("description") or "").strip() if info else ""
        control = (info.get("control") or "").strip() if info else ""

        self.pest_name_label.configure(text=name_fa)
        self.sci_name_label.configure(text=sci)
        self.description_label.configure(
            text=desc or "توضیحی برای این آفت در پایگاه اطلاعاتی ثبت نشده است.")
        self.control_label.configure(
            text=control or "راهکار کنترلی برای این آفت هنوز در پایگاه اطلاعاتی ثبت نشده است.")
        self.processing_time_label.configure(text=f"مدت زمان پردازش: {result['elapsed_ms']} میلی‌ثانیه")

        self.progress.set(confidence)
        self.progress_text.configure(text=f"{confidence * 100:.1f}%")

        if confidence >= HIGH_CONF_THRESHOLD:
            color, label = COLORS["conf_high"], "اطمینان بالا"
        elif confidence >= MEDIUM_CONF_THRESHOLD:
            color, label = COLORS["conf_med"], "اطمینان متوسط"
        else:
            color, label = COLORS["conf_low"], "اطمینان کم"
        self.progress.configure(progress_color=color)
        self.chip.configure(fg_color=color, text=label)

        if confidence < LOW_CONF_WARNING_THRESHOLD:
            self.warning_banner.pack(fill="x", pady=(0, 16), padx=18, before=self.header_row)
            self.warning_label.configure(
                text="سطح اطمینان مدل پایین است. مدل فعلی روی ۱٬۳۴۸ تصویر (۵ کلاس — ۴۲۰ عکس واقعی به‌علاوه‌ی "
                     "نسخه‌های augment‌شده برای متعادل‌سازی کلاس‌ها) با یک CNN واقعی "
                     "(MobileNetV2 با transfer learning) آموزش دیده و دقت صادقانه‌ی آن روی داده‌ی "
                     "اعتبارسنجی حدود ۷۱٪ است (در برابر ۲۰٪ حدس تصادفی) — برای مصارف واقعی، تشخیص را "
                     "با یک منبع معتبر تأیید کنید."
            )
        else:
            self.warning_banner.pack_forget()

    def _set_status(self, text, error=False):
        self.status_label.configure(text=text)
        self.status_dot.configure(text_color=COLORS["conf_low"] if error else COLORS["primary"])

    def _set_busy(self, busy: bool):
        self.detect_button.configure(state="disabled" if busy else "normal")
        if busy:
            self._set_status("در حال پردازش تصویر...", error=False)
        self.configure(cursor="watch" if busy else "")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
