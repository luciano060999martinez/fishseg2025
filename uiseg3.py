# infer_gui.py
# -*- coding: utf-8 -*-
import os
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image, ImageTk  # vistas

# ===== Config =====
CKPT_PATH = "checkpoints/best_miou_v5.pth"   # <-- AJUSTAR si tu nombre difiere
DEFAULT_OUT = "preds"
USE_TTA_DEFAULT = True
PREFERRED_DEVICE = "cuda"                 # "cuda" o "cpu"
MAX_PREVIEW_SIDE = 360                    # tamaño máximo de vista previa (px)

# ===== Normalización (igual que entrenamiento) =====
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ===== Colores BGR =====
BGR_BLACK = (0, 0, 0)
BGR_RED   = (0, 0, 255)
BGR_GREEN = (0, 255, 0)
BGR_BLUE  = (255, 0, 0)

# ===== Utilidades =====
def _norm_label_to_name(label_to_name):
    if label_to_name is None:
        return None
    if isinstance(label_to_name, list):
        return {i+1: n for i, n in enumerate(label_to_name)}
    out = {}
    for k, v in label_to_name.items():
        try:
            out[int(k)] = v
        except Exception:
            continue
    return out

def build_palette(num_classes, label_to_name=None):
    pal = {0: BGR_BLACK}
    label_to_name = _norm_label_to_name(label_to_name)

    def is_head(name):
        n = name.lower()
        return any(t in n for t in ["cabe", "head", "cara", "rostro"])
    def is_body(name):
        n = name.lower()
        return any(t in n for t in ["cuerpo", "body", "tronco"])
    def is_tail_or_fin(name):
        n = name.lower()
        return any(t in n for t in ["cola", "tail", "aleta", "aletas", "fin", "fins"])

    if label_to_name:
        for i in range(1, num_classes + 1):
            name = str(label_to_name.get(i, ""))
            if is_head(name):
                pal[i] = BGR_RED
            elif is_body(name):
                pal[i] = BGR_GREEN
            elif is_tail_or_fin(name):
                pal[i] = BGR_BLUE
            else:
                pal[i] = (128, 128, 128)
        return pal

    mapping = {1: BGR_GREEN, 2: BGR_BLUE, 3: BGR_RED}
    for i in range(1, num_classes + 1):
        pal[i] = mapping.get(i, (128, 128, 128))
    return pal

def colorize_mask(mask_np, palette):
    h, w = mask_np.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for k in np.unique(mask_np):
        out[mask_np == k] = palette.get(int(k), BGR_BLACK)
    return out

def load_model_and_meta(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt.get("config", {})
    label_to_name = _norm_label_to_name(ckpt.get("label_to_name", None))

    num_classes_no_bg = len(label_to_name) if label_to_name is not None else 3
    classes_total = num_classes_no_bg + 1  # + fondo

    encoder_name = cfg.get("ENCODER_NAME", "resnet50")
    image_size   = tuple(cfg.get("IMAGE_SIZE", (256, 256)))

    model = smp.DeepLabV3Plus(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=3,
        classes=classes_total
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    return model, image_size, label_to_name, classes_total

def preprocess_image(img_rgb, size):
    ih, iw = img_rgb.shape[:2]
    img_resized = cv2.resize(img_rgb, size, interpolation=cv2.INTER_LINEAR)
    img = img_resized.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)  # [C,H,W]
    ten = torch.from_numpy(img).unsqueeze(0)
    return ten, (ih, iw)

@torch.no_grad()
def predict_mask(model, image_tensor, orig_hw, device, use_tta=False):
    image_tensor = image_tensor.to(device, non_blocking=True)
    if device.type == "cuda":
        ctx = torch.autocast("cuda", dtype=torch.float16)
    else:
        ctx = torch.autocast("cpu", dtype=torch.bfloat16)

    with ctx:
        logits = model(image_tensor)
        if use_tta:
            logits_f = model(torch.flip(image_tensor, dims=[3]))
            logits_f = torch.flip(logits_f, dims=[3])
            logits = (logits + logits_f) / 2

    pred = torch.argmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    ih, iw = orig_hw
    pred = cv2.resize(pred, (iw, ih), interpolation=cv2.INTER_NEAREST)
    return pred

def is_image_file(p: Path):
    return p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def cv_bgr_to_tk(img_bgr, max_side=MAX_PREVIEW_SIDE):
    """Convierte BGR (OpenCV) a PhotoImage para mostrar en Tk, con resize."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        rgb = cv2.resize(rgb, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    pil = Image.fromarray(rgb)
    return ImageTk.PhotoImage(pil)

# ===== Interfaz Tkinter =====
class InferenceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Inferencia de Segmentación de Peces (DeepLabV3+)")
        self.root.geometry("1120x700")

        # Estado
        self.device = None
        self.model = None
        self.net_size = None
        self.label_to_name = None
        self.classes_total = None
        self.palette = None

        self.input_dir = tk.StringVar()
        self.output_dir = tk.StringVar(value=DEFAULT_OUT)
        self.use_tta = tk.BooleanVar(value=USE_TTA_DEFAULT)

        # Qué guardar (IDs 16-bit apagado por defecto)
        self.save_overlay = tk.BooleanVar(value=True)
        self.save_color = tk.BooleanVar(value=True)
        self.save_gray = tk.BooleanVar(value=False)
        self.save_ids16 = tk.BooleanVar(value=False)

        # Lista de PREVIEWS en memoria
        self.items = []     # cada item: {"name":str, "orig":bgr, "overlay":bgr, "mask":bgr}
        self.cur_idx = -1   # índice actual

        # UI
        frm = ttk.Frame(root, padding=12)
        frm.pack(fill="both", expand=True)

        # Modelo / Dispositivo
        self.status_model = ttk.Label(frm, text="Modelo: (no cargado)")
        self.status_model.grid(row=0, column=0, columnspan=5, sticky="w", pady=(0,6))

        # Selección de carpeta de entrada
        ttk.Label(frm, text="Carpeta de imágenes:").grid(row=1, column=0, sticky="w")
        ent_in = ttk.Entry(frm, textvariable=self.input_dir, width=60)
        ent_in.grid(row=1, column=1, columnspan=3, sticky="we", padx=6)
        ttk.Button(frm, text="Elegir...", command=self.browse_input).grid(row=1, column=4, sticky="e")

        # Selección de carpeta de salida
        ttk.Label(frm, text="Carpeta de salida:").grid(row=2, column=0, sticky="w", pady=(6,0))
        ent_out = ttk.Entry(frm, textvariable=self.output_dir, width=60)
        ent_out.grid(row=2, column=1, columnspan=3, sticky="we", padx=6, pady=(6,0))
        ttk.Button(frm, text="Elegir...", command=self.browse_output).grid(row=2, column=4, sticky="e", pady=(6,0))

        # Opciones
        opt_frame = ttk.Frame(frm)
        opt_frame.grid(row=3, column=0, columnspan=5, sticky="w", pady=(8,8))
        ttk.Checkbutton(opt_frame, text="Usar TTA (flip horizontal)", variable=self.use_tta).grid(row=0, column=0, padx=(0,12))
        ttk.Checkbutton(opt_frame, text="Guardar Overlay", variable=self.save_overlay).grid(row=0, column=1, padx=(0,12))
        ttk.Checkbutton(opt_frame, text="Guardar máscara coloreada", variable=self.save_color).grid(row=0, column=2, padx=(0,12))
        ttk.Checkbutton(opt_frame, text="Guardar máscara en grises (índice)", variable=self.save_gray).grid(row=0, column=3, padx=(0,12))
        #ttk.Checkbutton(opt_frame, text="Guardar IDs 16-bit", variable=self.save_ids16).grid(row=0, column=4, padx=(0,12))
        ttk.Button(frm, text="Procesar carpeta", command=self.run_clicked).grid(row=3, column=4, sticky="e")

        # Barra de progreso
        self.pbar = ttk.Progressbar(frm, orient="horizontal", mode="determinate")
        self.pbar.grid(row=4, column=0, columnspan=5, sticky="we", pady=(8,6))

        # Panel de previsualización con 3 vistas
        prev = ttk.LabelFrame(frm, text="Vista previa (Original / Overlay / Máscara)")
        prev.grid(row=5, column=0, columnspan=5, sticky="nsew", pady=(6,6))
        self.prev_orig   = ttk.Label(prev, text="Original")
        self.prev_overlay = ttk.Label(prev, text="Overlay")
        self.prev_mask    = ttk.Label(prev, text="Máscara")
        self.prev_orig.grid(row=0, column=0, padx=8, pady=8)
        self.prev_overlay.grid(row=0, column=1, padx=8, pady=8)
        self.prev_mask.grid(row=0, column=2, padx=8, pady=8)

        # Controles de navegación
        nav = ttk.Frame(prev)
        nav.grid(row=1, column=0, columnspan=3, pady=(8,0))
        ttk.Button(nav, text="⟨ Anterior", command=self.show_prev).grid(row=0, column=0, padx=6)
        ttk.Button(nav, text="Siguiente ⟩", command=self.show_next).grid(row=0, column=2, padx=6)
        self.lbl_index = ttk.Label(nav, text="0 / 0")
        self.lbl_index.grid(row=0, column=1, padx=10)

        # Log
        self.txt = tk.Text(frm, height=10, wrap="word")
        self.txt.grid(row=6, column=0, columnspan=5, sticky="nsew")
        vsb = ttk.Scrollbar(frm, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=vsb.set)
        vsb.grid(row=6, column=5, sticky="ns")

        # Resizable cols/rows
        for c in (1,2,3):
            frm.columnconfigure(c, weight=1)
        frm.rowconfigure(6, weight=1)
        prev.columnconfigure(0, weight=1)
        prev.columnconfigure(1, weight=1)
        prev.columnconfigure(2, weight=1)

        # referencias a PhotoImage (para que no las recolecte GC)
        self._img_orig = None
        self._img_overlay = None
        self._img_mask = None

        # Cargar modelo (en hilo)
        threading.Thread(target=self.load_model_thread, daemon=True).start()

    # -------- util ui --------
    def log(self, msg):
        self.txt.insert("end", msg + "\n")
        self.txt.see("end")
        self.root.update_idletasks()

    def browse_input(self):
        d = filedialog.askdirectory(title="Elegí la carpeta con imágenes")
        if d:
            self.input_dir.set(d)

    def browse_output(self):
        d = filedialog.askdirectory(title="Elegí la carpeta de salida")
        if d:
            self.output_dir.set(d)

    def load_model_thread(self):
        try:
            if torch.cuda.is_available() and PREFERRED_DEVICE == "cuda":
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
            self.status_model.config(text=f"Cargando modelo en {self.device} ...")
            self.root.update_idletasks()

            self.model, self.net_size, self.label_to_name, self.classes_total = load_model_and_meta(CKPT_PATH, self.device)
            self.palette = build_palette(self.classes_total - 1, self.label_to_name)

            gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
            self.status_model.config(text=f"Modelo cargado ✔  |  Dispositivo: {gpu_name}  |  NetSize: {self.net_size}")
            self.log(f"[INFO] Modelo cargado desde {CKPT_PATH}")
        except Exception as e:
            self.status_model.config(text="Error al cargar el modelo")
            messagebox.showerror("Error", f"No se pudo cargar el modelo:\n{e}")

    # -------- navegación --------
    def update_preview_index(self):
        n = len(self.items)
        if n == 0 or not (0 <= self.cur_idx < n):
            self.lbl_index.config(text="0 / 0")
            return
        item = self.items[self.cur_idx]
        self.lbl_index.config(text=f"{self.cur_idx+1} / {n}  —  {item['name']}")

        # Convertir a PhotoImage
        self._img_orig    = cv_bgr_to_tk(item["orig"])
        self._img_overlay = cv_bgr_to_tk(item["overlay"])
        self._img_mask    = cv_bgr_to_tk(item["mask"])

        self.prev_orig.config(image=self._img_orig)
        self.prev_overlay.config(image=self._img_overlay)
        self.prev_mask.config(image=self._img_mask)

    def show_prev(self):
        if self.items:
            self.cur_idx = (self.cur_idx - 1) % len(self.items)
            self.update_preview_index()

    def show_next(self):
        if self.items:
            self.cur_idx = (self.cur_idx + 1) % len(self.items)
            self.update_preview_index()

    # -------- procesamiento --------
    def run_clicked(self):
        in_dir = self.input_dir.get().strip()
        out_dir = self.output_dir.get().strip() or DEFAULT_OUT
        if not in_dir:
            messagebox.showwarning("Falta carpeta", "Seleccioná una carpeta de imágenes de entrada.")
            return
        if self.model is None:
            messagebox.showwarning("Modelo no cargado", "Esperá a que el modelo termine de cargar.")
            return

        # limpiar previews previas
        self.items.clear()
        self.cur_idx = -1
        self.update_preview_index()

        t = threading.Thread(target=self.process_folder, args=(in_dir, out_dir, self.use_tta.get()), daemon=True)
        t.start()

    def process_folder(self, in_dir, out_dir, use_tta):
        try:
            in_path = Path(in_dir)
            files = [p for p in in_path.iterdir() if p.is_file() and is_image_file(p)]
            if not files:
                self.log("[WARN] No se encontraron imágenes en la carpeta.")
                return

            os.makedirs(out_dir, exist_ok=True)
            self.pbar.configure(maximum=len(files), value=0)
            self.log(f"[INFO] Procesando {len(files)} imágenes...")
            for i, p in enumerate(files, start=1):
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    self.log(f"[WARN] No se pudo leer: {p.name}")
                    self.pbar.step(1); continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                ten, orig_hw = preprocess_image(rgb, self.net_size)
                pred = predict_mask(self.model, ten, orig_hw, self.device, use_tta=use_tta)

                # construir salidas
                mask_bgr = colorize_mask(pred, self.palette)
                overlay = cv2.addWeighted(bgr, 0.6, mask_bgr, 0.4, 0)

                # opcionales de guardado
                stem = Path(p).stem
                if self.save_color.get():
                    cv2.imwrite(str(Path(out_dir) / f"{stem}_mask.png"), mask_bgr)
                if self.save_overlay.get():
                    cv2.imwrite(str(Path(out_dir) / f"{stem}_overlay.png"), overlay)
                if self.save_gray.get():
                    classes_total = self.classes_total
                    scale = 255 // max(1, (classes_total - 1))
                    pred_vis = (pred * scale).astype(np.uint8)
                    cv2.imwrite(str(Path(out_dir) / f"{stem}_mask_index_vis.png"), pred_vis)
                if self.save_ids16.get():
                    cv2.imwrite(str(Path(out_dir) / f"{stem}_mask_ids.png"), pred.astype(np.uint16))

                # guardar preview en memoria y refrescar UI al instante
                self.items.append({"name": p.name, "orig": bgr, "overlay": overlay, "mask": mask_bgr})
                self.cur_idx = len(self.items) - 1
                self.root.after(0, self.update_preview_index)

                self.log(f"[OK] {p.name}")
                self.pbar.step(1)

            # Leyenda
            if self.label_to_name:
                legend_path = Path(out_dir) / "legend.txt"
                with open(legend_path, "w", encoding="utf-8") as f:
                    f.write("ID\tNombre\tColor(B,G,R)\n")
                    f.write("0\tFondo\t(0,0,0)\n")
                    for i in range(1, self.classes_total):
                        f.write(f"{i}\t{self.label_to_name.get(i, f'class_{i}')}\t{self.palette[i]}\n")
                self.log(f"[INFO] Leyenda guardada en {legend_path}")

            self.log("[DONE] Proceso finalizado.")
        except Exception as e:
            messagebox.showerror("Error", f"Ocurrió un error durante el proceso:\n{e}")

def main():
    root = tk.Tk()
    app = InferenceApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
