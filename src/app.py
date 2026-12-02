"""Inspect occupancy in a six-slot tray, via desktop UI or the command line."""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from src.data import CENTERS
from src.model import load_model, open_tray, patches

FILLED_COLOR = "#34d399"
EMPTY_COLOR = "#fbbf24"


@torch.inference_mode()
def predict(model, image):
    return model(patches(image)).sigmoid().numpy()


def annotate(image, scores, threshold):
    """Draw the same occupancy result used for both viewing and exporting."""
    width, height = 750, 520
    scale = width / image.width
    canvas = Image.new("RGB", (width, height + 116), "#142126")
    canvas.paste(image.resize((width, height), Image.Resampling.LANCZOS), (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    title = ImageFont.load_default(size=26)
    filled = scores >= threshold
    for index, ((x, y), score, occupied) in enumerate(zip(CENTERS, scores, filled), 1):
        x, y = round(x * scale), round(y * scale)
        radius = round(33 * scale)
        color = FILLED_COLOR if occupied else EMPTY_COLOR
        draw.rounded_rectangle((x-radius, y-radius, x+radius, y+radius), radius=14, outline=color, width=3)
        draw.rounded_rectangle((x-radius, y-radius, x-radius+78, y-radius+28), radius=5, fill="#142126")
        draw.text((x-radius+6, y-radius+3), f"{index}  {score:.2f}", fill=color, font=font)
    count = int(filled.sum())
    missing = len(CENTERS) - count
    color = EMPTY_COLOR if missing else FILLED_COLOR
    status = f"ADD {missing} TOKEN{'S' if missing > 1 else ''}" if missing else "TRAY COMPLETE"
    draw.text((24, height + 19), f"{count} / {len(CENTERS)} occupied", fill="white", font=title)
    draw.text((width - 24, height + 23), status, anchor="ra", fill=color, font=font)
    draw.text((24, height + 67), "Green  Occupied", fill=FILLED_COLOR, font=font)
    draw.text((213, height + 67), "Amber  Empty", fill=EMPTY_COLOR, font=font)
    draw.text((width - 24, height + 67), f"Model threshold  {threshold:.2f}",
              anchor="ra", fill="#d7e4e6", font=font)
    return canvas


def write_result(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path, format="PNG")


def inspect_path(path, model, threshold):
    image = open_tray(path)
    scores = predict(model, image)
    count = int((scores >= threshold).sum())
    missing = len(CENTERS) - count
    message = f"Có {count}/{len(CENTERS)} xu. "
    message += f"Cần bổ sung {missing} xu." if missing else "Khay đã đủ xu."
    return annotate(image, scores, threshold), message


def run_desktop(model, threshold):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import ImageTk

    window = tk.Tk()
    window.title("Khay 6 xu")
    window.minsize(680, 710)
    window.configure(padx=24, pady=20, bg="#edf4f3")
    heading = tk.Label(window, text="Kiểm kê khay 6 xu", font=("Segoe UI", 23, "bold"),
                       anchor="w", bg="#edf4f3", fg="#142126")
    heading.pack(fill="x")
    tk.Label(window, text="Chọn ảnh chụp từ trên xuống, đã cắt sát mép khay 2 × 3.",
             anchor="w", bg="#edf4f3", fg="#3e565a", font=("Segoe UI", 11)).pack(fill="x", pady=(4, 15))
    actions = tk.Frame(window, bg="#edf4f3")
    actions.pack(fill="x")
    status = tk.Label(window, text="Chưa chọn ảnh", bg="#edf4f3", fg="#142126",
                      anchor="w", font=("Segoe UI", 13, "bold"))
    status.pack(fill="x", pady=(14, 8))
    preview = tk.Label(window, bg="#d7e4e6", fg="#3e565a", text="Ảnh khay và kết quả sẽ xuất hiện ở đây.")
    preview.pack(fill="both", expand=True)
    result = None
    photo = None

    def choose():
        nonlocal result, photo
        filename = filedialog.askopenfilename(
            title="Chọn ảnh khay", filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.webp"), ("Tất cả tệp", "*.*")]
        )
        if not filename:
            return
        try:
            result, message = inspect_path(Path(filename), model, threshold)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            messagebox.showerror("Không mở được ảnh", str(error))
            return
        displayed = result.copy()
        displayed.thumbnail((615, 540), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(displayed)
        preview.configure(image=photo, text="")
        status.configure(text=message)
        save_button.configure(state="normal")

    def save():
        filename = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if filename:
            destination = Path(filename)
            if destination.suffix.lower() != ".png":
                messagebox.showerror("Không lưu được kết quả", "Hãy dùng phần mở rộng .png.")
                return
            try:
                write_result(result, destination)
            except OSError as error:
                messagebox.showerror("Không lưu được kết quả", str(error))

    ttk.Button(actions, text="Chọn ảnh", command=choose).pack(side="left")
    save_button = ttk.Button(actions, text="Lưu kết quả", state="disabled", command=save)
    save_button.pack(side="left", padx=(8, 0))
    window.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", help="input image; omit to open the desktop UI")
    parser.add_argument("--output", type=Path, help="save an annotated PNG")
    args = parser.parse_args()
    if args.output and (not args.image or args.output.suffix.lower() != ".png"):
        parser.error("--output requires an input image and a .png output path")
    if args.output and args.output.resolve() == args.image.resolve():
        parser.error("Choose a different path for the output PNG")
    torch.set_num_threads(2)
    try:
        model, config = load_model()
        if args.image is None:
            run_desktop(model, config["threshold"])
        else:
            result, message = inspect_path(args.image, model, config["threshold"])
            if args.output:
                write_result(result, args.output)
            if sys.stdout.encoding.lower().replace("-", "") != "utf8":
                sys.stdout.reconfigure(encoding="utf-8")
            print(message)
    except UnidentifiedImageError:
        parser.exit(1, "Lỗi: Tệp đầu vào không phải ảnh được hỗ trợ.\n")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.exit(1, f"Lỗi: {error}\n")


if __name__ == "__main__":
    main()
