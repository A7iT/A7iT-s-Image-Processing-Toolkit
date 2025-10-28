import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageFilter, ImageOps, ImageEnhance
import cv2
import numpy as np
from pathlib import Path
import os
import sys
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# Set appearance mode and color theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Try to import Windows acrylic blur
try:
    from BlurWindow.blurWindow import blur
    BLUR_AVAILABLE = True
except:
    BLUR_AVAILABLE = False


class ImageProcessingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("A7iT's Image Processing Toolkit")

        # Get screen dimensions and set adaptive window size
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()

        window_width = max(900, min(1600, int(screen_width * 0.9)))
        window_height = max(600, min(900, int(screen_height * 0.85)))

        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")
        self.root.minsize(800, 550)

        # Apply Windows 11 Acrylic Blur effect
        if BLUR_AVAILABLE:
            try:
                self.root.after(100, lambda: blur(self.root.winfo_id(), Acrylic=True, Dark=True))
            except:
                pass

        self.root.attributes('-alpha', 0.97)

        # Variables
        self.original_image = None
        self.processed_image = None
        self.zoom_level = 1.0
        self.is_comparing = False
        self.image_path = None
        self.base_display_size = None
        self.algorithm_buttons = []
        self.export_button = None
        self.resize_state = 0
        self.resize_button = None
        self.canvas_frame = None
        self.show_histogram = False
        self.histogram_type = None  # Track histogram type: 'histogram', 'threshold', 'gamma'

        # Colors
        self.bg_dark = "#0d0d0d"
        self.bg_secondary = "#1a1a1a"
        self.bg_tertiary = "#252525"
        self.bg_glass = "#1a1a1a"
        self.accent_color = "#0078d4"

        # Fonts
        try:
            self.custom_font = ("Aquarist", 12)
            self.title_font = ("Aquarist", 14, "bold")
            self.button_font = ("Aquarist", 11)
        except:
            self.custom_font = ("Segoe UI", 12)
            self.title_font = ("Segoe UI", 14, "bold")
            self.button_font = ("Segoe UI", 11)

        self.setup_ui()

        # Bind resize
        self.root.bind('<Configure>', self.on_window_resize)
        self.last_width = window_width
        self.last_height = window_height

    def on_window_resize(self, event):
        if event.widget == self.root:
            current_width = self.root.winfo_width()
            current_height = self.root.winfo_height()

            if abs(current_width - self.last_width) > 50 or abs(current_height - self.last_height) > 50:
                self.last_width = current_width
                self.last_height = current_height

                self.resize_ui_elements(current_width, current_height)

                if self.original_image:
                    self.calculate_base_size()
                    self.refresh_preview()

    def resize_ui_elements(self, width, height):
        """Scale fonts and buttons dynamically based on window width"""
        scale_factor = min(width / 1200, 1.0)

        new_font_size = max(9, int(11 * scale_factor))
        new_title_size = max(11, int(14 * scale_factor))

        self.button_font = (self.custom_font[0], new_font_size)
        self.title_font = (self.custom_font[0], new_title_size, "bold")

        btn_height = max(35, int(45 * scale_factor))
        btn_width = max(80, int(120 * scale_factor))

        for btn in self.algorithm_buttons + [
            self.import_btn, self.zoom_in_btn, self.zoom_out_btn, self.reset_image_btn, self.reset_zoom_btn, self.export_button
        ]:
            try:
                btn.configure(font=self.button_font, height=btn_height, width=btn_width)
            except:
                pass

    def setup_ui(self):
        main_frame = ctk.CTkFrame(self.root, fg_color="transparent")
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # Main image panel (left)
        left_panel = ctk.CTkFrame(main_frame, fg_color="transparent")
        left_panel.pack(side="left", fill="both", expand=True)

        # Import section
        top_frame = ctk.CTkFrame(left_panel, fg_color=self.bg_glass, corner_radius=20,
                                 border_width=1, border_color="#2d2d2d")
        top_frame.pack(fill="x", pady=(0, 10))

        self.import_btn = ctk.CTkButton(
            top_frame, text="Import Image", command=self.import_image,
            font=self.button_font, width=200, height=40, corner_radius=12,
            fg_color="#1f1f1f", hover_color=self.accent_color, text_color="#ffffff"
        )
        self.import_btn.pack(padx=20, pady=15, side="left")

        # Split preview area
        preview_container = ctk.CTkFrame(left_panel, fg_color="transparent")
        preview_container.pack(fill="x", pady=(0, 10))

        screen_height = self.root.winfo_screenheight()
        preview_height = 280 if screen_height < 720 else (350 if screen_height < 900 else 420)

        # Left preview (Original)
        self.preview_frame_original = ctk.CTkFrame(preview_container, fg_color=self.bg_glass, corner_radius=20,
                                                    border_width=1, border_color="#2d2d2d", height=preview_height)
        self.preview_frame_original.pack(side="left", fill="both", expand=True, padx=(0, 5))
        self.preview_frame_original.pack_propagate(False)

        original_title = ctk.CTkLabel(self.preview_frame_original, text="Original",
                                      font=(self.custom_font[0], 11, "bold"), text_color="#b0b0b0")
        original_title.pack(pady=(8, 0))

        self.preview_label_original = ctk.CTkLabel(self.preview_frame_original, text="No Image Loaded",
                                                    font=self.title_font, text_color="#b0b0b0")
        self.preview_label_original.pack(expand=True, padx=10, pady=10)

        # Right preview (Processed)
        self.preview_frame_processed = ctk.CTkFrame(preview_container, fg_color=self.bg_glass, corner_radius=20,
                                                     border_width=1, border_color="#2d2d2d", height=preview_height)
        self.preview_frame_processed.pack(side="right", fill="both", expand=True, padx=(5, 0))
        self.preview_frame_processed.pack_propagate(False)

        processed_title = ctk.CTkLabel(self.preview_frame_processed, text="Processed",
                                       font=(self.custom_font[0], 11, "bold"), text_color="#b0b0b0")
        processed_title.pack(pady=(8, 0))

        self.preview_label_processed = ctk.CTkLabel(self.preview_frame_processed, text="No Image Loaded",
                                                     font=self.title_font, text_color="#b0b0b0")
        self.preview_label_processed.pack(expand=True, padx=10, pady=10)

        # Controls
        control_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        control_frame.pack(fill="x", pady=(0, 10))

        self.reset_image_btn = ctk.CTkButton(
            control_frame, text="Reset Image", command=self.reset_image,
            font=self.button_font, width=80, height=40, corner_radius=12,
            fg_color="#1f1f1f", hover_color=self.accent_color, text_color="#ffffff", state="disabled"
        )
        self.reset_image_btn.pack(side="left", padx=(0, 5))

        self.reset_zoom_btn = ctk.CTkButton(
            control_frame, text="Reset Zoom", command=self.reset_zoom,
            font=self.button_font, width=80, height=40, corner_radius=12,
            fg_color="#1f1f1f", hover_color=self.accent_color, text_color="#ffffff", state="disabled"
        )
        self.reset_zoom_btn.pack(side="left", padx=(0, 10))

        self.zoom_in_btn = ctk.CTkButton(
            control_frame, text="Zoom +", command=self.zoom_in,
            font=self.button_font, width=80, height=40, corner_radius=12,
            fg_color="#1f1f1f", hover_color=self.accent_color, text_color="#ffffff"
        )
        self.zoom_in_btn.pack(side="left", padx=(0, 5))

        self.zoom_out_btn = ctk.CTkButton(
            control_frame, text="Zoom -", command=self.zoom_out,
            font=self.button_font, width=80, height=40, corner_radius=12,
            fg_color="#1f1f1f", hover_color=self.accent_color, text_color="#ffffff"
        )
        self.zoom_out_btn.pack(side="left")

        # Bottom algorithm section
        bottom_frame = ctk.CTkScrollableFrame(left_panel, fg_color="transparent", height=150)
        bottom_frame.pack(fill="both", expand=True)
        self.setup_algorithm_buttons(bottom_frame)

        # Developer panel (right)
        right_panel = ctk.CTkFrame(main_frame, fg_color=self.bg_glass, corner_radius=20,
                                   border_width=1, border_color="#2d2d2d")
        right_panel.pack(side="right", fill="y", padx=(10, 0))
        screen_width = self.root.winfo_screenwidth()
        right_panel.configure(width=220 if screen_width < 1024 else 280)
        right_panel.pack_propagate(False)
        self.setup_developer_panel(right_panel)

    def setup_developer_panel(self, panel):
        screen_width = self.root.winfo_screenwidth()
        title_size = 12 if screen_width < 1024 else 14
        info_size = 10 if screen_width < 1024 else 12

        title_label = ctk.CTkLabel(panel, text="Developer Info",
                                   font=(self.title_font[0], title_size, "bold"), text_color="#ffffff")
        title_label.pack(pady=(20, 15))

        img_frame = ctk.CTkFrame(panel, fg_color=self.bg_tertiary, corner_radius=15)
        img_frame.pack(pady=15)

        script_dir = os.path.dirname(os.path.abspath(__file__))
        dev_img_path = os.path.join(script_dir, "Atit.png")

        img_size = 140 if screen_width < 1024 else 160
        try:
            dev_img = Image.open(dev_img_path)
            dev_img = dev_img.resize((img_size, img_size), Image.Resampling.LANCZOS)
            dev_photo = ImageTk.PhotoImage(dev_img)
            img_label = ctk.CTkLabel(img_frame, image=dev_photo, text="")
            img_label.image = dev_photo
            img_label.pack(padx=10, pady=10)
        except Exception:
            placeholder = ctk.CTkLabel(img_frame, text="[Photo]",
                                       font=(self.custom_font[0], info_size),
                                       width=img_size, height=img_size,
                                       fg_color=self.bg_tertiary, corner_radius=10)
            placeholder.pack(padx=10, pady=10)

        details_frame = ctk.CTkFrame(panel, fg_color="transparent")
        details_frame.pack(pady=20, padx=15, fill="x")

        info = [("Name:", "Atit Imtiaz"),
                ("ID:", "0812120205101048"),
                ("GitHub:", "A7iT")]

        for label, value in info:
            row = ctk.CTkFrame(details_frame, fg_color="transparent")
            row.pack(fill="x", pady=6)

            ctk.CTkLabel(row, text=label, font=(self.custom_font[0], info_size),
                         text_color="#b0b0b0", anchor="w").pack(side="left")

            if label == "GitHub:":
                link = ctk.CTkLabel(row, text=value, font=(self.custom_font[0], info_size),
                                    text_color=self.accent_color, cursor="hand2")
                link.pack(side="right")
                link.bind("<Button-1>", lambda e: self.open_github())
            else:
                ctk.CTkLabel(row, text=value, font=(self.custom_font[0], info_size),
                             text_color="#ffffff").pack(side="right")

    def setup_algorithm_buttons(self, frame):
        algorithms = [
            ("Negative", self.apply_negative),
            ("Smooth", self.apply_smoothing),
            ("Sharpen", self.apply_sharpening),
            ("Edge Detect", self.apply_edge_detection),
            ("Resize", self.apply_resizing),
            ("Histogram", self.apply_histogram),
            ("Threshold", self.apply_thresholding),
            ("Gamma", self.apply_gamma),
        ]

        for i, (name, command) in enumerate(algorithms):
            row = i // 3
            col = i % 3
            btn = ctk.CTkButton(frame, text=name, command=command,
                                font=self.button_font, height=45, corner_radius=15,
                                fg_color="#1f1f1f", hover_color=self.accent_color,
                                text_color="#ffffff", state="disabled")
            btn.grid(row=row, column=col, padx=5, pady=5, sticky="ew")
            self.algorithm_buttons.append(btn)
            
            if name == "Resize":
                self.resize_button = btn

        self.export_button = ctk.CTkButton(frame, text="Export", command=self.export_image,
                                           font=self.button_font, height=45, corner_radius=15,
                                           fg_color="#178a17", hover_color="#13a113",
                                           text_color="#ffffff", state="disabled")
        self.export_button.grid(row=2, column=2, padx=5, pady=5, sticky="ew")

        for i in range(3):
            frame.grid_columnconfigure(i, weight=1)

    def import_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an Image", filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.gif")]
        )
        if file_path:
            self.image_path = file_path
            self.original_image = Image.open(file_path)
            self.processed_image = None
            self.zoom_level = 1.0
            self.is_comparing = False
            self.resize_state = 0
            self.show_histogram = False
            self.update_resize_button_text()
            self.calculate_base_size()
            self.enable_algorithm_buttons()
            self.export_button.configure(state="disabled")
            self.reset_image_btn.configure(state="normal")
            self.reset_zoom_btn.configure(state="normal")
            self.display_preview()

    def calculate_base_size(self):
        if self.original_image is None:
            return
        self.preview_frame_original.update_idletasks()
        max_width = (self.preview_frame_original.winfo_width() - 20) // 2
        max_height = self.preview_frame_original.winfo_height() - 50
        max_width = max(200, max_width)
        max_height = max(150, max_height)
        img_width, img_height = self.original_image.size
        fit_ratio = min(max_width / img_width, max_height / img_height, 1.0)
        self.base_display_size = (int(img_width * fit_ratio), int(img_height * fit_ratio))

    def enable_algorithm_buttons(self):
        for btn in self.algorithm_buttons:
            btn.configure(state="normal")

    def enable_export_button(self):
        self.export_button.configure(state="normal")

    def clear_histogram_effects(self):
        """Clear histogram display and reset show_histogram flag"""
        self.show_histogram = False
        if self.canvas_frame:
            self.canvas_frame.destroy()
            self.canvas_frame = None

    def display_image_in_frame(self, frame, label, image):
        """Display image in specified frame"""
        if image is None:
            label.configure(image="", text="No Image")
            return
        
        frame.update_idletasks()
        max_width = frame.winfo_width() - 20
        max_height = frame.winfo_height() - 50
        max_width = max(150, max_width)
        max_height = max(100, max_height)
        
        img_width, img_height = image.size
        fit_ratio = min(max_width / img_width, max_height / img_height, 1.0)
        
        display_width = int(img_width * fit_ratio * self.zoom_level)
        display_height = int(img_height * fit_ratio * self.zoom_level)
        
        img = image.resize((display_width, display_height), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        label.configure(image=photo, text="")
        label.image = photo

    def display_preview(self):
        """Display both original and processed images"""
        self.display_image_in_frame(self.preview_frame_original, self.preview_label_original, self.original_image)
        if not self.show_histogram:
            # Clean up any existing histogram canvas
            if self.canvas_frame:
                self.canvas_frame.destroy()
                self.canvas_frame = None
            # Show the processed image
            self.preview_label_processed.pack(expand=True, padx=10, pady=10)
            self.display_image_in_frame(self.preview_frame_processed, self.preview_label_processed, self.processed_image)
        else:
            # Hide the processed image label when showing histogram
            try:
                self.preview_label_processed.pack_forget()
            except:
                pass
            # Canvas frame will be created by show_histogram_graph()

    def zoom_in(self):
        if not self.original_image:
            return
        self.zoom_level = min(self.zoom_level * 1.2, 5.0)
        self.refresh_preview()

    def zoom_out(self):
        if not self.original_image:
            return
        self.zoom_level = max(self.zoom_level / 1.2, 0.2)
        self.refresh_preview()

    def refresh_preview(self):
        self.display_preview()

    def reset_image(self):
        if not self.original_image:
            return
        self.processed_image = None
        self.resize_state = 0
        self.update_resize_button_text()
        self.zoom_level = 1.0
        self.is_comparing = False
        self.clear_histogram_effects()
        self.export_button.configure(state="disabled")
        self.display_preview()

    def reset_zoom(self):
        if not self.original_image:
            return
        self.zoom_level = 1.0
        self.refresh_preview()
    
    def update_resize_button_text(self):
        """Update resize button text to show current state"""
        if self.resize_button:
            if self.resize_state == 0:
                self.resize_button.configure(text="Resize W")
            elif self.resize_state == 1:
                self.resize_button.configure(text="Resize H")
            else:
                self.resize_button.configure(text="Resize Reset")

    def reset_non_histogram_effects(self):
        """Reset processed_image and other effect-related states for histogram operations"""
        self.processed_image = None
        self.resize_state = 0
        self.update_resize_button_text()
        self.is_comparing = False
        self.clear_histogram_effects()

    def apply_negative(self):
        if not self.original_image:
            messagebox.showwarning("Warning", "Please import an image first!")
            return
        self.clear_histogram_effects()
        self.processed_image = ImageOps.invert(self.original_image.convert("RGB"))
        self.display_preview()
        self.enable_export_button()

    def apply_smoothing(self):
        if not self.original_image:
            messagebox.showwarning("Warning", "Please import an image first!")
            return
        self.clear_histogram_effects()
        img_array = np.array(self.original_image.convert("RGB"))
        kernel_size = 111
        smoothed = cv2.GaussianBlur(img_array, (kernel_size, kernel_size), 0)
        self.processed_image = Image.fromarray(smoothed)
        self.display_preview()
        self.enable_export_button()

    def apply_sharpening(self):
        if not self.original_image:
            messagebox.showwarning("Warning", "Please import an image first!")
            return
        self.clear_histogram_effects()
        img_array = np.array(self.original_image.convert("RGB"))
        kernel = np.array([[-10, -10, -10],
                           [-10,  81, -10],
                           [-10, -10, -10]])
        sharpened = cv2.filter2D(img_array, -1, kernel)
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        self.processed_image = Image.fromarray(sharpened)
        self.display_preview()
        self.enable_export_button()

    def apply_histogram(self):
        if not self.original_image:
            messagebox.showwarning("Warning", "Please import an image first!")
            return
        self.reset_non_histogram_effects()
        self.show_histogram = True
        self.histogram_type = "histogram"
        self.processed_image = ImageOps.equalize(self.original_image.convert("RGB"))
        self.show_histogram_graph(self.processed_image, "Histogram of Image Intensity")
        self.display_preview()
        self.enable_export_button()

    def apply_resizing(self):
        if not self.original_image:
            messagebox.showwarning("Warning", "Please import an image first!")
            return
        self.clear_histogram_effects()
        self.resize_state = (self.resize_state + 1) % 3

        if self.resize_state == 1:
            new_w = int(self.original_image.width * 0.5)
            new_h = self.original_image.height
            img = self.original_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        elif self.resize_state == 2:
            new_w = self.original_image.width
            new_h = int(self.original_image.height * 0.5)
            img = self.original_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        else:
            img = self.original_image.copy()

        self.processed_image = img
        self.update_resize_button_text()
        self.display_preview()
        self.enable_export_button()

    def apply_edge_detection(self):
        if not self.original_image:
            messagebox.showwarning("Warning", "Please import an image first!")
            return
        self.clear_histogram_effects()
        img_array = np.array(self.original_image.convert("RGB"))
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        self.processed_image = Image.fromarray(edges)
        self.display_preview()
        self.enable_export_button()

    def apply_thresholding(self):
        if not self.original_image:
            messagebox.showwarning("Warning", "Please import an image first!")
            return
        self.reset_non_histogram_effects()
        self.show_histogram = True
        self.histogram_type = "threshold"
        gray = self.original_image.convert("L")
        threshold = 128
        self.processed_image = gray.point(lambda p: 255 if p > threshold else 0)
        self.show_histogram_graph(gray, "Threshold Analysis")
        self.display_preview()
        self.enable_export_button()

    def apply_gamma(self):
        if not self.original_image:
            messagebox.showwarning("Warning", "Please import an image first!")
            return
        self.reset_non_histogram_effects()
        self.show_histogram = True
        self.histogram_type = "gamma"
        enhancer = ImageEnhance.Brightness(self.original_image)
        self.processed_image = enhancer.enhance(1.5)
        self.show_histogram_graph(self.processed_image, "Gamma Correction Analysis")
        self.display_preview()
        self.enable_export_button()

    def show_histogram_graph(self, image, title="Histogram of Image Intensity"):
        """Display histogram graph in the processed panel"""
        if self.canvas_frame:
            self.canvas_frame.destroy()
            self.canvas_frame = None

        if image.mode == 'L':
            img_array = np.array(image)
            channels = [img_array]
            colors = ['blue']
        else:
            img_array = np.array(image.convert('RGB'))
            channels = [img_array[:,:,i] for i in range(3)]
            colors = ['red', 'green', 'blue']

        fig = Figure(figsize=(5, 3.5), dpi=100, facecolor='#1a1a1a', edgecolor='#2d2d2d')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0d0d0d')

        for channel, color in zip(channels, colors):
            hist = np.histogram(channel, bins=256, range=(0, 256))[0]
            ax.plot(hist, color=color, alpha=0.7, linewidth=1.5)
            ax.fill_between(range(256), hist, alpha=0.3, color=color)

        ax.set_xlim(0, 255)
        ax.set_xlabel('Pixel Intensity', color='#b0b0b0', fontsize=9)
        ax.set_ylabel('Frequency', color='#b0b0b0', fontsize=9)
        ax.set_title(title, color='#ffffff', fontsize=10, fontweight='bold')
        ax.tick_params(colors='#b0b0b0', labelsize=8)
        ax.grid(True, alpha=0.2, color='#2d2d2d')

        fig.tight_layout()

        self.canvas_frame = ctk.CTkFrame(self.preview_frame_processed, fg_color='#0d0d0d')
        self.canvas_frame.pack(expand=True, fill="both", padx=5, pady=5)

        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def export_image(self):
        if not self.processed_image:
            messagebox.showwarning("Warning", "No processed image to export!")
            return
        save_path = filedialog.asksaveasfilename(
            title="Save Processed Image", defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("JPEG files", "*.jpeg")]
        )
        if save_path:
            self.processed_image.save(save_path)
            messagebox.showinfo("Export Successful", f"Image saved to:\n{save_path}")

    def open_github(self):
        import webbrowser
        webbrowser.open("https://github.com/A7iT")


if __name__ == "__main__":
    root = ctk.CTk()
    app = ImageProcessingApp(root)
    root.mainloop()