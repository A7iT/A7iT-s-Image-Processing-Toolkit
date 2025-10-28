# A7iT's Image Processing Toolkit

A modern, feature-rich desktop application for image processing built with Python and CustomTkinter. This toolkit provides an intuitive interface for applying various image processing algorithms with real-time preview and analysis capabilities.

## Features

### Core Functionality
- **Dual Preview System**: Side-by-side comparison of original and processed images
- **Multiple Processing Algorithms**:
  - Negative (Color Inversion)
  - Gaussian Smoothing with large kernel
  - Advanced Sharpening with custom kernel
  - Canny Edge Detection
  - Image Resizing (Width/Height toggle)
  - Histogram Equalization with visualization
  - Binary Thresholding with analysis
  - Gamma Correction with graphical analysis

### User Interface
- **Modern Dark Theme**: Sleek glass-morphism design with Windows 11 Acrylic blur support
- **Responsive Layout**: Adaptive UI that scales with window size
- **Zoom Controls**: Zoom in/out functionality (0.2x to 5x)
- **Interactive Previews**: Real-time visualization of processing results
- **Histogram Visualization**: Built-in matplotlib integration for intensity analysis

### Image Analysis
- RGB and grayscale histogram generation
- Threshold visualization
- Gamma correction analysis
- Real-time pixel intensity frequency plotting

## Installation

### Prerequisites
```bash
pip install customtkinter pillow opencv-python numpy matplotlib
```

### Optional (Windows 11 Acrylic Effect)
```bash
pip install BlurWindow
```

### Developer Image
Place `Atit.png` in the same directory as the script for the developer panel photo.

## Usage

1. **Launch the Application**
   ```bash
   python image_processing_app.py
   ```

2. **Import an Image**
   - Click "Import Image" button
   - Select an image file (PNG, JPG, JPEG)

3. **Apply Processing**
   - Choose any algorithm button
   - View results in the "Processed" panel
   - Use zoom controls for detailed inspection

4. **Export Results**
   - Click "Export" to save processed images
   - Choose PNG or JPEG format

## Technical Details

### Built With
- **CustomTkinter**: Modern UI framework
- **PIL/Pillow**: Image manipulation
- **OpenCV**: Advanced image processing
- **NumPy**: Array operations
- **Matplotlib**: Histogram visualization

### Key Algorithms
- **Smoothing**: 111x111 Gaussian kernel for extreme blur
- **Sharpening**: Custom 3x3 convolution kernel with center weight of 81
- **Edge Detection**: Canny algorithm with thresholds (100, 200)
- **Thresholding**: Binary threshold at intensity 128
- **Gamma**: Brightness enhancement factor of 1.5

### UI Features
- Adaptive window sizing (900x600 to 1400x800)
- Dynamic font and button scaling
- Persistent zoom levels across operations
- State management for multi-step operations (resize toggle)

## License

This project is open source and available for educational purposes.

## Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

---

**Note**: This application was developed as part of Digital Image Processing course project, demonstrating practical implementations of computer vision algorithms with a modern desktop interface.
