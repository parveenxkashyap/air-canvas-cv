# 🎨 air-canvas-cv

A virtual drawing application powered by Computer Vision—draw on your screen using nothing but hand gestures! This project leverages **OpenCV** and **MediaPipe** to turn your webcam into a dynamic digital canvas.

---

## 🚀 How It Works

The application uses the **MediaPipe Hands** solution to track 21 3D hand landmarks in real-time. By calculating the distance and position of specific fingertips, the script translates human motion into digital commands:

1. **Drawing Mode**: Use a single index finger (Landmark 8) to draw on the screen.
2. **Color Selection**: Hover over the top menu with two fingers (Index & Middle) to switch colors.
3. **Brush Thickness**: Adjust the stroke size by changing the distance between your thumb and index finger.
4. **Eraser/Clear**: Use a closed fist or specific gesture to wipe the canvas clean.



---

## 🛠️ Features

- ✅ **Real-time Tracking**: Ultra-low latency hand detection.
- ✅ **Dynamic UI**: Overlays a transparent drawing canvas directly onto your webcam feed.
- ✅ **Custom Gestures**: Intuitive controls for drawing, erasing, and color picking.
- ✅ **Brush Control**: Variable thickness based on finger proximity.

---

## 📂 Installation & Usage

### 1. Clone the repository
git clone https://github.com/parveenxkashyap/air-canvas-cv.git
cd air-canvas-cv

### 2. Install dependencies
pip install opencv-python mediapipe numpy

### 3. Run the project
python main.py

*Note: Position yourself clearly in front of the webcam in a well-lit area for the best tracking performance.*

---

## 💻 Technologies Used

- **Python 3**: Core logic and application flow.
- **OpenCV**: Image processing and webcam integration.
- **MediaPipe**: High-fidelity hand landmark tracking.
- **NumPy**: Matrix manipulations for the drawing canvas.

---

🚀 *Developed by [parveenxkashyap](https://github.com/parveenxkashyap) — pushing the boundaries of Human-Computer Interaction.*