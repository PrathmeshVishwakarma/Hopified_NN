import sys
import numpy as np
from PyQt6.QtWidgets import QApplication, QWidget, QPushButton, QVBoxLayout, QLabel
from PyQt6.QtGui import QPainter, QPen, QImage
from PyQt6.QtCore import Qt, QPoint
from PIL import Image
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy.ndimage import measurements

# ----- Autoencoder model -----
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, 784),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DenoisingAutoencoder().to(device)
model.load_state_dict(torch.load("dae_mnist.pth", map_location=device))
model.eval()


# ----- Drawing Canvas -----
class DrawCanvas(QWidget):
    def __init__(self, width=280, height=280):
        super().__init__()
        self.setFixedSize(width, height)
        self.image = QImage(width, height, QImage.Format.Format_RGB32)
        self.image.fill(Qt.GlobalColor.white)
        self.last_point = QPoint()
        self.drawing = False

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(self.rect(), self.image, self.image.rect())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            self.last_point = event.position().toPoint()

    def mouseMoveEvent(self, event):
        if self.drawing:
            painter = QPainter(self.image)
            pen = QPen(Qt.GlobalColor.black, 20, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawLine(self.last_point, event.position().toPoint())
            self.last_point = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def clear(self):
        self.image.fill(Qt.GlobalColor.white)
        self.update()

    def get_array(self):
        # Convert QImage -> numpy array
        buffer = self.image.bits().asstring(self.image.width() * self.image.height() * 4)
        arr = np.frombuffer(buffer, dtype=np.uint8).reshape(self.image.height(), self.image.width(), 4)

        # Grayscale
        gray = 0.2989 * arr[:,:,0] + 0.5870 * arr[:,:,1] + 0.1140 * arr[:,:,2]

        # Resize to 28x28
        img = Image.fromarray(gray).resize((28,28), Image.Resampling.LANCZOS)
        arr28 = np.array(img) / 255.0

        # Invert -> MNIST is white background, black digit
        arr28 = 1.0 - arr28

        # Center the digit (shift to center of mass)
        cy, cx = measurements.center_of_mass(arr28)
        shift_y, shift_x = int(14 - cy), int(14 - cx)
        arr28 = np.roll(arr28, shift_y, axis=0)
        arr28 = np.roll(arr28, shift_x, axis=1)

        return arr28.flatten().astype(np.float32)


# ----- Main App -----
class DrawApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Denoising Autoencoder Demo")
        self.canvas = DrawCanvas()
        self.clear_btn = QPushButton("Clear")
        self.submit_btn = QPushButton("Submit")
        self.status_label = QLabel("Draw a digit and press Submit")

        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        layout.addWidget(self.clear_btn)
        layout.addWidget(self.submit_btn)
        layout.addWidget(self.status_label)
        self.setLayout(layout)

        self.clear_btn.clicked.connect(self.canvas.clear)
        self.submit_btn.clicked.connect(self.submit)

    def submit(self):
        arr = self.canvas.get_array()
        x = torch.tensor(arr, device=device).unsqueeze(0)  # batch=1
        with torch.no_grad():
            recon = model(x).cpu().numpy().reshape(28,28)

        # Show side-by-side
        fig, axs = plt.subplots(1,2)
        axs[0].imshow(arr.reshape(28,28), cmap="gray")
        axs[0].set_title("Input")
        axs[1].imshow(recon, cmap="gray")
        axs[1].set_title("Reconstruction")
        plt.show()

        self.status_label.setText("Digit processed!")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DrawApp()
    window.show()
    sys.exit(app.exec())
