import sys
from PyQt6.QtWidgets import QApplication, QWidget, QPushButton, QVBoxLayout, QLabel
from PyQt6.QtGui import QPainter, QPen, QImage
from PyQt6.QtCore import Qt, QPoint
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from helper import show_array, reconstruct_image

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
            pen = QPen(Qt.GlobalColor.black, 16, Qt.PenStyle.SolidLine)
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
        # Convert QImage to numpy array
        buffer = self.image.bits().asstring(self.image.width() * self.image.height() * 4)
        arr = np.frombuffer(buffer, dtype=np.uint8).reshape(self.image.height(), self.image.width(), 4)
        # Convert to grayscale
        gray = 0.2989 * arr[:,:,0] + 0.5870 * arr[:,:,1] + 0.1140 * arr[:,:,2]
        # Resize to 28x28
        img = Image.fromarray(gray).resize((28,28), Image.Resampling.LANCZOS)
        arr28 = np.array(img)
        # Convert to -1/+1 for Hopfield
        arr28 = np.where(arr28 > 127, 1, -1).flatten()
        return arr28

class DrawApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PyQt Drawing Canvas")
        self.canvas = DrawCanvas()
        self.clear_btn = QPushButton("Clear")
        self.submit_btn = QPushButton("Submit")
        self.status_label = QLabel("Draw something and press Submit")
        self.w = np.load("weights.npy")
        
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
        # plt.imshow(arr, cmap="gray")
        # plt.show()
        img = reconstruct_image(self.w, arr)
        show_array(img)
        self.status_label.setText("Array captured! Check console output.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DrawApp()
    window.show()
    sys.exit(app.exec())
