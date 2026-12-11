"""Запуск: python main.py"""
import sys

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from inference import DigitPredictor, prepare_image


class DrawingCanvas(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedSize(400, 400)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.image = QImage(400, 400, QImage.Format.Format_RGB32)
        self.image.fill(Qt.GlobalColor.black)
        self.last_point = None
        self.brush_size = 28

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)

    def stroke(self, point):
        painter = QPainter(self.image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor('white'), self.brush_size,
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                            Qt.PenJoinStyle.RoundJoin))
        if self.last_point == point:
            painter.drawPoint(point)
        else:
            painter.drawLine(self.last_point, point)
        painter.end()
        self.last_point = point
        self.update()
        self.changed.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_point = event.position()
            self.stroke(event.position())

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self.last_point is not None:
            self.stroke(event.position())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.last_point is not None:
                self.stroke(event.position())
            self.last_point = None

    def clear(self):
        self.image.fill(Qt.GlobalColor.black)
        self.last_point = None
        self.update()
        self.changed.emit()

    def pixels(self):
        gray = self.image.convertToFormat(QImage.Format.Format_Grayscale8)
        data = np.frombuffer(gray.constBits(), dtype=np.uint8).reshape(
            gray.height(), gray.bytesPerLine())[:, :gray.width()].copy()
        return prepare_image(Image.fromarray(data))


class MainWindow(QMainWindow):
    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor
        self.setWindowTitle('Распознавание рукописных цифр • Qt + Python')
        self.canvas = DrawingCanvas()
        self.result = QLabel('Нарисуйте цифру')
        self.result.setObjectName('result')
        self.status = QLabel('Рисуйте левой кнопкой мыши — результат обновляется автоматически.')
        self.status.setWordWrap(True)
        self.preview = QLabel()
        self.preview.setFixedSize(96, 96)
        self.preview.setStyleSheet('background: black; border-radius: 4px;')
        self.bars = []
        self.percentages = []
        left, right = QVBoxLayout(), QVBoxLayout()
        title = QLabel('Напишите одну цифру от 0 до 9')
        title.setObjectName('title')
        left.addWidget(title)
        left.addWidget(self.canvas)
        tools = QHBoxLayout()
        clear = QPushButton('Очистить')
        clear.setShortcut('Ctrl+L')
        clear.clicked.connect(self.canvas.clear)
        tools.addWidget(clear)
        tools.addWidget(QLabel('Толщина'))
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(12, 48)
        slider.setValue(self.canvas.brush_size)
        slider.valueChanged.connect(lambda value: setattr(self.canvas, 'brush_size', value))
        tools.addWidget(slider)
        left.addLayout(tools)
        left.addWidget(self.status)
        right.addWidget(self.result)
        right.addWidget(QLabel('Вероятности модели'))
        for digit in range(10):
            row = QHBoxLayout()
            label = QLabel(str(digit))
            label.setFixedWidth(18)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setMinimumWidth(180)
            percentage = QLabel('—')
            percentage.setFixedWidth(65)
            percentage.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(label)
            row.addWidget(bar)
            row.addWidget(percentage)
            right.addLayout(row)
            self.bars.append(bar)
            self.percentages.append(percentage)
        right.addSpacing(12)
        right.addWidget(QLabel('Изображение 8×8, которое видит сеть'))
        right.addWidget(self.preview)
        right.addStretch()
        layout = QHBoxLayout()
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(30)
        layout.addLayout(left)
        layout.addLayout(right)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self.recognize)
        self.canvas.changed.connect(self.schedule_prediction)
        self.setStyleSheet('''
            QMainWindow { background: #f3f5fa; }
            QLabel { color: #202b42; font-size: 14px; }
            QLabel#title { font-size: 19px; font-weight: bold; }
            QLabel#result { font-size: 28px; font-weight: bold; margin-bottom: 12px; }
            QPushButton { background: #405de6; color: white; padding: 10px 18px;
                          border: none; border-radius: 6px; }
            QPushButton:hover { background: #3048be; }
            QProgressBar { background: #dfe5f0; border: none; border-radius: 5px; height: 17px; }
            QProgressBar::chunk { background: #5273e8; border-radius: 5px; }
        ''')

    def schedule_prediction(self):
        # Не перезапускаем активный таймер: распознавание идёт и во время штриха.
        if not self.timer.isActive():
            self.timer.start()

    def recognize(self):
        pixels = self.canvas.pixels()
        if pixels is None:
            self.result.setText('Нарисуйте цифру')
            self.preview.clear()
            for bar, label in zip(self.bars, self.percentages):
                bar.setValue(0)
                label.setText('—')
            return
        try:
            probabilities = self.predictor.predict_proba(pixels)[0]
        except Exception as error:
            self.status.setText(f'Ошибка распознавания: {error}')
            return
        digit = int(probabilities.argmax())
        self.result.setText(f'Цифра: {digit}  ·  {probabilities[digit]:.1%}')
        for index, (bar, label, probability) in enumerate(zip(
                self.bars, self.percentages, probabilities)):
            bar.setValue(round(float(probability) * 1000))
            label.setText(f'{probability * 100:.1f}%')
            bar.setStyleSheet('QProgressBar::chunk { background: %s; }' % (
                '#1aa880' if index == digit else '#5273e8'))
        small = (pixels.reshape(8, 8) * (255 / 16)).clip(0, 255).astype(np.uint8)
        image = QImage(small.data, 8, 8, 8, QImage.Format.Format_Grayscale8).copy()
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(96, 96))
        self.status.setText('Распознавание в реальном времени. Очистите поле перед следующей цифрой.')


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    try:
        predictor = DigitPredictor()
    except Exception as error:
        QMessageBox.critical(None, 'Не удалось загрузить модель', str(error))
        return 1
    window = MainWindow(predictor)
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
