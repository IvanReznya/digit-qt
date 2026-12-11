"""Проверка без открытия окна: QT_QPA_PLATFORM=offscreen python check_app.py."""
import os
import json
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from inference import DigitPredictor, prepare_image
from main import MainWindow


def main():
    predictor = DigitPredictor()
    summary = json.loads(Path(__file__).with_name('training_summary.json').read_text())
    assert [layer.out_features for layer in predictor.model.layers
            if hasattr(layer, 'out_features')] == [64, 100, 64, 10]
    digits = load_digits()
    probabilities = predictor.predict_proba(digits.data)
    assert probabilities.shape == (len(digits.data), 10)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    accuracy = (probabilities.argmax(axis=1) == digits.target).mean()
    assert accuracy > .9, accuracy
    _, test_indices = train_test_split(np.arange(len(digits.data)),
                                      test_size=.2, random_state=summary['seed'],
                                      stratify=digits.target)
    test_accuracy = (probabilities[test_indices].argmax(axis=1) ==
                     digits.target[test_indices]).mean()
    assert test_accuracy > .9, test_accuracy
    assert prepare_image(Image.new('L', (400, 400))) is None
    app = QApplication.instance() or QApplication([])
    window = MainWindow(predictor)
    window.show()
    app.processEvents()
    QTest.mousePress(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(200, 80))
    QTest.mouseMove(window.canvas, QPoint(200, 320), delay=10)
    # Результат должен появиться, даже пока кнопка ещё нажата.
    QTest.qWait(150)
    assert window.result.text().startswith('Цифра:'), window.result.text()
    QTest.mouseRelease(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(200, 320))
    QTest.qWait(100)
    assert all(label.text().endswith('%') for label in window.percentages)
    pixels = window.canvas.pixels()
    assert pixels.shape == (1, 64)
    assert 0 <= pixels.min() <= pixels.max() <= 16
    window.grab().save(str(__import__('pathlib').Path(__file__).with_name('preview.png')))
    window.canvas.clear()
    QTest.qWait(100)
    assert window.result.text() == 'Нарисуйте цифру'
    assert all(bar.value() == 0 for bar in window.bars)
    window.close()
    print(f'OK: модель {test_accuracy:.1%} на исходной тестовой выборке digits, '
          'рисование, обновление во время штриха, вероятности, очистка.')


if __name__ == '__main__':
    main()
