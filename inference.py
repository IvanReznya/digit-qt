"""Загрузка исходной сети и подготовка рисунка к формату sklearn digits."""
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
import torch

from model import DigitClassifier


def prepare_image(image: Image.Image):
    """Белые штрихи на чёрном фоне -> (1, 64), яркости от 0 до 16.

    Обрезаем свободное поле, центрируем в квадрате.
    Высота цифры занимает 8 строк, ширина — максимум 6 столбцов, как
    у большинства обучающих изображений digits.
    """
    image = image.convert('L')
    bbox = image.point(lambda p: 255 if p > 20 else 0).getbbox()
    if bbox is None:
        return None
    crop = image.crop(bbox)
    scale = min(6 / crop.width, 8 / crop.height)
    size = (max(1, round(crop.width * scale * 32)),
            max(1, round(crop.height * scale * 32)))
    # Очень узкая «1» иначе превращается в слабый однопиксельный столбец.
    # В digits её штрих обычно занимает как минимум два столбца.
    size = (max(64, size[0]), size[1])
    crop = crop.resize(size, Image.Resampling.LANCZOS)
    square = Image.new('L', (256, 256))
    square.paste(crop, ((256 - crop.width) // 2, (256 - crop.height) // 2))
    small = square.resize((8, 8), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32).reshape(1, 64) * (16 / 255)


class DigitPredictor:
    def __init__(self, directory=None):
        directory = Path(directory or Path(__file__).resolve().parent)
        summary = json.loads((directory / 'training_summary.json').read_text())
        self.model = DigitClassifier(summary['hidden_size'])
        try:
            self.model.load_state_dict(torch.load(
                directory / 'best_model.pth', map_location='cpu', weights_only=True))
        except RuntimeError as error:
            raise RuntimeError(
                'Веса не соответствуют архитектуре model.py. '
                'Обучите сеть командой python train.py и запустите окно заново.'
            ) from error
        self.model.eval()
        self.scaler = joblib.load(directory / 'scaler.joblib')

    def predict_proba(self, pixels):
        values = np.asarray(pixels, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 64 or not len(values):
            raise ValueError('Ожидается непустая матрица с 64 столбцами.')
        if not np.isfinite(values).all():
            raise ValueError('Изображение содержит некорректные значения.')
        values = torch.tensor(self.scaler.transform(values), dtype=torch.float32)
        with torch.inference_mode():
            return self.model(values).softmax(dim=1).numpy()
