"""Обучение расширенной сети: python train.py --epochs 400 --patience 30."""
import argparse
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import DigitClassifier


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('Значение должно быть положительным.')
    return value


def main():
    parser = argparse.ArgumentParser(description='Обучение сети 64 → 64 → 100 → 64 → 10 на digits.')
    parser.add_argument('--epochs', type=positive_int, default=400)
    parser.add_argument('--patience', type=positive_int, default=30)
    parser.add_argument('--batch-size', type=positive_int, default=32)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('--learning-rate должен быть положительным конечным числом')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed должен быть от 0 до 4294967295')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Для такой небольшой сети лишние потоки только замедляют вычисления.
    torch.set_num_threads(1)
    digits = load_digits()  # Датасет входит в scikit-learn, скачивание не нужно.
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=.2, random_state=args.seed,
        stratify=digits.target)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=.2, random_state=args.seed, stratify=y_train)
    scaler = StandardScaler().fit(x_train)

    def tensor(values):
        return torch.tensor(scaler.transform(values), dtype=torch.float32)

    x_train, x_val, x_test = map(tensor, (x_train, x_val, x_test))
    y_train, y_val, y_test = (torch.tensor(y, dtype=torch.long)
                              for y in (y_train, y_val, y_test))
    loader = DataLoader(TensorDataset(x_train, y_train),
                        batch_size=args.batch_size, shuffle=True)
    model = DigitClassifier(hidden_size=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = nn.CrossEntropyLoss()
    best_loss, best_epoch, best_weights = float('inf'), 0, None
    print('Архитектура: 64 → 64 → 100 → 64 → 10', flush=True)
    print(f'Обучение: {len(x_train)}, валидация: {len(x_val)}, тест: {len(x_test)}', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch, target in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch), target)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = loss_function(model(x_val), y_val).item()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(f'Эпоха {epoch:3d}: val_loss={val_loss:.5f}; лучшая={best_epoch}', flush=True)
        if epoch - best_epoch >= args.patience:
            print(f'Ранняя остановка: {args.patience} эпох без улучшения.', flush=True)
            break

    model.load_state_dict(best_weights)
    with torch.inference_mode():
        test_accuracy = (model(x_test).argmax(dim=1) == y_test).float().mean().item()
    summary = {
        'architecture': [64, 64, 100, 64, 10], 'hidden_size': 64,
        'seed': args.seed, 'batch_size': args.batch_size,
        'learning_rate': args.learning_rate, 'max_epoch': args.epochs,
        'patience': args.patience, 'best_epoch': best_epoch,
        'best_val_loss': best_loss, 'test_accuracy': test_accuracy,
        'dataset': 'sklearn.datasets.load_digits',
        'train_size': len(x_train), 'val_size': len(x_val), 'test_size': len(x_test),
    }
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # Публикуем только после успешного завершения обучения и оценки.
    torch.save(best_weights, directory / 'best_model.pth.tmp')
    joblib.dump(scaler, directory / 'scaler.joblib.tmp')
    (directory / 'training_summary.json.tmp').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    for name in ('best_model.pth', 'scaler.joblib', 'training_summary.json'):
        (directory / (name + '.tmp')).replace(directory / name)
    print(f'Лучшая эпоха: {best_epoch}. Точность на тесте: {test_accuracy:.2%}', flush=True)
    print(f'Веса, scaler и параметры сохранены в {directory}', flush=True)
    print('Теперь запустите python main.py', flush=True)


if __name__ == '__main__':
    main()
