import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from model import model_factory
from dataset import get_dataloaders

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

def load_config():
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def train_model():
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используемое устройство для расчетов: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(config)

    model_name = config.get("active_model", "custom_cnn") 
    print(f"Инициализация модели: {model_name}...")
    model = model_factory(model_name).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    epochs = config['training']['epochs']
    print(f"Старт обучения на {epochs} эпох...")

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for inputs, targets in X_batch_generator(train_loader, device):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_train += targets.size(0)
            correct_train += predicted.eq(targets).sum().item()

        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = 100.0 * correct_train / total_train

        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, targets in X_batch_generator(val_loader, device):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total_val += targets.size(0)
                correct_val += predicted.eq(targets).sum().item()

        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_acc = 100.0 * correct_val / total_val

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(epoch_val_acc)

        print(f"Эпоха {epoch:02d}/{epochs:02d} | "
              f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:.2f}%")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), f"models/{model_name}_best.pth")
            torch.save(model.state_dict(), "models/active_model_best.pth")

    print("Обучение завершено. Генерация и сохранение графиков...")
    save_training_plots(history, model_name)
    evaluate_on_test(model, test_loader, device, config, model_name)

def X_batch_generator(loader, device):
    for inputs, targets in loader:
        yield inputs.to(device), targets.to(device)

def save_training_plots(history, model_name):
    os.makedirs("outputs", exist_ok=True)
    epochs_range = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history["train_loss"], 'b-', label='Обучение (Train Loss)', lw=2)
    plt.plot(epochs_range, history["val_loss"], 'r--', label='Валидация (Val Loss)', lw=2)
    plt.title(f'Кривые потерь для модели {model_name.upper()}')
    plt.xlabel('Эпохи обучения')
    plt.ylabel('Потери (Cross-Entropy)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"outputs/{model_name}_loss_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history["train_acc"], 'b-', label='Обучение (Train Acc)', lw=2)
    plt.plot(epochs_range, history["val_acc"], 'r--', label='Валидация (Val Acc)', lw=2)
    plt.title(f'Кривые точности для модели {model_name.upper()}')
    plt.xlabel('Эпохи обучения')
    plt.ylabel('Точность (Accuracy), %')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"outputs/{model_name}_accuracy_curve.png", dpi=300)
    plt.close()

def evaluate_on_test(model, test_loader, device, config, model_name):
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in X_batch_generator(test_loader, device):
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    acc = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='macro')

    print(f"\n--- Результаты тестирования модели {model_name.upper()} ---")
    print(f"Accuracy:  {acc*100:.2f}%")
    print(f"Precision: {precision*100:.2f}%")
    print(f"Recall:    {recall*100:.2f}%")
    print(f"F1-Score:  {f1*100:.2f}%")

    classes = config['models']['classes']
    cm = confusion_matrix(all_targets, all_preds)

    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Матрица ошибок классификации: {model_name.upper()}')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontweight="bold")

    plt.ylabel('Истинный класс помехи')
    plt.xlabel('Предсказанный класс помехи')
    plt.tight_layout()
    plt.savefig(f"outputs/{model_name}_confusion_matrix.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    train_model()