import torch
import sys
import os

# Путь к папке src проекта GaitGraph (обрати внимание: папка называется GaitGraph-main)
gaitgraph_src = os.path.join(os.path.dirname(__file__), "GaitGraph-main", "src")
sys.path.insert(0, gaitgraph_src)

print("Добавлен путь к src:", gaitgraph_src)

# Проверим, видит ли Python модуль evaluate
try:
    import evaluate
    print("✅ Модуль evaluate найден")
except ImportError as e:
    print("❌ Не удалось импортировать evaluate:", e)

# Путь к файлу модели
model_path = "ckpt_epoch_best.pth"
checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

print("\nТип загруженного объекта:", type(checkpoint))

if isinstance(checkpoint, dict):
    print("Ключи верхнего уровня:")
    for key in checkpoint.keys():
        print(" -", key)
else:
    print("Объект не является словарём.")