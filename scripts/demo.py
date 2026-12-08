"""Демонстрация на защите (≈30–60 с): готовые файлы моделей → размер, точность на 10 000 тестовых изображений, время отклика.
Запуск: .venv/bin/python scripts/demo.py            (все варианты)
        .venv/bin/python scripts/demo.py --digit 7   (+ показать ответ каждой сети на одной картинке с цифрой)
"""
import argparse
import gzip
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "experiments", "models")
VARIANTS = [
    ("Исходная модель, FP32", "teacher_fp32.tflite"),
    ("Исходная модель, INT8", "teacher_int8.tflite"),
    ("Обнуление 50 %, INT8", "pruned50_int8.tflite"),
    ("Малая модель, FP32", "student_fp32.tflite"),
    ("Малая + обнул. 50 % + INT8", "student_pruned50_int8.tflite"),
]
ap = argparse.ArgumentParser()
ap.add_argument("--digit", type=int, default=None, help="показать ответы на первой тестовой картинке с этой цифрой")
ap.add_argument("--runs", type=int, default=300)
a = ap.parse_args()

(_, _), (x, y) = tf.keras.datasets.mnist.load_data()
x = (x.astype(np.float32) / 255.0)[..., None]


def run(path):
    it = tf.lite.Interpreter(model_path=path, num_threads=1)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]

    def prep(v):
        if i["dtype"] == np.int8:
            s, zp = i["quantization"]
            return np.clip(np.round(v / s + zp), -128, 127).astype(np.int8)
        return v

    def predict(v):
        it.set_tensor(i["index"], prep(v))
        it.invoke()
        return int(it.get_tensor(o["index"]).argmax())

    ok = sum(predict(x[k:k + 1]) == y[k] for k in range(len(x)))
    it.set_tensor(i["index"], prep(x[:1]))
    for _ in range(50):
        it.invoke()
    t = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        it.invoke()
        t.append((time.perf_counter() - t0) * 1e6)
    return ok / len(x), float(np.median(t)), predict


print(f"{'Вариант':30s}{'КБ':>7s}{'gzip':>7s}{'точн.,%':>9s}{'t50,мкс':>9s}")
print("-" * 62)
sample = None
if a.digit is not None:
    sample = int(np.where(y == a.digit)[0][0])
answers = []
for name, f in VARIANTS:
    p = os.path.join(M, f)
    blob = open(p, "rb").read()
    accuracy, t50, predict = run(p)
    print(f"{name:30s}{len(blob)/1000:7.1f}{len(gzip.compress(blob, 9))/1000:7.1f}{100*accuracy:9.2f}{t50:9.1f}",
          flush=True)
    if sample is not None:
        answers.append((name, predict(x[sample:sample + 1])))
if sample is not None:
    print(f"\nТестовая картинка № {sample}, верный ответ {y[sample]}:")
    for name, ans in answers:
        print(f"  {name:30s} → {ans}")
    rows = ["".join("#" if v > 0.5 else "." for v in x[sample, r, :, 0]) for r in range(0, 28, 2)]
    print("\n".join("  " + r for r in rows))
