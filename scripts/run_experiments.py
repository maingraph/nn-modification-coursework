"""Эксперименты курсовой: модификация нейросети для устройств с малыми ресурсами.

Все числа в тексте работы берутся из experiments/results.json, который пишет этот скрипт.
Запуск: .venv/bin/python scripts/run_experiments.py
"""
import gzip
import json
import os
import platform
import subprocess
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments")
MODELS = os.path.join(OUT, "models")
os.makedirs(MODELS, exist_ok=True)

SEED = 42
EPOCHS = 5
BATCH = 128
LAT_WARMUP = 100
LAT_RUNS = 1000
RESULTS = {}


def log(*a):
    print(*a, flush=True)


def save():
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- данные
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = (x_train.astype(np.float32) / 255.0)[..., None]
x_test = (x_test.astype(np.float32) / 255.0)[..., None]


def set_seed(s):
    tf.keras.utils.set_random_seed(s)


def build_teacher():
    return tf.keras.Sequential([
        tf.keras.layers.Input((28, 28, 1)),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10),  # логиты z
    ], name="teacher")


def build_student():
    return tf.keras.Sequential([
        tf.keras.layers.Input((28, 28, 1)),
        tf.keras.layers.Conv2D(8, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(10),
    ], name="student")


LOSS = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)


def compile_(m, lr=1e-3):
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=LOSS, metrics=["accuracy"])


def acc(m):
    z = m.predict(x_test, batch_size=1000, verbose=0)
    return float((z.argmax(1) == y_test).mean())


def n_params(m):
    return int(sum(np.prod(w.shape) for w in m.get_weights()))


def n_nonzero(m):
    return int(sum(np.count_nonzero(w) for w in m.get_weights()))


# ---------------------------------------------------------------- TFLite
def to_tflite(m, mode):
    c = tf.lite.TFLiteConverter.from_keras_model(m)
    if mode == "dynamic":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    elif mode == "fp16":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        rep = x_train[:500]
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = lambda: ([rep[i:i + 1]] for i in range(len(rep)))
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.int8
        c.inference_output_type = tf.int8
    return c.convert()


def tflite_eval(blob, name):
    path = os.path.join(MODELS, name + ".tflite")
    with open(path, "wb") as f:
        f.write(blob)
    it = tf.lite.Interpreter(model_path=path, num_threads=1)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]

    def prep(x):
        if inp["dtype"] == np.int8:
            s, zp = inp["quantization"]
            return np.clip(np.round(x / s + zp), -128, 127).astype(np.int8)
        return x

    # точность на всех 10 000 тестовых изображениях
    correct = 0
    for i in range(len(x_test)):
        it.set_tensor(inp["index"], prep(x_test[i:i + 1]))
        it.invoke()
        correct += int(it.get_tensor(out["index"]).argmax() == y_test[i])
    # задержка: только вызов invoke(), один поток
    xi = prep(x_test[:1])
    it.set_tensor(inp["index"], xi)
    for _ in range(LAT_WARMUP):
        it.invoke()
    t = []
    for _ in range(LAT_RUNS):
        t0 = time.perf_counter()
        it.invoke()
        t.append((time.perf_counter() - t0) * 1e6)
    t = np.array(t)
    return {
        "file_bytes": len(blob),
        "gzip_bytes": len(gzip.compress(blob, 9)),
        "accuracy": correct / len(x_test),
        "lat_p50_us": float(np.percentile(t, 50)),
        "lat_p95_us": float(np.percentile(t, 95)),
        "lat_mean_us": float(t.mean()),
    }


# ---------------------------------------------------------------- среда
def env():
    def sh(c):
        try:
            return subprocess.check_output(c, shell=True, text=True).strip()
        except Exception:
            return ""
    return {
        "cpu": sh("sysctl -n machdep.cpu.brand_string"),
        "ram_gb": round(int(sh("sysctl -n hw.memsize") or 0) / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "seed": SEED, "epochs": EPOCHS, "batch": BATCH,
        "lat_warmup": LAT_WARMUP, "lat_runs": LAT_RUNS, "threads": 1,
        "train_size": int(len(x_train)), "test_size": int(len(x_test)),
    }


RESULTS["env"] = env()
log(RESULTS["env"])

# ---------------------------------------------------------------- 0. исходная сеть
set_seed(SEED)
teacher = build_teacher()
compile_(teacher)
t0 = time.time()
teacher.fit(x_train, y_train, epochs=EPOCHS, batch_size=BATCH, verbose=2)
teacher.save(os.path.join(MODELS, "teacher.keras"))
RESULTS["teacher"] = {
    "params": n_params(teacher), "accuracy": acc(teacher),
    "train_sec": round(time.time() - t0, 1),
    "layers": [(l.name, int(sum(np.prod(w.shape) for w in l.get_weights()))) for l in teacher.layers],
}
log("teacher", RESULTS["teacher"])
save()
W0 = [w.copy() for w in teacher.get_weights()]


def kernel_ids(m):
    # индексы матриц весов (ядра свёрток и полносвязных слоёв), смещения не трогаем
    return [i for i, w in enumerate(m.get_weights()) if w.ndim > 1]


KID = kernel_ids(teacher)

# ---------------------------------------------------------------- 1. округление весов вручную
rows = []
for bits in [32, 8, 6, 4, 3, 2]:
    if bits == 32:
        rows.append({"bits": 32, "accuracy": RESULTS["teacher"]["accuracy"], "mean_abs_err": 0.0,
                     "max_abs_err": 0.0, "weight_bytes": RESULTS["teacher"]["params"] * 4})
        continue
    qmax = 2 ** (bits - 1) - 1
    W = [w.copy() for w in W0]
    errs, mx = [], 0.0
    for i in KID:
        w = W0[i]
        s = np.abs(w).max() / qmax          # шаг сетки
        q = np.clip(np.round(w / s), -qmax, qmax)  # целые числа
        wh = s * q                           # восстановленный вес
        errs.append(np.abs(w - wh).ravel())
        mx = max(mx, float(np.abs(w - wh).max()))
        W[i] = wh.astype(np.float32)
    teacher.set_weights(W)
    e = np.concatenate(errs)
    kparams = sum(W0[i].size for i in KID)
    other = RESULTS["teacher"]["params"] - kparams
    rows.append({"bits": bits, "accuracy": acc(teacher), "mean_abs_err": float(e.mean()),
                 "max_abs_err": mx,
                 "weight_bytes": int(np.ceil(kparams * bits / 8) + other * 4 + 4 * len(KID))})
    log("quant", rows[-1])
teacher.set_weights(W0)
RESULTS["manual_quant"] = rows
# пример для текста: первые 6 весов первого полносвязного слоя
w = W0[KID[2]].ravel()[:6]
s = np.abs(W0[KID[2]]).max() / 127
RESULTS["quant_example"] = {"w": w.tolist(), "s": float(s), "q": np.round(w / s).tolist(),
                            "w_hat": (np.round(w / s) * s).tolist()}
save()

# ---------------------------------------------------------------- 2. TFLite: 4 формата
tfl = {}
for mode in ["fp32", "fp16", "dynamic", "int8"]:
    tfl[mode] = tflite_eval(to_tflite(teacher, mode), "teacher_" + mode)
    log("tflite", mode, tfl[mode])
RESULTS["tflite_teacher"] = tfl
save()

# ---------------------------------------------------------------- 3. обнуление малых весов
class KeepMask(tf.keras.callbacks.Callback):
    def __init__(self, masks):
        super().__init__()
        self.masks = masks

    def on_train_batch_end(self, batch, logs=None):
        W = self.model.get_weights()
        for i, m in self.masks.items():
            W[i] = W[i] * m
        self.model.set_weights(W)


def magnitude_masks(W, ids, p):
    masks = {}
    for i in ids:
        thr = np.quantile(np.abs(W[i]), p)  # порог: доля p весов меньше по модулю
        masks[i] = (np.abs(W[i]) > thr).astype(np.float32)
    return masks


prune_rows = []
for p in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
    masks = magnitude_masks(W0, KID, p)
    W = [w.copy() for w in W0]
    for i, m in masks.items():
        W[i] = W[i] * m
    teacher.set_weights(W)
    a_no_ft = acc(teacher)
    set_seed(SEED)
    compile_(teacher, lr=5e-4)
    teacher.fit(x_train, y_train, epochs=1, batch_size=BATCH, verbose=0, callbacks=[KeepMask(masks)])
    a_ft = acc(teacher)
    kz = sum(int((teacher.get_weights()[i] == 0).sum()) for i in KID)
    ktot = sum(W0[i].size for i in KID)
    r32 = tflite_eval(to_tflite(teacher, "fp32"), f"pruned{int(p*100)}_fp32")
    r8 = tflite_eval(to_tflite(teacher, "int8"), f"pruned{int(p*100)}_int8")
    prune_rows.append({"p": p, "acc_no_finetune": a_no_ft, "acc_finetune": a_ft,
                       "zero_share": kz / ktot, "nonzero_params": n_nonzero(teacher),
                       "fp32": r32, "int8": r8})
    log("prune", p, a_no_ft, a_ft, r32["gzip_bytes"], r8["gzip_bytes"], r8["accuracy"])
    if p == 0.5:
        teacher.save(os.path.join(MODELS, "teacher_pruned50.keras"))
    teacher.set_weights(W0)
    save()
RESULTS["pruning"] = prune_rows
teacher.set_weights(W0)
save()

# ---------------------------------------------------------------- 4. разложение матрицы (SVD)
dense_i = KID[2]  # матрица 800x64
Wd = W0[dense_i]
U, S, Vt = np.linalg.svd(Wd, full_matrices=False)
svd_rows = []
for k in [64, 32, 16, 8, 4, 2]:
    W = [w.copy() for w in W0]
    W[dense_i] = (U[:, :k] * S[:k]) @ Vt[:k]
    teacher.set_weights(W)
    svd_rows.append({"k": k, "params_layer": int(k * (Wd.shape[0] + Wd.shape[1])),
                     "params_layer_full": int(Wd.size), "accuracy": acc(teacher),
                     "energy": float((S[:k] ** 2).sum() / (S ** 2).sum())})
    log("svd", svd_rows[-1])
teacher.set_weights(W0)
RESULTS["svd"] = {"shape": list(Wd.shape), "rows": svd_rows}
save()

# ---------------------------------------------------------------- 5. обучение малой сети по большой
T, ALPHA = 4.0, 0.5


class Distiller(tf.keras.Model):
    def __init__(self, student, teacher):
        super().__init__()
        self.s, self.t = student, teacher
        self.tracker = tf.keras.metrics.Mean(name="loss")

    def call(self, x):
        return self.s(x)

    def train_step(self, data):
        x, y = data
        zt = self.t(x, training=False)
        with tf.GradientTape() as tape:
            zs = self.s(x, training=True)
            l_hard = LOSS(y, zs)
            pt = tf.nn.softmax(zt / T)
            log_ps = tf.nn.log_softmax(zs / T)
            l_soft = tf.reduce_mean(tf.reduce_sum(pt * (tf.math.log(pt + 1e-9) - log_ps), axis=1))
            loss = ALPHA * l_hard + (1 - ALPHA) * T * T * l_soft
        g = tape.gradient(loss, self.s.trainable_variables)
        self.optimizer.apply_gradients(zip(g, self.s.trainable_variables))
        self.tracker.update_state(loss)
        return {"loss": self.tracker.result()}

    @property
    def metrics(self):
        return [self.tracker]


kd = {"T": T, "alpha": ALPHA, "runs": []}
for subset in [60000, 5000]:
    for seed in [1, 2, 3]:
        xs, ys = x_train[:subset], y_train[:subset]
        set_seed(seed)
        s_plain = build_student()
        compile_(s_plain)
        s_plain.fit(xs, ys, epochs=EPOCHS, batch_size=BATCH, verbose=0)
        a_plain = acc(s_plain)
        set_seed(seed)
        s_kd = build_student()
        d = Distiller(s_kd, teacher)
        d.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
        d.fit(xs, ys, epochs=EPOCHS, batch_size=BATCH, verbose=0)
        a_kd = acc(s_kd)
        kd["runs"].append({"train_size": subset, "seed": seed, "acc_plain": a_plain, "acc_kd": a_kd})
        log("kd", subset, seed, a_plain, a_kd)
        if subset == 60000 and seed == 1:
            s_kd.save(os.path.join(MODELS, "student_kd.keras"))
            kd_student = s_kd
        save()
kd["student_params"] = n_params(build_student())
RESULTS["distillation"] = kd
save()

# ---------------------------------------------------------------- 6. цепочка: малая сеть -> обнуление 50% -> INT8
Ws = [w.copy() for w in kd_student.get_weights()]
KS = kernel_ids(kd_student)
chain = {"student_fp32": tflite_eval(to_tflite(kd_student, "fp32"), "student_fp32")}
masks = magnitude_masks(Ws, KS, 0.5)
W = [w.copy() for w in Ws]
for i, m in masks.items():
    W[i] = W[i] * m
kd_student.set_weights(W)
set_seed(SEED)
compile_(kd_student, lr=5e-4)
kd_student.fit(x_train, y_train, epochs=1, batch_size=BATCH, verbose=0, callbacks=[KeepMask(masks)])
chain["student_pruned50_int8"] = tflite_eval(to_tflite(kd_student, "int8"), "student_pruned50_int8")
chain["student_pruned50_nonzero"] = n_nonzero(kd_student)
log("chain", chain)
RESULTS["chain"] = chain
save()
log("DONE")
