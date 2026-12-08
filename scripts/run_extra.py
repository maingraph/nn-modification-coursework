"""Дополнительные опыты (версия 08.12.2026). Пишет experiments/results_extra.json.

Разделы (можно запускать по отдельности: run_extra.py seeds structured svdft qat cifar):
  seeds      — 5 запусков (seed 42, 1, 2, 3, 4): исходная сеть, округление, обнуление, разложение, INT8;
  structured — удаление целых каналов свёрток и нейронов полносвязного слоя + дообучение; сравнение с обучением с нуля;
  svdft      — разложение слоя 800→64 как два слоя + дообучение; размер и время TFLite;
  qat        — обучение с учётом округления (4, 3, 2 бита) против простого округления;
  cifar      — сокращённый повтор на CIFAR-10.
Запуск: .venv/bin/python scripts/run_extra.py [разделы]
"""
import gzip
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments")
MODELS = os.path.join(OUT, "models_extra")
os.makedirs(MODELS, exist_ok=True)
RES_PATH = os.path.join(OUT, "results_extra.json")

EPOCHS, BATCH, LAT_WARMUP, LAT_RUNS = 5, 128, 100, 1000
SEEDS = [42, 1, 2, 3, 4]
SECTIONS = sys.argv[1:] or ["seeds", "structured", "svdft", "qat", "cifar"]
RES = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save():
    json.dump(RES, open(RES_PATH, "w"), ensure_ascii=False, indent=2)


def set_seed(s):
    tf.keras.utils.set_random_seed(s)


LOSS = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)


def compile_(m, lr=1e-3):
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=LOSS, metrics=["accuracy"])


# ---------------------------------------------------------------- данные
DATA = {}


def load(name):
    if name not in DATA:
        if name == "mnist":
            (xa, ya), (xb, yb) = tf.keras.datasets.mnist.load_data()
            xa, xb = (xa.astype(np.float32) / 255.0)[..., None], (xb.astype(np.float32) / 255.0)[..., None]
        else:
            (xa, ya), (xb, yb) = tf.keras.datasets.cifar10.load_data()
            xa, xb = xa.astype(np.float32) / 255.0, xb.astype(np.float32) / 255.0
            ya, yb = ya.ravel(), yb.ravel()
        DATA[name] = (xa, ya.astype(np.int64), xb, yb.astype(np.int64))
    return DATA[name]


def acc(m, ds="mnist"):
    _, _, xb, yb = load(ds)
    z = m.predict(xb, batch_size=1000, verbose=0)
    return float((z.argmax(1) == yb).mean())


def n_params(m):
    return int(sum(np.prod(w.shape) for w in m.get_weights()))


# ---------------------------------------------------------------- модели
def build_cnn(inp, c1, c2, d, name="net", bottleneck=None):
    x0 = tf.keras.layers.Input(inp)
    x = tf.keras.layers.Conv2D(c1, 3, activation="relu")(x0)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(c2, 3, activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Flatten()(x)
    if bottleneck:
        x = tf.keras.layers.Dense(bottleneck, use_bias=False)(x)
    x = tf.keras.layers.Dense(d, activation="relu")(x)
    x = tf.keras.layers.Dense(10)(x)
    return tf.keras.Model(x0, x, name=name)


def teacher_mnist():
    return build_cnn((28, 28, 1), 16, 32, 64, "teacher")


def teacher_cifar():
    return build_cnn((32, 32, 3), 32, 64, 128, "teacher_cifar")


def mults(inp_hw, cin, c1, c2, d, bottleneck=None):
    h1 = inp_hw - 2
    h2 = h1 // 2 - 2
    flat = (h2 // 2) ** 2 * c2
    m = h1 * h1 * 9 * cin * c1 + h2 * h2 * 9 * c1 * c2
    m += flat * bottleneck + bottleneck * d if bottleneck else flat * d
    return int(m + d * 10)


# ---------------------------------------------------------------- TFLite
def to_tflite(m, mode, ds="mnist"):
    xa = load(ds)[0]
    c = tf.lite.TFLiteConverter.from_keras_model(m)
    if mode == "int8":
        rep = xa[:500]
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = lambda: ([rep[i:i + 1]] for i in range(len(rep)))
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c.inference_input_type = tf.int8
        c.inference_output_type = tf.int8
    return c.convert()


def tflite_eval(blob, name, ds="mnist", latency=True):
    _, _, xb, yb = load(ds)
    path = os.path.join(MODELS, name + ".tflite")
    open(path, "wb").write(blob)
    it = tf.lite.Interpreter(model_path=path, num_threads=1)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]

    def prep(x):
        if inp["dtype"] == np.int8:
            s, zp = inp["quantization"]
            return np.clip(np.round(x / s + zp), -128, 127).astype(np.int8)
        return x

    correct = 0
    for i in range(len(xb)):
        it.set_tensor(inp["index"], prep(xb[i:i + 1]))
        it.invoke()
        correct += int(it.get_tensor(out["index"]).argmax() == yb[i])
    r = {"file_bytes": len(blob), "gzip_bytes": len(gzip.compress(blob, 9)), "accuracy": correct / len(xb)}
    if latency:
        it.set_tensor(inp["index"], prep(xb[:1]))
        for _ in range(LAT_WARMUP):
            it.invoke()
        t = []
        for _ in range(LAT_RUNS):
            t0 = time.perf_counter()
            it.invoke()
            t.append((time.perf_counter() - t0) * 1e6)
        t = np.array(t)
        r.update({"lat_p50_us": float(np.percentile(t, 50)), "lat_p95_us": float(np.percentile(t, 95))})
    return r


# ---------------------------------------------------------------- методы (как в run_experiments.py)
def kernel_ids(m):
    return [i for i, w in enumerate(m.get_weights()) if w.ndim > 1]


def manual_quant(W0, kid, bits):
    qmax = 2 ** (bits - 1) - 1
    W = [w.copy() for w in W0]
    for i in kid:
        s = np.abs(W0[i]).max() / qmax
        W[i] = (s * np.clip(np.round(W0[i] / s), -qmax, qmax)).astype(np.float32)
    return W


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
    return {i: (np.abs(W[i]) > np.quantile(np.abs(W[i]), p)).astype(np.float32) for i in ids}


def prune_ft(m, W0, kid, p, seed, ds="mnist", epochs=1):
    xa, ya = load(ds)[:2]
    masks = magnitude_masks(W0, kid, p)
    W = [w.copy() for w in W0]
    for i, mk in masks.items():
        W[i] = W[i] * mk
    m.set_weights(W)
    a0 = acc(m, ds)
    set_seed(seed)
    compile_(m, lr=5e-4)
    m.fit(xa, ya, epochs=epochs, batch_size=BATCH, verbose=0, callbacks=[KeepMask(masks)])
    return a0, acc(m, ds)


def svd_weights(W0, k, dense_i):
    U, S, Vt = np.linalg.svd(W0[dense_i], full_matrices=False)
    W = [w.copy() for w in W0]
    W[dense_i] = ((U[:, :k] * S[:k]) @ Vt[:k]).astype(np.float32)
    return W, U, S, Vt


def train_teacher(seed, ds="mnist", epochs=EPOCHS):
    xa, ya = load(ds)[:2]
    set_seed(seed)
    m = teacher_mnist() if ds == "mnist" else teacher_cifar()
    compile_(m)
    t0 = time.time()
    m.fit(xa, ya, epochs=epochs, batch_size=BATCH, verbose=0)
    return m, round(time.time() - t0, 1)


# ---------------------------------------------------------------- удаление каналов
def structured(m, W0, keep, ds="mnist", inp=(28, 28, 1), base=(16, 32, 64)):
    """keep — доля оставляемых каналов/нейронов. Каналы выбираются по сумме модулей весов (L1)."""
    k1, b1, k2, b2, k3, b3, k4, b4 = W0
    c1n, c2n, dn = [max(1, int(round(keep * c))) for c in base]
    c1 = np.sort(np.argsort(-np.abs(k1).sum(axis=(0, 1, 2)))[:c1n])
    k2s = k2[:, :, c1, :]
    c2 = np.sort(np.argsort(-np.abs(k2s).sum(axis=(0, 1, 2)))[:c2n])
    pos = k3.shape[0] // base[1]
    rows = np.array([p * base[1] + c for p in range(pos) for c in c2])
    k3s = k3[rows]
    dd = np.sort(np.argsort(-np.abs(k3s).sum(axis=0))[:dn])
    new = build_cnn(inp, c1n, c2n, dn, f"struct{int(keep*100)}")
    new.set_weights([k1[..., c1], b1[c1], k2s[..., c2], b2[c2], k3s[:, dd], b3[dd], k4[dd], b4])
    return new, (c1n, c2n, dn)


# ================================================================ 1. несколько запусков
if "seeds" in SECTIONS:
    rows = []
    for seed in SEEDS:
        m, sec = train_teacher(seed)
        W0 = [w.copy() for w in m.get_weights()]
        kid = kernel_ids(m)
        r = {"seed": seed, "train_sec": sec, "teacher": acc(m)}
        for b in [8, 4, 3, 2]:
            m.set_weights(manual_quant(W0, kid, b))
            r[f"quant{b}"] = acc(m)
        for k in [32, 16, 8]:
            m.set_weights(svd_weights(W0, k, kid[2])[0])
            r[f"svd{k}"] = acc(m)
        m.set_weights(W0)
        r["int8_tflite"] = tflite_eval(to_tflite(m, "int8"), f"seed{seed}_int8", latency=False)["accuracy"]
        for p in [0.5, 0.7, 0.9]:
            a0, a1 = prune_ft(m, W0, kid, p, seed)
            r[f"prune{int(p*100)}_noft"], r[f"prune{int(p*100)}_ft"] = a0, a1
            m.set_weights(W0)
        rows.append(r)
        log("seed", r)
        RES["seeds"] = rows
        save()
    keys = [k for k in rows[0] if k not in ("seed", "train_sec")]
    RES["seeds_summary"] = {k: {"mean": float(np.mean([r[k] for r in rows])),
                                "std": float(np.std([r[k] for r in rows], ddof=1)),
                                "min": float(min(r[k] for r in rows)), "max": float(max(r[k] for r in rows))}
                            for k in keys}
    save()

# общий учитель для разделов 2–4 (seed 42, как в основной работе)
if any(s in SECTIONS for s in ["structured", "svdft", "qat"]):
    T, _ = train_teacher(42)
    TW = [w.copy() for w in T.get_weights()]
    TKID = kernel_ids(T)
    RES["teacher42_check"] = acc(T)
    log("teacher42", RES["teacher42_check"])
    xa, ya = load("mnist")[:2]

# ================================================================ 2. удаление каналов
if "structured" in SECTIONS:
    st = {"base": {"params": n_params(T), "mults": mults(28, 1, 16, 32, 64),
                   "fp32": tflite_eval(to_tflite(T, "fp32"), "base_fp32"),
                   "int8": tflite_eval(to_tflite(T, "int8"), "base_int8")}}
    log("struct base", st["base"])
    st["rows"] = []
    for keep in [0.75, 0.5, 0.25]:
        new, (c1n, c2n, dn) = structured(T, TW, keep)
        r = {"keep": keep, "channels": [c1n, c2n, dn], "params": n_params(new),
             "mults": mults(28, 1, c1n, c2n, dn), "acc_no_ft": acc(new)}
        set_seed(42)
        compile_(new, lr=5e-4)
        new.fit(xa, ya, epochs=2, batch_size=BATCH, verbose=0)
        r["acc_ft2"] = acc(new)
        r["fp32"] = tflite_eval(to_tflite(new, "fp32"), f"struct{int(keep*100)}_fp32")
        r["int8"] = tflite_eval(to_tflite(new, "int8"), f"struct{int(keep*100)}_int8")
        accs = []
        for seed in [42, 1, 2]:  # та же маленькая сеть, обученная с нуля
            set_seed(seed)
            sc = build_cnn((28, 28, 1), c1n, c2n, dn, "scratch")
            compile_(sc)
            sc.fit(xa, ya, epochs=EPOCHS, batch_size=BATCH, verbose=0)
            accs.append(acc(sc))
        r["scratch_acc"] = accs
        st["rows"].append(r)
        log("struct", keep, r["acc_no_ft"], r["acc_ft2"], r["int8"], accs)
        RES["structured"] = st
        save()

# ================================================================ 3. разложение + дообучение
if "svdft" in SECTIONS:
    rows = []
    U, S, Vt = np.linalg.svd(TW[TKID[2]], full_matrices=False)
    for k in [16, 8, 4, 2]:
        m = build_cnn((28, 28, 1), 16, 32, 64, f"svd{k}", bottleneck=k)
        m.set_weights([TW[0], TW[1], TW[2], TW[3], (U[:, :k] * S[:k]).astype(np.float32),
                       Vt[:k].astype(np.float32), TW[5], TW[6], TW[7]])
        r = {"k": k, "params": n_params(m), "mults": mults(28, 1, 16, 32, 64, bottleneck=k), "acc_no_ft": acc(m)}
        set_seed(42)
        compile_(m, lr=5e-4)
        m.fit(xa, ya, epochs=1, batch_size=BATCH, verbose=0)
        r["acc_ft1"] = acc(m)
        r["fp32"] = tflite_eval(to_tflite(m, "fp32"), f"svd{k}_fp32")
        r["int8"] = tflite_eval(to_tflite(m, "int8"), f"svd{k}_int8")
        rows.append(r)
        log("svdft", r)
        RES["svd_finetune"] = rows
        save()

# ================================================================ 4. обучение с учётом округления
if "qat" in SECTIONS:

    def fq(w, bits):
        qmax = 2 ** (bits - 1) - 1
        s = tf.stop_gradient(tf.reduce_max(tf.abs(w)) / qmax)
        wq = s * tf.clip_by_value(tf.round(w / s), -qmax, qmax)
        return w + tf.stop_gradient(wq - w)  # прямой проход — округлённый вес, градиент — как у обычного

    rows = []
    for bits in [4, 3, 2]:
        m = teacher_mnist()
        m.set_weights(TW)
        opt = tf.keras.optimizers.Adam(5e-4)
        kvars = [m.trainable_variables[i] for i in TKID]
        ds = tf.data.Dataset.from_tensor_slices((xa, ya)).shuffle(60000, seed=42).batch(BATCH)
        set_seed(42)
        for ep in range(2):
            for xb_, yb_ in ds:
                with tf.GradientTape() as tape:
                    orig = [v.numpy().copy() for v in kvars]
                    # подменяем веса округлёнными: градиент считается в округлённой точке и применяется к точным весам
                    q = [fq(tf.constant(o), bits) for o in orig]
                    for v, qq in zip(kvars, q):
                        v.assign(qq)
                    loss = LOSS(yb_, m(xb_, training=True))
                g = tape.gradient(loss, m.trainable_variables)
                for v, o in zip(kvars, orig):
                    v.assign(o)
                opt.apply_gradients(zip(g, m.trainable_variables))
        Wf = [w.copy() for w in m.get_weights()]
        m.set_weights(manual_quant(Wf, TKID, bits))
        a_qat = acc(m)
        m.set_weights(manual_quant(TW, TKID, bits))
        a_ptq = acc(m)
        rows.append({"bits": bits, "acc_ptq": a_ptq, "acc_qat": a_qat, "epochs": 2})
        log("qat", rows[-1])
        RES["qat"] = rows
        save()

# ================================================================ 5. CIFAR-10
if "cifar" in SECTIONS:
    xa, ya, xb, yb = load("cifar")
    C = {}
    m, sec = train_teacher(42, "cifar", epochs=10)
    W0 = [w.copy() for w in m.get_weights()]
    kid = kernel_ids(m)
    C["teacher"] = {"params": n_params(m), "mults": mults(32, 3, 32, 64, 128), "accuracy": acc(m, "cifar"),
                    "train_sec": sec, "epochs": 10}
    log("cifar teacher", C["teacher"])
    # разброс: ещё два запуска исходной сети
    C["teacher_other_seeds"] = [acc(train_teacher(s, "cifar", epochs=10)[0], "cifar") for s in [1, 2]]
    log("cifar seeds", C["teacher_other_seeds"])
    C["fp32"] = tflite_eval(to_tflite(m, "fp32", "cifar"), "cifar_fp32", "cifar")
    C["int8"] = tflite_eval(to_tflite(m, "int8", "cifar"), "cifar_int8", "cifar")
    log("cifar tflite", C["fp32"], C["int8"])
    C["quant"] = {}
    for b in [8, 6, 4, 3, 2]:
        m.set_weights(manual_quant(W0, kid, b))
        C["quant"][str(b)] = acc(m, "cifar")
    m.set_weights(W0)
    C["svd"] = {}
    for k in [64, 32, 16, 8]:
        m.set_weights(svd_weights(W0, k, kid[2])[0])
        C["svd"][str(k)] = acc(m, "cifar")
    m.set_weights(W0)
    log("cifar quant/svd", C["quant"], C["svd"])
    C["prune"] = {}
    for p in [0.5, 0.7, 0.9]:
        a0, a1 = prune_ft(m, W0, kid, p, 42, "cifar")
        C["prune"][str(int(p * 100))] = {"no_ft": a0, "ft1": a1,
                                        "int8": tflite_eval(to_tflite(m, "int8", "cifar"), f"cifar_prune{int(p*100)}_int8",
                                                            "cifar", latency=False)}
        m.set_weights(W0)
    log("cifar prune", C["prune"])
    new, ch = structured(m, W0, 0.5, "cifar", (32, 32, 3), (32, 64, 128))
    r = {"channels": list(ch), "params": n_params(new), "mults": mults(32, 3, *ch), "acc_no_ft": acc(new, "cifar")}
    set_seed(42)
    compile_(new, lr=5e-4)
    new.fit(xa, ya, epochs=2, batch_size=BATCH, verbose=0)
    r["acc_ft2"] = acc(new, "cifar")
    r["int8"] = tflite_eval(to_tflite(new, "int8", "cifar"), "cifar_struct50_int8", "cifar")
    C["structured50"] = r
    log("cifar struct", r)
    RES["cifar"] = C
    save()

log("DONE", SECTIONS)
