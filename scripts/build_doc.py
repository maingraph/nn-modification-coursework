"""Сборка курсовой: results.json + text/kursovaya.md -> build/*.docx.

Запуск: .venv/bin/python scripts/build_doc.py [--pages N]
Все числа подставляются из experiments/results.json.
"""
import argparse
import copy
import json
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "experiments", "results.json"), encoding="utf-8"))
FIG = os.path.join(ROOT, "figs")
BUILD = os.path.join(ROOT, "build")
os.makedirs(FIG, exist_ok=True)
os.makedirs(BUILD, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--pages", default="??")
ap.add_argument("--out", default="4к12грБуйневичАА_Курсовая_работа.docx")
args = ap.parse_args()

LINE_SPACING = "18pt"  # межстрочный интервал: 18 пт (требования БГУ к курсовым; «минимум», чтобы не обрезались формулы)


# ------------------------------------------------------------ форматирование чисел
def num(x, d=2):
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",").replace("-", "−")
    return s.replace(" ", " ")


def pct(x, d=2):
    return num(100 * x, d) + " %"


def kb(b, d=1):
    return num(b / 1000, d)


def us(x):
    return num(x, 1)


def intf(n):
    return f"{n:,}".replace(",", " ")


# ------------------------------------------------------------ данные
env = R["env"]
T = R["teacher"]
tfl = R["tflite_teacher"]
MQ = {r["bits"]: r for r in R["manual_quant"]}
PR = {round(r["p"] * 100): r for r in R["pruning"]}
SVD = {r["k"]: r for r in R["svd"]["rows"]}
KD = R["distillation"]
CH = R["chain"]
base_acc = T["accuracy"]


def mac_counts(c1, c2, d):
    conv1 = 26 * 26 * 9 * 1 * c1
    conv2 = 11 * 11 * 9 * c1 * c2
    dense = 5 * 5 * c2 * d
    out = d * 10
    return conv1, conv2, dense, out


T_MAC = sum(mac_counts(16, 32, 64))
S_MAC = sum(mac_counts(8, 16, 32))
S_PARAMS = KD["student_params"]


def kd_stats(n):
    rows = [r for r in KD["runs"] if r["train_size"] == n]
    a = np.array([r["acc_plain"] for r in rows])
    b = np.array([r["acc_kd"] for r in rows])
    return a.mean(), np.abs(a - a.mean()).max(), b.mean(), np.abs(b - b.mean()).max(), rows


kd60 = kd_stats(60000)
kd5 = kd_stats(5000)

f32, f16, fdy, fi8 = tfl["fp32"], tfl["fp16"], tfl["dynamic"], tfl["int8"]
ch8 = CH["student_pruned50_int8"]
p_lat = [PR[p]["int8"]["lat_p50_us"] for p in PR]
qe = R["quant_example"]
qe_wmax = qe["s"] * 127


def diff_pp(a):
    """Изменение точности относительно исходной модели в процентных пунктах."""
    d = 100 * (a - base_acc)
    sign = "+" if d > 0 else ("−" if d < 0 else "")
    return f"{sign}{num(abs(d), 2)}"


def loss(a):
    return num(100 * (base_acc - a), 2) + " п. п."


V = {
    "T_PARAMS": intf(T["params"]), "S_PARAMS": intf(S_PARAMS),
    "S_RATIO": num(T["params"] / S_PARAMS, 1),
    "T_MAC": intf(T_MAC), "S_MAC": intf(S_MAC),
    "T_ACC": pct(base_acc), "T_TRAIN_SEC": num(T["train_sec"], 0),
    "DENSE_SHARE": pct(51264 / T["params"], 0),
    "EPOCHS": str(env["epochs"]), "BATCH": str(env["batch"]),
    "WARMUP": str(env["lat_warmup"]), "RUNS": intf(env["lat_runs"]),
    "KD_T": num(KD["T"], 0), "KD_A": num(KD["alpha"], 1),
    "QE_WMAX": num(qe_wmax, 4), "QE_S": num(qe["s"], 5), "QE_HALF_S": num(qe["s"] / 2, 5),
    "TF32_KB": kb(f32["file_bytes"]), "TINT8_KB": kb(fi8["file_bytes"]),
    "TF32_US": us(f32["lat_p50_us"]), "TINT8_US": us(fi8["lat_p50_us"]), "TDYN_US": us(fdy["lat_p50_us"]),
    "TF32_ACC": pct(f32["accuracy"]), "TINT8_ACC": pct(fi8["accuracy"]),
    "TINT8_SAVE": "−" + pct(1 - fi8["file_bytes"] / f32["file_bytes"], 0),
    "TINT8_RATIO": num(f32["file_bytes"] / fi8["file_bytes"], 1),
    "TINT8_SPEED": num(f32["lat_p50_us"] / fi8["lat_p50_us"], 1),
    "TINT8_LOSS": loss(min(fi8["accuracy"], fdy["accuracy"])),
    "Q4_LOSS": loss(MQ[4]["accuracy"]), "Q3_LOSS": loss(MQ[3]["accuracy"]), "Q2_ACC": pct(MQ[2]["accuracy"]),
    "Q_ERR_RATIO": num(MQ[4]["mean_abs_err"] / MQ[8]["mean_abs_err"], 1),
    "P50_NOFT": pct(PR[50]["acc_no_finetune"]), "P80_NOFT": pct(PR[80]["acc_no_finetune"]),
    "P50_FT": pct(PR[50]["acc_finetune"]), "P70_FT": pct(PR[70]["acc_finetune"]),
    "P90_FT": pct(PR[90]["acc_finetune"]), "P95_FT": pct(PR[95]["acc_finetune"]),
    "P70_LOSS": loss(PR[70]["acc_finetune"]),
    "P0_GZ32": kb(f32["gzip_bytes"]), "P50_GZ32": kb(PR[50]["fp32"]["gzip_bytes"]),
    "P90_GZ32": kb(PR[90]["fp32"]["gzip_bytes"]),
    "P70_GZ8": kb(PR[70]["int8"]["gzip_bytes"]), "P70_ACC8": pct(PR[70]["int8"]["accuracy"]),
    "P70_RATIO": num(f32["file_bytes"] / PR[70]["int8"]["gzip_bytes"], 1),
    "P_LAT_RANGE": f"{us(min(p_lat))}–{us(max(p_lat))}",
    "SVD16_LOSS": loss(SVD[16]["accuracy"]), "SVD8_ACC": pct(SVD[8]["accuracy"]),
    "SVD4_ACC": pct(SVD[4]["accuracy"]),
    "SVD16_E": num(SVD[16]["energy"], 2), "SVD16_E_REST": pct(1 - SVD[16]["energy"], 0),
    "CH_KB": kb(ch8["file_bytes"]), "CH_US": us(ch8["lat_p50_us"]), "CH_ACC": pct(ch8["accuracy"]),
    "CH_ACC_EN": f"{100 * ch8['accuracy']:.2f} %",
    "CH_RATIO": num(f32["file_bytes"] / ch8["file_bytes"], 1),
    "CH_GZ_RATIO": num(f32["gzip_bytes"] / ch8["gzip_bytes"], 1),
    "CH_LAT_RATIO": num(f32["lat_p50_us"] / ch8["lat_p50_us"], 1),
    "CH_LOSS": diff_pp(ch8["accuracy"]) + " процентного пункта",
    "PAGES": str(args.pages),
    "Z2": pct(R["zero_share_after_rounding"]["2"], 1), "Z4": pct(R["zero_share_after_rounding"]["4"], 1),
    "Z8": pct(R["zero_share_after_rounding"]["8"], 1),
    "P70_RATIO_GZ": num(f32["gzip_bytes"] / PR[70]["int8"]["gzip_bytes"], 1),
    "CH_GZ_KB": kb(ch8["gzip_bytes"]),
    "P50_GAIN": num(100 * (PR[50]["acc_finetune"] - base_acc), 2),
    "TINT8_SAVE_ABS": pct(1 - fi8["file_bytes"] / f32["file_bytes"], 0),
}
# в аннотации на английском — десятичная точка
for k in ["TF32_KB", "TINT8_KB", "TF32_US", "TINT8_US", "CH_KB"]:
    V[k + "_EN"] = V[k].replace(",", ".")

# ------------------------------------------------------------ текст про обучение по учителю
d60 = 100 * (kd60[2] - kd60[0])
d5 = 100 * (kd5[2] - kd5[0])
V["KD_TEXT"] = (
    f"На всех 60 000 обучающих примерах ученик, обученный по учителю, показал в среднем {pct(kd60[2])} "
    f"против {pct(kd60[0])} при обычном обучении — разница {num(d60, 2)} процентного пункта, "
    f"что меньше разброса между запусками (до {num(100 * max(kd60[1], kd60[3]), 2)} п. п.) и меньше погрешности "
    f"оценки точности (около 0,12–0,14 %, п. 1.4). На 5 000 примерах обучение по учителю дало "
    f"{pct(kd5[2])} против {pct(kd5[0])}, то есть оказалось хуже на {num(-d5, 2)} п. п.\n\n"
    "Таким образом, в данной постановке обучение по выходам модели-учителя не дало надёжного выигрыша. "
    "Вероятные причины: задача MNIST настолько проста, что правильных ответов достаточно и без «подсказок» учителя; "
    f"обучение длилось всего {env['epochs']} эпох, а вторая часть функции ошибки (2.14), умноженная на $T^2 = {int(KD['T'] ** 2)}$, "
    "замедляет подгонку под правильные ответы; параметры $T$ и $\\alpha$ взяты из исходной статьи [{{c:hinton}}] без подбора. "
    "Проверка этих причин (подбор $T$, $\\alpha$ и числа эпох, более сложный набор данных) — направление дальнейшей работы.\n\n"
    f"Главный выигрыш здесь дал сам переход к модели меньшего размера: ученик имеет в {V['S_RATIO']} раза меньше параметров и "
    f"в {num(T_MAC / S_MAC, 1)} раза меньше умножений, а теряет около {num(100 * base_acc - 100 * kd60[2], 1)} п. п. точности. "
    f"В формате FP32 его файл занимает {kb(CH['student_fp32']['file_bytes'])} КБ против {V['TF32_KB']} КБ у учителя."
)

# ------------------------------------------------------------ источники
REFS = [
    ("goodfellow", "Гудфеллоу, Я. Глубокое обучение / Я. Гудфеллоу, И. Бенджио, А. Курвилль ; пер. с англ. А. А. Слинкина. – 2-е изд., испр. – М. : ДМК Пресс, 2018. – 652 с."),
    ("nikolenko", "Николенко, С. Глубокое обучение / С. Николенко, А. Кадурин, Е. Архангельская. – СПб. : Питер, 2018. – 480 с."),
    ("golovko", "Головко, В. А. Нейросетевые технологии обработки данных : учеб. пособие / В. А. Головко, В. В. Краснопрошин. – Минск : БГУ, 2017. – 263 с. – (Классическое университетское издание)."),
    ("chollet", "Шолле, Ф. Глубокое обучение на Python / Ф. Шолле. – СПб. : Питер, 2018. – 400 с."),
    ("abadi", "Abadi, M. TensorFlow: A System for Large-Scale Machine Learning / M. Abadi, P. Barham, J. Chen [et al.] // 12th USENIX Symposium on Operating Systems Design and Implementation (OSDI 16). – 2016. – P. 265–283."),
    ("banbury", "Banbury, C. MLPerf Tiny Benchmark / C. Banbury, V. J. Reddi, P. Torelli [et al.] // Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks. – 2021. – Vol. 1."),
    ("denton", "Denton, E. Exploiting Linear Structure Within Convolutional Networks for Efficient Evaluation / E. Denton, W. Zaremba, J. Bruna [et al.] // Advances in Neural Information Processing Systems. – 2014. – Vol. 27. – P. 1269–1277."),
    ("eckart", "Eckart, C. The approximation of one matrix by another of lower rank / C. Eckart, G. Young // Psychometrika. – 1936. – Vol. 1, № 3. – P. 211–218."),
    ("gholami", "Gholami, A. A Survey of Quantization Methods for Efficient Neural Network Inference / A. Gholami, S. Kim, Z. Dong [et al.] // arXiv preprint arXiv:2103.13630. – 2021."),
    ("gou", "Gou, J. Knowledge Distillation: A Survey / J. Gou, B. Yu, S. J. Maybank, D. Tao // International Journal of Computer Vision. – 2021. – Vol. 129. – P. 1789–1819."),
    ("han_deep", "Han, S. Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding / S. Han, H. Mao, W. J. Dally // International Conference on Learning Representations (ICLR). – 2016."),
    ("han_learning", "Han, S. Learning both Weights and Connections for Efficient Neural Networks / S. Han, J. Pool, J. Tran, W. J. Dally // Advances in Neural Information Processing Systems. – 2015. – Vol. 28. – P. 1135–1143."),
    ("hinton", "Hinton, G. Distilling the Knowledge in a Neural Network / G. Hinton, O. Vinyals, J. Dean // arXiv preprint arXiv:1503.02531. – 2015."),
    ("jacob", "Jacob, B. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference / B. Jacob, S. Kligys, B. Chen [et al.] // Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). – 2018. – P. 2704–2713."),
    ("kingma", "Kingma, D. P. Adam: A Method for Stochastic Optimization / D. P. Kingma, J. Ba // International Conference on Learning Representations (ICLR). – 2015."),
    ("krishnamoorthi", "Krishnamoorthi, R. Quantizing deep convolutional networks for efficient inference: A whitepaper / R. Krishnamoorthi // arXiv preprint arXiv:1806.08342. – 2018."),
    ("krizhevsky", "Krizhevsky, A. Learning Multiple Layers of Features from Tiny Images : tech. rep. / A. Krizhevsky. – Toronto : University of Toronto, 2009. – 60 p."),
    ("lecun_mnist", "LeCun, Y. Gradient-Based Learning Applied to Document Recognition / Y. LeCun, L. Bottou, Y. Bengio, P. Haffner // Proceedings of the IEEE. – 1998. – Vol. 86, № 11. – P. 2278–2324."),
    ("lecun_obd", "LeCun, Y. Optimal Brain Damage / Y. LeCun, J. S. Denker, S. A. Solla // Advances in Neural Information Processing Systems. – 1990. – Vol. 2. – P. 598–605."),
    ("li_filters", "Li, H. Pruning Filters for Efficient ConvNets / H. Li, A. Kadav, I. Durdanovic [et al.] // International Conference on Learning Representations (ICLR). – 2017."),
    ("tflite", "LiteRT overview [Электронный ресурс] // Google AI Edge. – Режим доступа: https://ai.google.dev/edge/litert. – Дата доступа: 04.12.2026."),
    ("onnxrt", "ONNX Runtime. Quantize ONNX models [Электронный ресурс]. – Режим доступа: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html. – Дата доступа: 04.12.2026."),
    ("pytorch", "Paszke, A. PyTorch: An Imperative Style, High-Performance Deep Learning Library / A. Paszke, S. Gross, F. Massa [et al.] // Advances in Neural Information Processing Systems. – 2019. – Vol. 32. – P. 8024–8035."),
    ("tflite_ptq", "Post-training quantization [Электронный ресурс] // Google AI Edge. LiteRT. – Режим доступа: https://ai.google.dev/edge/litert/models/post_training_quantization. – Дата доступа: 04.12.2026."),
    ("tfmot", "TensorFlow Model Optimization Toolkit [Электронный ресурс]. – Режим доступа: https://www.tensorflow.org/model_optimization. – Дата доступа: 04.12.2026."),
    ("warden", "Warden, P. TinyML: Machine Learning with TensorFlow Lite on Arduino and Ultra-Low-Power Microcontrollers / P. Warden, D. Situnayake. – Sebastopol : O'Reilly Media, 2019. – 504 p."),
    ("zhu_gupta", "Zhu, M. To prune, or not to prune: exploring the efficacy of pruning for model compression / M. Zhu, S. Gupta // arXiv preprint arXiv:1710.01878. – 2017."),
]


def sort_key(item):
    t = item[1]
    cyr = bool(re.match(r"[А-Яа-яЁё]", t))
    return (0 if cyr else 1, t.lower())


REFS.sort(key=sort_key)
CITE = {k: i + 1 for i, (k, _) in enumerate(REFS)}
V["N_SRC"] = str(len(REFS))

# ------------------------------------------------------------ рисунки
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 100, "savefig.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#1f4e79", "#c0504d", "#7f7f7f"


def dense_weights():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    m = tf.keras.models.load_model(os.path.join(ROOT, "experiments", "models", "teacher.keras"))
    ws = [w for w in m.get_weights() if w.ndim == 2]
    return ws[0].ravel()


wd = dense_weights()

FIGS = {}


def savefig(name, caption):
    path = os.path.join(FIG, name + ".png")
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    FIGS[name] = (path, caption)


# 2.1 гистограмма весов и сетка 3 бит
wmax = np.abs(wd).max()
s3 = wmax / 3
plt.figure(figsize=(7.5, 3.6))
plt.hist(wd, bins=150, color=C1, alpha=0.85)
for i in range(-3, 4):
    plt.axvline(i * s3, color=C2, lw=1.2, ls="--")
plt.xlabel("значение веса w")
plt.ylabel("число весов")
plt.title(f"Веса слоя 800 → 64 ({intf(wd.size)} чисел) и сетка при b = 3 (шаг s = {num(s3, 3)})", fontsize=12)
savefig("hist_quant", "Распределение весов полносвязного слоя исходной модели и точки сетки округления при b = 3")

# 2.2 пороги обнуления
plt.figure(figsize=(7.5, 3.6))
plt.hist(wd, bins=150, color=C1, alpha=0.85)
for p, c in [(0.5, C2), (0.9, "#e3a21a")]:
    t = np.quantile(np.abs(wd), p)
    plt.axvline(t, color=c, lw=1.6)
    plt.axvline(-t, color=c, lw=1.6, label=f"p = {int(p * 100)} %, τ = {num(t, 3)}")
plt.xlabel("значение веса w")
plt.ylabel("число весов")
plt.legend(loc="upper right", fontsize=11)
savefig("hist_prune", "Пороги обнуления ±τ для долей p = 50 % и p = 90 % на весах полносвязного слоя")


# 2.3 схема цепочки
def boxes(items, title_y=None, fname="", cap=""):
    fig, ax = plt.subplots(figsize=(8.2, 2.3))
    ax.set_axis_off()
    n = len(items)
    w, h, gap = 1.0 / n - 0.04, 0.62, 0.04
    for i, (head, body) in enumerate(items):
        x = i * (w + gap) + 0.01
        ax.add_patch(FancyBboxPatch((x, 0.2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                    fc="#eef3f8" if i % 2 == 0 else "#f7efe9", ec=C1, lw=1.2,
                                    transform=ax.transAxes))
        ax.text(x + w / 2, 0.68, head, ha="center", va="center", fontsize=12, weight="bold", transform=ax.transAxes)
        ax.text(x + w / 2, 0.42, body, ha="center", va="center", fontsize=11, transform=ax.transAxes)
        if i < n - 1:
            ax.annotate("", xy=(x + w + gap - 0.002, 0.51), xytext=(x + w + 0.002, 0.51),
                        xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color=C1, lw=1.5))
    savefig(fname, cap)


boxes([("Модель-учитель", f"{intf(T['params'])} парам.\nFP32, {V['TF32_KB']} КБ"),
       ("Модель-ученик", f"{intf(S_PARAMS)} парам.\nобучение по учителю"),
       ("Обнуление", "50 % весов = 0\n+ дообучение"),
       ("Округление", f"INT8\n{V['CH_KB']} КБ")],
      fname="pipeline", cap="Последовательность применения методов модификации (числа — из опыта п. 4.6)")

# 3.1 архитектура платформы
boxes([("Веб-страница", "вход, загрузка\nмодели, выбор\nрежимов"),
       ("Сервер", "приём заданий,\nбаза данных,\nвыдача отчётов"),
       ("Вычислительный\nмодуль", "обучение, обнуление,\nокругление, замеры")],
      fname="arch", cap="Устройство разработанной ранее платформы")
FIGS["web"] = (os.path.join(ROOT, "source", "figs_old", "web_upload.png"),
               "Страница платформы: загрузка модели и выбор режимов округления и обнуления")

# 4.1 точность от числа бит
bits = [32, 8, 6, 4, 3, 2]
plt.figure(figsize=(7, 3.6))
xs = range(len(bits))
plt.plot(xs, [100 * MQ[b]["accuracy"] for b in bits], "o-", color=C1, lw=2)
for i, b in enumerate(bits):
    plt.annotate(num(100 * MQ[b]["accuracy"], 2), (i, 100 * MQ[b]["accuracy"]), textcoords="offset points",
                 xytext=(0, 8), ha="center", fontsize=11)
plt.xticks(list(xs), [str(b) for b in bits])
plt.xlabel("число бит на вес b")
plt.ylabel("точность, %")
plt.ylim(0, 110)
savefig("quant", "Зависимость точности от числа бит при округлении весов")

# 4.2 форматы TFLite
modes = ["fp32", "fp16", "dynamic", "int8"]
lab = ["FP32", "FP16", "веса 8 бит", "INT8"]
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
ax[0].bar(lab, [tfl[m]["file_bytes"] / 1000 for m in modes], color=C1)
ax[0].set_ylabel("размер файла, КБ")
ax[1].bar(lab, [tfl[m]["lat_p50_us"] for m in modes], color=C2)
ax[1].set_ylabel("время отклика (медиана), мкс")
for a in ax:
    a.tick_params(axis="x", labelsize=11)
    for p_ in a.patches:
        a.annotate(num(p_.get_height(), 1), (p_.get_x() + p_.get_width() / 2, p_.get_height()),
                   ha="center", va="bottom", fontsize=10)
savefig("tflite", "Размер файла и время отклика исходной модели в четырёх форматах TensorFlow Lite")

# 4.3 обнуление
ps = sorted(PR)
plt.figure(figsize=(7, 3.6))
plt.plot([0] + ps, [100 * base_acc] + [100 * PR[p]["acc_no_finetune"] for p in ps], "o--", color=C3, label="сразу после обнуления")
plt.plot([0] + ps, [100 * base_acc] + [100 * PR[p]["acc_finetune"] for p in ps], "o-", color=C1, lw=2, label="после 1 эпохи дообучения")
plt.xlabel("доля обнулённых весов p, %")
plt.ylabel("точность, %")
plt.legend(fontsize=11)
savefig("prune", "Точность модели в зависимости от доли обнулённых весов")

# 4.4 SVD
ks = sorted(SVD, reverse=True)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(range(len(ks)), [100 * SVD[k]["accuracy"] for k in ks], "o-", color=C1, lw=2, label="точность, %")
ax.plot(range(len(ks)), [100 * SVD[k]["energy"] for k in ks], "s--", color=C2, label="доля $E_k$, %")
ax.set_xticks(range(len(ks)))
ax.set_xticklabels([str(k) for k in ks])
ax.set_xlabel("число слагаемых k")
ax.set_ylabel("%")
ax.legend(fontsize=11)
savefig("svd", "Точность модели и доля сохранённой «информации» матрицы (формула 2.12) при разложении полносвязного слоя")

# ------------------------------------------------------------ таблицы
TABLES = {}


def table(name, caption, header, rows, widths=None):
    TABLES[name] = (caption, header, rows)


def pp(a):
    return num(100 * a, 2)


table("layers", "Число параметров и умножений исходной модели",
      ["Слой", "Размер", "Параметры", "Умножения", "FP32, байт"],
      [["Свёртка 1", "3×3, 1→16", intf(160), intf(mac_counts(16, 32, 64)[0]), intf(160 * 4)],
       ["Свёртка 2", "3×3, 16→32", intf(4640), intf(mac_counts(16, 32, 64)[1]), intf(4640 * 4)],
       ["Полносвязный", "800→64", intf(51264), intf(mac_counts(16, 32, 64)[2]), intf(51264 * 4)],
       ["Выходной", "64→10", intf(650), intf(mac_counts(16, 32, 64)[3]), intf(650 * 4)],
       ["Итого", "", intf(T["params"]), intf(T_MAC), intf(T["params"] * 4)]])

table("qexample", "Округление первых шести весов полносвязного слоя при b = 8",
      ["w", "w / s", "q = round(w/s)", "ŵ = s·q", "Ошибка w − ŵ по модулю"],
      [[num(w, 5), num(w / qe["s"], 2), str(int(q)).replace("-", "−"), num(wh, 5), num(abs(w - wh), 5)]
       for w, q, wh in zip(qe["w"], qe["q"], qe["w_hat"])])

table("env", "Характеристики экспериментального стенда",
      ["Параметр", "Значение"],
      [["Процессор", env["cpu"]], ["Оперативная память", f"{num(env['ram_gb'], 0)} ГБ"],
       ["Операционная система", "macOS (" + env["os"].split("-")[0] + " " + env["os"].split("-")[1] + ")"],
       ["Python / TensorFlow / NumPy", f"{env['python']} / {env['tensorflow']} / {env['numpy']}"],
       ["Данные", f"MNIST: {intf(env['train_size'])} обучающих, {intf(env['test_size'])} тестовых"],
       ["Обучение", f"{env['epochs']} эпох, пакет {env['batch']}, Adam, шаг 0,001"],
       ["Замер времени", f"{env['lat_warmup']} прогревочных + {intf(env['lat_runs'])} замеров, 1 поток"],
       ["Начальное значение генератора", str(env["seed"])]])

table("quant", "Округление весов вручную по формулам (2.1)–(2.3)",
      ["b, бит", "Точность, %", "Изменение, п. п.", "Средняя ошибка веса", "Наибольшая ошибка веса", "Память весов, КБ"],
      [[str(b), pp(MQ[b]["accuracy"]), "—" if b == 32 else diff_pp(MQ[b]["accuracy"]),
        "—" if b == 32 else num(MQ[b]["mean_abs_err"], 4), "—" if b == 32 else num(MQ[b]["max_abs_err"], 4),
        kb(MQ[b]["weight_bytes"])] for b in bits])

table("tflite", "Исходная модель в четырёх форматах TensorFlow Lite",
      ["Формат", "Файл, КБ", "Сжатый, КБ", "Точность, %", "t₅₀, мкс", "t₉₅, мкс"],
      [[l, kb(tfl[m]["file_bytes"]), kb(tfl[m]["gzip_bytes"]), pp(tfl[m]["accuracy"]),
        us(tfl[m]["lat_p50_us"]), us(tfl[m]["lat_p95_us"])] for m, l in zip(modes, lab)])

table("prune", "Обнуление малых весов: точность и размер файла",
      ["p, %", "Точность без дообуч., %", "Точность после дообуч., %", "FP32 сжатый, КБ", "INT8 сжатый, КБ", "INT8 точность, %", "INT8 t₅₀, мкс"],
      [["0", pp(base_acc), pp(base_acc), kb(f32["gzip_bytes"]), kb(fi8["gzip_bytes"]), pp(fi8["accuracy"]), us(fi8["lat_p50_us"])]] +
      [[str(p), pp(PR[p]["acc_no_finetune"]), pp(PR[p]["acc_finetune"]), kb(PR[p]["fp32"]["gzip_bytes"]),
        kb(PR[p]["int8"]["gzip_bytes"]), pp(PR[p]["int8"]["accuracy"]), us(PR[p]["int8"]["lat_p50_us"])] for p in ps])

table("svd", "Разложение матрицы полносвязного слоя 800 → 64 без дообучения",
      ["k", "Весов в слое", "Доля от исходного, %", "Доля E (2.12)", "Точность, %"],
      [[str(k), intf(SVD[k]["params_layer"]), num(100 * SVD[k]["params_layer"] / SVD[k]["params_layer_full"], 1),
        num(SVD[k]["energy"], 3), pp(SVD[k]["accuracy"])] for k in ks])

kdrows = []
for n, st in [(60000, kd60), (5000, kd5)]:
    kdrows.append([intf(n), "обычное", f"{pp(st[0])} ± {num(100 * st[1], 2)}",
                   "; ".join(pp(r["acc_plain"]) for r in st[4])])
    kdrows.append([intf(n), "по учителю", f"{pp(st[2])} ± {num(100 * st[3], 2)}",
                   "; ".join(pp(r["acc_kd"]) for r in st[4])])
table("kd", f"Точность модели-ученика ({intf(S_PARAMS)} параметров), три запуска",
      ["Обучающих примеров", "Обучение", "Точность, %", "Отдельные запуски, %"], kdrows)

sf = CH["student_fp32"]
table("chain", "Итог применения цепочки методов",
      ["Вариант", "Параметров (ненулевых)", "Файл, КБ", "Сжатый, КБ", "Точность, %", "t₅₀, мкс"],
      [["Исходная модель, FP32", intf(T["params"]), kb(f32["file_bytes"]), kb(f32["gzip_bytes"]), pp(f32["accuracy"]), us(f32["lat_p50_us"])],
       ["Исходная модель, INT8", intf(T["params"]), kb(fi8["file_bytes"]), kb(fi8["gzip_bytes"]), pp(fi8["accuracy"]), us(fi8["lat_p50_us"])],
       ["Ученик (запуск 1), FP32", intf(S_PARAMS), kb(sf["file_bytes"]), kb(sf["gzip_bytes"]), pp(sf["accuracy"]), us(sf["lat_p50_us"])],
       ["Ученик (запуск 1) + обнуление 50 % + INT8", intf(CH["student_pruned50_nonzero"]), kb(ch8["file_bytes"]), kb(ch8["gzip_bytes"]), pp(ch8["accuracy"]), us(ch8["lat_p50_us"])]])

# дополнительные опыты (run_extra.py)
exec(open(os.path.join(ROOT, "scripts", "extra_tables.py"), encoding="utf-8").read())

# ------------------------------------------------------------ сборка markdown
md = open(os.path.join(ROOT, "text", "kursovaya.md"), encoding="utf-8").read()

chapter = 0
fig_no = {}
tab_no = {}
counters = {}
out = []
for line in md.split("\n"):
    m = re.match(r"# ГЛАВА (\d+)", line)
    if m:
        chapter = int(m.group(1))
        counters[chapter] = {"fig": 0, "tab": 0}
    if line.startswith("# ") and "ГЛАВА" not in line:
        chapter = 0
    mt = re.match(r"<<TABLE:(\w+)>>", line)
    mf = re.match(r"<<FIG:(\w+)>>", line)
    if mt:
        name = mt.group(1)
        counters[chapter]["tab"] += 1
        no = f"{chapter}.{counters[chapter]['tab']}"
        tab_no[name] = no
        cap, head, rows = TABLES[name]
        out.append('::: {custom-style="TableCaption"}')
        out.append(f"Таблица {no} – {cap}")
        out.append(":::")
        out.append("")
        out.append("| " + " | ".join(head) + " |")
        al = ":---" if name == "env" else "---:"
        out.append("|" + "|".join([":---"] + [al] * (len(head) - 1)) + "|")
        for r in rows:
            out.append("| " + " | ".join(str(c) for c in r) + " |")
        out.append("")
        continue
    if mf:
        name = mf.group(1)
        counters[chapter]["fig"] += 1
        no = f"{chapter}.{counters[chapter]['fig']}"
        fig_no[name] = no
        path, cap = FIGS[name]
        width = "16cm" if name in ("web", "tflite", "pipeline") else ("13cm" if name == "arch" else "15cm")
        out.append('::: {custom-style="Figure"}')
        out.append(f"![]({path}){{width={width}}}")
        out.append(":::")
        out.append("")
        out.append('::: {custom-style="FigureCaption"}')
        out.append(f"Рисунок {no} – {cap}")
        out.append(":::")
        out.append("")
        continue
    out.append(line)
md = "\n".join(out)
# ссылки на номера таблиц и рисунков: {{tab:name}}, {{fig:name}}
md = re.sub(r"\{\{tab:(\w+)\}\}", lambda m: tab_no[m.group(1)], md)
md = re.sub(r"\{\{fig:(\w+)\}\}", lambda m: fig_no[m.group(1)], md)

V["N_FIG"] = str(len(fig_no))
V["N_TAB"] = str(len(tab_no))

# источники
refs_md = ['::: {custom-style="Reference"}']
for i, (k, t) in enumerate(REFS):
    refs_md.append(f"{i + 1}. {t}")
    refs_md.append("")
refs_md.append(":::")
md = md.replace("<<REFS>>", "\n".join(refs_md))

# приложения
src = open(os.path.join(ROOT, "scripts", "run_experiments.py"), encoding="utf-8").read()


def between(a, b):
    i = src.index(a)
    j = src.index(b, i)
    return src[i:j].rstrip()


appx_a = {
    "env": {k: env[k] for k in ["cpu", "tensorflow", "seed", "lat_runs", "threads"]},
    "teacher": {k: T[k] for k in ["params", "accuracy"]},
    "tflite_teacher.int8": {k: round(v, 4) if isinstance(v, float) else v for k, v in fi8.items()},
    "pruning[p=0.5]": {k: PR[50][k] for k in ["acc_no_finetune", "acc_finetune", "zero_share"]},
    "chain.student_pruned50_int8": {k: round(v, 4) if isinstance(v, float) else v for k, v in ch8.items()},
}
md = md.replace("<<APPX:A>>",
                "Полный файл `experiments/results.json` создаётся сценарием `run_experiments.py`. Ниже приведены ключевые записи "
                "(точность — доля верных ответов, время — в микросекундах, размер — в байтах).\n\n```json\n"
                + json.dumps(appx_a, ensure_ascii=False, indent=1) + "\n```")
md = md.replace("<<APPX:B>>",
                "Листинг Б.1 – округление весов по формулам (2.1)–(2.3):\n\n```python\n" +
                between("for bits in [32, 8, 6, 4, 3, 2]:", "teacher.set_weights(W)\n    e = np") +
                "\n```\n\nЛистинг Б.2 – маска по порогу (2.6) и сохранение нулей при дообучении (2.7):\n\n```python\n" +
                between("class KeepMask", "prune_rows = []") + "\n```")
md = md.replace("<<APPX:C>>",
                "Листинг В.1 – функция ошибки (2.14)–(2.15) при обучении модели-ученика по модели-учителю:\n\n```python\n" +
                between("T, ALPHA = 4.0, 0.5", "kd = {") + "\n```")

md = md.replace("<<APPX:D>>",
                "Сценарий `demo.py` загружает готовые файлы моделей, считает точность на 10 000 тестовых изображениях и время отклика "
                "и показывает ответы всех вариантов на одной картинке. Запуск: `python scripts/demo.py --digit 7`. "
                "Время отклика при показе отличается от таблиц главы 4: оно зависит от загрузки компьютера и числа замеров, поэтому сравнивать его можно только между строками одного вывода.\n\nЛистинг Г.1 – вывод сценария demo.py:\n\n```text\n"
                + open(os.path.join(ROOT, "experiments", "demo_output.txt"), encoding="utf-8").read().rstrip() + "\n```")
# ссылки на источники и подстановки
md = re.sub(r"\{\{c:(\w+)\}\}", lambda m: str(CITE[m.group(1)]), md)


def subst(m):
    k = m.group(1)
    if k not in V:
        raise KeyError(k)
    return V[k]


for _ in range(2):  # KD_TEXT содержит вложенные подстановки
    md = re.sub(r"\{\{c:(\w+)\}\}", lambda m: str(CITE[m.group(1)]), md)
    md = re.sub(r"\{\{(\w+)\}\}", subst, md)
assert "{{" not in md and "<<" not in md, re.findall(r"(\{\{.*?\}\}|<<.*?>>)", md)[:5]
# сортировка номеров в [a; b]
md = re.sub(r"\[(\d+(?:; \d+)+)\]", lambda m: "[" + "; ".join(sorted(m.group(1).split("; "), key=int)) + "]", md)

# неиспользованные источники
used = set(int(x) for g in re.findall(r"\[(\d+(?:; \d+)*)\]", md) for x in g.split("; "))
unused = [k for k, n in CITE.items() if n not in used]
if unused:
    print("WARNING unused refs:", unused)

EQ_NUMS = []


def _eq(m):
    EQ_NUMS.append(m.group(2))
    return "$$" + m.group(1).rstrip(", ") + "$$"


md = re.sub(r"\$\$(.*?),?\s*\\qquad \((\d+\.\d+)\)\$\$", _eq, md)
md = md.replace("п. п.", "п.\u00a0п.").replace(" %", "\u00a0%")
md_path = os.path.join(BUILD, "kursovaya_filled.md")
open(md_path, "w", encoding="utf-8").write(md)
json.dump({"V": V, "figs": fig_no, "tabs": tab_no}, open(os.path.join(BUILD, "vars.json"), "w"), ensure_ascii=False, indent=1)

# ------------------------------------------------------------ reference.docx
import docx  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402,F401
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING  # noqa: E402,F401
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

ref_path = os.path.join(BUILD, "reference.docx")
subprocess.check_call(["pandoc", "-o", ref_path, "--print-default-data-file", "reference.docx"])
ref = docx.Document(ref_path)


def set_font(style, size=14, bold=None, italic=None, color=True, name="Times New Roman"):
    f = style.font
    f.name = name
    f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color:
        f.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ["w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"]:
        rf.set(qn(a), name)
    for a in ["w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"]:
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]


def body_fmt(pf, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=LINE_SPACING):
    pf.alignment = align
    pf.first_line_indent = Cm(1.25) if indent else Cm(0)
    pf.left_indent = Cm(0)
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    if spacing == LINE_SPACING:
        pf.line_spacing = Pt(18)
        pf.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
    else:
        pf.line_spacing = spacing
    pf.widow_control = True


styles = ref.styles


def get_style(name, base="Normal"):
    try:
        return styles[name]
    except KeyError:
        st = styles.add_style(name, docx.enum.style.WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = styles[base]
        return st


for n in ["Normal", "Body Text", "First Paragraph", "Compact", "Block Text"]:
    st = get_style(n)
    set_font(st)
    body_fmt(st.paragraph_format)

h1 = styles["Heading 1"]
set_font(h1, 14, bold=True, italic=False)
body_fmt(h1.paragraph_format, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
h1.paragraph_format.space_after = Pt(18)
h1.paragraph_format.keep_with_next = True
h1.paragraph_format.page_break_before = True
h2 = styles["Heading 2"]
set_font(h2, 14, bold=True, italic=False)
body_fmt(h2.paragraph_format, indent=True, align=WD_ALIGN_PARAGRAPH.LEFT)
h2.paragraph_format.space_before = Pt(12)
h2.paragraph_format.space_after = Pt(6)
h2.paragraph_format.keep_with_next = True
for n in ["Heading 3", "Title", "Subtitle"]:
    set_font(styles[n], 14, bold=True, italic=False)

for n, al, sz in [("TableCaption", WD_ALIGN_PARAGRAPH.LEFT, 14), ("FigureCaption", WD_ALIGN_PARAGRAPH.CENTER, 14),
                  ("Figure", WD_ALIGN_PARAGRAPH.CENTER, 14)]:
    st = get_style(n)
    set_font(st, sz)
    body_fmt(st.paragraph_format, indent=False, align=al)
    st.font.italic = False
    if n == "TableCaption":
        st.paragraph_format.space_before = Pt(6)
        st.paragraph_format.keep_with_next = True
    if n == "Figure":
        st.paragraph_format.space_before = Pt(6)
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.line_spacing = 1.0
    if n == "FigureCaption":
        st.paragraph_format.space_after = Pt(6)
st = get_style("Glossary")
set_font(st)
body_fmt(st.paragraph_format, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
st = get_style("Reference")
set_font(st)
body_fmt(st.paragraph_format)
for n, ind in [("toc 1", 0), ("toc 2", 0.5)]:
    st = get_style(n)
    set_font(st)
    body_fmt(st.paragraph_format, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
    st.paragraph_format.left_indent = Cm(ind)
for n in ["Source Code"]:
    st = get_style(n)
    set_font(st, 10, name="Courier New")
    body_fmt(st.paragraph_format, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0)
for n in ["Verbatim Char"]:
    try:
        set_font(styles[n], 12, name="Courier New")
    except KeyError:
        pass
try:
    set_font(styles["Hyperlink"], 14)
except KeyError:
    pass
ref.save(ref_path)

# ------------------------------------------------------------ pandoc
raw = os.path.join(BUILD, "raw.docx")
subprocess.check_call(["pandoc", md_path, "-f", "markdown+tex_math_dollars", "-o", raw,
                       "--reference-doc", ref_path, "--resource-path", ROOT, "--syntax-highlighting=none"])

# ------------------------------------------------------------ постобработка
d = docx.Document(raw)
body = d.element.body

sec = d.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin, sec.right_margin = Cm(3.0), Cm(1.5)
sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
sec.different_first_page_header_footer = True

# номер страницы внизу по центру
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_field(par, instr, size=12):
    r = par.add_run()
    r.font.size = Pt(size)
    r.font.name = "Times New Roman"
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    t = OxmlElement("w:instrText")
    t.set(qn("xml:space"), "preserve")
    t.text = instr
    s = OxmlElement("w:fldChar")
    s.set(qn("w:fldCharType"), "separate")
    tx = OxmlElement("w:t")
    tx.text = "1"
    e = OxmlElement("w:fldChar")
    e.set(qn("w:fldCharType"), "end")
    r._r.append(b)
    r._r.append(t)
    r._r.append(s)
    r._r.append(tx)
    r._r.append(e)


add_field(fp, "PAGE", 14)

# таблицы: границы, шрифт 12, одинарный интервал, по ширине страницы
for t in d.tables:
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)
    w = tblPr.find(qn("w:tblW"))
    if w is None:
        w = OxmlElement("w:tblW")
        tblPr.append(w)
    w.set(qn("w:type"), "pct")
    w.set(qn("w:w"), "5000")
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.keep_with_next = (len(t.rows) <= 18 and ri < len(t.rows) - 1) or ri < 2
                for r in p.runs:
                    r.font.size = Pt(12)
                    r.font.name = "Times New Roman"
                    if ri == 0:
                        r.font.bold = True
                if ri == 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

# подпись таблицы 4.6 иначе остаётся внизу страницы отдельно от таблицы (проверено рендером Word)
# подписи, которые Word оставляет внизу страницы отдельно от таблицы (найдены scripts/check_orphans.sh)
BREAK_BEFORE = os.environ.get("BREAK_BEFORE", "Таблица 1.1").split(";")
for p in d.paragraphs:
    if any(b and p.text.startswith(b + " –") for b in BREAK_BEFORE):
        p.paragraph_format.page_break_before = True

# первый заголовок (перечень) — без разрыва перед ним: разрыв ставим после оглавления
paras = d.paragraphs


def make_par(text="", style=None, align=None, bold=False, size=14, caps=False, space_after=0, spacing=1.0):
    p = OxmlElement("w:p")
    para = docx.text.paragraph.Paragraph(p, d._body)
    if style:
        para.style = d.styles[style]
    pf = para.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.line_spacing = spacing
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(0)
    if align is not None:
        pf.alignment = align
    if text:
        r = para.add_run(text)
        r.bold = bold
        r.font.size = Pt(size)
        r.font.name = "Times New Roman"
        r.font.all_caps = caps
    return para


def page_break_par():
    para = make_par()
    para.add_run().add_break(WD_BREAK.PAGE)
    return para


C = WD_ALIGN_PARAGRAPH.CENTER
L = WD_ALIGN_PARAGRAPH.LEFT
title = [
    make_par("МИНИСТЕРСТВО ОБРАЗОВАНИЯ РЕСПУБЛИКИ БЕЛАРУСЬ", align=C),
    make_par("БЕЛОРУССКИЙ ГОСУДАРСТВЕННЫЙ УНИВЕРСИТЕТ", align=C),
    make_par("ФАКУЛЬТЕТ ПРИКЛАДНОЙ МАТЕМАТИКИ И ИНФОРМАТИКИ", align=C),
    make_par("Кафедра технологий программирования", align=C),
]
for _ in range(8):
    title.append(make_par())
title.append(make_par("МЕТОДЫ И СРЕДСТВА МОДИФИКАЦИИ НЕЙРОННЫХ СЕТЕЙ В СИСТЕМАХ С ОГРАНИЧЕННЫМИ АППАРАТНЫМИ РЕСУРСАМИ",
                      align=C, bold=True, size=16, spacing=1.15, space_after=12))
title.append(make_par("Курсовая работа", align=C))
for _ in range(5):
    title.append(make_par())
right = [("Буйневича Андрея Александровича", False), ("студента 4 курса, 12 группы,", False),
         ("специальность «Прикладная информатика»", False), ("", False),
         ("Научный руководитель:", False), ("кандидат физико-математических наук,", False),
         ("доцент К. А. Зубович", False)]
for txt, b in right:
    p = make_par(txt, align=L, bold=b)
    p.paragraph_format.left_indent = Cm(7.0)
    title.append(p)
for _ in range(11):
    title.append(make_par())
title.append(make_par("Минск, 2026", align=C))
title.append(page_break_par())

# оглавление
toc_head = make_par("ОГЛАВЛЕНИЕ", align=C, bold=True, space_after=18)
toc = make_par()
toc.paragraph_format.line_spacing = 1.0
r = toc.add_run()
for tag, val in [("begin", None), ("instr", 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None),
                 ("text", "Оглавление обновится при открытии (F9)."), ("end", None)]:
    if tag == "instr":
        el = OxmlElement("w:instrText")
        el.set(qn("xml:space"), "preserve")
        el.text = val
    elif tag == "text":
        el = OxmlElement("w:t")
        el.text = val
    else:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), tag)
    r._r.append(el)

first = body[0]
for el in title + [toc_head, toc]:
    first.addprevious(el._p)

# «Листинг», «Полный файл» в приложениях — без отступа
for p in d.paragraphs:
    if p.text.startswith("Листинг"):
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True

# обновлять поля при открытии
settings = d.settings.element
uf = OxmlElement("w:updateFields")
uf.set(qn("w:val"), "true")
settings.append(uf)

# формулы: формула по центру, номер у правого края (табуляция)
from docx.enum.text import WD_TAB_ALIGNMENT  # noqa: E402
eq_i = 0
all_p = d.paragraphs
for pi, p in enumerate(all_p):
    omp = p._p.find(qn("m:oMathPara"))
    if omp is None:
        continue
    om = omp.find(qn("m:oMath"))
    num_txt = EQ_NUMS[eq_i] if eq_i < len(EQ_NUMS) else ""
    eq_i += 1
    # формула — таблица без рамок: [пусто | формула по центру | номер у правого края]
    tbl = d.add_table(rows=1, cols=3)
    tbl.autofit = False
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Cm(2.0), Cm(12.5), Cm(2.0)]
    grid = tbl._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w.twips)))
    tblPr = tbl._tbl.tblPr
    for ch in list(tblPr):
        tblPr.remove(ch)
    # порядок элементов по схеме OOXML: tblW, jc, tblBorders, tblLayout, tblLook
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(w.twips for w in widths)))); tw.set(qn("w:type"), "dxa")
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center")
    bd = OxmlElement("w:tblBorders")
    for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "nil"); bd.append(e)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed")
    look = OxmlElement("w:tblLook"); look.set(qn("w:val"), "0000")
    for el in (tw, jc, bd, lay, look):
        tblPr.append(el)
    for ci, (cell, w) in enumerate(zip(tbl.rows[0].cells, widths)):
        cell.width = w
        cell.vertical_alignment = docx.enum.table.WD_CELL_VERTICAL_ALIGNMENT.CENTER
        tcPr = cell._tc.get_or_add_tcPr()
        tcb = OxmlElement("w:tcBorders")
        for side in ["top", "left", "bottom", "right"]:
            e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "nil"); tcb.append(e)
        vA = tcPr.find(qn("w:vAlign"))
        if vA is not None:
            vA.addprevious(tcb)
        else:
            tcPr.append(tcb)
        cp = cell.paragraphs[0]
        cpf = cp.paragraph_format
        cpf.first_line_indent = Cm(0)
        cpf.left_indent = Cm(0)
        cpf.space_before = Pt(6)
        cpf.space_after = Pt(6)
        cpf.line_spacing = 1.0
        cpf.alignment = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT][ci]
        if ci == 1:
            cp._p.append(om)
        if ci == 2:
            r = cp.add_run("(" + num_txt + ")")
            r.font.size = Pt(14)
            r.font.name = "Times New Roman"
    p._p.addprevious(tbl._tbl)
    p._p.getparent().remove(p._p)
    # продолжение предложения после формулы — без абзацного отступа
    if pi + 1 < len(all_p):
        nxt = all_p[pi + 1]
        t = nxt.text.strip()
        if t and (t[0].islower() or t[:2] in ("а ", "и ") or t.startswith("где")):
            nxt.paragraph_format.first_line_indent = Cm(0)
assert eq_i == len(EQ_NUMS), (eq_i, len(EQ_NUMS))

# шрифт по умолчанию документа — Times New Roman (иначе Word берёт тему: Aptos/Calibri)
rpr_def = d.styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr"))
rf = rpr_def.find(qn("w:rFonts"))
for a in list(rf.attrib):
    del rf.attrib[a]
for a in ["w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"]:
    rf.set(qn(a), "Times New Roman")
sz = rpr_def.find(qn("w:sz")); sz.set(qn("w:val"), "28")
szc = rpr_def.find(qn("w:szCs")); szc.set(qn("w:val"), "28")

# стили оглавления: по левому краю, без абзацного отступа, номер страницы у правого края с точками
from lxml import etree  # noqa: E402
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
stroot = d.styles.element
for sid in ["TOC1", "TOC2"]:
    for old in stroot.findall(qn("w:style")):
        if old.get(qn("w:styleId")) == sid:
            stroot.remove(old)
for sid, name, left in [("TOC1", "toc 1", 0), ("TOC2", "toc 2", 397)]:
    xml = (f'<w:style xmlns:w="{W}" w:type="paragraph" w:styleId="{sid}"><w:name w:val="{name}"/>'
           f'<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/><w:unhideWhenUsed/>'
           f'<w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9345"/></w:tabs>'
           f'<w:spacing w:before="0" w:after="0" w:line="360" w:lineRule="auto"/>'
           f'<w:ind w:left="{left}" w:right="567" w:firstLine="0"/><w:jc w:val="left"/></w:pPr>'
           f'<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
           f'<w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>')
    stroot.append(etree.fromstring(xml))

out_path = os.path.join(BUILD, args.out)
d.save(out_path)
print("saved", out_path, "figs", V["N_FIG"], "tabs", V["N_TAB"], "refs", V["N_SRC"])
