"""Графики для слайдов: те же данные, что в курсовой (results.json, results_extra.json),
но Arial и крупный шрифт под размер картинки на слайде (4,85 × 3,3 дюйма).
Выход: figs_slides/*.png. Запуск: uv run -q --with matplotlib --with numpy python scripts/slide_charts.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figs_slides")
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(ROOT, "experiments", "results.json"), encoding="utf-8"))
RX = json.load(open(os.path.join(ROOT, "experiments", "results_extra.json"), encoding="utf-8"))

plt.rcParams.update({"font.family": "Arial", "font.size": 12, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 250, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11})
C1, C2, C3 = "#1f4e9a", "#c0504d", "#7f7f7f"
SIZE = (4.85, 3.3)


def num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name + ".png"))
    plt.close()


MQ = {r["bits"]: r for r in R["manual_quant"]}
PR = {round(r["p"] * 100): r for r in R["pruning"]}
SVD = {r["k"]: r for r in R["svd"]["rows"]}
base = R["teacher"]["accuracy"]

# квантование: точность от числа бит
bits = [32, 8, 6, 4, 3, 2]
fig, ax = plt.subplots(figsize=SIZE)
ys = [100 * MQ[b]["accuracy"] for b in bits]
ax.plot(range(len(bits)), ys, "o-", color=C1, lw=2.5, ms=7)
for i, y in enumerate(ys):
    if i in (0, 3, 4, 5):
        ax.annotate(num(y), (i, y), textcoords="offset points", xytext=(0, 9) if y > 50 else (-12, 6),
                    ha="center" if y > 50 else "right", fontsize=12, color=C1)
ax.set_xticks(range(len(bits)))
ax.set_xticklabels([str(b) for b in bits])
ax.set_xlabel("число бит на вес b")
ax.set_ylabel("точность, %")
ax.set_ylim(0, 112)
save("quant")

# прунинг
ps = sorted(PR)
fig, ax = plt.subplots(figsize=SIZE)
ax.plot([0] + ps, [100 * base] + [100 * PR[p]["acc_no_finetune"] for p in ps], "o--", color=C3, lw=2,
        label="без дообучения")
ax.plot([0] + ps, [100 * base] + [100 * PR[p]["acc_finetune"] for p in ps], "o-", color=C1, lw=2.5,
        label="после 1 эпохи дообучения")
ax.set_xlabel("доля обнулённых весов p, %")
ax.set_ylabel("точность, %")
ax.legend(loc="lower left")
save("prune")

# удаление каналов
ST = RX["structured"]
stb = ST["base"]
fig, ax = plt.subplots(figsize=SIZE)
labs = ["100 %"] + [f"{int(r['keep'] * 100)} %" for r in ST["rows"]]
lat = [stb["int8"]["lat_p50_us"]] + [r["int8"]["lat_p50_us"] for r in ST["rows"]]
accs = [100 * stb["int8"]["accuracy"]] + [100 * r["int8"]["accuracy"] for r in ST["rows"]]
bars = ax.bar(labs, lat, color=C1, width=0.55, alpha=0.9)
for b_, v in zip(bars, lat):
    ax.text(b_.get_x() + b_.get_width() / 2, v / 2, num(v, 1), ha="center", va="center", fontsize=12,
            color="white", fontweight="bold")
ax.set_ylabel("время вывода, мкс")
ax.set_xlabel("доля оставленных каналов")
ax.set_ylim(0, max(lat) * 1.3)
for b_, v in zip(bars, accs):
    ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + max(lat) * 0.03, num(v) + " %", ha="center",
            va="bottom", fontsize=12, color=C2, fontweight="bold")
ax.text(0.99, 0.99, "столбцы — время вывода INT8,\nподписи сверху — точность", transform=ax.transAxes,
        ha="right", va="top", fontsize=10, color=C3)
save("struct")

# низкоранговое разложение
ks = sorted(SVD, reverse=True)
fig, ax = plt.subplots(figsize=SIZE)
ax.plot(range(len(ks)), [100 * SVD[k]["accuracy"] for k in ks], "o-", color=C1, lw=2.5, ms=7,
        label="точность, %")
ax.plot(range(len(ks)), [100 * SVD[k]["energy"] for k in ks], "s--", color=C2, lw=2, label="доля $E_k$, %")
ax.set_xticks(range(len(ks)))
ax.set_xticklabels([str(k) for k in ks])
ax.set_xlabel("число слагаемых k")
ax.set_ylabel("%")
ax.legend(loc="lower left")
save("svd")

# CIFAR-10 vs MNIST
CF = RX["cifar"]
c_acc = CF["teacher"]["accuracy"]
bl = [8, 6, 4, 3, 2]
mn = [100 * (MQ[b]["accuracy"] - MQ[32]["accuracy"]) for b in bl]
cf = [100 * (CF["quant"][str(b)] - c_acc) for b in bl]
fig, ax = plt.subplots(figsize=SIZE)
xs = list(range(len(bl)))
ax.plot(xs, mn, "o-", color=C1, lw=2.5, ms=7, label="MNIST")
ax.plot(xs, cf, "s--", color=C2, lw=2.5, ms=7, label="CIFAR-10")
ax.set_xticks(xs)
ax.set_xticklabels([str(b) for b in bl])
ax.set_xlabel("число бит на вес b")
ax.set_ylabel("изменение точности, п. п.")
ax.set_ylim(-17, 2)
ax.axhline(0, color=C3, lw=1)
ax.annotate(num(cf[2]), (2, cf[2]), textcoords="offset points", xytext=(-10, -2), ha="right", va="center", color=C2, fontsize=12)
ax.annotate(num(cf[3]), (3, cf[3]), textcoords="offset points", xytext=(-10, 0), ha="right", va="center", color=C2, fontsize=12)
ax.annotate(num(mn[3]), (3, mn[3]), textcoords="offset points", xytext=(0, 9), ha="center", color=C1, fontsize=12)
ax.text(0.1, -6.0, "2 бита: обе модели\nна уровне угадывания\n(точки ниже шкалы)", ha="left", va="top", fontsize=11, color=C3)
ax.legend(loc="lower left")
save("cifar_quant")
print("ok", sorted(os.listdir(OUT)))
