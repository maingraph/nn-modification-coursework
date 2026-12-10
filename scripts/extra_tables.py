# Таблицы, рисунки и подстановки по дополнительным опытам (experiments/results_extra.json).
# Выполняется внутри build_doc.py (exec), использует его функции num/pp/kb/us/intf/table/savefig/V.
RX = json.load(open(os.path.join(ROOT, "experiments", "results_extra.json"), encoding="utf-8"))

# ---------- пять запусков
SS = RX["seeds_summary"]
SEEDS_N = len(RX["seeds"])


def ms(k, d=2):
    return f"{num(100 * SS[k]['mean'], d)} ± {num(100 * SS[k]['std'], d)}"


def mm(k):
    return f"{num(100 * SS[k]['min'], 2)}–{num(100 * SS[k]['max'], 2)}"


s42 = [r for r in RX["seeds"] if r["seed"] == 42][0]
seed_rows = [("Исходная модель", "teacher"), ("Округление, 8 бит", "quant8"), ("Округление, 4 бита", "quant4"),
             ("Округление, 3 бита", "quant3"), ("Округление, 2 бита", "quant2"), ("TFLite INT8", "int8_tflite"),
             ("Обнуление 50 % + дообучение", "prune50_ft"), ("Обнуление 70 % + дообучение", "prune70_ft"),
             ("Обнуление 90 % + дообучение", "prune90_ft"), ("Разложение, k = 32", "svd32"),
             ("Разложение, k = 16", "svd16"), ("Разложение, k = 8", "svd8")]
table("seeds", f"Точность при {SEEDS_N} запусках обучения исходной модели, %",
      ["Вариант", "Запуск 42", "Среднее ± СКО", "Наименьшая–наибольшая"],
      [[lab, pp(s42[k]), ms(k), mm(k)] for lab, k in seed_rows])
V["SEEDS_N"] = str(SEEDS_N)
for k in SS:
    V["SS_" + k.upper()] = ms(k)
    V["SSMIN_" + k.upper()] = num(100 * SS[k]["min"], 2) + " %"
    V["SSMAX_" + k.upper()] = num(100 * SS[k]["max"], 2) + " %"
    V["SSSTD_" + k.upper()] = num(100 * SS[k]["std"], 2)

# ---------- удаление каналов
ST = RX["structured"]
stb = ST["base"]
st_rows = [["100 % (16 / 32 / 64)", intf(stb["mults"]), "—", pp(stb["int8"]["accuracy"]), "—",
            kb(stb["int8"]["file_bytes"]), us(stb["int8"]["lat_p50_us"])]]
for r in ST["rows"]:
    c = r["channels"]
    st_rows.append([f"{int(r['keep'] * 100)} % ({c[0]} / {c[1]} / {c[2]})", intf(r["mults"]),
                    pp(r["acc_no_ft"]), pp(r["int8"]["accuracy"]), num(100 * np.mean(r["scratch_acc"]), 2),
                    kb(r["int8"]["file_bytes"]), us(r["int8"]["lat_p50_us"])])
table("struct", "Удаление целых каналов и нейронов (2 эпохи дообучения, формат INT8)",
      ["Оставлено (каналы / нейроны)", "Умножения", "Без дообуч., %", "INT8, %", "С нуля, %", "Файл, КБ", "t₅₀, мкс"], st_rows)
for r in ST["rows"]:
    t = str(int(r["keep"] * 100))
    V[f"ST{t}_ACC"] = pp(r["int8"]["accuracy"]) + " %"
    V[f"ST{t}_ACCFT"] = pp(r["acc_ft2"]) + " %"
    V[f"ST{t}_NOFT"] = pp(r["acc_no_ft"]) + " %"
    V[f"ST{t}_US"] = us(r["int8"]["lat_p50_us"])
    V[f"ST{t}_KB"] = kb(r["int8"]["file_bytes"])
    V[f"ST{t}_SPEED"] = num(stb["int8"]["lat_p50_us"] / r["int8"]["lat_p50_us"], 1)
    V[f"ST{t}_MULTR"] = num(stb["mults"] / r["mults"], 1)
    V[f"ST{t}_SCR"] = num(100 * np.mean(r["scratch_acc"]), 2) + " %"
    V[f"ST{t}_LOSS"] = num(100 * (stb["int8"]["accuracy"] - r["int8"]["accuracy"]), 2)
V["STB_US"] = us(stb["int8"]["lat_p50_us"])
V["STB_ACC"] = pp(stb["int8"]["accuracy"]) + " %"

fig, ax = plt.subplots(figsize=(7.5, 3.6))
labs = ["100 %"] + [f"{int(r['keep'] * 100)} %" for r in ST["rows"]]
lat = [stb["int8"]["lat_p50_us"]] + [r["int8"]["lat_p50_us"] for r in ST["rows"]]
accs = [100 * stb["int8"]["accuracy"]] + [100 * r["int8"]["accuracy"] for r in ST["rows"]]
bars = ax.bar(labs, lat, color=C1, width=0.55)
for b_, v in zip(bars, lat):
    ax.text(b_.get_x() + b_.get_width() / 2, v, num(v, 1), ha="center", va="bottom", fontsize=11)
ax.set_ylabel("время отклика INT8 (медиана), мкс")
ax.set_xlabel("доля оставленных каналов и нейронов")
ax2 = ax.twinx()
ax2.plot(labs, accs, "o-", color=C2, lw=2)
for x_, v in zip(labs, accs):
    ax2.annotate(num(v, 2), (x_, v), textcoords="offset points", xytext=(0, 9), ha="center", color=C2, fontsize=11,
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
ax2.set_ylabel("точность, %", color=C2)
ax2.set_ylim(min(accs) - 3, 100.5)
ax2.grid(False)
savefig("struct", "Время отклика (столбцы) и точность (линия) после удаления каналов и дообучения, формат INT8")

# ---------- разложение + дообучение
SF = RX["svd_finetune"]
SVDD = {r["k"]: r for r in RX["svd_finetune"]}
table("svdft", "Разложение слоя 800 → 64 в виде двух слоёв: до и после одной эпохи дообучения",
      ["k", "Параметры модели", "Умножения", "Точность без дообуч., %", "После дообуч., %", "INT8 файл, КБ", "INT8 t₅₀, мкс"],
      [[str(r["k"]), intf(r["params"]), intf(r["mults"]), pp(r["acc_no_ft"]), pp(r["acc_ft1"]),
        kb(r["int8"]["file_bytes"]), us(r["int8"]["lat_p50_us"])] for r in SF])
for r in SF:
    V[f"SVF{r['k']}_NOFT"] = pp(r["acc_no_ft"]) + " %"
    V[f"SVF{r['k']}_FT"] = pp(r["acc_ft1"]) + " %"
    V[f"SVF{r['k']}_KB"] = kb(r["int8"]["file_bytes"])
    V[f"SVF{r['k']}_US"] = us(r["int8"]["lat_p50_us"])
    V[f"SVF{r['k']}_P"] = intf(r["params"])

# ---------- обучение с учётом округления
QA = RX["qat"]
table("qat", "Простое округление и обучение с учётом округления (2 эпохи)",
      ["b, бит", "Простое округление, %", "Обучение с учётом округления, %", "Разница, п. п."],
      [[str(r["bits"]), pp(r["acc_ptq"]), pp(r["acc_qat"]),
        ("+" if r["acc_qat"] >= r["acc_ptq"] else "") + num(100 * (r["acc_qat"] - r["acc_ptq"]), 2)] for r in QA])
for r in QA:
    V[f"QAT{r['bits']}"] = pp(r["acc_qat"]) + " %"
    V[f"PTQ{r['bits']}"] = pp(r["acc_ptq"]) + " %"

# ---------- CIFAR-10
CF = RX["cifar"]
cft = CF["teacher"]
c_acc = cft["accuracy"]
c_rows = [["Исходная модель, FP32", pp(c_acc), "—", kb(CF["fp32"]["file_bytes"]), us(CF["fp32"]["lat_p50_us"])],
          ["TFLite INT8", pp(CF["int8"]["accuracy"]), num(100 * (CF["int8"]["accuracy"] - c_acc), 2),
           kb(CF["int8"]["file_bytes"]), us(CF["int8"]["lat_p50_us"])]]
for b in ["8", "6", "4", "3", "2"]:
    c_rows.append([f"Округление, {b} бит" + ("а" if b in ("3", "4", "2") else ""), pp(CF["quant"][b]),
                   num(100 * (CF["quant"][b] - c_acc), 2), "—", "—"])
for p in ["50", "70", "90"]:
    c_rows.append([f"Обнуление {p} % + дообуч., INT8", pp(CF["prune"][p]["int8"]["accuracy"]),
                   num(100 * (CF["prune"][p]["int8"]["accuracy"] - c_acc), 2),
                   kb(CF["prune"][p]["int8"]["gzip_bytes"]) + " (сжат.)", "—"])
for k in ["32", "16", "8"]:
    c_rows.append([f"Разложение, k = {k}", pp(CF["svd"][k]), num(100 * (CF["svd"][k] - c_acc), 2), "—", "—"])
cs = CF["structured50"]
c_rows.append(["Каналы 50 % + 2 эпохи, INT8", pp(cs["int8"]["accuracy"]), num(100 * (cs["int8"]["accuracy"] - c_acc), 2),
               kb(cs["int8"]["file_bytes"]), us(cs["int8"]["lat_p50_us"])])
c_rows = [[r[0], r[1], (("+" + r[2]) if r[2] not in ("—",) and not r[2].startswith("−") else r[2]), r[3], r[4]] for r in c_rows]
table("cifar", "Повтор основных опытов на CIFAR-10",
      ["Вариант", "Точность, %", "Изменение, п. п.", "Файл, КБ", "t₅₀, мкс"], c_rows)
V["C_ACC"] = pp(c_acc) + " %"
V["C_SEEDS"] = "; ".join(pp(a) for a in [c_acc] + CF["teacher_other_seeds"])
V["C_PARAMS"] = intf(cft["params"])
V["C_MULTS"] = intf(cft["mults"])
V["C_TRAIN"] = num(cft["train_sec"], 0)
V["C_F32KB"] = kb(CF["fp32"]["file_bytes"])
V["C_I8KB"] = kb(CF["int8"]["file_bytes"])
V["C_F32US"] = us(CF["fp32"]["lat_p50_us"])
V["C_I8US"] = us(CF["int8"]["lat_p50_us"])
V["C_I8ACC"] = pp(CF["int8"]["accuracy"]) + " %"
V["C_I8SPEED"] = num(CF["fp32"]["lat_p50_us"] / CF["int8"]["lat_p50_us"], 1)
V["C_I8RATIO"] = num(CF["fp32"]["file_bytes"] / CF["int8"]["file_bytes"], 1)
for b in ["8", "6", "4", "3", "2"]:
    V[f"C_Q{b}"] = pp(CF["quant"][b]) + " %"
for p in ["50", "70", "90"]:
    V[f"C_P{p}"] = pp(CF["prune"][p]["int8"]["accuracy"]) + " %"
    V[f"C_P{p}NOFT"] = pp(CF["prune"][p]["no_ft"]) + " %"
for k in ["64", "32", "16", "8"]:
    V[f"C_S{k}"] = pp(CF["svd"][k]) + " %"
V["C_ST_ACC"] = pp(cs["int8"]["accuracy"]) + " %"
V["C_ST_US"] = us(cs["int8"]["lat_p50_us"])
V["C_ST_SPEED"] = num(CF["int8"]["lat_p50_us"] / cs["int8"]["lat_p50_us"], 1)
V["C_ST_NOFT"] = pp(cs["acc_no_ft"]) + " %"

# рисунок: потеря точности от числа бит на двух наборах
fig, ax = plt.subplots(figsize=(7.5, 3.6))
bl = [8, 6, 4, 3, 2]
mn = [100 * (MQ[b]["accuracy"] - MQ[32]["accuracy"]) for b in bl]
cf = [100 * (CF["quant"][str(b)] - c_acc) for b in bl]
xs_ = range(len(bl))
ax.plot(xs_, mn, "o-", color=C1, lw=2, label="MNIST")
ax.plot(xs_, cf, "s--", color=C2, lw=2, label="CIFAR-10")
ax.set_xticks(list(xs_))
ax.set_xticklabels([str(b) for b in bl])
ax.set_xlabel("число бит на вес b")
ax.set_ylabel("изменение точности, п. п.")
ax.set_ylim(-17, 1)
ax.axhline(0, color=C3, lw=1)
for x_, v in zip(xs_, mn):
    if v > -17:
        ax.annotate(num(v, 2), (x_, v), textcoords="offset points", xytext=(0, 7), ha="center", color=C1, fontsize=10)
for x_, v in zip(xs_, cf):
    if v > -17:
        ax.annotate(num(v, 2), (x_, v), textcoords="offset points", xytext=(0, -15), ha="center", color=C2, fontsize=10)
ax.text(len(bl) - 1.1, -16.3, "при 2 битах точность обеих\nмоделей на уровне угадывания", ha="right", fontsize=10, color=C3)
ax.legend(loc="lower left")
savefig("cifar_quant", "Изменение точности при простом округлении весов на MNIST и CIFAR-10")
