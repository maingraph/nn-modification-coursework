"""Доп. показатель для п. 4.2: доля весов, округляемых в ноль при b бит (по сохранённой сети-учителю)."""
import json, os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "experiments", "results.json")
R = json.load(open(p, encoding="utf-8"))
m = tf.keras.models.load_model(os.path.join(ROOT, "experiments", "models", "teacher.keras"))
ws = [w for w in m.get_weights() if w.ndim > 1]
out = {}
for b in [8, 6, 4, 3, 2]:
    qmax = 2 ** (b - 1) - 1
    z = sum(int((np.round(w / (np.abs(w).max() / qmax)) == 0).sum()) for w in ws)
    out[str(b)] = z / sum(w.size for w in ws)
R["zero_share_after_rounding"] = out
json.dump(R, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(out)
