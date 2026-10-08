import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from edge_mvp.data import load_mnist

def _tflite_infer(interpreter, x):
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    x_in = x
    if inp["dtype"] == np.int8:
        scale, zp = inp["quantization"]
        if scale == 0:
            raise ValueError("Bad quantization params: scale=0")
        x_in = (x / scale + zp).round().clip(-128, 127).astype(np.int8)

    interpreter.set_tensor(inp["index"], x_in)
    interpreter.invoke()
    y = interpreter.get_tensor(out["index"])

    if out["dtype"] == np.int8:
        scale, zp = out["quantization"]
        y = (y.astype(np.float32) - zp) * scale

    return y

def benchmark_one(model_path, x_val, y_val, warmup=30, runs=300, threads=1):
    interpreter = tf.lite.Interpreter(model_path=model_path, num_threads=threads)
    interpreter.allocate_tensors()

    # warmup
    for i in range(min(warmup, len(x_val))):
        _ = _tflite_infer(interpreter, x_val[i:i+1])

    times = []
    correct = 0
    n = min(runs, len(x_val))

    for i in range(n):
        x = x_val[i:i+1]
        y_true = int(y_val[i])

        t0 = time.perf_counter()
        y = _tflite_infer(interpreter, x)
        dt = (time.perf_counter() - t0) * 1000.0
        times.append(dt)

        y_pred = int(np.argmax(y, axis=-1)[0])
        correct += (y_pred == y_true)

    times = np.array(times, dtype=np.float64)
    accuracy = correct / n

    return {
        "model_path": model_path,
        "size_mb": os.path.getsize(model_path) / (1024 * 1024),
        "threads": threads,
        "warmup": warmup,
        "runs": n,
        "latency_mean_ms": float(times.mean()),
        "latency_p50_ms": float(np.percentile(times, 50)),
        "latency_p95_ms": float(np.percentile(times, 95)),
        "accuracy": float(accuracy),
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", required=True, help="CSV output path")
    p.add_argument("--json", required=True, help="JSON output path")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--runs", type=int, default=300)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--limit-val", type=int, default=3000)
    args = p.parse_args()

    _, (x_val, y_val) = load_mnist(limit_train=0, limit_val=args.limit_val)

    rows = []
    for m in args.models:
        print(f"Benchmarking: {m}")
        rows.append(benchmark_one(m, x_val, y_val,
                                  warmup=args.warmup,
                                  runs=args.runs,
                                  threads=args.threads))

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"Saved CSV: {args.out}")
    print(f"Saved JSON: {args.json}")

if __name__ == "__main__":
    main()
