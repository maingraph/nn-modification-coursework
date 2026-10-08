import argparse
import tensorflow as tf
from edge_mvp.data import load_mnist, representative_dataset

def convert_fp32(model):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    return converter.convert()

def convert_dynamic_range(model):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    return converter.convert()

def convert_fp16(model):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    return converter.convert()

def convert_int8(model, rep_samples=200):
    (x_train, _), _ = load_mnist(limit_train=rep_samples, limit_val=0)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset(x_train, n=rep_samples)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

    # для полного int8 обычно задают int8 вход/выход;
    # MNIST модель это выдерживает, но если будет ошибка — можно снять эти две строки.
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    return converter.convert()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path", required=True, help="Input Keras model path (.keras)")
    p.add_argument("--out", dest="out_path", required=True, help="Output .tflite path")
    p.add_argument("--mode", choices=["fp32", "dynamic", "fp16", "int8"], required=True)
    p.add_argument("--rep-samples", type=int, default=200)
    args = p.parse_args()

    model = tf.keras.models.load_model(args.in_path)

    if args.mode == "fp32":
        tflite_model = convert_fp32(model)
    elif args.mode == "dynamic":
        tflite_model = convert_dynamic_range(model)
    elif args.mode == "fp16":
        tflite_model = convert_fp16(model)
    elif args.mode == "int8":
        tflite_model = convert_int8(model, rep_samples=args.rep_samples)
    else:
        raise ValueError("Unknown mode")

    with open(args.out_path, "wb") as f:
        f.write(tflite_model)

    print(f"Saved TFLite model: {args.out_path} (mode={args.mode})")

if __name__ == "__main__":
    main()
