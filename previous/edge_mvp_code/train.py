import argparse
import tensorflow as tf
from edge_mvp.data import load_mnist

def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPool2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Path to output Keras model (.keras)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--limit-train", type=int, default=20000)
    p.add_argument("--limit-val", type=int, default=5000)
    args = p.parse_args()

    (x_train, y_train), (x_val, y_val) = load_mnist(args.limit_train, args.limit_val)

    model = build_model()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    model.fit(x_train, y_train,
              validation_data=(x_val, y_val),
              epochs=args.epochs,
              batch_size=128,
              verbose=2)

    model.save(args.out)
    print(f"Saved baseline model to: {args.out}")

if __name__ == "__main__":
    main()
