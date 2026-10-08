import numpy as np
import tensorflow as tf

def load_mnist(limit_train=None, limit_val=None):
    (x_train, y_train), (x_val, y_val) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype(np.float32) / 255.0
    x_val = x_val.astype(np.float32) / 255.0

    x_train = np.expand_dims(x_train, -1)
    x_val = np.expand_dims(x_val, -1)

    if limit_train is not None:
        x_train = x_train[:limit_train]
        y_train = y_train[:limit_train]

    if limit_val is not None:
        x_val = x_val[:limit_val]
        y_val = y_val[:limit_val]

    return (x_train, y_train), (x_val, y_val)

def representative_dataset(x_samples, n=200):
    n = min(n, len(x_samples))
    for i in range(n):
        yield [x_samples[i:i+1]]
