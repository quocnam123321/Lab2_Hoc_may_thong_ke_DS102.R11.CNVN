from pathlib import Path
from urllib.request import urlopen
import gzip

import numpy as np


def main():
    raw = Path('data/raw')
    raw.mkdir(parents=True, exist_ok=True)
    url = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
    files = ['train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
             't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz']

    for name in files:
        path = raw / name
        if not path.exists():
            with urlopen(url + name, timeout=60) as response:
                path.write_bytes(response.read())

    with gzip.open(raw / files[0], 'rb') as f:
        X_train = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(60000, 784)
    with gzip.open(raw / files[1], 'rb') as f:
        y_train = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    with gzip.open(raw / files[2], 'rb') as f:
        X_test = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(10000, 784)
    with gzip.open(raw / files[3], 'rb') as f:
        y_test = np.frombuffer(f.read(), dtype=np.uint8, offset=8)

    np.savez_compressed('data/mnist.npz', X_train=X_train, y_train=y_train,
                        X_test=X_test, y_test=y_test)


if __name__ == '__main__':
    main()
