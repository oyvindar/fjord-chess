"""Små kjørbare NumPy-forsøk fra de første oppgavene."""

import numpy as np


def conv2d_multi(x, k, b, stride=1, padding=0):
    c, h, w = x.shape
    f, cc, kh, kw = k.shape
    assert c == cc and b.shape == (f,)
    x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))
    z = np.empty(
        (f, 1 + (h + 2 * padding - kh) // stride, 1 + (w + 2 * padding - kw) // stride)
    )
    for i in range(z.shape[1]):
        for j in range(z.shape[2]):
            r, s = i * stride, j * stride
            z[:, i, j] = (k * x[:, r : r + kh, s : s + kw]).sum(axis=(1, 2, 3)) + b
    return z


def tap_grad(x, y, w1, b1, w2, b2, c=10):
    h = np.tanh(x @ w1 + b1)
    a = np.tanh((h @ w2 + b2) / c)
    dz2 = 2 * (a - y) * (1 - a * a) / (len(x) * c)
    dz1 = (dz2 @ w2.T) * (1 - h * h)
    return np.mean((a - y) ** 2), [
        x.T @ dz1,
        dz1.sum(0, keepdims=True),
        h.T @ dz2,
        dz2.sum(0, keepdims=True),
    ]


def gradienttest(x, y, param, h=1e-5):
    _, grads = tap_grad(x, y, *param)
    for p, g in zip(param, grads):
        tall = np.zeros_like(p)
        for idx in np.ndindex(p.shape):
            v = p[idx]
            try:
                p[idx] = v + h
                pluss = tap_grad(x, y, *param)[0]
                p[idx] = v - h
                minus = tap_grad(x, y, *param)[0]
            finally:
                p[idx] = v
            tall[idx] = (pluss - minus) / (2 * h)
        np.testing.assert_allclose(tall, g, rtol=1e-4, atol=1e-9)


def bootstrap(d, b=10000):
    # Ett observert avvik per parti, eller ett resultat per åpningspar.
    rng = np.random.default_rng(42)
    means = [rng.choice(d, len(d)).mean() for _ in range(b)]
    return np.percentile(means, [2.5, 97.5])


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    x = rng.integers(-2, 3, (1000, 5)).astype(float)
    y = np.tanh(x @ np.array([[1, 3, 3, 5, 9]]).T / 10)
    w = np.zeros((5, 1))
    for _ in range(5000):
        a = np.tanh(x @ w / 10)
        w -= 0.5 * x.T @ (2 * (a - y) * (1 - a * a) / (10 * len(x)))
    print("Gradient descent", w.ravel())
    print(
        "Minste kvadrater",
        np.linalg.lstsq(x, 10 * np.arctanh(y), rcond=None)[0].ravel(),
    )
    p = [
        rng.normal(0, 0.1, (5, 8)),
        np.zeros((1, 8)),
        rng.normal(0, 0.1, (8, 1)),
        np.zeros((1, 1)),
    ]
    gradienttest(x[:100], y[:100], p)
    for _ in range(1000):
        loss, grad = tap_grad(x, y, *p)
        for a, g in zip(p, grad):
            a -= 0.5 * g
    print("Skjult lag, MSE", loss)
    x = np.zeros((18, 8, 8))
    x[1, 4, 4] = x[11, 2, 3] = x[10, 2, 5] = 1
    k = np.zeros((1, 18, 5, 5))
    k[0, 1, 2, 2] = k[0, 11, 0, 1] = k[0, 10, 0, 3] = 1
    kart = np.maximum(0, conv2d_multi(x, k, np.array([-2]), padding=2))
    assert kart.sum() == kart[0, 4, 4] == 1
    print("Springergaffel på e4 funnet")
