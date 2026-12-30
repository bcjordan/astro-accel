from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike

from ._common import Backend, Values, array_module, asarray, kernel, measure, real


def _bank(widths: np.ndarray) -> Iterator[list[tuple[int, int, float, float]]]:
    # Nested boxes. Variance increments include covariance with all enclosing boxes.
    for width in widths:
        for left, right, den, h in [
            (1, 1, 6, [1.0, 0.0, 0.0]),
            (1, 1, 6, [0.2, 0.45, 0.35]),
            (0, 2, 6, [1 / 3] * 3),
            (2, 0, 6, [1 / 3] * 3),
            (1, 1, 12, [1 / 3] * 3),
        ]:
            yield [
                (
                    left * width * j // den,
                    width + 1 - right * width * j // den,
                    v,
                    v * (v + 2 * sum(h[:j])),
                )
                for j, v in enumerate(h)
            ]


@measure
def batched_occultation_filter(
    night: ArrayLike,
    residual: ArrayLike,
    error: ArrayLike,
    offsets: ArrayLike,
    *,
    days: int = 2922,
    widths: ArrayLike = (5, 10, 20, 40, 80, 160, 250),
    floor: float = 0.025,
    backend: Backend = "cpu",
    compute_hash: bool = False,
    return_device: bool = False,
) -> Values:
    """Two-band dip filter. Two CSR segments per object (g then r), unique nights in [0, days).
    Positive residuals are dimmings in magnitudes. Returns peaks per width and polarity.
    """
    t, o, ws = map(asarray, (night, offsets, widths))
    r, e = real(residual, 1), real(error, 1)
    if (
        any(a.ndim != 1 or a.dtype.kind not in "iu" or not a.size for a in (t, o, ws))
        or len(t) != len(r)
        or len(e) != len(r)
        or len(o) < 3
        or len(o) % 2 != 1
        or o[0] != 0
        or o[-1] != len(r)
        or (o[1:] <= o[:-1]).any()
        or np.any(e <= 0)
        or not np.isfinite(floor)
        or floor < 0
        or not isinstance(days, int)
        or days > 1000000
        or t.min() < 0
        or t.max() >= days
        or len(ws) > 65535
        or ws.min() < 1
        or ws.max() >= days
    ):
        raise ValueError("invalid two-band CSR, errors or window span")
    n = (len(o) - 1) // 2
    o = o.astype("i8")
    t = t.astype("i8")
    ws = ws.astype("i4")
    bad = t[1:] <= t[:-1]
    bad[o[1:-1] - 1] = False
    if bad.any():
        raise ValueError("nights must be strictly increasing per band")
    bank = np.array(list(_bank(ws))).reshape(len(ws), 5, 3, 4)
    cp = array_module(backend)
    result = cp.empty((n, len(ws), 2, 3))
    if cp is not np:
        templates = cp.asarray(bank)
    # Limit dense prefix workspace even for long observations.
    batch = min(512, max(1, 2000000 // days))
    for lo in range(0, n, batch):
        hi = min(n, lo + batch)
        m = hi - lo
        s = slice(o[2 * lo], o[2 * hi])
        b = np.repeat(np.arange(m * 2), np.diff(o[2 * lo : 2 * hi + 1]))
        x = np.zeros((m * 2, 2, days + 1))
        w = 1 / (e[s] ** 2 + floor**2)
        x[b, 0, t[s] + 1] = r[s] * w
        x[b, 1, t[s] + 1] = w
        np.cumsum(x, axis=-1, out=x)
        if cp is not np:
            out = cp.empty((m, len(ws), 2, 3), "d")
            kernel("events")(
                (m, len(ws)), (256,), (cp.asarray(x), templates, np.int32(days), out)
            )
            result[lo:hi] = out
        else:
            for j, width in enumerate(ws):
                span = days - width
                best = np.full((m, 2), -np.inf)
                for mode, boxes in enumerate(bank[j]):
                    num = np.zeros((m * 2, span), dtype="d")
                    den = np.zeros((m * 2, span), dtype="d")
                    for a, z, h, v in boxes:
                        a, z = int(a), int(z)
                        num = num + h * (x[:, 0, z : z + span] - x[:, 0, a : a + span])
                        den = den + v * (x[:, 1, z : z + span] - x[:, 1, a : a + span])
                    q = num / np.sqrt(np.maximum(1.0, den))
                    for pol, sign in enumerate((1, -1)):
                        coherent = np.minimum(sign * q[::2], sign * q[1::2])
                        idx = coherent.argmax(axis=1)
                        peak = coherent[np.arange(m), idx]
                        good = peak > best[:, pol]
                        best[good, pol] = peak[good]
                        result[lo:hi, j, pol][good] = np.column_stack(
                            (peak, idx, np.full(m, mode))
                        )[good]
    return {
        "snr": result[..., 0],
        "start": result[..., 1].astype("i4"),
        "template": result[..., 2].astype("i4"),
    }
