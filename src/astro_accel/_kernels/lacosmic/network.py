def network(n):
    """Batcher odd-even merge, dropping infinity pads and dead outputs."""
    pairs = []

    def merge(i, size, step):
        if 2 * step < size:
            merge(i, size, 2 * step)
            merge(i + step, size, 2 * step)
            for j in range(i + step, i + size - step, 2 * step):
                pairs.append((j, j + step))
        else:
            pairs.append((i, i + step))

    def sort(i, size):
        if size > 1:
            sort(i, size // 2)
            sort(i + size // 2, size // 2)
            merge(i, size, 1)

    sort(0, 1 << (n - 1).bit_length())
    needed = {n // 2}
    lines = []
    for i, j in reversed(pairs):
        if j < n and needed.intersection((i, j)):
            lines.append(f"EX({i},{j});")
            needed.update((i, j))
    return "\n".join(reversed(lines))


def generate():
    return "\n".join(
        f"FN T med{k}(T *a){{\n{network(k * k)}\nreturn a[{k * k // 2}];}}"
        for k in (3, 5, 7)
    )
