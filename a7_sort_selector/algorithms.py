"""Sort (key, original_index) records in a caller-owned working list."""


def insertion(rows):
    for i in range(1, len(rows)):
        row = rows[i]
        j = i
        while j > 0 and rows[j - 1][0] > row[0]:
            rows[j] = rows[j - 1]
            j -= 1
        rows[j] = row


def merge(rows):
    n = len(rows)
    buffer = [None] * n
    width = 1
    while width < n:
        for start in range(0, n, 2 * width):
            middle = min(start + width, n)
            end = min(start + 2 * width, n)
            left, right = start, middle
            for i in range(start, end):
                if left < middle and (right == end or rows[left][0] <= rows[right][0]):
                    buffer[i] = rows[left]
                    left += 1
                else:
                    buffer[i] = rows[right]
                    right += 1
        for i in range(n):
            rows[i] = buffer[i]
        width *= 2


def counting(rows):
    if not rows:
        return
    low = min(row[0] for row in rows)
    high = max(row[0] for row in rows)
    offsets = [0] * (high - low + 1)
    for key, _ in rows:
        offsets[key - low] += 1
    total = 0
    for i, count in enumerate(offsets):
        offsets[i] = total
        total += count
    buffer = [None] * len(rows)
    for row in rows:
        index = row[0] - low
        buffer[offsets[index]] = row
        offsets[index] += 1
    for i, row in enumerate(buffer):
        rows[i] = row


def sift_down(rows, root, end):
    while 2 * root + 1 < end:
        child = 2 * root + 1
        if child + 1 < end and rows[child][0] < rows[child + 1][0]:
            child += 1
        if rows[root][0] >= rows[child][0]:
            return
        rows[root], rows[child] = rows[child], rows[root]
        root = child


def heap(rows):
    for root in range(len(rows) // 2 - 1, -1, -1):
        sift_down(rows, root, len(rows))
    for end in range(len(rows) - 1, 0, -1):
        rows[0], rows[end] = rows[end], rows[0]
        sift_down(rows, 0, end)


ALGORITHMS = {"insertion": insertion, "merge": merge, "counting": counting, "heap": heap}


def auxiliary_slots(name, n, span):
    if name == "counting":
        return n + span
    if name == "merge":
        return n
    return 0


def feasible(n, span, stable, budget):
    return [name for name in ALGORITHMS
            if (not stable or name != "heap") and auxiliary_slots(name, n, span) <= budget]


def verify(rows, expected, stable):
    keys = [key for key, _ in rows]
    if keys != [key for key, _ in expected] or sorted(rows) != expected:
        raise RuntimeError("Sort changed keys or records")
    if stable and rows != expected:
        raise RuntimeError("Sort changed the relative order of equal keys")
