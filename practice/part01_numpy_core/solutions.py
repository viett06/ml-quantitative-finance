"""Part 01 — reference solutions. Chỉ mở sau khi đã tự làm!

Mỗi lời giải có ghi chú "Vì sao" — đó mới là phần cần học.
"""

import numpy as np


def checkerboard(n: int) -> np.ndarray:
    # np.indices trả về 2 lưới (i, j); hoặc broadcasting: (np.arange(n)[:, None] + np.arange(n)) % 2
    i, j = np.indices((n, n))
    return (i + j) % 2


def replace_negatives(a: np.ndarray, value: float = 0) -> np.ndarray:
    # np.where luôn tạo mảng mới -> không đụng vào a.
    return np.where(a < 0, value, a)


def argmax_2d(a: np.ndarray) -> tuple[int, int]:
    # argmax trả index trên mảng đã duỗi phẳng; unravel_index đổi về toạ độ.
    r, c = np.unravel_index(np.argmax(a), a.shape)
    return int(r), int(c)


def row_normalize(X: np.ndarray) -> np.ndarray:
    # keepdims=True -> shape (n, 1) để broadcast theo hàng.
    s = X.sum(axis=1, keepdims=True).astype(float)
    # Chia an toàn: chỗ s == 0 thì thay mẫu bằng 1 (tử cũng là 0 -> ra 0).
    return X / np.where(s == 0, 1.0, s)


def standardize_columns(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)  # ddof=0, giống sklearn StandardScaler
    sd = np.where(sd == 0, 1.0, sd)  # cột hằng: X - mu = 0, chia 1 vẫn 0
    return (X - mu) / sd  # phép trừ tạo mảng mới -> không sửa X


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((len(y), num_classes))
    out[np.arange(len(y)), y] = 1.0  # fancy indexing ghép cặp (i, y[i])
    return out


def pick_per_row(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return P[np.arange(len(y)), y]


def top_k_indices(x: np.ndarray, k: int) -> np.ndarray:
    # argsort tăng dần, lấy k cuối rồi đảo. O(n log n).
    # Với n rất lớn, k nhỏ: np.argpartition O(n) rồi mới sort k phần tử (Part 04).
    return np.argsort(x)[-k:][::-1]


def impute_nan_with_column_mean(X: np.ndarray) -> np.ndarray:
    col_mean = np.nanmean(X, axis=0)  # shape (d,)
    # np.isnan(X): (n, d), col_mean broadcast (d,) -> (n, d)
    return np.where(np.isnan(X), col_mean, X)


def count_occurrences(idx: np.ndarray, n: int) -> np.ndarray:
    # Cách 1 (nhanh nhất): np.bincount(idx, minlength=n)
    # Cách 2 (tổng quát, cộng giá trị tuỳ ý theo index trùng):
    out = np.zeros(n, dtype=int)
    np.add.at(out, idx, 1)
    return out


def first_true_index(mask: np.ndarray) -> np.ndarray:
    first = mask.argmax(axis=1)  # True > False, argmax lấy vị trí đầu tiên của max
    return np.where(mask.any(axis=1), first, -1)


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x, dtype=float)])
    return (c[w:] - c[:-w]) / w
    # Cách khác: np.lib.stride_tricks.sliding_window_view(x, w).mean(axis=1) — O(n*w) nhưng rõ nghĩa.


def train_val_split(X, y, val_frac, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))  # 1 hoán vị dùng chung cho X và y
    n_val = int(round(len(X) * val_frac))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    return X[tr_idx], X[val_idx], y[tr_idx], y[val_idx]


def minibatches(X, y, batch_size, seed):
    perm = np.random.default_rng(seed).permutation(len(X))
    return [
        (X[perm[s : s + batch_size]], y[perm[s : s + batch_size]])
        for s in range(0, len(X), batch_size)
    ]
