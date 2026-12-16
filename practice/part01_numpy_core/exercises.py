"""Part 01 — NumPy core exercises.

Luật chơi:
- Thay mỗi `raise NotImplementedError` bằng code của bạn.
- KHÔNG dùng vòng lặp Python (for/while/list comprehension) trừ khi đề ghi "được dùng vòng lặp".
- Không được sửa mảng đầu vào trừ khi đề yêu cầu.
- Chấm: venv/bin/python -m pytest practice/part01_numpy_core -q
- Mục tiêu thời gian: ★ ≤ 3 phút, ★★ ≤ 7 phút, ★★★ ≤ 15 phút.
"""

import numpy as np


# ----------------------------------------------------------------------------
# ★ Warm-up
# ----------------------------------------------------------------------------

def checkerboard(n: int) -> np.ndarray:
    """★ Trả về ma trận n x n kiểu int gồm 0/1 xen kẽ, góc trên trái là 0.

    checkerboard(3) ->
        [[0 1 0]
         [1 0 1]
         [0 1 0]]

    Hint: (i + j) % 2, hoặc slicing với bước 2.
    """
    raise NotImplementedError


def replace_negatives(a: np.ndarray, value: float = 0) -> np.ndarray:
    """★ Trả về mảng MỚI, các phần tử < 0 được thay bằng `value`. Không sửa `a`.

    Hint: np.where, hoặc copy rồi gán qua boolean mask.
    """
    raise NotImplementedError


def argmax_2d(a: np.ndarray) -> tuple[int, int]:
    """★ Trả về (row, col) của phần tử lớn nhất trong ma trận 2D.

    Hint: argmax trên 2D trả về index phẳng.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------
# ★★ Axis, keepdims, indexing
# ----------------------------------------------------------------------------

def row_normalize(X: np.ndarray) -> np.ndarray:
    """★★ Chia mỗi hàng cho tổng của hàng đó, để mỗi hàng có tổng bằng 1.

    Hàng có tổng bằng 0 giữ nguyên toàn 0 (không được ra NaN).
    X shape (n, d) -> output shape (n, d), dtype float.
    """
    raise NotImplementedError


def standardize_columns(X: np.ndarray) -> np.ndarray:
    """★★ Z-score từng cột: (x - mean_cột) / std_cột, dùng ddof=0.

    Cột hằng số (std == 0) -> trả về cột toàn 0.
    Không sửa X. Output dtype float.
    """
    raise NotImplementedError


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """★★ Mã hóa one-hot.

    y: shape (n,), giá trị nguyên trong [0, num_classes).
    Trả về shape (n, num_classes), dtype float, mỗi hàng đúng một số 1.

    Hint: tạo zeros rồi gán bằng fancy indexing theo cặp (hàng, cột).
          Hoặc: np.eye(num_classes)[y].
    """
    raise NotImplementedError


def pick_per_row(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """★★ Với mỗi hàng i, lấy P[i, y[i]]. Trả về shape (n,).

    Đây chính là bước lấy xác suất của lớp đúng trong cross-entropy:
        loss = -np.log(pick_per_row(P, y)).mean()
    """
    raise NotImplementedError


def top_k_indices(x: np.ndarray, k: int) -> np.ndarray:
    """★★ Trả về index của k phần tử lớn nhất, sắp theo giá trị GIẢM dần.

    top_k_indices(np.array([5, 1, 9, 3]), 2) -> array([2, 0])
    Giả sử không có giá trị trùng.
    """
    raise NotImplementedError


def impute_nan_with_column_mean(X: np.ndarray) -> np.ndarray:
    """★★ Thay mỗi NaN bằng trung bình (bỏ qua NaN) của cột chứa nó.

    Không sửa X. Giả sử mỗi cột có ít nhất một giá trị không NaN.

    Hint: np.nanmean(axis=0) + np.where với broadcasting.
    """
    raise NotImplementedError


# ----------------------------------------------------------------------------
# ★★★ Gotchas & ML building blocks
# ----------------------------------------------------------------------------

def count_occurrences(idx: np.ndarray, n: int) -> np.ndarray:
    """★★★ Đếm số lần mỗi giá trị 0..n-1 xuất hiện trong `idx` (có thể trùng).

    count_occurrences(np.array([0, 0, 2]), 4) -> array([2, 0, 1, 0])
    Cấm dùng `out[idx] += 1` (sai khi có index trùng — hãy tự thử để thấy!).
    """
    raise NotImplementedError


def first_true_index(mask: np.ndarray) -> np.ndarray:
    """★★★ mask: bool shape (n, m). Với mỗi hàng, trả về cột đầu tiên là True;
    nếu hàng không có True nào thì trả về -1. Output shape (n,), dtype int.

    Bẫy: argmax của hàng toàn False cũng trả về 0.
    """
    raise NotImplementedError


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    """★★★ Trung bình trượt cửa sổ w (chỉ các cửa sổ đầy đủ), O(n).

    moving_average(np.array([1, 2, 3, 4, 5]), 3) -> array([2., 3., 4.])
    Output shape (len(x) - w + 1,).

    Hint: dùng cumsum. sum(x[i:i+w]) = c[i+w] - c[i] với c = [0, cumsum(x)...].
    """
    raise NotImplementedError


def train_val_split(
    X: np.ndarray, y: np.ndarray, val_frac: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """★★★ Xáo trộn ngẫu nhiên rồi chia (X_train, X_val, y_train, y_val).

    - n_val = int(round(len(X) * val_frac))
    - Dùng np.random.default_rng(seed) và rng.permutation.
    - Hàng của X và y phải được xáo trộn CÙNG một hoán vị.
    - Tập val là n_val phần tử ĐẦU của hoán vị, train là phần còn lại.
    """
    raise NotImplementedError


def minibatches(X: np.ndarray, y: np.ndarray, batch_size: int, seed: int) -> list:
    """★★★ Trả về list các tuple (X_batch, y_batch) phủ toàn bộ dữ liệu đúng 1 lần
    (1 epoch), thứ tự xáo trộn bằng np.random.default_rng(seed).permutation.

    Batch cuối có thể nhỏ hơn batch_size. ĐƯỢC dùng vòng lặp qua các batch
    (không phải qua từng phần tử).
    Đây là khung của vòng lặp mini-batch gradient descent ở các phần sau.
    """
    raise NotImplementedError
