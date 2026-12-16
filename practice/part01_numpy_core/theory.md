# Part 01 — NumPy core: ndarray, dtype, view/copy, indexing, axis

> Mục tiêu: sau phần này bạn đọc một dòng NumPy là biết ngay **shape đầu ra**, **có copy hay không**, và **có vòng lặp ẩn nào chậm không**. Đây là nền cho mọi phần sau (broadcasting, cài model).

---

## 1. Vì sao NumPy nhanh hơn list?

| | `list` Python | `np.ndarray` |
|---|---|---|
| Bộ nhớ | mảng các *con trỏ* tới object rải rác | 1 khối bộ nhớ liền mạch |
| Kiểu | mỗi phần tử một kiểu, phải kiểm tra lúc chạy | 1 `dtype` chung cho cả mảng |
| Vòng lặp | interpreter chạy từng phần tử | vòng lặp C đã biên dịch (+ SIMD) |

→ **Vectorization** = đẩy vòng lặp từ Python xuống C. Quy tắc thực hành: thấy `for i in range(len(x))` trên dữ liệu số → gần như luôn viết lại được bằng NumPy.

```python
import numpy as np
x = np.random.default_rng(0).random(1_000_000)
%timeit sum(v * v for v in x)   # ~100 ms
%timeit (x * x).sum()            # ~1 ms
%timeit x @ x                     # còn nhanh hơn (BLAS)
```

## 2. Tạo mảng

```python
np.array([[1, 2], [3, 4]])      # từ list
np.zeros((2, 3)); np.ones(5); np.full((2, 2), 7.0)
np.empty(3)                      # KHÔNG khởi tạo -> giá trị rác, chỉ dùng khi sẽ ghi đè hết
np.arange(0, 10, 2)              # [0 2 4 6 8] — giống range, end không bao gồm
np.linspace(0, 1, 5)             # [0. .25 .5 .75 1.] — gồm cả end, chọn SỐ ĐIỂM
np.eye(3); np.zeros_like(a); np.ones_like(a, dtype=float)

rng = np.random.default_rng(42)  # API mới, KHUYÊN DÙNG (thay vì np.random.seed)
rng.random((2, 3)); rng.normal(0, 1, size=5); rng.integers(0, 10, size=4)
rng.permutation(10); rng.choice(10, size=3, replace=False)
```

> Phỏng vấn: *"Sao dùng `default_rng` thay vì `np.random.seed`?"* → `seed` là trạng thái **toàn cục**, mọi thư viện dùng chung nên khó tái lập; `Generator` là object riêng, truyền vào hàm được, tốt hơn cho reproducibility và chạy song song.

## 3. Thuộc tính cần thuộc lòng

```python
a = np.arange(6).reshape(2, 3)
a.shape    # (2, 3)
a.ndim     # 2
a.size     # 6
a.dtype    # int64
a.itemsize # 8 (bytes/phần tử)
a.nbytes   # 48
a.strides  # (24, 8): sang hàng tiếp nhảy 24 byte, sang cột tiếp nhảy 8 byte
```

`strides` là chìa khóa hiểu **view**: `a.T` không di chuyển dữ liệu, chỉ đảo strides thành `(8, 24)`.

## 4. dtype — nguồn bug thầm lặng

- Mảng có **1 dtype**. Trộn kiểu → NumPy "nâng" lên kiểu chung: `np.array([1, 2.5])` → `float64`; `np.array([1, 'a'])` → chuỗi `<U21` (mọi phép toán số hỏng).
- **Integer overflow không báo lỗi** trong mảng: `np.array([127], dtype=np.int8) + np.int8(1)` → `[-128]`.
- `NaN` là float → mảng int không chứa được NaN. (Pandas cũng vì vậy mà ép cột int có missing thành float.)
- `astype` **luôn tạo copy** (mặc định).
- `float32` tiết kiệm nửa bộ nhớ, nhanh trên GPU, nhưng chỉ ~7 chữ số chính xác → cẩn thận khi cộng dồn nhiều số.
- `/` luôn ra float; `//` chia nguyên.
- `np.nan == np.nan` là `False` → dùng `np.isnan`.

## 5. Shape manipulation

```python
a = np.arange(12)
a.reshape(3, 4); a.reshape(3, -1)     # -1: tự suy ra
a.reshape(3, 4).T                     # (4, 3)
a[:, np.newaxis]                      # (12, 1)   == a[:, None] == a.reshape(-1, 1)
np.expand_dims(a, 0)                  # (1, 12)
np.squeeze(np.zeros((1, 3, 1)))       # (3,)
a.ravel()                             # 1D, view nếu được
a.flatten()                           # 1D, LUÔN copy
```

**Bẫy kinh điển `(n,)` vs `(n, 1)`**:

```python
y_true = np.array([1, 0, 1])          # (3,)
y_pred = np.array([[1], [0], [1]])    # (3, 1)  — ví dụ output của model
(y_true - y_pred).shape               # (3, 3) !!! broadcasting, không lỗi, loss sai
```

→ Khi cài model, luôn `assert y.shape == y_hat.shape`. (Phần 02 sẽ học kỹ broadcasting.)

## 6. View vs Copy — câu hỏi phỏng vấn số 1

| Thao tác | Kết quả |
|---|---|
| Slicing cơ bản `a[1:3]`, `a[::2]`, `a[:, 0]` | **view** |
| `reshape`, `.T`, `ravel` (khi bộ nhớ cho phép) | **view** |
| Fancy indexing `a[[0, 2]]` | **copy** |
| Boolean indexing `a[a > 0]` | **copy** |
| `astype`, `flatten`, `np.copy`, `a.copy()` | **copy** |
| `b = a` | không phải view hay copy — **cùng một object** |

Kiểm tra: `np.shares_memory(a, b)` hoặc `b.base is a`.

```python
a = np.arange(5)
v = a[1:3]; v[0] = 100      # a đổi thành [0 100 2 3 4]
c = a[[1, 2]]; c[0] = -1    # a KHÔNG đổi

a[a > 2] = 0                # GÁN qua boolean -> sửa trực tiếp a (đây là __setitem__)
a[a > 2][0] = 99            # KHÔNG sửa a: a[a>2] tạo copy, rồi gán vào copy
```

Vì sao quan trọng trong ML: hàm `preprocess(X)` mà sửa `X[:, 0] -= mean` trên slice → **làm hỏng dữ liệu gốc của người gọi**. Quy ước: hàm thuần (pure) thì phải `X = X.copy()` hoặc tạo mảng mới (`X - mean`).

## 7. Indexing đầy đủ

```python
A = np.arange(12).reshape(3, 4)
A[1, 2]            # phần tử
A[1]               # hàng 1, shape (4,)
A[:, 1]            # cột 1, shape (3,)   <- mất 1 chiều
A[:, 1:2]          # cột 1, shape (3, 1) <- giữ chiều
A[[0, 2]]          # hàng 0 và 2
A[[0, 2], [1, 3]]  # các ĐIỂM (0,1) và (2,3) -> shape (2,)  (ghép cặp, không phải lưới!)
A[np.ix_([0, 2], [1, 3])]  # LƯỚI hàng {0,2} x cột {1,3} -> shape (2, 2)
A[A % 2 == 0]      # boolean -> 1D
A[np.arange(3), [0, 1, 2]]  # chọn 1 phần tử mỗi hàng: kỹ thuật lấy p[y] trong cross-entropy
```

**Bẫy chỉ số trùng**:

```python
x = np.zeros(3)
x[[0, 0, 1]] += 1          # [1, 1, 0]  — chỉ cộng 1 lần cho index 0!
np.add.at(x2, [0, 0, 1], 1)  # [2, 1, 0] — cộng dồn đúng (unbuffered)
np.bincount([0, 0, 1], minlength=3)  # [2, 1, 0] — đếm nhanh nhất
```

Trong ML: cập nhật gradient embedding với index trùng phải dùng `np.add.at`.

## 8. `axis` — cách nghĩ không bao giờ nhầm

> **`axis=k` là chiều bị "gộp lại" (biến mất).**

```python
X = np.arange(6).reshape(2, 3)   # 2 mẫu (hàng), 3 feature (cột)
X.sum(axis=0)    # (3,)  gộp các hàng -> 1 giá trị/feature  (mean feature)
X.sum(axis=1)    # (2,)  gộp các cột  -> 1 giá trị/mẫu
X.sum(axis=1, keepdims=True)   # (2, 1) -> chia lại được: X / X.sum(1, keepdims=True)
```

Với mảng 3D `(batch, time, feature)`: `mean(axis=1)` = trung bình theo thời gian → `(batch, feature)`.

## 9. Aggregation & hàm element-wise hay dùng

```python
x.sum(), x.mean(), x.std(), x.var(), x.min(), x.max()
x.argmax(), x.argmin()           # vị trí (trên mảng đã duỗi phẳng nếu không chỉ axis)
np.unravel_index(A.argmax(), A.shape)   # đổi về (row, col)
np.cumsum(x), np.cumprod(x), np.diff(x)
np.nanmean, np.nansum, np.nanstd  # bỏ qua NaN
np.any(m), np.all(m), m.sum()     # đếm số True = m.sum()
np.where(cond, a, b)              # if/else vector hóa
np.where(cond)                    # tuple các index thỏa (như np.nonzero)
np.clip(x, lo, hi)
np.select([c1, c2], [v1, v2], default=v3)   # if/elif/else nhiều nhánh
np.sort(x), np.argsort(x)         # argsort: index để sắp xếp; [::-1] để giảm dần
np.concatenate([a, b], axis=0); np.stack([a, b], axis=0)  # stack tạo CHIỀU MỚI
np.vstack, np.hstack, np.column_stack
```

**Bẫy**:
- NumPy `std` mặc định `ddof=0` (population); Pandas `std` mặc định `ddof=1` (sample). Cùng dữ liệu → khác kết quả.
- `argmax` của mảng toàn `False` trả về `0`, không phải "không tìm thấy" → phải kiểm tra `any()`.
- `x.argmax()` trên 2D trả về index phẳng.

## 10. Checklist phỏng vấn — trả lời bằng lời của bạn

<details><summary>1. View và copy khác nhau thế nào? Kể 3 thao tác tạo view, 3 thao tác tạo copy.</summary>

View dùng chung bộ nhớ (chỉ khác shape/strides/offset), sửa view là sửa gốc. View: slicing, reshape, `.T`. Copy: fancy indexing, boolean indexing, `astype`/`copy()`/`flatten`.
</details>

<details><summary>2. `a[[0,0,1]] += 1` ra gì? Vì sao? Sửa thế nào?</summary>

Tương đương `a[[0,0,1]] = a[[0,0,1]] + 1` — vế phải tính một lần, gán đè nên index 0 chỉ tăng 1. Dùng `np.add.at` hoặc `np.bincount`.
</details>

<details><summary>3. Vì sao `(y - y_hat)` có thể ra shape (n, n)?</summary>

Một mảng `(n,)` và một mảng `(n,1)` → broadcasting thành `(n,n)`. Luôn kiểm shape trước khi tính loss.
</details>

<details><summary>4. Vì sao mảng int không chứa được NaN và hệ quả với Pandas?</summary>

NaN là giá trị IEEE-754 của float. Pandas cột int có missing bị ép thành float64 (hoặc phải dùng nullable `Int64`).
</details>

<details><summary>5. `ravel` vs `flatten`? `reshape` có luôn là view không?</summary>

`flatten` luôn copy; `ravel`/`reshape` trả view nếu bố cục bộ nhớ cho phép (vd sau `.T` thì không contiguous → phải copy).
</details>

<details><summary>6. Tại sao vectorized nhanh? Khi nào vectorize lại tệ hơn?</summary>

Vòng lặp chạy trong C, dữ liệu liền mạch, cache-friendly, SIMD. Có thể tệ hơn khi tạo mảng trung gian khổng lồ (vd pairwise distance n×n×d tràn RAM) → chia batch.
</details>

<details><summary>7. std của NumPy và Pandas khác nhau vì sao?</summary>

`ddof`: NumPy 0, Pandas 1. Khi standardize feature trong model thì dùng nhất quán; sklearn `StandardScaler` dùng ddof=0.
</details>

---

➡️ Giờ làm `exercises.py`. Chạy: `venv/bin/python -m pytest practice/part01_numpy_core -q`
