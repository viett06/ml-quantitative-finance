# Practice — NumPy, Pandas & ML from scratch

Lộ trình luyện tập có chủ đích cho 2 mục tiêu:

1. **Phỏng vấn**: viết NumPy/Pandas nhanh, đúng, không vòng lặp thừa; trả lời được các câu "tại sao".
2. **Hiểu bản chất ML**: tự cài model bằng NumPy, kiểm chứng bằng gradient check và so với scikit-learn.

## Cách học mỗi phần

```text
partXX_*/
├── theory.md        # lý thuyết chắt lọc + bẫy phỏng vấn + câu hỏi tự kiểm tra
├── exercises.py     # bài tập: bạn điền code vào chỗ `raise NotImplementedError`
├── test_partXX.py   # tự chấm (pytest)
└── solutions.py     # lời giải tham khảo — chỉ mở SAU khi đã tự làm
```

Quy trình đề xuất cho mỗi phần:

1. Đọc `theory.md`, gõ lại các ví dụ trong REPL/notebook (đừng chỉ đọc).
2. Làm `exercises.py` theo thứ tự (dễ → khó). Ràng buộc chung: **không dùng vòng lặp Python** trừ khi đề cho phép.
3. Chấm điểm:

   ```bash
   venv/bin/python -m pytest practice/part01_numpy_core -q
   ```

4. Bí quá 20 phút một bài → xem gợi ý (`Hint`) trong docstring → vẫn bí thì mới xem `solutions.py`.
5. Kiểm tra lời giải tham khảo chạy đúng:

   ```bash
   PRACTICE_SOLUTIONS=1 venv/bin/python -m pytest practice/part01_numpy_core -q
   ```

6. Trả lời các câu hỏi cuối `theory.md` bằng lời của mình (nói to ra như đang phỏng vấn).

## Lộ trình

| # | Phần | Nội dung chính | Trạng thái |
|---|------|----------------|-----------|
| **A. NumPy** ||||
| 01 | `part01_numpy_core` | ndarray, dtype, shape, view vs copy, indexing, axis, aggregation | ✅ |
| 02 | Broadcasting & vectorization | quy tắc broadcasting, pairwise distance, `einsum`, khử vòng lặp | ⏳ |
| 03 | Linear algebra & numerical stability | `@`, `solve` vs `inv`, `lstsq`, SVD, logsumexp, stable sigmoid/softmax | ⏳ |
| 04 | NumPy nâng cao | `argpartition`, `unique`, `searchsorted`, `cumsum`, `sliding_window_view`, strides, memory | ⏳ |
| **B. Pandas** ||||
| 05 | Pandas core | Series/DataFrame, `loc`/`iloc`, filter, dtype, missing values, `SettingWithCopy`/Copy-on-Write | ⏳ |
| 06 | groupby & reshape | `agg`/`transform`/`apply`, `merge`, `pivot_table`/`melt` | ⏳ |
| 07 | Time series (quant) | datetime index, `resample`, `rolling`, `shift`, returns, look-ahead bias | ⏳ |
| 08 | Pandas interview drills | top-N per group, dedup, window function kiểu SQL, cohort, tối ưu tốc độ | ⏳ |
| **C. ML from scratch** ||||
| 09 | Linear regression | normal equation, GD/mini-batch, Ridge, so với sklearn | ⏳ |
| 10 | Logistic regression | BCE, gradient, L2, gradient check, ROC-AUC tự viết | ⏳ |
| 11 | kNN, k-means, PCA | khoảng cách vector hóa, Lloyd's algorithm, PCA qua SVD | ⏳ |
| 12 | Decision tree & Naive Bayes | gini/entropy, best split vector hóa, đệ quy | ⏳ |
| 13 | Neural network (MLP) | forward/backward, backprop bằng tay, softmax + CE, init | ⏳ |
| 14 | Optimizers & evaluation | SGD/Momentum/Adam, k-fold CV, early stopping, calibration | ⏳ |

Mỗi phần xong thì nói "làm phần tiếp theo" để mở phần kế.
