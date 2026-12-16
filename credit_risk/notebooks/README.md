# Notebook học nền tảng — Credit Risk

Thư mục này là **phần học**: mỗi notebook tự cài đặt lại một bước của hệ thống từ đầu, trên dữ liệu thật, rồi chứng minh bản tự viết **khớp** với code sản phẩm (`credit_model/`). Phần sản phẩm (API, database, giao diện) nằm ở các thư mục khác, không ảnh hưởng tới đây.

Đọc kèm: [`docs/problem_statement.md`](../docs/problem_statement.md) (Bước 1) và [`docs/notes/01_data_fundamentals.md`](../docs/notes/01_data_fundamentals.md).

## Thứ tự học

| Notebook | Bước | Học gì | Chạy mất |
|---|---|---|---|
| [01_label_and_leakage](01_label_and_leakage.ipynb) | 2 | Tải dữ liệu, gán nhãn, dữ liệu bị kiểm duyệt (censored), tìm cột leakage | vài phút lần đầu |
| [02_split_and_eda](02_split_and_eda.ipynb) | 3 | Chốt phạm vi, chia theo thời gian, EDA chỉ trên train, chọn cột | ~1 phút |
| [03_preprocessing](03_preprocessing.ipynb) | 4 | Ô trống và cờ thiếu, cắt outlier, log1p, chuẩn hóa, one-hot và nhóm gốc | ~30 giây |
| [04_logistic_regression_numpy](04_logistic_regression_numpy.ipynb) | 5 | Sigmoid, BCE, đạo hàm, gradient check, mini-batch GD, L2, so với scikit-learn | ~2 phút |
| [05_evaluation_calibration_threshold](05_evaluation_calibration_threshold.ipynb) | 6 | AUC/Gini/KS, Brier, calibration bằng Newton, ngưỡng theo lợi nhuận thật | ~1 phút |
| [06_explain_and_monitoring](06_explain_and_monitoring.ipynb) | 7 | Lý do từng quyết định, PSI, data drift và concept drift, `model.json` | ~1 phút |

Notebook 01–04 tự đứng được. Notebook 05–06 nạp model đã train ở `artifacts/credit_lr_v1/`; nếu chưa có, chạy trước:

```bash
cd credit_risk && ../venv/bin/python -m credit_model.train
```

## Cách học hiệu quả

1. Đọc phần markdown, **đoán kết quả** trước khi chạy ô code.
2. Chạy, so với dự đoán của mình. Chỗ nào bất ngờ là chỗ đáng ghi chép.
3. Làm phần **Câu hỏi tự kiểm tra** cuối mỗi notebook trước khi mở đáp án.
4. Thử sửa một chỗ để xem điều gì hỏng. Ví dụ: bỏ chuẩn hóa rồi train lại, giữ đủ nhóm one-hot, dùng gradient descent cho Platt.

Kernel: chọn interpreter `quant_ml/venv` (Python 3.11).
