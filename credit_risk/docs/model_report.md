# Báo cáo model — `credit_lr_v1`

> Tạo tự động bởi `python -m credit_model.train` lúc 2026-12-14T19:45:03+00:00. Không sửa tay.

**Model:** LogisticRegression (NumPy, mini-batch gradient descent, L2) + Platt scaling
**Phạm vi:** 36-month Lending Club loans issued from 2013-01. Train ≤ 2014-12-31, val ≤ 2015-06-30, test sau đó.

## 1. Kiểm chứng phần toán

| Kiểm tra | Kết quả |
|---|---|
| Gradient giải tích so với sai phân hữu hạn (relative error) | 2.34e-10 |
| AUC val — NumPy tự viết | 0.6820 |
| AUC val — scikit-learn (cùng hàm mục tiêu) | 0.6820 |
| Loss trên train — NumPy / sklearn | 0.366681 / 0.366637 |
| Chênh lệch xác suất trung bình / lớn nhất | 0.0029 / 0.0478 |
| Tương quan hệ số w (NumPy vs sklearn) | 0.9978 |

## 2. Chọn hệ số regularization L2 trên val

| λ | Số epoch | AUC val | Log loss val |
|---|---|---|---|
| 1e-05 | 150 | 0.6820 | 0.3986 |
| 0.0001 | 150 | 0.6820 | 0.3985 |
| 0.001 | 150 | 0.6818 | 0.3986 |
| 0.01 | 150 | 0.6799 | 0.3994 |

Chọn **λ = 0.0001**.

## 3. Chất lượng xếp hạng và xác suất

| Tập | AUC | KS | PR-AUC | Brier | Tỉ lệ vỡ nợ thật | PD trung bình (trước calibration) | PD trung bình (sau) |
|---|---|---|---|---|---|---|---|
| train | 0.6792 | 0.2595 | 0.2344 | 0.1092 | 13.19% | 13.21% | 14.35% |
| val | 0.6820 | 0.2661 | 0.2628 | 0.1216 | 15.12% | 13.94% | 15.12% |
| test | 0.6921 | 0.2783 | 0.2775 | 0.1211 | 15.21% | 13.49% | 14.64% |

| So sánh trên test | AUC |
|---|---|
| **Model này** | **0.6921** |
| Benchmark: `sub_grade` của Lending Club | 0.6859 |
| Challenger: Gradient Boosting (không triển khai) | 0.6972 |

## 4. Calibration trên test (theo decile PD)

| Decile | Số khoản vay | PD dự đoán | Tỉ lệ vỡ nợ thật |
|---|---|---|---|
| 1 | 25,203 | 3.84% | 3.25% |
| 2 | 25,202 | 6.39% | 6.13% |
| 3 | 25,202 | 8.32% | 8.34% |
| 4 | 25,202 | 10.13% | 10.29% |
| 5 | 25,202 | 12.00% | 12.76% |
| 6 | 25,202 | 14.02% | 14.84% |
| 7 | 25,202 | 16.37% | 17.45% |
| 8 | 25,202 | 19.28% | 20.53% |
| 9 | 25,202 | 23.36% | 25.24% |
| 10 | 25,202 | 32.65% | 33.23% |

## 5. Giá trị kinh doanh trên test (lợi nhuận thực tế = tổng tiền thu − tiền giải ngân)

| Chính sách | Lợi nhuận |
|---|---|
| Duyệt tất cả | 189.95 triệu $ |
| **Model: duyệt khi PD < 0.410** (duyệt 99.1%) | **191.86 triệu $** |
| `sub_grade` của Lending Club, duyệt cùng tỉ lệ 99.1% | 191.34 triệu $ |

Tỉ lệ vỡ nợ trong nhóm được duyệt: **14.92%**, nhóm bị từ chối: **44.87%**.

**Đọc kết quả:** lãi suất của Lending Club đã được định giá theo rủi ro, nên gần như mọi khoản vay đều có lãi kỳ vọng → ngưỡng tối ưu lợi nhuận duyệt gần hết. Giá trị của model nằm ở **xếp hạng**: khi ngân hàng chỉ có vốn để duyệt một phần hồ sơ, chọn đúng người quan trọng hơn nhiều.

| Tỉ lệ duyệt | Tỉ lệ vỡ nợ (model) | Lợi nhuận — model | Lợi nhuận — `sub_grade` | Chênh lệch |
|---|---|---|---|---|
| 50% | 8.15% | 128.84 triệu $ | 115.67 triệu $ | 13.17 triệu $ |
| 70% | 10.44% | 168.81 triệu $ | 154.57 triệu $ | 14.23 triệu $ |
| 80% | 11.70% | 183.56 triệu $ | 172.24 triệu $ | 11.32 triệu $ |
| 90% | 13.20% | 192.21 triệu $ | 185.84 triệu $ | 6.37 triệu $ |
| 95% | 14.05% | 193.79 triệu $ | 190.92 triệu $ | 2.87 triệu $ |
| 100% | 15.21% | 189.95 triệu $ | 189.95 triệu $ | 0.00 triệu $ |

## 6. 15 trọng số lớn nhất (feature đã chuẩn hóa → so sánh được với nhau)

Dấu **+** làm tăng rủi ro, dấu **−** làm giảm rủi ro.

| Feature | w |
|---|---|
| `purpose=small_business` | +0.7488 |
| `purpose=moving` | +0.3856 |
| `purpose=medical` | +0.3500 |
| `emp_length_yrs__missing` | +0.3179 |
| `loan_amnt` | +0.2376 |
| `annual_inc` | -0.2120 |
| `fico_range_low` | -0.2073 |
| `purpose=other` | +0.1972 |
| `home_ownership=RENT` | +0.1825 |
| `purpose=credit_card` | -0.1667 |
| `acc_open_past_24mths` | +0.1661 |
| `dti` | +0.1571 |
| `num_rev_accts` | -0.1564 |
| `purpose=house` | +0.1491 |
| `purpose=vacation` | +0.1438 |
