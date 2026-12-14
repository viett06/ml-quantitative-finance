# Ghi chép: Kiến thức nền tảng về dữ liệu cho ML

> Ví dụ trong ghi chép lấy từ bài toán dự đoán vỡ nợ với dữ liệu Lending Club.
> Mỗi phần có: **khái niệm → ví dụ → vì sao quan trọng → ghi nhớ**.

## Mục lục

1. [Cấu trúc dữ liệu: hàng, cột, nhãn](#1-cấu-trúc-dữ-liệu-hàng-cột-nhãn)
2. [Kiểu dữ liệu: ý nghĩa quan trọng hơn dtype](#2-kiểu-dữ-liệu-ý-nghĩa-quan-trọng-hơn-dtype)
3. [Thời điểm dự đoán và data leakage](#3-thời-điểm-dự-đoán-và-data-leakage)
4. [Nhãn (target)](#4-nhãn-target)
5. [Chất lượng dữ liệu](#5-chất-lượng-dữ-liệu)
6. [Phân phối và thang đo](#6-phân-phối-và-thang-đo)
7. [Quan hệ giữa feature và target](#7-quan-hệ-giữa-feature-và-target)
8. [Chia dữ liệu train / validation / test](#8-chia-dữ-liệu-train--validation--test)
9. [Dữ liệu thay đổi theo thời gian (drift)](#9-dữ-liệu-thay-đổi-theo-thời-gian-drift)
10. [Công bằng và feature nhạy cảm](#10-công-bằng-và-feature-nhạy-cảm)
11. [Checklist trước khi train](#11-checklist-trước-khi-train)
12. [Bài tập tự kiểm tra](#12-bài-tập-tự-kiểm-tra)

---

## 1. Cấu trúc dữ liệu: hàng, cột, nhãn

### Khái niệm

| Thuật ngữ | Ý nghĩa | Trong Lending Club |
|---|---|---|
| **Sample / Observation** (hàng) | Một đối tượng ta muốn dự đoán | Một **khoản vay** |
| **Feature** (cột đầu vào) | Thông tin mô tả đối tượng, ký hiệu `X` | `loan_amnt`, `annual_inc`, `dti`, ... |
| **Target / Label** (nhãn) | Thứ cần dự đoán, ký hiệu `y` | Vỡ nợ (1) hay trả tốt (0) |

Viết dưới dạng ma trận (liên hệ với đại số tuyến tính bạn đã học):

- `X` có kích thước `m × n`: `m` khoản vay, `n` feature.
- `y` là vector độ dài `m`.
- Logistic Regression học `w` (độ dài `n`) sao cho `σ(Xw + b) ≈ P(y = 1)`.

### Đơn vị quan sát (unit of observation)

Câu hỏi đầu tiên luôn phải là: **mỗi hàng là cái gì?**

**Ví dụ:** anh Nam vay 2 lần, năm 2015 và năm 2018.

- Nếu mỗi hàng là một **khoản vay**, anh Nam xuất hiện **2 lần**.
- Nếu sau này chia train/test ngẫu nhiên, khoản 2015 có thể nằm trong train còn khoản 2018 nằm trong test. Khi đó model đã "gặp" anh Nam rồi, nên điểm test cao hơn thực tế.

### Ghi nhớ

> Luôn xác định **mỗi hàng là gì** và **một thực thể có thể xuất hiện nhiều lần không**.

---

## 2. Kiểu dữ liệu: ý nghĩa quan trọng hơn dtype

### Các loại dữ liệu

| Loại | Đặc điểm | Ví dụ Lending Club | Cách xử lý thường gặp |
|---|---|---|---|
| **Số liên tục** (continuous) | Giá trị bất kỳ trong khoảng | `annual_inc`, `dti`, `revol_util` | Chuẩn hóa, có thể log |
| **Số rời rạc** (discrete) | Số đếm nguyên | `open_acc` (số tài khoản đang mở), `delinq_2yrs` | Giữ dạng số, có thể cắt ngưỡng |
| **Phân loại danh nghĩa** (nominal) | Nhóm **không có thứ tự** | `purpose` (`car`, `wedding`, `debt_consolidation`), `home_ownership` | One-hot encoding |
| **Phân loại thứ tự** (ordinal) | Nhóm **có thứ tự** | `grade` (A < B < ... < G), `emp_length` (`< 1 year` ... `10+ years`) | Mã hóa thành số theo thứ tự |
| **Thời gian** (datetime) | Ngày tháng | `issue_d` (`Dec-2015`), `earliest_cr_line` | Tách năm/tháng, tính khoảng cách thời gian |
| **Văn bản** (text) | Chuỗi tự do | `emp_title` (`Teacher`, `teacher `, `TEACHER`) | Chuẩn hóa chữ, gom nhóm, hoặc bỏ |

### Bẫy 1: dtype của Python không cho biết ý nghĩa

**Ví dụ:** mã bưu điện `zip_code` = `10001`, `94105`.

- Pandas đọc thành `int64`, trông như số.
- Nhưng `94105 > 10001` **không có ý nghĩa gì**. Đây là dữ liệu **phân loại**, không phải số.
- Nếu đưa thẳng vào Logistic Regression, model sẽ học "mã bưu điện càng lớn thì rủi ro càng ..." — vô nghĩa.

### Bẫy 2: số bị lưu thành chữ

| Cột | Giá trị thô | Cần chuyển thành |
|---|---|---|
| `term` | `" 36 months"` | `36` |
| `int_rate` | `"13.56%"` (ở một số phiên bản) | `13.56` |
| `emp_length` | `"10+ years"`, `"< 1 year"` | `10`, `0` |

### Vì sao quan trọng

Model chỉ làm việc với số. **Cách bạn biến dữ liệu thành số quyết định model hiểu dữ liệu đúng hay sai.**

- Mã hóa `purpose` thành `car = 1, wedding = 2, house = 3` → model hiểu sai là `house = 3 × car`.
- Đúng ra phải one-hot: mỗi giá trị thành một cột 0/1.

### Ghi nhớ

> Với mỗi cột, hỏi: **"Phép so sánh lớn/nhỏ và phép cộng trừ trên cột này có ý nghĩa không?"**
> - Cả hai có ý nghĩa → số.
> - Chỉ so sánh có ý nghĩa → ordinal.
> - Không cái nào có ý nghĩa → nominal.

---

## 3. Thời điểm dự đoán và data leakage

### Khái niệm

**Thời điểm dự đoán (prediction time):** lúc model được gọi khi chạy thật. Trong bài này là **lúc khách vừa nộp đơn**.

**Data leakage:** model được dùng thông tin mà nó **sẽ không có khi chạy thật**.

```
Nộp đơn ──────────── Tháng 3 ──────────── Tháng 20 ──────── Tháng 36
   ▲                    ▲                     ▲
Model dự đoán     Khách mới trả         Khách vỡ nợ
(MỐC CẮT)         được 3 kỳ
```

Mọi thông tin **sau mốc cắt** đều là leakage, kể cả khi nó xảy ra **trước** lúc vỡ nợ.

### Ba dạng leakage

| Dạng | Ví dụ | Hậu quả |
|---|---|---|
| **1. Cột từ tương lai** | `recoveries`, `total_pymnt`, `last_pymnt_d`, `last_fico_range_high` | Model "chép đáp án" |
| **2. Chia dữ liệu sai thời gian** | Train có khoản vay 2018, test có khoản vay 2015 | Model học từ tương lai để đoán quá khứ |
| **3. Tiền xử lý trên toàn bộ dữ liệu** | Tính mean/std để chuẩn hóa trên cả train và test | Thông tin của test lọt vào train |

### Ví dụ chi tiết: `recoveries`

| Khách | recoveries | Kết cục |
|---|---|---|
| A | 0 | Fully Paid |
| B | 0 | Fully Paid |
| C | 1.200 $ | Charged Off |
| D | 350 $ | Charged Off |

- Model học quy tắc: `recoveries > 0` → vỡ nợ. Trên test, AUC ≈ 0,99.
- Chạy thật: khách mới **chưa vỡ nợ** nên `recoveries = 0` với **mọi người** → model nói ai cũng an toàn.

### Dấu hiệu nhận biết leakage

- Điểm số **cao bất thường** (AUC > 0,95 trong bài toán tín dụng là đáng nghi).
- Một feature **một mình** đã dự đoán gần như hoàn hảo.
- Hiệu năng trên test cao nhưng tụt mạnh khi chạy thật.

### Ghi nhớ

> Với mỗi cột, hỏi: **"Lúc khách vừa nộp đơn, ngân hàng đã biết giá trị này chưa?"**
> Chưa biết → **loại**.

---

## 4. Nhãn (target)

### 4.1. Định nghĩa nhãn là một quyết định thiết kế

Dữ liệu không tự có sẵn nhãn "vỡ nợ". **Bạn** phải định nghĩa nó.

| `loan_status` | Nhãn | Lý do |
|---|---|---|
| Fully Paid | `y = 0` | Đã trả hết |
| Charged Off, Default | `y = 1` | Đã vỡ nợ |
| Current, In Grace Period, Late | **Loại** | Chưa biết kết cục |

### 4.2. Dữ liệu bị cắt ngang (censored data)

**Ví dụ:** 100 khoản vay 36 tháng giải ngân tháng 1/2020. Tải dữ liệu tháng 7/2021 (mới qua 18 tháng):

| Trạng thái | Số lượng |
|---|---|
| Fully Paid | 20 |
| Charged Off | 10 |
| Current | 70 |

- Đến tháng 1/2023, giả sử thêm 15 khoản trong nhóm Current vỡ nợ → tỉ lệ vỡ nợ thật = **25%**.
- Nếu gán Current là `y = 0` → model thấy tỉ lệ vỡ nợ chỉ **10%** → đánh giá thấp rủi ro **2,5 lần**.

**Cách xử lý:** chỉ lấy các khoản vay **giải ngân đủ lâu** để gần như tất cả đã kết thúc.

### 4.3. Mất cân bằng nhãn (class imbalance)

Lending Club: khoảng **80% trả tốt, 20% vỡ nợ**.

- "Model" luôn đoán "trả tốt" đã đạt **accuracy 80%** mà không phát hiện được khách xấu nào.
- Vì vậy phải dùng metric khác: ROC-AUC, PR-AUC, recall, lợi nhuận.
- Khi chia dữ liệu phải giữ đúng tỉ lệ 80/20 ở mỗi tập (stratified split).

| Mức mất cân bằng | Ví dụ | Mức độ |
|---|---|---|
| 80/20 | Vỡ nợ tín dụng | Vừa phải |
| 99/1 | Gian lận thẻ | Nghiêm trọng |
| 99,9/0,1 | Phát hiện xâm nhập mạng | Rất nghiêm trọng |

### 4.4. Nhãn bị nhiễu (label noise)

Nhãn không phải lúc nào cũng đúng.

**Ví dụ:** một khách mất việc đột ngột vì công ty phá sản rồi vỡ nợ. Hồ sơ lúc nộp đơn hoàn toàn tốt. Không model nào đoán được trường hợp này → **luôn có giới hạn trên** cho độ chính xác của model.

### Ghi nhớ

> Nhãn là **định nghĩa do con người đặt ra**. Ghi rõ định nghĩa, và kiểm tra: kết cục đã thực sự xảy ra chưa? Tỉ lệ các lớp là bao nhiêu?

---

## 5. Chất lượng dữ liệu

### 5.1. Giá trị thiếu (missing values)

Có 3 loại, cách xử lý khác nhau:

| Loại | Ý nghĩa | Ví dụ |
|---|---|---|
| **MCAR** — thiếu hoàn toàn ngẫu nhiên | Thiếu không liên quan gì đến dữ liệu | Lỗi hệ thống làm mất vài dòng |
| **MAR** — thiếu phụ thuộc vào cột khác | Thiếu liên quan đến một cột **đã quan sát được** | Hồ sơ vay chung mới có thu nhập của người đồng vay |
| **MNAR** — thiếu phụ thuộc vào chính giá trị đó | **Việc thiếu tự nó mang thông tin** | Người thất nghiệp hay bỏ trống `emp_length` |

#### Ví dụ quan trọng: `mths_since_last_delinq`

Cột này là "số tháng kể từ lần trễ hạn gần nhất". Khoảng **50% giá trị bị thiếu**.

- Thiếu vì sao? Vì khách **chưa bao giờ trễ hạn**, nên không có "lần gần nhất".
- **Sai lầm:** điền `0` → model hiểu là "vừa trễ hạn tháng trước", tức rủi ro **cao nhất**. Ngược hoàn toàn với sự thật.
- **Sai lầm:** điền giá trị trung bình (ví dụ 34 tháng) → biến khách tốt nhất thành khách trung bình.
- **Cách đúng:** tạo cột mới `ever_delinquent` (0/1), rồi điền phần thiếu bằng một giá trị rất lớn (ví dụ 999 hoặc giá trị lớn nhất) mang nghĩa "rất lâu rồi / chưa bao giờ".

> Giá trị thiếu **thường mang thông tin**. Trước khi điền, hỏi: **"Vì sao giá trị này thiếu?"**

### 5.2. Dữ liệu trùng (duplicates)

- **Trùng hoàn toàn:** cùng một khoản vay xuất hiện 2 lần do lỗi ghi dữ liệu → xóa.
- **Trùng thực thể:** cùng một khách vay nhiều lần → không xóa, nhưng phải để ý khi chia dữ liệu (xem phần 1).

### 5.3. Giá trị ngoại lai (outliers)

**Ví dụ:** `annual_inc = 9.000.000 $`.

Đặt câu hỏi:
1. **Có thể là thật không?** Có, một số người thu nhập rất cao.
2. **Có thể là lỗi nhập không?** Có, ví dụ gõ thừa số 0.
3. **Có hợp lý với các cột khác không?** Thu nhập 9 triệu $/năm mà vay 3.000 $ → khả năng cao là lỗi.

Cách xử lý thường gặp: **cắt ngưỡng (capping / winsorize)**, ví dụ mọi giá trị lớn hơn phân vị 99% gán bằng phân vị 99%.

### 5.4. Giá trị vô lý (invalid values)

| Cột | Giá trị vô lý | Vì sao |
|---|---|---|
| `dti` | `-1` hoặc `999` | Tỉ lệ nợ/thu nhập không thể âm, và 999% là bất thường |
| `revol_util` | `> 100%` | Có thể xảy ra (dùng vượt hạn mức) nhưng cần kiểm tra |
| `emp_title` | `"Teacher"`, `"teacher "`, `"TEACHER"` | Cùng một nghề nhưng viết khác nhau |

### Ghi nhớ

> Không có giá trị nào được xử lý "mặc định". Mỗi cách xử lý là một **giả định**, và giả định cần được ghi lại.

---

## 6. Phân phối và thang đo

### 6.1. Phân phối lệch (skewed distribution)

**Ví dụ:** thu nhập `annual_inc`.

- Phần lớn khách thu nhập 40.000–100.000 $.
- Một số ít thu nhập 500.000 $ – vài triệu $.
- Phân phối có **đuôi dài bên phải** → mean bị kéo lên cao hơn median nhiều.

| Thống kê | Giá trị minh họa |
|---|---|
| Median | 65.000 $ |
| Mean | 78.000 $ |

**Cách xử lý:** biến đổi log, `log(1 + x)`.
- 50.000 → 10,8
- 500.000 → 13,1
- Khoảng cách 10 lần trở thành chênh lệch 2,3 đơn vị → phân phối cân đối hơn.

**Ý nghĩa thực tế:** tăng thu nhập từ 20.000 lên 30.000 $ thay đổi khả năng trả nợ **nhiều hơn hẳn** việc tăng từ 500.000 lên 510.000 $. Log thể hiện đúng điều này.

### 6.2. Chênh lệch thang đo (scale)

| Feature | Khoảng giá trị |
|---|---|
| `loan_amnt` | 1.000 – 40.000 |
| `dti` | 0 – 40 |
| `delinq_2yrs` | 0 – 10 |

**Vì sao ảnh hưởng đến Gradient Descent** (liên hệ kiến thức bạn đã học):

- Gradient: `∂J/∂w = (1/m) · Xᵀ(ŷ − y)`.
- Cột `loan_amnt` có giá trị lớn gấp ~1.000 lần `dti` → gradient theo `w_loan_amnt` cũng lớn gấp ~1.000 lần.
- Hàm loss có dạng **thung lũng dài và hẹp**. Learning rate đủ nhỏ cho `loan_amnt` thì quá nhỏ cho `dti` → hội tụ rất chậm, đường đi zíc-zắc.

**Cách xử lý:** chuẩn hóa (standardization):

$$x' = \frac{x - \mu}{\sigma}$$

Sau chuẩn hóa mọi cột có mean = 0, độ lệch chuẩn = 1.

> Chú ý: `μ` và `σ` **chỉ được tính trên tập train** (xem phần 8).

### Ghi nhớ

> Model tuyến tính và Gradient Descent **nhạy với thang đo và phân phối**. Model dạng cây (Decision Tree, XGBoost) thì gần như không bị ảnh hưởng.

---

## 7. Quan hệ giữa feature và target

### 7.1. Tỉ lệ vỡ nợ theo nhóm (cách nhìn hữu ích nhất)

Thay vì chỉ nhìn biểu đồ phân phối, hãy chia feature thành nhóm rồi tính **tỉ lệ vỡ nợ** của từng nhóm. Đây chính là `P(y = 1 | x)`, đúng thứ model cần học.

**Ví dụ minh họa** với `grade`:

| Grade | Tỉ lệ vỡ nợ (minh họa) |
|---|---|
| A | 6% |
| B | 13% |
| C | 22% |
| D | 30% |
| E–G | 38–50% |

→ Quan hệ **đơn điệu**: grade càng xấu, rủi ro càng cao.

### 7.2. Tương quan (correlation) và giới hạn của nó

Hệ số Pearson chỉ đo quan hệ **tuyến tính**.

**Ví dụ quan hệ hình chữ U** với tuổi:

| Nhóm tuổi | Tỉ lệ vỡ nợ (minh họa) |
|---|---|
| 21–25 | 27% |
| 30–35 | 19% |
| 50+ | 25% |

→ Rủi ro cao ở hai đầu, thấp ở giữa. Pearson ≈ 0, **nhưng tuổi vẫn mang thông tin**.

### 7.3. Tương quan ≠ nhân quả

**Ví dụ:** `int_rate` (lãi suất) tương quan mạnh với vỡ nợ.

- Đọc sai: "lãi suất cao **gây ra** vỡ nợ".
- Thực tế: Lending Club **đã đánh giá** khách có rủi ro cao nên mới đặt lãi suất cao. Lãi suất là **hệ quả** của đánh giá rủi ro.
- (Một phần lãi suất cao cũng làm khoản trả hàng tháng nặng hơn, nên quan hệ nhân quả ở đây phức tạp.)

### 7.4. Đa cộng tuyến (multicollinearity)

Các feature **gần như trùng thông tin** với nhau:

| Feature | Ý nghĩa |
|---|---|
| `loan_amnt` | Số tiền khách xin vay |
| `funded_amnt` | Số tiền được duyệt (gần như luôn bằng `loan_amnt`) |
| `installment` | Số tiền trả hàng tháng (tính từ `loan_amnt`, `int_rate`, `term`) |

**Hậu quả với Logistic Regression:**
- Hệ số `w` của các cột này **không ổn định**: chạy lại có thể đổi dấu.
- **Không thể diễn giải** "cột nào quan trọng".
- Độ chính xác dự đoán thường ít bị ảnh hưởng.

**Cách xử lý:** bỏ bớt cột trùng, gộp thành feature mới (ví dụ `installment / (annual_inc / 12)` = tỉ lệ trả hàng tháng trên thu nhập), hoặc dùng L2 regularization.

### Ghi nhớ

> - Nhìn **tỉ lệ vỡ nợ theo nhóm**, đừng chỉ nhìn hệ số tương quan.
> - Tương quan thấp ≠ không có thông tin.
> - Tương quan cao ≠ nguyên nhân.

---

## 8. Chia dữ liệu train / validation / test

### 8.1. Vai trò của từng tập

| Tập | Dùng để | Ví von |
|---|---|---|
| **Train** | Model học tham số `w`, `b` | Học bài |
| **Validation** | Chọn model, chọn hyperparameter (learning rate, λ regularization, ngưỡng) | Làm đề thi thử |
| **Test** | Đánh giá **một lần duy nhất** ở cuối | Thi thật |

Nếu nhìn kết quả test rồi quay lại chỉnh model nhiều lần, tập test **trở thành validation**, và con số cuối cùng **lạc quan hơn thực tế**.

### 8.2. Chia ngẫu nhiên và chia theo thời gian

**Chia ngẫu nhiên:** trộn đều rồi chia 70/15/15.

**Chia theo thời gian (out-of-time):**

```
2012 ─────────────── 2015 ──────── 2016 ──────── 2017
|        Train        | Validation |    Test     |
```

Với bài toán tín dụng, **chia theo thời gian là bắt buộc**, vì:
- Khi chạy thật, model **luôn dự đoán khoản vay tương lai**.
- Chia ngẫu nhiên cho model học từ năm 2017 để đoán năm 2014 → kết quả đẹp hơn thực tế.

### 8.3. Stratified split

Khi chia ngẫu nhiên, giữ **cùng tỉ lệ nhãn** ở mỗi tập (ví dụ 20% vỡ nợ ở cả train, validation, test). Tập nhỏ mà không stratify có thể bị lệch, ví dụ test chỉ có 15% vỡ nợ.

### 8.4. Fit trên train, transform trên tập còn lại

**Ví dụ chuẩn hóa `annual_inc`:**

| | Đúng | Sai |
|---|---|---|
| Tính `μ`, `σ` từ | **Chỉ train** | Toàn bộ dữ liệu |
| Áp dụng cho | Train, validation, test | Train, validation, test |

**Vì sao cách "sai" là leakage:** nếu tập test có nhiều khách thu nhập cao, `μ` tính trên toàn bộ dữ liệu đã "biết" điều đó. Khi chạy thật, bạn không thể tính `μ` từ những khách hàng chưa xuất hiện.

Quy tắc áp dụng cho **mọi** bước tiền xử lý có "học" từ dữ liệu: chuẩn hóa, điền giá trị thiếu bằng mean/median, mã hóa phân loại, chọn feature.

### Ghi nhớ

> **Split trước → fit trên train → transform phần còn lại.** Test chỉ dùng **một lần**.

---

## 9. Dữ liệu thay đổi theo thời gian (drift)

### Khái niệm

| Loại | Ý nghĩa | Ví dụ |
|---|---|---|
| **Data drift** | Phân phối **đầu vào** thay đổi | Lending Club mở rộng sang nhóm khách thu nhập thấp hơn |
| **Concept drift** | Quan hệ **giữa đầu vào và nhãn** thay đổi | Trước COVID, nhân viên nhà hàng ít rủi ro. Trong COVID, rủi ro tăng vọt dù hồ sơ không đổi |

### Vì sao quan trọng

Model học từ quá khứ. Khi thế giới thay đổi, model **âm thầm kém đi** mà không báo lỗi. Đây là lý do phải **theo dõi model sau khi triển khai** (phần ML Engineering ở các bước sau).

**PSI (Population Stability Index)** là chỉ số chuẩn trong ngành tín dụng để đo mức thay đổi của phân phối:

| PSI | Ý nghĩa |
|---|---|
| < 0,1 | Ổn định |
| 0,1 – 0,25 | Thay đổi vừa, cần theo dõi |
| > 0,25 | Thay đổi lớn, cần xem xét train lại |

### Ghi nhớ

> Một model tốt hôm nay chưa chắc tốt năm sau. Phải **đo** để biết.

---

## 10. Công bằng và feature nhạy cảm

### Khái niệm

Trong tín dụng, luật nhiều nước (ví dụ ECOA ở Mỹ) **cấm** phân biệt dựa trên giới tính, chủng tộc, tôn giáo, tình trạng hôn nhân, tuổi (trừ một số trường hợp)...

### Bẫy: biến đại diện (proxy)

Dù đã bỏ cột "chủng tộc", model vẫn có thể **học gián tiếp** qua cột khác.

**Ví dụ:** `zip_code`. Ở nhiều thành phố, khu dân cư gắn với nhóm chủng tộc. Model dùng mã bưu điện có thể vô tình phân biệt đối xử.

### Ghi nhớ

> Bỏ cột nhạy cảm **chưa đủ**. Cần kiểm tra các cột có thể là **proxy** cho thông tin nhạy cảm.

---

## 11. Checklist trước khi train

Chép checklist này và dùng cho mọi project:

- [ ] Mỗi hàng là gì? Một thực thể có xuất hiện nhiều lần không?
- [ ] Thời điểm dự đoán là khi nào?
- [ ] Đã loại mọi cột chỉ biết **sau** thời điểm dự đoán chưa?
- [ ] Nhãn được định nghĩa thế nào? Đã loại dữ liệu chưa biết kết cục chưa?
- [ ] Tỉ lệ các lớp là bao nhiêu? Baseline accuracy là bao nhiêu?
- [ ] Mỗi cột thuộc loại gì: số, nominal, ordinal, thời gian, văn bản?
- [ ] Cột nào thiếu dữ liệu? **Vì sao** thiếu?
- [ ] Có giá trị trùng, ngoại lai, vô lý không?
- [ ] Phân phối có lệch không? Thang đo có chênh lệch không?
- [ ] Feature nào liên quan đến nhãn? Có quan hệ phi tuyến không? Có đa cộng tuyến không?
- [ ] Chia dữ liệu theo thời gian hay ngẫu nhiên? Có stratify không?
- [ ] Mọi bước tiền xử lý đều fit **chỉ trên train** chưa?
- [ ] Có cột nhạy cảm hoặc proxy nào không?

---

## 12. Bài tập tự kiểm tra

Tự trả lời trước, sau đó mới xem đáp án.

**Câu 1.** Ba cột sau, cột nào là leakage?
- a) `annual_inc`: thu nhập năm khách khai trong hồ sơ
- b) `last_pymnt_amnt`: số tiền của lần trả gần nhất
- c) `int_rate`: lãi suất Lending Club đặt cho khoản vay

**Câu 2.** `purpose` có các giá trị `car`, `wedding`, `house`, `medical`. Bạn mã hóa thành `1, 2, 3, 4`. Sai ở đâu?

**Câu 3.** Cột `mths_since_last_record` (số tháng kể từ lần có hồ sơ công khai xấu, ví dụ phá sản) bị thiếu 85%. Bạn có nên xóa cột này không?

**Câu 4.** Bạn chia dữ liệu ngẫu nhiên, đạt AUC 0,72 trên test. Một bạn khác chia theo thời gian, đạt AUC 0,68. Model của ai tốt hơn?

**Câu 5.** Bạn điền giá trị thiếu của `dti` bằng median của toàn bộ dataset trước khi chia train/test. Có vấn đề gì không?

---

<details>
<summary><b>Đáp án (bấm để mở)</b></summary>

**Câu 1.**
- a) `annual_inc`: **không phải leakage**. Khách khai lúc nộp đơn.
- b) `last_pymnt_amnt`: **leakage**. Chỉ có sau khi khoản vay chạy.
- c) `int_rate`: **không phải leakage theo thời gian**, vì lãi suất được đặt lúc duyệt. Nhưng lãi suất là **đầu ra của mô hình đánh giá rủi ro của chính Lending Club** (grade → lãi suất). Nếu sản phẩm của bạn là bước **đánh giá rủi ro để quyết định duyệt và định giá**, thì dùng `int_rate` là vòng lặp: dùng kết quả đánh giá rủi ro để đánh giá rủi ro. Cần quyết định rõ và ghi lại trong problem statement. Điều tương tự áp dụng cho `grade` và `sub_grade`.

**Câu 2.** `purpose` là **nominal**. Mã hóa `1, 2, 3, 4` khiến model hiểu `medical = 4 × car` và `wedding` nằm "giữa" `car` và `house`. Phải dùng **one-hot encoding**.

**Câu 3.** **Không nên xóa ngay.** Thiếu vì khách **chưa từng có hồ sơ xấu**, nên việc thiếu là MNAR và mang thông tin. Nên tạo cột `has_public_record` (0/1) và kiểm tra tỉ lệ vỡ nợ giữa hai nhóm.

**Câu 4.** Không so sánh được, vì hai con số đo **hai thứ khác nhau**. AUC 0,68 chia theo thời gian **gần với hiệu năng khi chạy thật hơn**. AUC 0,72 chia ngẫu nhiên có thể bị thổi phồng do model học từ tương lai.

**Câu 5.** Có, đây là **leakage dạng 3**. Median đã dùng thông tin của tập test. Phải tính median **chỉ trên train**, rồi dùng chính giá trị đó để điền cho validation và test.

</details>
