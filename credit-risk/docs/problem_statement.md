# Problem Statement — Credit Risk Scoring System

**Dataset dự kiến:** Lending Club (khoản vay cá nhân tại Mỹ, có ngày giải ngân, số tiền vay, lãi suất, số tiền thu hồi).

---

## 1. Người dùng và quyết định

**Câu hỏi:** Người dùng là ai? Họ ra quyết định gì nhờ model?

- **Người dùng:** nhân viên tín dụng (bộ phận duyệt vay) của ngân hàng / công ty cho vay.
- **Quyết định họ đưa ra:** duyệt hay từ chối một đơn vay mới.
- **Model hỗ trợ quyết định đó như thế nào:** model ước lượng xác suất vỡ nợ (PD) của khách hàng từ thông tin trong hồ sơ vay. Nhân viên tín dụng dùng PD, cùng chính sách rủi ro của ngân hàng, để duyệt hay từ chối. Model **hỗ trợ**, không tự động ra quyết định.

---

## 2. Đầu vào và đầu ra của model

**Câu hỏi:** Model nhận gì, trả ra gì? Đầu ra là nhãn 0/1 hay xác suất, và vì sao?

- **Đầu vào (input):** chỉ những thông tin **đã biết tại thời điểm nộp đơn**:
  - Khoản vay: số tiền vay, kỳ hạn (36 hoặc 60 tháng), mục đích vay.
  - Tài chính: thu nhập năm, tỉ lệ nợ trên thu nhập (DTI), số năm làm việc, tình trạng nhà ở.
  - Lịch sử tín dụng **trước khi nộp đơn**: điểm FICO, số lần trễ hạn trong 2 năm qua, số tài khoản tín dụng đang mở, mức sử dụng hạn mức thẻ.
- **Đầu ra (output):** **xác suất vỡ nợ PD ∈ [0, 1]**, ví dụ PD = 0.18 nghĩa là ước tính 18% khả năng vỡ nợ.
- **Vì sao chọn dạng đầu ra này:** nếu chỉ có nhãn 0/1, nhân viên tín dụng không biết rủi ro của khách hàng cao hay thấp đến đâu. Có xác suất thì:
  - xếp hạng được khách hàng từ ít rủi ro đến nhiều rủi ro;
  - ngân hàng tự chọn **ngưỡng duyệt** theo khẩu vị rủi ro, và đổi ngưỡng mà không cần train lại model;
  - tính được lỗ kỳ vọng: `EL = PD × LGD × EAD` (LGD: tỉ lệ mất khi vỡ nợ, EAD: dư nợ tại thời điểm vỡ nợ).

  Quyết định "cho vay / không cho vay" là **bước sau model**: `PD < ngưỡng → duyệt`.

---

## 3. Định nghĩa nhãn "vỡ nợ"

**Câu hỏi:** Khoản vay nào tính là vỡ nợ (`y = 1`), khoản nào là trả tốt (`y = 0`)?
Khoản vay đang trong thời hạn trả (chưa kết thúc) thì xử lý thế nào?

- **`y = 1` (vỡ nợ):** khách hàng không trả được khoản vay theo lịch đã thỏa thuận và khoản vay bị xóa nợ. Trong Lending Club là `loan_status` = **Charged Off** hoặc **Default**.
- **`y = 0` (trả tốt):** khách hàng trả đủ toàn bộ khoản vay. Trong Lending Club là `loan_status` = **Fully Paid**.
- **Khoản vay chưa kết thúc:** (`Current`, `In Grace Period`, `Late (16–30 days)`, `Late (31–120 days)`) → **loại khỏi tập train/test**.
- **Lý do:** khoản vay chưa kết thúc thì **chưa biết kết cục**. Một khoản đang trả đúng hạn ở tháng thứ 6 vẫn có thể vỡ nợ ở tháng thứ 30. Gán nó là `y = 0` sẽ làm model đánh giá thấp rủi ro.
  - **Hệ quả cần lưu ý:** chỉ giữ khoản vay đã kết thúc thì dữ liệu nghiêng về các khoản vay cũ. Vì vậy chỉ nên lấy các khoản giải ngân đủ lâu để phần lớn đã kết thúc, và chia train/test **theo thời gian giải ngân**.

---

## 4. Thông tin bị cấm dùng (data leakage)

**Câu hỏi:** Liệt kê 3 thông tin chỉ biết được **sau** thời điểm duyệt vay, nên không được dùng làm feature.

| # | Thông tin bị cấm | Vì sao chỉ biết sau khi duyệt vay |
|---|---|---|
| 1 | `total_pymnt`, `total_rec_prncp` (tổng tiền khách đã trả) | Chỉ phát sinh sau khi giải ngân. Khách vỡ nợ thì trả ít, nên cột này gần như "chép đáp án" |
| 2 | `recoveries`, `collection_recovery_fee` (tiền thu hồi sau vỡ nợ) | Chỉ khác 0 **khi đã vỡ nợ** → lộ thẳng nhãn |
| 3 | `last_fico_range_high/low`, `last_pymnt_d` (điểm FICO mới nhất, ngày trả gần nhất) | Được cập nhật trong suốt thời gian vay, phản ánh tình trạng *sau* khi duyệt |

> Quy tắc chung: với mỗi cột, hỏi **"Lúc khách vừa nộp đơn, ngân hàng đã biết giá trị này chưa?"** Chưa biết thì loại.

---

## 5. Thước đo thành công

**Câu hỏi:** Nếu chỉ được chọn một con số để đánh giá sản phẩm thành công, bạn chọn gì? Vì sao không phải accuracy?

- **Con số tôi chọn:** **lợi nhuận kỳ vọng của danh mục cho vay** khi duyệt theo ngưỡng PD của model, đo trên tập test **ở giai đoạn thời gian sau tập train**.
- **Vì sao:** ngân hàng không cần đoán đúng nhiều nhất, mà cần **kiếm được nhiều tiền nhất với rủi ro chấp nhận được**. Hai loại lỗi tốn chi phí rất khác nhau:
  - Duyệt nhầm khách sẽ vỡ nợ → **mất phần lớn tiền gốc**.
  - Từ chối nhầm khách tốt → chỉ **mất tiền lãi** lẽ ra thu được.
  - Lợi nhuận kỳ vọng phản ánh đúng sự chênh lệch này.
  - Để đo chất lượng của riêng model (độc lập với ngưỡng), dùng thêm **ROC-AUC / KS**, là các chỉ số chuẩn trong ngành tín dụng.
- **Vì sao không phải accuracy:** khoảng 80% khoản vay trong Lending Club là Fully Paid. Một "model" duyệt tất cả mọi người đã đạt accuracy ~80% mà không phát hiện được khách hàng rủi ro nào. Ngoài ra, accuracy coi hai loại lỗi có giá như nhau, trong khi thực tế chênh lệch rất lớn.
