# Quyết định về các cột dữ liệu

> File này được tạo tự động bởi `notebooks/01_label_and_leakage.ipynb`. Không sửa tay; sửa trong notebook rồi chạy lại.

- Số khoản vay sau khi lọc: **776,277**
- Tỉ lệ vỡ nợ: **15.15%**
- Snapshot dữ liệu: **2019-03**

## ❌ Leakage — loại (38 cột)

| Cột | Lý do | AUC một cột | % thiếu |
|---|---|---|---|
| `collection_recovery_fee` | Phí thu hồi nợ | 0.859 | 0.0 |
| `debt_settlement_flag` | Khách đã thỏa thuận tất toán nợ | 0.557 | 0.0 |
| `debt_settlement_flag_date` | Ngày thỏa thuận tất toán | 0.988 | 98.3 |
| `deferral_term` | Số kỳ được hoãn trả |  | 99.8 |
| `hardship_amount` | Số tiền hỗ trợ |  | 99.8 |
| `hardship_dpd` | Số ngày quá hạn lúc vào chương trình |  | 99.8 |
| `hardship_end_date` | Ngày kết thúc hỗ trợ |  | 99.8 |
| `hardship_flag` | Khách đang trong chương trình hỗ trợ khó khăn | 0.500 | 0.0 |
| `hardship_last_payment_amount` | Lần trả cuối lúc vào chương trình |  | 99.8 |
| `hardship_length` | Độ dài chương trình hỗ trợ |  | 99.8 |
| `hardship_loan_status` | Trạng thái khoản vay lúc vào chương trình |  | 99.8 |
| `hardship_payoff_balance_amount` | Dư nợ lúc vào chương trình |  | 99.8 |
| `hardship_reason` | Lý do gặp khó khăn |  | 99.8 |
| `hardship_start_date` | Ngày bắt đầu hỗ trợ |  | 99.8 |
| `hardship_status` | Trạng thái hỗ trợ |  | 99.8 |
| `hardship_type` | Loại hỗ trợ khó khăn |  | 99.8 |
| `last_credit_pull_d` | Lần gần nhất Lending Club kiểm tra tín dụng | 0.794 | 0.0 |
| `last_fico_range_high` | Điểm FICO cập nhật gần nhất | 0.918 | 0.0 |
| `last_fico_range_low` | Điểm FICO cập nhật gần nhất | 0.918 | 0.0 |
| `last_pymnt_amnt` | Số tiền lần trả gần nhất | 0.765 | 0.0 |
| `last_pymnt_d` | Ngày trả nợ gần nhất | 0.646 | 0.1 |
| `next_pymnt_d` | Ngày trả nợ kế tiếp |  | 100.0 |
| `orig_projected_additional_accrued_interest` | Lãi dự kiến phát sinh thêm do hỗ trợ |  | 99.8 |
| `out_prncp` | Dư nợ gốc còn lại, thay đổi theo quá trình trả nợ | 0.500 | 0.0 |
| `out_prncp_inv` | Dư nợ gốc còn lại (phần nhà đầu tư) | 0.500 | 0.0 |
| `payment_plan_start_date` | Ngày bắt đầu kế hoạch trả nợ |  | 99.8 |
| `pymnt_plan` | Có kế hoạch trả nợ đặc biệt (phát sinh khi gặp khó khăn) | 0.500 | 0.0 |
| `recoveries` | Tiền thu hồi sau khi vỡ nợ | 0.894 | 0.0 |
| `settlement_amount` | Số tiền tất toán | 0.606 | 98.3 |
| `settlement_date` | Ngày tất toán | 0.980 | 98.3 |
| `settlement_percentage` | Tỉ lệ tất toán | 0.630 | 98.3 |
| `settlement_status` | Trạng thái tất toán | 0.901 | 98.3 |
| `settlement_term` | Kỳ hạn tất toán | 0.516 | 98.3 |
| `total_pymnt` | Tổng tiền khách đã trả | 0.738 | 0.0 |
| `total_pymnt_inv` | Tổng tiền đã trả (phần nhà đầu tư) | 0.738 | 0.0 |
| `total_rec_int` | Tổng tiền lãi đã thu | 0.513 | 0.0 |
| `total_rec_late_fee` | Phí trả chậm đã thu | 0.550 | 0.0 |
| `total_rec_prncp` | Tổng tiền gốc đã thu | 0.831 | 0.0 |

## 🗂️ Metadata — không phải feature (8 cột)

| Cột | Lý do | AUC một cột | % thiếu |
|---|---|---|---|
| `desc` | Mô tả tự do của khách, phần lớn rỗng |  | 84.1 |
| `id` | Mã khoản vay |  | 0.0 |
| `issue_d` | Dùng để chia dữ liệu theo thời gian, không dùng làm feature | 0.525 | 0.0 |
| `loan_status` | Nguồn của nhãn y |  | 0.0 |
| `member_id` | Mã khách hàng (rỗng) |  | 100.0 |
| `policy_code` | Hằng số | 0.500 | 0.0 |
| `title` | Tiêu đề khách tự đặt, trùng ý nghĩa với purpose |  | 0.9 |
| `url` | Đường link khoản vay |  | 0.0 |

## ⚠️ Cần quyết định (11 cột)

| Cột | Lý do | AUC một cột | % thiếu |
|---|---|---|---|
| `addr_state` | Bang cư trú → có thể là proxy | 0.532 | 0.0 |
| `disbursement_method` | Chỉ xuất hiện từ khoảng 2017 | 0.501 | 0.0 |
| `emp_title` | Văn bản tự do, hàng trăm nghìn giá trị khác nhau |  | 6.6 |
| `funded_amnt` | Số tiền được duyệt, gần như trùng loan_amnt | 0.504 | 0.0 |
| `funded_amnt_inv` | Số tiền nhà đầu tư rót, biết sau khi đăng khoản vay lên sàn | 0.503 | 0.0 |
| `grade` | Hạng rủi ro do Lending Club chấm → đầu ra của mô hình cũ | 0.662 | 0.0 |
| `initial_list_status` | Cách Lending Club phân bổ khoản vay cho nhà đầu tư | 0.523 | 0.0 |
| `installment` | Tính từ loan_amnt, int_rate, term → mang thông tin của int_rate | 0.510 | 0.0 |
| `int_rate` | Lãi suất do mô hình rủi ro của Lending Club đặt → dùng là 'chép' mô hình cũ | 0.666 | 0.0 |
| `sub_grade` | Hạng rủi ro chi tiết → đầu ra của mô hình cũ | 0.671 | 0.0 |
| `zip_code` | 3 số đầu mã bưu điện → có thể là proxy cho chủng tộc/thu nhập |  | 0.0 |

## ✅ Dùng được (94 cột)

| Cột | Lý do | AUC một cột | % thiếu |
|---|---|---|---|
| `acc_now_delinq` | Có tại thời điểm nộp đơn | 0.500 | 0.0 |
| `acc_open_past_24mths` | Có tại thời điểm nộp đơn | 0.578 | 6.1 |
| `all_util` | Có tại thời điểm nộp đơn | 0.558 | 86.5 |
| `annual_inc` | Có tại thời điểm nộp đơn | 0.566 | 0.0 |
| `annual_inc_joint` | Có tại thời điểm nộp đơn |  | 99.8 |
| `application_type` | Có tại thời điểm nộp đơn | 0.500 | 0.0 |
| `avg_cur_bal` | Có tại thời điểm nộp đơn | 0.564 | 8.7 |
| `bc_open_to_buy` | Có tại thời điểm nộp đơn | 0.575 | 7.0 |
| `bc_util` | Có tại thời điểm nộp đơn | 0.549 | 7.1 |
| `chargeoff_within_12_mths` | Có tại thời điểm nộp đơn | 0.500 | 0.0 |
| `collections_12_mths_ex_med` | Có tại thời điểm nộp đơn | 0.502 | 0.0 |
| `delinq_2yrs` | Có tại thời điểm nộp đơn | 0.507 | 0.0 |
| `delinq_amnt` | Có tại thời điểm nộp đơn | 0.500 | 0.0 |
| `dti` | Có tại thời điểm nộp đơn | 0.565 | 0.0 |
| `dti_joint` | Có tại thời điểm nộp đơn |  | 99.8 |
| `earliest_cr_line` | Có tại thời điểm nộp đơn |  | 0.0 |
| `emp_length` | Có tại thời điểm nộp đơn | 0.512 | 5.8 |
| `fico_range_high` | Có tại thời điểm nộp đơn | 0.595 | 0.0 |
| `fico_range_low` | Có tại thời điểm nộp đơn | 0.595 | 0.0 |
| `home_ownership` | Có tại thời điểm nộp đơn | 0.546 | 0.0 |
| `il_util` | Có tại thời điểm nộp đơn | 0.559 | 88.4 |
| `inq_fi` | Có tại thời điểm nộp đơn | 0.548 | 86.5 |
| `inq_last_12m` | Có tại thời điểm nộp đơn | 0.572 | 86.5 |
| `inq_last_6mths` | Có tại thời điểm nộp đơn | 0.552 | 0.0 |
| `loan_amnt` | Có tại thời điểm nộp đơn | 0.505 | 0.0 |
| `max_bal_bc` | Có tại thời điểm nộp đơn | 0.564 | 86.5 |
| `mo_sin_old_il_acct` | Có tại thời điểm nộp đơn | 0.529 | 11.9 |
| `mo_sin_old_rev_tl_op` | Có tại thời điểm nộp đơn | 0.549 | 8.7 |
| `mo_sin_rcnt_rev_tl_op` | Có tại thời điểm nộp đơn | 0.552 | 8.7 |
| `mo_sin_rcnt_tl` | Có tại thời điểm nộp đơn | 0.557 | 8.7 |
| `mort_acc` | Có tại thời điểm nộp đơn | 0.554 | 6.1 |
| `mths_since_last_delinq` | Có tại thời điểm nộp đơn | 0.508 | 51.3 |
| `mths_since_last_major_derog` | Có tại thời điểm nộp đơn | 0.501 | 74.9 |
| `mths_since_last_record` | Có tại thời điểm nộp đơn | 0.522 | 84.2 |
| `mths_since_rcnt_il` | Có tại thời điểm nộp đơn | 0.574 | 86.9 |
| `mths_since_recent_bc` | Có tại thời điểm nộp đơn | 0.551 | 6.9 |
| `mths_since_recent_bc_dlq` | Có tại thời điểm nộp đơn | 0.503 | 76.7 |
| `mths_since_recent_inq` | Có tại thời điểm nộp đơn | 0.546 | 16.1 |
| `mths_since_recent_revol_delinq` | Có tại thời điểm nộp đơn | 0.505 | 67.3 |
| `num_accts_ever_120_pd` | Có tại thời điểm nộp đơn | 0.510 | 8.7 |
| `num_actv_bc_tl` | Có tại thời điểm nộp đơn | 0.519 | 8.7 |
| `num_actv_rev_tl` | Có tại thời điểm nộp đơn | 0.543 | 8.7 |
| `num_bc_sats` | Có tại thời điểm nộp đơn | 0.502 | 7.2 |
| `num_bc_tl` | Có tại thời điểm nộp đơn | 0.513 | 8.7 |
| `num_il_tl` | Có tại thời điểm nộp đơn | 0.508 | 8.7 |
| `num_op_rev_tl` | Có tại thời điểm nộp đơn | 0.520 | 8.7 |
| `num_rev_accts` | Có tại thời điểm nộp đơn | 0.506 | 8.7 |
| `num_rev_tl_bal_gt_0` | Có tại thời điểm nộp đơn | 0.543 | 8.7 |
| `num_sats` | Có tại thời điểm nộp đơn | 0.511 | 7.2 |
| `num_tl_120dpd_2m` | Có tại thời điểm nộp đơn | 0.500 | 12.1 |
| `num_tl_30dpd` | Có tại thời điểm nộp đơn | 0.500 | 8.7 |
| `num_tl_90g_dpd_24m` | Có tại thời điểm nộp đơn | 0.503 | 8.7 |
| `num_tl_op_past_12m` | Có tại thời điểm nộp đơn | 0.571 | 8.7 |
| `open_acc` | Có tại thời điểm nộp đơn | 0.510 | 0.0 |
| `open_acc_6m` | Có tại thời điểm nộp đơn | 0.569 | 86.5 |
| `open_act_il` | Có tại thời điểm nộp đơn | 0.511 | 86.5 |
| `open_il_12m` | Có tại thời điểm nộp đơn | 0.563 | 86.5 |
| `open_il_24m` | Có tại thời điểm nộp đơn | 0.562 | 86.5 |
| `open_rv_12m` | Có tại thời điểm nộp đơn | 0.571 | 86.5 |
| `open_rv_24m` | Có tại thời điểm nộp đơn | 0.591 | 86.5 |
| `pct_tl_nvr_dlq` | Có tại thời điểm nộp đơn | 0.506 | 8.7 |
| `percent_bc_gt_75` | Có tại thời điểm nộp đơn | 0.551 | 7.0 |
| `pub_rec` | Có tại thời điểm nộp đơn | 0.513 | 0.0 |
| `pub_rec_bankruptcies` | Có tại thời điểm nộp đơn | 0.510 | 0.1 |
| `purpose` | Có tại thời điểm nộp đơn | 0.538 | 0.0 |
| `revol_bal` | Có tại thời điểm nộp đơn | 0.525 | 0.0 |
| `revol_bal_joint` | Có tại thời điểm nộp đơn |  | 100.0 |
| `revol_util` | Có tại thời điểm nộp đơn | 0.541 | 0.1 |
| `sec_app_chargeoff_within_12_mths` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_collections_12_mths_ex_med` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_earliest_cr_line` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_fico_range_high` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_fico_range_low` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_inq_last_6mths` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_mort_acc` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_mths_since_last_major_derog` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_num_rev_accts` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_open_acc` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_open_act_il` | Có tại thời điểm nộp đơn |  | 100.0 |
| `sec_app_revol_util` | Có tại thời điểm nộp đơn |  | 100.0 |
| `tax_liens` | Có tại thời điểm nộp đơn | 0.501 | 0.0 |
| `term` | Có tại thời điểm nộp đơn | 0.533 | 0.0 |
| `tot_coll_amt` | Có tại thời điểm nộp đơn | 0.509 | 8.7 |
| `tot_cur_bal` | Có tại thời điểm nộp đơn | 0.556 | 8.7 |
| `tot_hi_cred_lim` | Có tại thời điểm nộp đơn | 0.567 | 8.7 |
| `total_acc` | Có tại thời điểm nộp đơn | 0.516 | 0.0 |
| `total_bal_ex_mort` | Có tại thời điểm nộp đơn | 0.515 | 6.1 |
| `total_bal_il` | Có tại thời điểm nộp đơn | 0.508 | 86.5 |
| `total_bc_limit` | Có tại thời điểm nộp đơn | 0.570 | 6.1 |
| `total_cu_tl` | Có tại thời điểm nộp đơn | 0.507 | 86.5 |
| `total_il_high_credit_limit` | Có tại thời điểm nộp đơn | 0.511 | 8.7 |
| `total_rev_hi_lim` | Có tại thời điểm nộp đơn | 0.559 | 8.7 |
| `verification_status` | Có tại thời điểm nộp đơn | 0.556 | 0.0 |
| `verification_status_joint` | Có tại thời điểm nộp đơn |  | 99.8 |
