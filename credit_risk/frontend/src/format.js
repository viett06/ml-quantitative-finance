export const pct = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`

export const usdMillions = (value) =>
  `${(value / 1e6).toLocaleString('vi-VN', { maximumFractionDigits: 1 })} tr $`

export const dateTime = (iso) => new Date(iso).toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' })

export const DECISIONS = {
  approve: { label: 'Duyệt', tone: 'good' },
  review: { label: 'Xem xét thủ công', tone: 'warn' },
  decline: { label: 'Từ chối', tone: 'bad' },
}

// Tên hiển thị cho các trường hay gặp; trường khác hiện tên gốc.
export const FIELD_LABELS = {
  loan_amnt: 'Số tiền vay (USD)',
  purpose: 'Mục đích vay',
  annual_inc: 'Thu nhập năm (USD)',
  emp_length_yrs: 'Số năm làm việc',
  home_ownership: 'Nhà ở',
  verification_status: 'Xác minh thu nhập',
  dti: 'Nợ / thu nhập (DTI, %)',
  fico_range_low: 'Điểm FICO',
  inq_last_6mths: 'Lần tra cứu tín dụng (6 tháng)',
  delinq_2yrs: 'Lần trễ hạn 30+ ngày (2 năm)',
  revol_util: 'Tỉ lệ dùng hạn mức thẻ (%)',
  revol_bal: 'Dư nợ thẻ (USD)',
  acc_open_past_24mths: 'Tài khoản mở trong 24 tháng',
  mort_acc: 'Số khoản vay thế chấp',
  mths_since_last_delinq: 'Tháng từ lần trễ hạn gần nhất',
  mths_since_recent_inq: 'Tháng từ lần tra cứu gần nhất',
  pub_rec_bankruptcies: 'Số lần phá sản',
  mo_sin_old_rev_tl_op: 'Tuổi tài khoản thẻ lâu nhất (tháng)',
}

export const fieldLabel = (name) => FIELD_LABELS[name] || name

export const OPTION_LABELS = {
  debt_consolidation: 'Gộp nợ', credit_card: 'Trả nợ thẻ', home_improvement: 'Sửa nhà', major_purchase: 'Mua sắm lớn',
  car: 'Mua xe', medical: 'Y tế', moving: 'Chuyển nhà', house: 'Mua nhà', vacation: 'Du lịch', wedding: 'Cưới hỏi',
  renewable_energy: 'Năng lượng tái tạo', small_business: 'Kinh doanh nhỏ', educational: 'Học tập', other: 'Khác',
  MORTGAGE: 'Đang trả góp nhà', RENT: 'Thuê nhà', OWN: 'Sở hữu nhà', OTHER: 'Khác',
  'Not Verified': 'Chưa xác minh', 'Source Verified': 'Đã xác minh nguồn', Verified: 'Đã xác minh',
}
