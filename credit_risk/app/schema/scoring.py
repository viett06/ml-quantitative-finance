from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Decision = Literal["approve", "review", "decline"]
HomeOwnership = Literal["MORTGAGE", "RENT", "OWN", "OTHER"]
VerificationStatus = Literal["Not Verified", "Source Verified", "Verified"]
Purpose = Literal[
    "debt_consolidation", "credit_card", "home_improvement", "major_purchase", "car", "medical", "moving",
    "house", "vacation", "wedding", "renewable_energy", "small_business", "educational", "other",
]
Count = Annotated[float | None, Field(ge=0, le=1_000)]
Months = Annotated[float | None, Field(ge=0, le=1_200)]
Money = Annotated[float | None, Field(ge=0, le=100_000_000)]
Percent = Annotated[float | None, Field(ge=0, le=1_000)]


class ApplicationIn(BaseModel):
    """Hồ sơ vay 36 tháng tại thời điểm nộp đơn.

    Chỉ gồm thông tin ngân hàng biết **trước** khi duyệt (không có leakage). Trường nào bỏ trống
    được điền bằng median của tập train, đúng như lúc huấn luyện.
    """

    model_config = ConfigDict(extra="forbid")

    # --- Khoản vay và người vay (nên điền) ---
    loan_amnt: float = Field(ge=500, le=40_000, description="Số tiền xin vay (USD)")
    purpose: Purpose = Field(description="Mục đích vay")
    annual_inc: float = Field(gt=0, le=10_000_000, description="Thu nhập năm tự khai (USD)")
    emp_length_yrs: float | None = Field(default=None, ge=0, le=10, description="Số năm làm việc (10 = từ 10 năm trở lên); bỏ trống nếu không khai")
    home_ownership: HomeOwnership = Field(description="Tình trạng nhà ở")
    verification_status: VerificationStatus = Field(description="Thu nhập đã được xác minh chưa")
    dti: float | None = Field(default=None, ge=0, le=100, description="Tổng nợ hằng tháng / thu nhập tháng (%)")
    fico_range_low: float = Field(ge=300, le=850, description="Điểm FICO (cận dưới) lúc nộp đơn")

    # --- Lịch sử tín dụng (tùy chọn) ---
    inq_last_6mths: Count = Field(default=None, description="Số lần bị tra cứu tín dụng trong 6 tháng")
    delinq_2yrs: Count = Field(default=None, description="Số lần trễ hạn 30+ ngày trong 2 năm")
    pub_rec: Count = Field(default=None, description="Số hồ sơ công khai xấu")
    pub_rec_bankruptcies: Count = Field(default=None, description="Số lần phá sản")
    tax_liens: Count = None
    collections_12_mths_ex_med: Count = None
    chargeoff_within_12_mths: Count = None
    mths_since_last_delinq: Months = Field(default=None, description="Số tháng từ lần trễ hạn gần nhất; bỏ trống nếu chưa từng")
    mths_since_last_record: Months = None
    mths_since_last_major_derog: Months = None
    mths_since_recent_bc_dlq: Months = None
    mths_since_recent_revol_delinq: Months = None
    mths_since_recent_inq: Months = Field(default=None, description="Số tháng từ lần bị tra cứu gần nhất; bỏ trống nếu chưa từng")
    num_accts_ever_120_pd: Count = None
    num_tl_120dpd_2m: Count = None
    num_tl_90g_dpd_24m: Count = None
    pct_tl_nvr_dlq: Percent = None

    # --- Tài khoản và dư nợ (tùy chọn) ---
    revol_bal: Money = Field(default=None, description="Dư nợ quay vòng (thẻ tín dụng)")
    revol_util: Percent = Field(default=None, description="Tỉ lệ dùng hạn mức quay vòng (%)")
    total_acc: Count = None
    total_rev_hi_lim: Money = None
    tot_coll_amt: Money = None
    acc_open_past_24mths: Count = Field(default=None, description="Số tài khoản mở trong 24 tháng")
    avg_cur_bal: Money = None
    bc_open_to_buy: Money = None
    bc_util: Percent = None
    mo_sin_old_il_acct: Months = None
    mo_sin_old_rev_tl_op: Months = Field(default=None, description="Tuổi của tài khoản quay vòng lâu nhất (tháng)")
    mo_sin_rcnt_rev_tl_op: Months = None
    mo_sin_rcnt_tl: Months = None
    mort_acc: Count = Field(default=None, description="Số khoản vay thế chấp")
    mths_since_recent_bc: Months = None
    num_actv_bc_tl: Count = None
    num_actv_rev_tl: Count = None
    num_bc_sats: Count = None
    num_bc_tl: Count = None
    num_il_tl: Count = None
    num_op_rev_tl: Count = None
    num_rev_accts: Count = None
    num_sats: Count = None
    num_tl_op_past_12m: Count = None
    percent_bc_gt_75: Percent = None
    tot_hi_cred_lim: Money = None
    total_bal_ex_mort: Money = None
    total_bc_limit: Money = None
    total_il_high_credit_limit: Money = None


class Reason(BaseModel):
    feature: str
    value: float | str | None
    # Đóng góp vào log-odds so với một hồ sơ trung bình: dương = tăng rủi ro.
    contribution: float


class Reasons(BaseModel):
    increase_risk: list[Reason]
    decrease_risk: list[Reason]


class ScoreResult(BaseModel):
    id: int
    created_at: datetime
    model_version: str
    pd: float = Field(description="Xác suất vỡ nợ đã calibration")
    decision: Decision
    threshold: float
    review_band: float
    reasons: Reasons


class ApplicationDetail(ScoreResult):
    applicant: dict


class ApplicationPage(BaseModel):
    total: int
    items: list[ScoreResult]


class FieldInfo(BaseModel):
    name: str
    kind: Literal["numeric", "categorical"]
    required: bool
    description: str | None
    default: float | None = Field(description="Median của tập train, dùng khi bỏ trống")
    options: list[str] | None = None


class ProfitRow(BaseModel):
    approval_rate: float
    default_rate_model: float
    profit_model: float
    profit_sub_grade: float


class CalibrationRow(BaseModel):
    n: int
    predicted: float
    observed: float


class ModelInfo(BaseModel):
    version: str
    algorithm: str
    scope: str
    trained_at: str
    threshold: float
    review_band: float
    test_auc: float
    test_ks: float
    benchmark_sub_grade_auc: float
    challenger_gbm_auc: float
    test_default_rate: float
    profit_by_approval_rate: list[ProfitRow]
    calibration: list[CalibrationRow]
    top_weights: dict[str, float]


class FeatureDrift(BaseModel):
    feature: str
    psi: float
    status: Literal["stable", "watch", "shifted"]


class DriftReport(BaseModel):
    status: Literal["ok", "insufficient_data"]
    window: int
    samples: int
    features: list[FeatureDrift]
