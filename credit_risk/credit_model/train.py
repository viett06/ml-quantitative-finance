"""Train, verify, calibrate and evaluate the credit scoring model, then write the artifact.

    python -m credit_model.train            # from the credit_risk/ folder

Inputs come from notebooks/02_split_and_eda.ipynb (data/processed/splits/). Realised profit per
loan (total_pymnt − funded_amnt) is read from the raw data for evaluation only, never as a feature.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from credit_model import metrics
from credit_model.calibration import fit_platt
from credit_model.logistic_regression import LogisticRegressionGD
from credit_model.model import CreditScoringModel
from credit_model.preprocessing import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
RAW_PARQUET = ROOT / "data" / "raw" / "accepted.parquet"
L2_GRID = [1e-5, 1e-4, 1e-3, 1e-2]
PSI_FEATURES = 10


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sub_grade_rank(sub_grade: pd.Series) -> np.ndarray:
    """A1 → 0 … G5 → 34: Lending Club's own risk ranking, used as the benchmark score."""
    s = sub_grade.astype(str)
    return ((s.str[0].map(ord) - ord("A")) * 5 + s.str[1].astype(int) - 1).to_numpy(dtype=float)


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "auc": metrics.roc_auc(y, p),
        "gini": metrics.gini(y, p),
        "ks": metrics.ks_statistic(y, p),
        "pr_auc": metrics.average_precision(y, p),
        "brier": metrics.brier(y, p),
        "log_loss": metrics.log_loss(y, p),
        "mean_pd": float(np.mean(p)),
        "default_rate": float(np.mean(y)),
    }


def profit_curve(pd_values: np.ndarray, pnl: np.ndarray, grid: np.ndarray) -> pd.DataFrame:
    rows = []
    for t in grid:
        approved = pd_values < t
        rows.append({
            "threshold": float(t),
            "approval_rate": float(approved.mean()),
            "profit": float(pnl[approved].sum()),
        })
    return pd.DataFrame(rows)


def profit_at_approval_rate(score: np.ndarray, pnl: np.ndarray, rate: float) -> float:
    """Profit when approving the `rate` share of applicants with the lowest risk score."""
    k = int(round(rate * len(score)))
    return float(pnl[np.argsort(score, kind="stable")[:k]].sum())


def reference_bins(values: pd.Series, bins: int = 10) -> dict:
    edges = np.unique(np.nanquantile(values.astype(float), np.linspace(0, 1, bins + 1)[1:-1])).tolist()
    return {"edges": edges, "shares": metrics.bin_shares(values.to_numpy(dtype=float), edges).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="credit_lr_v1")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "model_report.md")
    args = parser.parse_args()

    # ---- data -------------------------------------------------------------
    spec = json.loads((SPLIT_DIR / "features.json").read_text())
    splits = {name: pd.read_parquet(SPLIT_DIR / f"{name}.parquet") for name in ("train", "val", "test")}
    pnl_table = pd.read_parquet(RAW_PARQUET, columns=["id", "total_pymnt", "funded_amnt"])
    pnl_table = pnl_table.assign(pnl=pnl_table["total_pymnt"] - pnl_table["funded_amnt"]).set_index("id")["pnl"]
    for name, frame in splits.items():
        frame["pnl"] = frame["id"].map(pnl_table)
        assert frame["pnl"].notna().all(), f"missing realised P&L in {name}"
        log(f"{name}: {len(frame):,} loans, default rate {frame['y'].mean():.2%}")
    y = {name: frame["y"].to_numpy(dtype=float) for name, frame in splits.items()}

    # ---- preprocessing (fit on train only) --------------------------------
    prep = Preprocessor.fit(splits["train"], spec["numeric"], spec["categorical"], spec["missing_indicator_candidates"])
    X = {name: prep.transform(frame) for name, frame in splits.items()}
    log(f"design matrix: {X['train'].shape[1]} columns "
        f"({len(prep.numeric)} numeric, {len(prep.missing_indicators)} missing flags, "
        f"{X['train'].shape[1] - len(prep.numeric) - len(prep.missing_indicators)} one-hot); "
        f"log1p on {len(prep.log_columns)} columns")

    # ---- 1. gradient check -----------------------------------------------
    rng = np.random.default_rng(0)
    sample = rng.choice(len(y["train"]), 2000, replace=False)
    grad_error = LogisticRegressionGD(l2=1e-3).gradient_check(X["train"][sample], y["train"][sample])
    log(f"gradient check relative error: {grad_error:.2e}")
    assert grad_error < 1e-6, "analytic gradient disagrees with finite differences"

    # ---- 2. choose L2 on validation ---------------------------------------
    search = []
    for l2 in L2_GRID:
        candidate = LogisticRegressionGD(l2=l2).fit(X["train"], y["train"], X["val"], y["val"])
        p_val = candidate.predict_proba(X["val"])
        search.append({"l2": l2, "epochs": len(candidate.history), "val_auc": metrics.roc_auc(y["val"], p_val),
                       "val_log_loss": metrics.log_loss(y["val"], p_val), "model": candidate})
        log(f"l2={l2:g}: val AUC {search[-1]['val_auc']:.4f}, epochs {search[-1]['epochs']}")
    best = max(search, key=lambda r: r["val_auc"])
    clf = best["model"]
    log(f"selected l2={best['l2']:g}")

    # ---- 3. same objective in scikit-learn --------------------------------
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    m = len(y["train"])
    sk = LogisticRegression(C=1 / (best["l2"] * m), max_iter=3000).fit(X["train"], y["train"])
    sk_val = sk.predict_proba(X["val"])[:, 1]
    ours_val = clf.predict_proba(X["val"])
    sklearn_check = {
        "val_auc_numpy": metrics.roc_auc(y["val"], ours_val),
        "val_auc_sklearn": metrics.roc_auc(y["val"], sk_val),
        "max_abs_prob_diff": float(np.max(np.abs(ours_val - sk_val))),
        "mean_abs_prob_diff": float(np.mean(np.abs(ours_val - sk_val))),
        "train_loss_numpy": clf.loss(X["train"], y["train"]),
        "train_loss_sklearn": clf.loss(X["train"], y["train"], sk.coef_[0], float(sk.intercept_[0])),
        "coef_correlation": float(np.corrcoef(clf.w, sk.coef_[0])[0, 1]),
    }
    log(f"numpy vs sklearn: {sklearn_check}")

    # ---- 4. challenger: gradient boosted trees ----------------------------
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=42).fit(X["train"], y["train"])
    challenger = {name: metrics.roc_auc(y[name], hgb.predict_proba(X[name])[:, 1]) for name in ("val", "test")}
    log(f"gradient boosting AUC: {challenger}")

    # ---- 5. calibration on validation (Platt scaling) ---------------------
    raw = {name: clf.predict_proba(X[name]) for name in X}
    calibration = fit_platt(raw["val"], y["val"])
    model = CreditScoringModel(args.version, prep, clf, calibration, threshold=0.5)
    pd_scores = {name: model.predict_pd(frame) for name, frame in splits.items()}
    log(f"calibration a={calibration['a']:.3f} c={calibration['c']:.3f}")

    # ---- 6. decision threshold by realised profit on validation -----------
    grid = np.round(np.arange(0.02, 0.61, 0.005), 3)
    val_curve = profit_curve(pd_scores["val"], splits["val"]["pnl"].to_numpy(), grid)
    model.threshold = float(val_curve.loc[val_curve["profit"].idxmax(), "threshold"])
    log(f"profit-maximising threshold on val: PD < {model.threshold:.3f}")

    # ---- 7. final evaluation on test (used once) --------------------------
    test_pnl = splits["test"]["pnl"].to_numpy()
    approved = pd_scores["test"] < model.threshold
    approval_rate = float(approved.mean())
    bench_test = sub_grade_rank(splits["test"]["sub_grade"])
    business = {
        "threshold": model.threshold,
        "approval_rate": approval_rate,
        "default_rate_approved": float(y["test"][approved].mean()),
        "default_rate_declined": float(y["test"][~approved].mean()),
        "profit_model": float(test_pnl[approved].sum()),
        "profit_approve_all": float(test_pnl.sum()),
        "profit_sub_grade_same_rate": profit_at_approval_rate(bench_test, test_pnl, approval_rate),
    }
    evaluation = {
        name: {
            "uncalibrated": evaluate(y[name], raw[name]),
            "calibrated": evaluate(y[name], pd_scores[name]),
        }
        for name in ("train", "val", "test")
    }
    benchmark = {name: metrics.roc_auc(y[name], sub_grade_rank(splits[name]["sub_grade"])) for name in ("val", "test")}
    # Ranking value in dollars: approve the lowest-risk X% by each score and compare profit.
    rate_table = [
        {"approval_rate": rate,
         "profit_model": profit_at_approval_rate(pd_scores["test"], test_pnl, rate),
         "profit_sub_grade": profit_at_approval_rate(bench_test, test_pnl, rate),
         "default_rate_model": float(y["test"][np.argsort(pd_scores["test"], kind="stable")[:int(rate * len(test_pnl))]].mean())}
        for rate in (0.5, 0.7, 0.8, 0.9, 0.95, 1.0)
    ]
    calib_test = metrics.calibration_table(y["test"], pd_scores["test"])

    # ---- 8. monitoring reference (PSI) ------------------------------------
    top_fields = (pd.Series(np.abs(clf.w[:len(prep.numeric)]), index=prep.numeric)
                  .sort_values(ascending=False).head(PSI_FEATURES).index.tolist())
    reference = {"pd": reference_bins(pd.Series(pd_scores["train"]))}
    reference |= {field: reference_bins(splits["train"][field]) for field in top_fields}

    weights = pd.Series(clf.w, index=prep.feature_names)
    model.metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LogisticRegression (NumPy, mini-batch gradient descent, L2) + Platt scaling",
        "scope": "36-month Lending Club loans issued from 2013-01",
        "split": spec["split"],
        "n_train": int(len(y["train"])),
        "l2": best["l2"],
        "gradient_check_error": grad_error,
        "l2_search": [{k: v for k, v in r.items() if k != "model"} for r in search],
        "sklearn_check": sklearn_check,
        "challenger_gbm_auc": challenger,
        "benchmark_sub_grade_auc": benchmark,
        "evaluation": evaluation,
        "business_test": business,
        "profit_by_approval_rate_test": rate_table,
        "calibration_test": calib_test.to_dict(orient="records"),
        "top_weights": weights.reindex(weights.abs().sort_values(ascending=False).index).head(15).round(4).to_dict(),
        "monitoring_reference": reference,
    }
    path = model.save(args.out / args.version)
    log(f"artifact written: {path.relative_to(ROOT)}")
    write_report(args.report, model, calib_test)
    log(f"report written: {args.report.relative_to(ROOT)}")


def write_report(path: Path, model: CreditScoringModel, calib: pd.DataFrame) -> None:
    md = model.metadata
    ev, biz, chk = md["evaluation"], md["business_test"], md["sklearn_check"]
    usd = lambda v: f"{v / 1e6:,.2f} triệu $"  # noqa: E731
    rows = "\n".join(
        f"| {name} | {ev[name]['calibrated']['auc']:.4f} | {ev[name]['calibrated']['ks']:.4f} | "
        f"{ev[name]['calibrated']['pr_auc']:.4f} | {ev[name]['calibrated']['brier']:.4f} | "
        f"{ev[name]['calibrated']['default_rate']:.2%} | {ev[name]['uncalibrated']['mean_pd']:.2%} | "
        f"{ev[name]['calibrated']['mean_pd']:.2%} |"
        for name in ("train", "val", "test")
    )
    calib_rows = "\n".join(f"| {i + 1} | {int(r.n):,} | {r.predicted:.2%} | {r.observed:.2%} |" for i, r in calib.iterrows())
    rate_rows = "\n".join(
        f"| {r['approval_rate']:.0%} | {r['default_rate_model']:.2%} | {usd(r['profit_model'])} | {usd(r['profit_sub_grade'])} | "
        f"{usd(r['profit_model'] - r['profit_sub_grade'])} |"
        for r in md["profit_by_approval_rate_test"]
    )
    search_rows = "\n".join(f"| {r['l2']:g} | {r['epochs']} | {r['val_auc']:.4f} | {r['val_log_loss']:.4f} |" for r in md["l2_search"])
    weight_rows = "\n".join(f"| `{k}` | {v:+.4f} |" for k, v in md["top_weights"].items())

    path.write_text(f"""# Báo cáo model — `{model.version}`

> Tạo tự động bởi `python -m credit_model.train` lúc {md['trained_at']}. Không sửa tay.

**Model:** {md['algorithm']}
**Phạm vi:** {md['scope']}. Train ≤ {md['split']['train_end']}, val ≤ {md['split']['val_end']}, test sau đó.

## 1. Kiểm chứng phần toán

| Kiểm tra | Kết quả |
|---|---|
| Gradient giải tích so với sai phân hữu hạn (relative error) | {md['gradient_check_error']:.2e} |
| AUC val — NumPy tự viết | {chk['val_auc_numpy']:.4f} |
| AUC val — scikit-learn (cùng hàm mục tiêu) | {chk['val_auc_sklearn']:.4f} |
| Loss trên train — NumPy / sklearn | {chk['train_loss_numpy']:.6f} / {chk['train_loss_sklearn']:.6f} |
| Chênh lệch xác suất trung bình / lớn nhất | {chk['mean_abs_prob_diff']:.4f} / {chk['max_abs_prob_diff']:.4f} |
| Tương quan hệ số w (NumPy vs sklearn) | {chk['coef_correlation']:.4f} |

## 2. Chọn hệ số regularization L2 trên val

| λ | Số epoch | AUC val | Log loss val |
|---|---|---|---|
{search_rows}

Chọn **λ = {md['l2']:g}**.

## 3. Chất lượng xếp hạng và xác suất

| Tập | AUC | KS | PR-AUC | Brier | Tỉ lệ vỡ nợ thật | PD trung bình (trước calibration) | PD trung bình (sau) |
|---|---|---|---|---|---|---|---|
{rows}

| So sánh trên test | AUC |
|---|---|
| **Model này** | **{ev['test']['calibrated']['auc']:.4f}** |
| Benchmark: `sub_grade` của Lending Club | {md['benchmark_sub_grade_auc']['test']:.4f} |
| Challenger: Gradient Boosting (không triển khai) | {md['challenger_gbm_auc']['test']:.4f} |

## 4. Calibration trên test (theo decile PD)

| Decile | Số khoản vay | PD dự đoán | Tỉ lệ vỡ nợ thật |
|---|---|---|---|
{calib_rows}

## 5. Giá trị kinh doanh trên test (lợi nhuận thực tế = tổng tiền thu − tiền giải ngân)

| Chính sách | Lợi nhuận |
|---|---|
| Duyệt tất cả | {usd(biz['profit_approve_all'])} |
| **Model: duyệt khi PD < {biz['threshold']:.3f}** (duyệt {biz['approval_rate']:.1%}) | **{usd(biz['profit_model'])}** |
| `sub_grade` của Lending Club, duyệt cùng tỉ lệ {biz['approval_rate']:.1%} | {usd(biz['profit_sub_grade_same_rate'])} |

Tỉ lệ vỡ nợ trong nhóm được duyệt: **{biz['default_rate_approved']:.2%}**, nhóm bị từ chối: **{biz['default_rate_declined']:.2%}**.

**Đọc kết quả:** lãi suất của Lending Club đã được định giá theo rủi ro, nên gần như mọi khoản vay đều có lãi kỳ vọng → ngưỡng tối ưu lợi nhuận duyệt gần hết. Giá trị của model nằm ở **xếp hạng**: khi ngân hàng chỉ có vốn để duyệt một phần hồ sơ, chọn đúng người quan trọng hơn nhiều.

| Tỉ lệ duyệt | Tỉ lệ vỡ nợ (model) | Lợi nhuận — model | Lợi nhuận — `sub_grade` | Chênh lệch |
|---|---|---|---|---|
{rate_rows}

## 6. 15 trọng số lớn nhất (feature đã chuẩn hóa → so sánh được với nhau)

Dấu **+** làm tăng rủi ro, dấu **−** làm giảm rủi ro.

| Feature | w |
|---|---|
{weight_rows}
""", encoding="utf-8")


if __name__ == "__main__":
    main()
