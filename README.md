# Credit Risk Scoring

Hệ thống chấm điểm rủi ro tín dụng: ước lượng **xác suất vỡ nợ (PD)** cho đơn vay cá nhân, đưa ra đề xuất **duyệt / xem xét / từ chối**, giải thích lý do và theo dõi drift dữ liệu đầu vào.

Model được huấn luyện trên dữ liệu Lending Club và chỉ dùng thông tin **đã biết tại thời điểm nộp đơn**.

## Kiến trúc

![Credit Risk Scoring — System Architecture](credit_risk/docs/images/architecture.svg)

Nét liền là phần **đã triển khai**, nét đứt có nhãn `planned` là phần **dự kiến**. Sơ đồ được sinh từ [draw_architecture.py](credit_risk/docs/images/draw_architecture.py): khi một thành phần làm xong, đổi `built=False` thành `True` rồi chạy lại `python credit_risk/docs/images/draw_architecture.py`.

### Trạng thái thành phần

| Khối | Thành phần | Trạng thái |
|---|---|---|
| Data Platform | Lending Club (kagglehub) → raw parquet → splits theo thời gian | ✅ |
| | Airflow DAG: ingest → validate → features → train → register | ⏳ |
| | Data contracts (Pandera / Great Expectations) | ⏳ |
| | Feature store Feast (offline PIT join, online Redis) | ⏳ |
| Training | `credit_model.train`: NumPy LogReg + Platt calibration, `model.json`, `model_report.md` | ✅ |
| | Challenger LightGBM / XGBoost + Optuna | ⏳ |
| | MLflow tracking & model registry (champion / challenger) | ⏳ |
| Serving | FastAPI + PostgreSQL + Alembic, reason codes, quyết định 3 mức | ✅ |
| | Frontend Vue 3 + nginx, Docker Compose | ✅ |
| | Model router (A/B, shadow, canary) | ⏳ |
| | Kubernetes + Helm, HPA, Istio gateway | ⏳ |
| CI/CD | GitHub Actions (ruff, pytest, build image) | ⏳ |
| | Container registry (GHCR) + Trivy scan | ⏳ |
| Observability | Drift report PSI (`GET /monitoring/drift`) | ✅ |
| | OpenTelemetry → Prometheus / Loki → Grafana | ⏳ |
| | Alerting + trigger retraining tự động | ⏳ |
| | Model monitoring theo vintage (nhãn đến muộn) | ⏳ |
| | Secrets: `.env` → Vault / K8s Secrets | ⏳ |

### Hiện tại hệ thống chạy như sau

- **Frontend** gọi API qua nginx (`/gateway/*` được proxy tới service `api`).
- **API** nạp model từ `model.json` khi khởi động, chấm điểm, lưu hồ sơ và kết quả vào PostgreSQL. Alembic chạy migration trước khi API khởi động.
- **`credit_model/`** là package ML dùng chung cho cả train lẫn serving, nên preprocessing lúc phục vụ giống hệt lúc huấn luyện (không có training–serving skew).

## Luồng chấm điểm một đơn vay

```mermaid
sequenceDiagram
    participant FE as Frontend
    participant API as FastAPI
    participant M as CreditScoringModel
    participant DB as PostgreSQL

    FE->>API: POST /applications (hồ sơ vay)
    API->>M: preprocess → logistic regression → Platt scaling
    M-->>API: PD + top lý do (đóng góp feature)
    API->>API: quyết định theo ngưỡng
    API->>DB: lưu credit_application (gắn model_version)
    API-->>FE: PD, decision, reasons
```

Quy tắc quyết định, với `threshold` lưu trong model và `REVIEW_BAND` cấu hình qua env (mặc định 0.05):

| Điều kiện | Quyết định |
|---|---|
| `PD < threshold` | `approve` |
| `threshold ≤ PD < threshold + REVIEW_BAND` | `review` |
| `PD ≥ threshold + REVIEW_BAND` | `decline` |

## Cấu trúc mã nguồn

```text
credit_risk/
├── app/                    # Backend FastAPI
│   ├── main.py             #   khởi tạo app, router, exception handler
│   ├── api/                #   router HTTP (mỏng: nhận request, gọi service)
│   ├── core/               #   config (pydantic-settings), errors, dependencies
│   ├── db/                 #   engine, session, Base
│   ├── models/             #   bảng SQLAlchemy
│   ├── schema/             #   Pydantic request/response
│   ├── crud/               #   truy vấn database
│   └── services/           #   nghiệp vụ: chấm điểm, giải thích, drift, model registry
├── credit_model/           # Core ML: preprocessing, logistic regression (NumPy), calibration, metrics, train
├── artifacts/credit_lr_v1/ # Model đã huấn luyện (model.json)
├── migration/              # Alembic migrations
├── frontend/               # Vue + Vite, phục vụ bằng nginx
├── tests/                  # pytest cho model và API
├── docs/                   # problem statement, model report, hướng dẫn chạy
├── Dockerfile
└── compose.yaml
```

## Database

```mermaid
erDiagram
    model_versions ||--o{ credit_applications : "chấm bởi"
    model_versions {
        int id PK
        string code
        string algorithm
        float threshold
        datetime trained_at
        json metrics
        bool is_active
    }
    credit_applications {
        int id PK
        int model_version_id FK
        json applicant
        float pd
        string decision
        json reasons
        datetime created_at
    }
```

Các bảng dùng soft delete và có `created_at` / `updated_at`.

## API

Swagger: http://localhost:8010/docs

| Method | Endpoint | Chức năng |
|---|---|---|
| `POST` | `/applications` | Chấm điểm và lưu một đơn vay |
| `GET` | `/applications` | Danh sách hồ sơ (phân trang, lọc theo quyết định) |
| `GET` | `/applications/{id}` | Chi tiết hồ sơ kèm lý do |
| `DELETE` | `/applications/{id}` | Xóa hồ sơ (soft delete) |
| `GET` | `/model` | Thông tin model đang phục vụ |
| `GET` | `/model/fields` | Danh sách trường đầu vào |
| `GET` | `/monitoring/drift` | Báo cáo drift (PSI) trên các đơn gần nhất |

## Model `credit_lr_v1`

- Logistic Regression cài bằng NumPy (mini-batch gradient descent, L2), calibrate bằng Platt scaling.
- Dữ liệu: khoản vay 36 tháng của Lending Club từ 2013-01, chia theo thời gian giải ngân (train ≤ 2014-12, val ≤ 2015-06, test sau đó).

| Chỉ số trên test | Giá trị |
|---|---|
| AUC | 0.692 (benchmark `sub_grade` của Lending Club: 0.686) |
| KS | 0.278 |
| Brier | 0.121 |
| PD trung bình / tỉ lệ vỡ nợ thật | 14.6% / 15.2% |

Báo cáo đầy đủ: [credit_risk/docs/model_report.md](credit_risk/docs/model_report.md).

## Công nghệ

| Lớp | Công nghệ |
|---|---|
| ML | NumPy, pandas |
| Backend | FastAPI, SQLAlchemy 2, Alembic, Pydantic Settings, Uvicorn |
| Database | PostgreSQL 17 |
| Frontend | Vue 3, Vite, nginx |
| Hạ tầng | Docker, Docker Compose |

## Chạy hệ thống

```bash
cd credit_risk
cp .env.example .env
docker compose up -d --build --wait
```

| Service | Địa chỉ |
|---|---|
| Giao diện | http://localhost:5180 |
| API + Swagger | http://localhost:8010/docs |
| PostgreSQL | 127.0.0.1:55440 |

Huấn luyện lại model:

```bash
cd credit_risk
../venv/bin/python -m credit_model.train
docker compose up -d --build api
```

Chạy test:

```bash
cd credit_risk
../venv/bin/python -m pytest tests -q
```

Chi tiết thêm: [credit_risk/docs/running.md](credit_risk/docs/running.md).
