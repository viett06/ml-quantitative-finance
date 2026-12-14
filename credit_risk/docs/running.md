# Chạy hệ thống

```bash
cp .env.example .env              # lần đầu
docker compose up -d --build --wait
```

| Service | Địa chỉ |
|---|---|
| Giao diện (Vue + nginx) | http://localhost:5180 |
| API + Swagger | http://localhost:8010/docs |
| PostgreSQL | 127.0.0.1:55440 |

## Huấn luyện lại model

```bash
../venv/bin/python -m credit_model.train   # ghi artifacts/credit_lr_v1/model.json và docs/model_report.md
docker compose up -d --build api           # image mới chứa artifact mới
```

## Test

```bash
../venv/bin/python -m pytest tests -q
```

## Phát triển frontend không cần Docker

```bash
cd frontend && npm install && npm run dev   # http://127.0.0.1:5180, proxy /gateway/ → API cổng 8010
```

## Kiến trúc backend (theo CareWayV)

```
app/
  main.py            FastAPI app, gắn router và exception handler
  api/               router HTTP (mỏng: nhận request, gọi service)
  core/              config (pydantic-settings), errors, dependencies (DbSession, ScoringModel)
  db/                engine, session, Base với naming convention
  models/            bảng SQLAlchemy (mỗi bảng một file)
  schema/            Pydantic request/response
  crud/              câu truy vấn SQLAlchemy
  services/          nghiệp vụ: chấm điểm, giải thích, drift; nạp model một lần mỗi process
credit_model/        core ML dùng chung giữa train và serving (tránh training–serving skew)
migration/           Alembic
```
