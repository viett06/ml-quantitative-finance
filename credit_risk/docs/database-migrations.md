# Database migrations

Alembic quản lý schema PostgreSQL. Container `api` tự chạy `alembic upgrade head` mỗi lần khởi động.

## Bảng

| Bảng | Nội dung |
|---|---|
| `model_versions` | Mỗi phiên bản model đã triển khai: ngưỡng, chỉ số đánh giá lúc train (JSONB) |
| `credit_applications` | Mỗi hồ sơ đã chấm: đầu vào (JSONB), PD, quyết định, lý do; khóa ngoại tới `model_versions` |

Cả hai bảng có `created_at`, `updated_at`, `deleted_at` (xóa mềm: `DELETE` qua API chỉ đặt `deleted_at`).

## Lệnh thường dùng (chạy từ `credit-risk/`, database đang chạy)

```bash
../venv/bin/python -m alembic upgrade head
../venv/bin/python -m alembic current
../venv/bin/python -m alembic revision --autogenerate -m "describe change"
```

Trên máy host, `.env` trỏ `DB_HOST=127.0.0.1` và `DB_PORT` là cổng đã publish của container `db`.
Revision sinh tự động phải được đọc lại trước khi commit; đặt tên file theo `000N_<mô tả>.py`.
