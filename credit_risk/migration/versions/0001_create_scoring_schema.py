"""Create model versions and scored credit applications."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def audit_columns() -> list[sa.Column]:
    return [
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
    ]


def upgrade() -> None:
    op.create_table(
        "model_versions",
        sa.Column("code", sa.String(length=80), nullable=False),
        sa.Column("algorithm", sa.String(length=200), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("trained_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        *audit_columns(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_model_versions")),
        sa.UniqueConstraint("code", name=op.f("uq_model_versions_code")),
    )
    op.create_table(
        "credit_applications",
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("applicant", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("pd", sa.Float(), nullable=False),
        sa.Column("decision", sa.String(length=16), nullable=False),
        sa.Column("reasons", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        *audit_columns(),
        sa.ForeignKeyConstraint(
            ["model_version_id"], ["model_versions.id"],
            name=op.f("fk_credit_applications_model_version_id_model_versions"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_credit_applications")),
    )
    op.create_index(op.f("ix_credit_applications_created_at"), "credit_applications", ["created_at"])
    op.create_index(op.f("ix_credit_applications_decision"), "credit_applications", ["decision"])
    op.create_index(op.f("ix_credit_applications_model_version_id"), "credit_applications", ["model_version_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_credit_applications_model_version_id"), table_name="credit_applications")
    op.drop_index(op.f("ix_credit_applications_decision"), table_name="credit_applications")
    op.drop_index(op.f("ix_credit_applications_created_at"), table_name="credit_applications")
    op.drop_table("credit_applications")
    op.drop_table("model_versions")
