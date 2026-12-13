"""Replace email OTP challenges with password hashes.

Revision ID: 20261213_02
Revises: 20261213_01
Create Date: 2026-12-13
"""

from alembic import op
import sqlalchemy as sa

revision = "20261213_02"
down_revision = "20261213_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("password_hash", sa.String(length=255), nullable=True))
    op.drop_index("ix_email_otps_email", table_name="email_otps")
    op.drop_table("email_otps")


def downgrade() -> None:
    op.create_table(
        "email_otps",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("code_hash", sa.String(length=64), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_email_otps_email", "email_otps", ["email"])
    op.drop_column("users", "password_hash")
