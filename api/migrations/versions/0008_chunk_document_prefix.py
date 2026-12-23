"""record the text put in front of each passage before embedding (part of the index identity)

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-22
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("chunks") as batch:
        batch.add_column(
            sa.Column("embedding_document_prefix", sa.Text(), server_default="", nullable=False)
        )


def downgrade() -> None:
    with op.batch_alter_table("chunks") as batch:
        batch.drop_column("embedding_document_prefix")
