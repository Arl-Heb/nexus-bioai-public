"""The full tables a run writes beside its result.

A result is one JSON document, so a genome-wide table belongs in object storage with its key
here rather than in the document a reader loads to see a summary.

Revision ID: 0006
Revises: 0005
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "analysis_runs",
        sa.Column(
            "table_keys",
            JSONB(none_as_null=True),
            nullable=False,
            server_default=sa.text("'{}'"),
        ),
    )


def downgrade() -> None:
    op.drop_column("analysis_runs", "table_keys")
