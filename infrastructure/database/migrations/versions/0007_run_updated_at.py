"""When a run last changed, so a reader can ask only for what has moved.

A page watching runs re-reads every one of them to notice that a stage advanced. This column
is written on every update of the row, and indexed, so a reader can ask for the runs that
changed since the moment it last looked.

Revision ID: 0007
Revises: 0006
"""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "analysis_runs",
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("clock_timestamp()"),
        ),
    )
    # Runs that already exist last changed when they were made, as far as anyone can tell.
    op.execute("UPDATE analysis_runs SET updated_at = COALESCE(finished_at, created_at)")
    op.create_index("ix_analysis_runs_updated_at", "analysis_runs", ["updated_at"])


def downgrade() -> None:
    op.drop_index("ix_analysis_runs_updated_at", table_name="analysis_runs")
    op.drop_column("analysis_runs", "updated_at")
