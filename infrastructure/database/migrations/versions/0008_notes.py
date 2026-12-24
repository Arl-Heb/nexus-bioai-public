"""Notes kept beside a project and its runs.

A study's reasoning — why this dataset, what the run was meant to settle, what is still
unsure — belongs with its results rather than in another application.

Revision ID: 0008
Revises: 0007
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "notes",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("clock_timestamp()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("clock_timestamp()"),
        ),
        sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id"), nullable=False),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("analysis_runs.id"), nullable=True),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("pinned_figure", sa.String(length=100), nullable=True),
    )
    op.create_index("ix_notes_project_id", "notes", ["project_id"])
    op.create_index("ix_notes_project_run", "notes", ["project_id", "run_id"])


def downgrade() -> None:
    op.drop_index("ix_notes_project_run", table_name="notes")
    op.drop_index("ix_notes_project_id", table_name="notes")
    op.drop_table("notes")
