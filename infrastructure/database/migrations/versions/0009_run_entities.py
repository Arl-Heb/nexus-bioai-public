"""What each run named, so a finding can be followed across the engines.

Revision ID: 0009
Revises: 0008
"""

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "run_entities",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("clock_timestamp()"),
        ),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("analysis_runs.id"), nullable=False),
        sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id"), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("entity_id", sa.String(length=300), nullable=False),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("role", sa.String(length=200), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("matched_on", sa.String(length=100), nullable=False),
    )
    op.create_index("ix_run_entities_run_id", "run_entities", ["run_id"])
    op.create_index("ix_run_entities_project_id", "run_entities", ["project_id"])
    op.create_index("ix_run_entities_run", "run_entities", ["run_id"])
    op.create_index("ix_run_entities_lookup", "run_entities", ["kind", "entity_id"])


def downgrade() -> None:
    op.drop_index("ix_run_entities_lookup", table_name="run_entities")
    op.drop_index("ix_run_entities_run", table_name="run_entities")
    op.drop_index("ix_run_entities_project_id", table_name="run_entities")
    op.drop_index("ix_run_entities_run_id", table_name="run_entities")
    op.drop_table("run_entities")
