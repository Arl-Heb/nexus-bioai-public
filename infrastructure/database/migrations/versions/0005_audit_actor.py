"""The API key behind each audit event.

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("audit_events", sa.Column("actor_api_key_id", sa.Uuid(), nullable=True))
    op.create_index(op.f("ix_audit_events_actor_api_key_id"), "audit_events", ["actor_api_key_id"])
    op.create_foreign_key(
        op.f("fk_audit_events_actor_api_key_id_api_keys"),
        "audit_events",
        "api_keys",
        ["actor_api_key_id"],
        ["id"],
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("fk_audit_events_actor_api_key_id_api_keys"), "audit_events", type_="foreignkey"
    )
    op.drop_index(op.f("ix_audit_events_actor_api_key_id"), table_name="audit_events")
    op.drop_column("audit_events", "actor_api_key_id")
