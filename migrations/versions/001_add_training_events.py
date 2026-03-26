"""add training events

Revision ID: 001_add_events
Revises: 000_add_datasets
Create Date: 2026-03-25 15:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "001_add_events"
down_revision: Union[str, Sequence[str], None] = "000_add_datasets"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "tbl_training_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("training_run_id", sa.Uuid(), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("event_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["training_run_id"],
            ["tbl_training_runs.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    # could add an index on this table as this would have many rows for each.
    # adding index on training_run_id makes sense since read will be on trainging_run_id


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("tbl_training_events")
