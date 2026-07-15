"""add json columns to evaluations

Revision ID: add_json_cols
Revises: initial_schema
Create Date: 2026-07-03 16:00:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = 'add_json_cols'
down_revision: Union[str, None] = 'initial_schema'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('evaluations', sa.Column('confusion_matrix', sa.JSON(), nullable=True))
    op.add_column('evaluations', sa.Column('classification_report', sa.JSON(), nullable=True))
    op.add_column('evaluations', sa.Column('error_analysis', sa.JSON(), nullable=True))

def downgrade() -> None:
    op.drop_column('evaluations', 'error_analysis')
    op.drop_column('evaluations', 'classification_report')
    op.drop_column('evaluations', 'confusion_matrix')
