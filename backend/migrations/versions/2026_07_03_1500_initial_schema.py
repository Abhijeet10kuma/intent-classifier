"""initial schema

Revision ID: initial_schema
Revises: 
Create Date: 2026-07-03 15:00:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = 'initial_schema'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    # Users
    op.create_table(
        'users',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('username', sa.String(length=100), nullable=False),
        sa.Column('email', sa.String(length=255), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('username'),
        sa.UniqueConstraint('email')
    )

    # Predictions
    op.create_table(
        'predictions',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('sentence', sa.Text(), nullable=False),
        sa.Column('predicted_intent', sa.String(length=100), nullable=False),
        sa.Column('true_intent', sa.String(length=100), nullable=True),
        sa.Column('model_used', sa.String(length=100), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=False),
        sa.Column('latency', sa.Float(), nullable=False),
        sa.Column('tokens', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )
    # Indexes on predictions
    op.create_index('ix_predictions_created_at', 'predictions', ['created_at'], unique=False)
    op.create_index('ix_predictions_model_used', 'predictions', ['model_used'], unique=False)
    op.create_index('ix_predictions_predicted_intent', 'predictions', ['predicted_intent'], unique=False)

    # Evaluations
    op.create_table(
        'evaluations',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('model_name', sa.String(length=100), nullable=False),
        sa.Column('accuracy', sa.Float(), nullable=False),
        sa.Column('precision', sa.Float(), nullable=False),
        sa.Column('recall', sa.Float(), nullable=False),
        sa.Column('f1', sa.Float(), nullable=False),
        sa.Column('latency', sa.Float(), nullable=False),
        sa.Column('memory_usage', sa.Float(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )

    # Experiments
    op.create_table(
        'experiments',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('experiment_name', sa.String(length=100), nullable=False),
        sa.Column('learning_rate', sa.Float(), nullable=False),
        sa.Column('batch_size', sa.Integer(), nullable=False),
        sa.Column('epochs', sa.Integer(), nullable=False),
        sa.Column('lora_rank', sa.Integer(), nullable=False),
        sa.Column('dropout', sa.Float(), nullable=False),
        sa.Column('optimizer', sa.String(length=50), nullable=False),
        sa.Column('scheduler', sa.String(length=50), nullable=False),
        sa.Column('training_time', sa.Float(), nullable=False),
        sa.Column('checkpoint', sa.String(length=255), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )

    # Models
    op.create_table(
        'models',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('model_name', sa.String(length=100), nullable=False),
        sa.Column('version', sa.String(length=50), nullable=False),
        sa.Column('training_dataset', sa.String(length=255), nullable=False),
        sa.Column('checkpoint_path', sa.String(length=255), nullable=False),
        sa.Column('status', sa.String(length=50), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id')
    )

def downgrade() -> None:
    op.drop_table('models')
    op.drop_table('experiments')
    op.drop_table('evaluations')
    op.drop_index('ix_predictions_predicted_intent', table_name='predictions')
    op.drop_index('ix_predictions_model_used', table_name='predictions')
    op.drop_index('ix_predictions_created_at', table_name='predictions')
    op.drop_table('predictions')
    op.drop_table('users')
