"""Alembic environment. The database URL comes from the application settings."""

from alembic import context

# Importing the model modules registers their tables on Base.metadata.
import nexus.accounts.models
import nexus.core.audit
import nexus.datasets.models
import nexus.entities.models
import nexus.experiments.models
import nexus.notebook.models
import nexus.projects.models  # noqa: F401
from nexus.core.config import Settings
from nexus.core.database import Base, create_database_engine
from nexus.core.logging import configure_logging


def run_online(settings: Settings) -> None:
    engine = create_database_engine(settings)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


def run_offline(settings: Settings) -> None:
    """Print the SQL instead of executing it, for ``alembic upgrade head --sql``."""
    context.configure(
        dialect_name=settings.sqlalchemy_url.get_backend_name(),
        target_metadata=Base.metadata,
        literal_binds=True,
    )
    with context.begin_transaction():
        context.run_migrations()


# Tests pass their own settings; the command line reads the environment.
current = context.config.attributes.get("settings") or Settings()
configure_logging(current.log_level)
if context.is_offline_mode():
    run_offline(current)
else:
    run_online(current)
