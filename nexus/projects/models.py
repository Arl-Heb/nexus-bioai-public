"""Research projects, which group analysis runs."""

from sqlalchemy import String, Text
from sqlalchemy.orm import Mapped, mapped_column

from nexus.core.database import Entity


class Project(Entity):
    __tablename__ = "projects"

    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
