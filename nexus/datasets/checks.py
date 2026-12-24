"""Result of validating a dataset."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel


class Issue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str


@dataclass
class DatasetCheck[Data, Summary: BaseModel]:
    """`data` is only set when there are no errors."""

    issues: list[Issue] = field(default_factory=list)
    data: Data | None = None
    summary: Summary | None = None

    def error(self, code: str, message: str) -> None:
        self.issues.append(Issue(severity="error", code=code, message=message))

    def warn(self, code: str, message: str) -> None:
        self.issues.append(Issue(severity="warning", code=code, message=message))

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "error"]


def examples(values: Sequence[object]) -> str:
    """A few offenders, not all of them."""
    shown = ", ".join(str(value)[:50] for value in values[:3])
    return f"{shown}, and {len(values) - 3} more" if len(values) > 3 else shown
