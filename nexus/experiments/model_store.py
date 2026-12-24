"""Save and load models with skops, not pickle: loading a pickle can run code.

Types that aren't listed here are refused.
"""

from typing import Any

import skops.io

from nexus.core.errors import StorageError
from nexus.core.storage import LocalObjectStore, StoredObject
from nexus.engines.base import TrainedModel
from nexus.experiments.models import ModelRecord

# Types that our pipelines contain and that skops does not already trust.
_ALLOWED_TYPES = frozenset(
    {
        "numpy.dtype",
        "sklearn.feature_selection._univariate_selection.f_classif",
        "sklearn.tree._tree.Tree",
    }
)


def save_estimator(store: LocalObjectStore, estimator: Any) -> StoredObject:  # noqa: ANN401
    return store.put_bytes(skops.io.dumps(estimator))


def load_model(store: LocalObjectStore, record: ModelRecord) -> TrainedModel:
    """Checks the checksum first."""
    content = store.verified_path(record.storage_key).read_bytes()
    unexpected = set(skops.io.get_untrusted_types(data=content)) - _ALLOWED_TYPES
    if unexpected:
        raise StorageError(f"Model {record.id} contains types that are not allowed")
    return TrainedModel(
        name=record.name,
        estimator=skops.io.loads(content, trusted=sorted(_ALLOWED_TYPES)),
        context=record.context,
        metrics=record.metrics,
        is_primary=record.is_primary,
    )
