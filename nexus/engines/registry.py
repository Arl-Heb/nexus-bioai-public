from nexus.core.errors import InvalidInputError
from nexus.engines.activity.engine import CompoundActivityEngine
from nexus.engines.activity.validation import CompoundActivityValidationEngine
from nexus.engines.base import Engine
from nexus.engines.biomarkers.external import ExternalValidationEngine
from nexus.engines.biomarkers.training import BiomarkerDiscoveryEngine
from nexus.engines.compounds.engine import CompoundEngine
from nexus.engines.imaging.engine import ImagingEngine
from nexus.engines.literature.engine import LiteratureEngine
from nexus.engines.microbiome.engine import MicrobiomeEngine
from nexus.engines.proteins.engine import ProteinDatabaseSearchEngine, ProteinSequenceEngine
from nexus.engines.structures.engine import ProteinStructureEngine
from nexus.engines.survival.engine import SurvivalEngine

_ENGINES: tuple[Engine, ...] = (
    BiomarkerDiscoveryEngine(),
    ExternalValidationEngine(),
    ProteinSequenceEngine(),
    ProteinDatabaseSearchEngine(),
    ProteinStructureEngine(),
    MicrobiomeEngine(),
    CompoundEngine(),
    CompoundActivityEngine(),
    CompoundActivityValidationEngine(),
    ImagingEngine(),
    LiteratureEngine(),
    SurvivalEngine(),
)
ENGINES = {engine.kind: engine for engine in _ENGINES}


def get_engine(kind: str) -> Engine:
    try:
        return ENGINES[kind]
    except KeyError:
        raise InvalidInputError(f"Unknown analysis kind {kind!r}") from None
