"""M-tier paddock feed package for equestrian arena footing ingestion."""

from .contracts import (
    FEATURE_FIELDS,
    CuringWindow,
    FeedIngestionReport,
    MicroBatchSlice,
    PaddockObservation,
)
from .service import PaddockFeedService, build_sample_paddock_records

__all__ = [
    "FEATURE_FIELDS",
    "CuringWindow",
    "FeedIngestionReport",
    "MicroBatchSlice",
    "PaddockObservation",
    "PaddockFeedService",
    "build_sample_paddock_records",
]
