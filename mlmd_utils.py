"""
Shared helpers for pipeline.py and lineage.py: opening the metadata store,
registering the types, and reading properties and events.
"""

import os

from ml_metadata.metadata_store import metadata_store
from ml_metadata.proto import metadata_store_pb2 as mlmd_pb2

DEFAULT_DB = os.path.join("mlmd", "metadata.sqlite")
EXPERIMENT_NAME = "chicago-taxi-data-validation"

_S, _I = mlmd_pb2.STRING, mlmd_pb2.INT

ARTIFACT_TYPES = {
    "DataSet": {"name": _S, "split": _S, "version": _I, "row_count": _I, "sha256": _S},
    "Statistics": {"name": _S, "split": _S},
    "Schema": {"name": _S, "version": _I, "num_features": _I},
    "Anomalies": {"name": _S, "split": _S, "anomaly_count": _I},
}
EXECUTION_TYPES = {
    "StatisticsGen": {"split": _S},
    "SchemaGen": {},
    "ExampleValidator": {"split": _S},
}
CONTEXT_TYPES = {
    "Experiment": {"note": _S},
    "PipelineRun": {"note": _S, "started_at": _S},
}

INPUT_EVENTS = (mlmd_pb2.Event.INPUT, mlmd_pb2.Event.DECLARED_INPUT)
OUTPUT_EVENTS = (mlmd_pb2.Event.OUTPUT, mlmd_pb2.Event.DECLARED_OUTPUT)


def connect(db_path=DEFAULT_DB, create=True):
    """Open the SQLite-backed metadata store, creating it on first use."""
    if not create and not os.path.exists(db_path):
        raise SystemExit(f"No metadata store at {db_path}. Run `python pipeline.py` first.")
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    config = mlmd_pb2.ConnectionConfig()
    config.sqlite.filename_uri = db_path
    config.sqlite.connection_mode = mlmd_pb2.SqliteMetadataSourceConfig.READWRITE_OPENCREATE
    return metadata_store.MetadataStore(config)


def register_types(store):
    """Register every artifact, execution and context type.

    Registering a type that already exists with the same definition returns
    its existing id, so this is safe to call on every run.
    Returns three dicts mapping type name -> type id.
    """
    def put(type_class, put_fn, specs):
        ids = {}
        for name, props in specs.items():
            type_proto = type_class(name=name)
            for prop_name, prop_type in props.items():
                type_proto.properties[prop_name] = prop_type
            ids[name] = put_fn(type_proto, can_add_fields=True, can_omit_fields=True)
        return ids

    return (
        put(mlmd_pb2.ArtifactType, store.put_artifact_type, ARTIFACT_TYPES),
        put(mlmd_pb2.ExecutionType, store.put_execution_type, EXECUTION_TYPES),
        put(mlmd_pb2.ContextType, store.put_context_type, CONTEXT_TYPES),
    )


def prop(node, key, default=None):
    """Read a property or custom property from an artifact, execution or context."""
    for values in (node.properties, node.custom_properties):
        if key in values:
            kind = values[key].WhichOneof("value")
            return getattr(values[key], kind) if kind else default
    return default


def event_key(event):
    """The name an event was recorded under, such as 'schema' or 'statistics'."""
    return next((step.key for step in event.path.steps if step.HasField("key")), "")


def state_name(execution):
    return mlmd_pb2.Execution.State.Name(execution.last_known_state)
