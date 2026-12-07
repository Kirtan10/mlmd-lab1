"""
Chicago Taxi data-validation pipeline with full lineage in ML Metadata (MLMD).

This is my extension of the lab notebook (C2_W3_Lab_1_MLMetadata.ipynb), which
records a single TFDV schema-inference step in a temporary in-memory store.

- Persistent store: metadata goes to a SQLite file (mlmd/metadata.sqlite), so
  the lineage of every run survives and can be queried later with lineage.py.
- Three steps instead of one: StatisticsGen (train, eval and serving),
  SchemaGen (schema from train, with TRAINING/SERVING environments because
  serving data has no `tips` label), and ExampleValidator (eval and serving
  checked against the schema). Each step reads its inputs from the URIs of its
  input artifacts, like a real pipeline component.
- Dataset versioning: each CSV is fingerprinted with SHA-256. An unchanged file
  reuses its DataSet artifact, and a changed file becomes a new version.
- Caching from lineage: before running a step, the pipeline asks MLMD whether a
  completed execution of the same step already had exactly the same inputs. If
  so, it reuses that execution's outputs and records the new execution as CACHED.
- Contexts: every run gets its own PipelineRun context (note, status, anomaly
  count), and all runs belong to one Experiment context.
- Executions use MLMD's built-in last_known_state (RUNNING, COMPLETE, FAILED,
  CACHED) and are written with put_execution, which stores an execution, its
  events and its context links in one transaction.

Usage:
  python pipeline.py --note "baseline"
  python pipeline.py --serving data/serving_drifted/data.csv --note "drifted serving data"
"""

import argparse
import datetime
import getpass
import hashlib
import os
import sys
import time
import urllib.request
import zipfile

import tensorflow_data_validation as tfdv
from ml_metadata.proto import metadata_store_pb2 as mlmd_pb2

import mlmd_utils as mu

DATA_URL = "https://storage.googleapis.com/artifacts.tfx-oss-public.appspot.com/datasets/chicago_data.zip"
DEFAULT_DATA = {
    "train": os.path.join("data", "train", "data.csv"),
    "eval": os.path.join("data", "eval", "data.csv"),
    "serving": os.path.join("data", "serving", "data.csv"),
}
# Bump this when a step's logic changes, so older results are no longer reused from the cache.
PIPELINE_VERSION = "1"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_rows(path):
    with open(path, "rb") as f:
        return max(sum(1 for _ in f) - 1, 0)  # minus the header line


def ensure_data(paths):
    """Download the lab's Chicago Taxi CSVs if the default files are missing."""
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if not missing:
        return
    custom = [p for p in missing if p not in DEFAULT_DATA.values()]
    if custom:
        sys.exit(f"Data file not found: {', '.join(custom)}")
    print("Downloading the Chicago Taxi dataset...")
    archive, _ = urllib.request.urlretrieve(DATA_URL)
    with zipfile.ZipFile(archive) as z:
        z.extractall()


class PipelineRun:
    """One pipeline run: its contexts, its output folder, and how steps get recorded."""

    def __init__(self, store, db_path, note, use_cache):
        self.store = store
        self.db_path = db_path
        self.use_cache = use_cache
        self.artifact_type, self.execution_type, self.context_type = mu.register_types(store)

        started = datetime.datetime.now()
        self.name = self._unique_run_name("run-" + started.strftime("%Y%m%d-%H%M%S"))
        self.out_dir = os.path.join("outputs", self.name)
        os.makedirs(self.out_dir, exist_ok=True)
        self.run_context = self._create_run_context(note, started)
        self.contexts = [self._get_or_create_experiment(), self.run_context]

    # ---- contexts ----------------------------------------------------------

    def _unique_run_name(self, base):
        """Context names must be unique per type, so add a suffix if a run started in the same second."""
        name, n = base, 1
        while self.store.get_context_by_type_and_name("PipelineRun", name) is not None:
            n += 1
            name = f"{base}-{n}"
        return name

    def _get_or_create_experiment(self):
        ctx = self.store.get_context_by_type_and_name("Experiment", mu.EXPERIMENT_NAME)
        if ctx is None:
            ctx = mlmd_pb2.Context(type_id=self.context_type["Experiment"], name=mu.EXPERIMENT_NAME)
            ctx.properties["note"].string_value = "Chicago Taxi data validation with lineage tracking"
            ctx.id = self.store.put_contexts([ctx])[0]
        return ctx

    def _create_run_context(self, note, started):
        ctx = mlmd_pb2.Context(type_id=self.context_type["PipelineRun"], name=self.name)
        ctx.properties["note"].string_value = note
        ctx.properties["started_at"].string_value = started.isoformat(timespec="seconds")
        ctx.custom_properties["user"].string_value = getpass.getuser()
        ctx.custom_properties["tfdv_version"].string_value = tfdv.version.__version__
        ctx.custom_properties["status"].string_value = "RUNNING"
        ctx.id = self.store.put_contexts([ctx])[0]
        return ctx

    def finish(self, status, total_anomalies=None):
        ctx = self.run_context
        ctx.custom_properties["status"].string_value = status
        ctx.custom_properties["finished_at"].string_value = (
            datetime.datetime.now().isoformat(timespec="seconds"))
        if total_anomalies is not None:
            ctx.custom_properties["total_anomalies"].int_value = total_anomalies
        self.store.put_contexts([ctx])

    # ---- artifacts ---------------------------------------------------------

    def new_artifact(self, type_name, uri, **properties):
        art = mlmd_pb2.Artifact(type_id=self.artifact_type[type_name], uri=uri,
                                state=mlmd_pb2.Artifact.LIVE)
        for key, value in properties.items():
            if isinstance(value, int):
                art.properties[key].int_value = value
            else:
                art.properties[key].string_value = str(value)
        return art

    def register_dataset(self, split, path):
        """Reuse the DataSet artifact if the file is unchanged, else register a new version."""
        digest = file_sha256(path)
        versions = [a for a in self.store.get_artifacts_by_uri(path)
                    if a.type_id == self.artifact_type["DataSet"]]
        for art in versions:
            if mu.prop(art, "sha256") == digest:
                print(f"  {split:<8} {path}: unchanged, DataSet #{art.id} (v{mu.prop(art, 'version')})")
                return art
        art = self.new_artifact("DataSet", path, name="Chicago Taxi dataset", split=split,
                                version=len(versions) + 1, row_count=count_rows(path), sha256=digest)
        art.id = self.store.put_artifacts([art])[0]
        print(f"  {split:<8} {path}: registered DataSet #{art.id} (v{len(versions) + 1}, "
              f"{mu.prop(art, 'row_count'):,} rows)")
        return art

    # ---- executions --------------------------------------------------------

    @staticmethod
    def _events(inputs, outputs):
        """Pair each artifact with an input/output event named after its role."""
        pairs = []
        for event_type, artifacts in ((mlmd_pb2.Event.DECLARED_INPUT, inputs),
                                      (mlmd_pb2.Event.DECLARED_OUTPUT, outputs)):
            for key, art in artifacts.items():
                event = mlmd_pb2.Event(type=event_type)
                if art.HasField("id"):
                    event.artifact_id = art.id
                event.path.steps.add().key = key
                pairs.append((art, event))
        return pairs

    def find_cached(self, execution_type, inputs):
        """Look for a completed execution of this step with exactly the same inputs."""
        wanted = sorted((key, art.id) for key, art in inputs.items())
        for previous in reversed(self.store.get_executions_by_type(execution_type)):
            if previous.last_known_state != mlmd_pb2.Execution.COMPLETE:
                continue
            if mu.prop(previous, "pipeline_version") != PIPELINE_VERSION:
                continue
            events = self.store.get_events_by_execution_ids([previous.id])
            had = sorted((mu.event_key(e), e.artifact_id) for e in events if e.type in mu.INPUT_EVENTS)
            if had != wanted:
                continue
            out_events = [e for e in events if e.type in mu.OUTPUT_EVENTS]
            by_id = {a.id: a for a in self.store.get_artifacts_by_id([e.artifact_id for e in out_events])}
            outputs = {mu.event_key(e): by_id[e.artifact_id] for e in out_events}
            # Only reuse results whose files still exist on disk.
            if outputs and all(os.path.exists(a.uri) for a in outputs.values()):
                return previous.id, outputs
        return None

    def run_step(self, execution_type, step_name, inputs, compute, split=None):
        """Run one step and record it, or reuse a previous result with the same inputs.

        inputs:  {role: artifact} already stored in MLMD
        compute: function returning {role: new artifact} for the step's outputs
        """
        execution = mlmd_pb2.Execution(type_id=self.execution_type[execution_type],
                                       name=f"{self.name}/{step_name}")
        if split:
            execution.properties["split"].string_value = split
        execution.custom_properties["pipeline_version"].string_value = PIPELINE_VERSION

        cached = self.find_cached(execution_type, inputs) if self.use_cache else None
        if cached:
            source_id, outputs = cached
            execution.last_known_state = mlmd_pb2.Execution.CACHED
            execution.custom_properties["cached_from_execution"].int_value = source_id
            self.store.put_execution(execution, self._events(inputs, outputs), self.contexts)
            print(f"  {step_name:<20} CACHED     reused outputs of execution #{source_id}")
            return outputs

        # Record the start (execution + input events + context links) before doing the work.
        execution.last_known_state = mlmd_pb2.Execution.RUNNING
        execution.id, _, _ = self.store.put_execution(execution, self._events(inputs, {}), self.contexts)
        start = time.time()
        try:
            outputs = compute()
        except Exception as err:
            execution.last_known_state = mlmd_pb2.Execution.FAILED
            execution.custom_properties["error"].string_value = f"{type(err).__name__}: {err}"[:1000]
            self.store.put_executions([execution])
            print(f"  {step_name:<20} FAILED     {type(err).__name__}: {err}")
            raise

        # Record the outputs, their events and the final state in one transaction.
        seconds = round(time.time() - start, 1)
        execution.last_known_state = mlmd_pb2.Execution.COMPLETE
        execution.custom_properties["duration_seconds"].double_value = seconds
        _, artifact_ids, _ = self.store.put_execution(execution, self._events({}, outputs), self.contexts)
        for art, art_id in zip(outputs.values(), artifact_ids):
            art.id = art_id
        print(f"  {step_name:<20} COMPLETE   {seconds}s")
        return outputs


# ---- pipeline steps ----------------------------------------------------------

def statistics_step(run, split, dataset):
    def compute():
        stats = tfdv.generate_statistics_from_csv(data_location=dataset.uri)
        path = os.path.join(run.out_dir, f"{split}_stats.pbtxt")
        tfdv.write_stats_text(stats, path)
        return {"statistics": run.new_artifact("Statistics", path,
                                               name=f"Chicago Taxi {split} statistics", split=split)}

    outputs = run.run_step("StatisticsGen", f"statistics-{split}", {"examples": dataset},
                           compute, split=split)
    return outputs["statistics"]


def schema_step(run, train_stats):
    def compute():
        schema = tfdv.infer_schema(statistics=tfdv.load_stats_text(train_stats.uri))
        # Serving requests don't include the label, so `tips` is only expected in TRAINING.
        schema.default_environment.extend(["TRAINING", "SERVING"])
        if any(feature.name == "tips" for feature in schema.feature):
            tfdv.get_feature(schema, "tips").not_in_environment.append("SERVING")
        path = os.path.join(run.out_dir, "schema.pbtxt")
        tfdv.write_schema_text(schema, path)
        version = len(run.store.get_artifacts_by_type("Schema")) + 1
        return {"schema": run.new_artifact("Schema", path, name="Chicago Taxi schema",
                                           version=version, num_features=len(schema.feature))}

    return run.run_step("SchemaGen", "schema", {"statistics": train_stats}, compute)["schema"]


def validation_step(run, split, stats, schema, environment):
    def compute():
        anomalies = tfdv.validate_statistics(statistics=tfdv.load_stats_text(stats.uri),
                                             schema=tfdv.load_schema_text(schema.uri),
                                             environment=environment)
        path = os.path.join(run.out_dir, f"{split}_anomalies.pbtxt")
        tfdv.write_anomalies_text(anomalies, path)
        features = sorted(anomalies.anomaly_info.keys())
        art = run.new_artifact("Anomalies", path, name=f"Chicago Taxi {split} anomalies",
                               split=split, anomaly_count=len(features))
        art.custom_properties["anomalous_features"].string_value = ", ".join(features)
        art.custom_properties["environment"].string_value = environment
        return {"anomalies": art}

    outputs = run.run_step("ExampleValidator", f"validate-{split}",
                           {"statistics": stats, "schema": schema}, compute, split=split)
    return outputs["anomalies"]


def print_summary(run, reports):
    print("\nValidation results")
    for split, art in reports.items():
        anomalies = tfdv.load_anomalies_text(art.uri)
        count = len(anomalies.anomaly_info)
        print(f"  {split:<8} {count} anomal{'y' if count == 1 else 'ies'}  ({art.uri})")
        for feature, info in sorted(anomalies.anomaly_info.items()):
            print(f"    - {feature}: {info.short_description}")
    print(f"\nLineage saved in {run.db_path}. Explore it with: python lineage.py runs")


def main():
    parser = argparse.ArgumentParser(description="TFDV data-validation pipeline with MLMD lineage")
    parser.add_argument("--train", default=DEFAULT_DATA["train"])
    parser.add_argument("--eval", default=DEFAULT_DATA["eval"])
    parser.add_argument("--serving", default=DEFAULT_DATA["serving"])
    parser.add_argument("--note", default="", help="short description stored on the run")
    parser.add_argument("--no-cache", action="store_true",
                        help="recompute every step even if its inputs haven't changed")
    parser.add_argument("--fail-on-anomalies", action="store_true",
                        help="exit with status 1 if any anomalies are found (useful in CI)")
    parser.add_argument("--db", default=mu.DEFAULT_DB, help="path of the SQLite metadata store")
    args = parser.parse_args()

    paths = {"train": args.train, "eval": args.eval, "serving": args.serving}
    ensure_data(paths)

    run = PipelineRun(mu.connect(args.db), args.db, args.note, use_cache=not args.no_cache)
    print(f"Pipeline run {run.name}" + (f"  ({args.note})" if args.note else ""))
    try:
        print("\nDatasets")
        datasets = {split: run.register_dataset(split, path) for split, path in paths.items()}
        print("\nSteps")
        stats = {split: statistics_step(run, split, ds) for split, ds in datasets.items()}
        schema = schema_step(run, stats["train"])
        reports = {
            "eval": validation_step(run, "eval", stats["eval"], schema, "TRAINING"),
            "serving": validation_step(run, "serving", stats["serving"], schema, "SERVING"),
        }
    except BaseException:
        run.finish("FAILED")
        raise

    total = sum(mu.prop(art, "anomaly_count", 0) for art in reports.values())
    run.finish("COMPLETED", total)
    print_summary(run, reports)
    if args.fail_on_anomalies and total:
        sys.exit(1)


if __name__ == "__main__":
    main()
