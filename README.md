# ML Metadata Lab 1: Lineage Tracking for a Data-Validation Pipeline

This repo is my version of MLMD Lab 1 (`C2_W3_Lab_1_MLMetadata.ipynb`) from the [MLMD Labs](https://github.com/raminmohammadi/MLOps/tree/main/Labs/MLMD_Labs) of the Northeastern MLOps course. The original notebook records a single TFDV step (inferring a schema from Chicago Taxi training data) in a temporary in-memory metadata store, then walks back from the schema to the dataset it came from. My version turns this into a re-runnable three-step pipeline. Its full lineage persists across runs, unchanged results are reused through MLMD queries, and the lineage can be explored from the command line.

## My modifications

**1. Persistent SQLite metadata store.** The notebook uses `fake_database`, which disappears when the process ends. Here, every run writes to `mlmd/metadata.sqlite`, so lineage from all runs accumulates and can be queried later, which is how MLMD is meant to be used in production.

**2. A three-step pipeline instead of one step.**

| Step | Execution type | Inputs | Output artifact |
|---|---|---|---|
| Statistics for train, eval and serving | `StatisticsGen` (3 executions) | `DataSet` | `Statistics` |
| Schema inference | `SchemaGen` | train `Statistics` | `Schema` |
| Validation of eval and serving | `ExampleValidator` (2 executions) | `Statistics` + `Schema` | `Anomalies` |

The schema uses TFDV environments. `tips` is the label, so serving requests don't include it, and the schema only expects it in the `TRAINING` environment. Without this, every serving batch would be flagged for a missing column. The `Statistics` artifact type from the notebook's bonus exercise is now actually used. Each step reads its inputs from the URIs of its input artifacts, the way real pipeline components do, so a step never depends on another step's variables in memory.

**3. Dataset versioning by content.** Each CSV is fingerprinted with SHA-256. An unchanged file reuses its existing `DataSet` artifact, and a changed file at the same path is registered as a new version. Each artifact records its `version`, `row_count` and `sha256`.

**4. Caching through lineage.** Before running a step, the pipeline queries MLMD for a completed execution of the same step whose input events point to exactly the same artifacts. If it finds one, the outputs are reused and the new execution is recorded with the state `CACHED` and a link to the original execution. This is the MLMD use case "determine if an execution has been run on the same inputs before," the same mechanism TFX uses. `--no-cache` forces a full recompute, and changing `PIPELINE_VERSION` invalidates old results after a logic change.

**5. Contexts, built-in states, and atomic writes.** Every run gets its own `PipelineRun` context, which records its note, start and finish times, user, TFDV version, status and total anomalies. All runs also belong to one `Experiment` context. Executions use MLMD's built-in `last_known_state` (`RUNNING`, `COMPLETE`, `FAILED`, `CACHED`) instead of a custom `state` property. They are written with `put_execution`, which stores an execution, its events and its context links in one transaction. A step that raises an error is recorded as `FAILED` with the error message, and the run is marked `FAILED`. `--fail-on-anomalies` makes the pipeline exit with status 1, so it can act as a data-quality gate in CI.

**6. A lineage explorer, `lineage.py`.** The notebook's single lookup became a command-line tool:

| Command | What it answers | MLMD feature used |
|---|---|---|
| `runs` | What did each run compute, reuse, or fail? | Contexts, associations |
| `trace` | Which datasets and schema produced this anomaly report? | Recursing upstream through events |
| `downstream` | What was derived from this dataset, and in which runs? | Recursing downstream through events, attributions |
| `problems` | Which anomaly reports found something, and from which data? | Artifact properties, recursing upstream |
| `graph` | What does a run's lineage look like? | Executions, artifacts and events of one context |

MLMD 1.21 removed declarative filter queries, which depended on ZetaSQL, so `problems` filters artifacts on their `anomaly_count` property in Python instead.

**7. A data-drift experiment.** `make_drifted_serving.py` writes a copy of the serving data with three realistic upstream problems: a dropped column, a payment type the schema has never seen, and an unexpected new column. Running the pipeline on it shows that only the two serving steps are recomputed, and that `trace` and `problems` lead straight back to the bad file.

## Results

I ran the pipeline three times against the same metadata store. This is the output of `python lineage.py runs`:

```
Run                    Status     Computed  Cached  Failed Anomalies  Note
--------------------------------------------------------------------------
run-20261206-222802    COMPLETED         6       0       0         2  baseline
run-20261206-222918    COMPLETED         0       6       0         2  rerun, nothing changed
run-20261206-222940    COMPLETED         2       4       0         5  drifted serving data
```

**Baseline.** The eval data has two anomalies. `company` has cab companies that never appear in the training data, and `payment_type` has the value `Prcard`, which the schema doesn't know. The serving data passes with no anomalies, because the schema doesn't expect the `tips` label in the `SERVING` environment.

**Rerun.** Every dataset was recognized by its SHA-256 fingerprint, and every step found a completed execution with identical inputs. All six steps were reused and recorded as `CACHED`.

**Drifted serving data.** Only the two steps that depend on the serving data ran again. The other four were reused from earlier runs. The serving validator found one anomaly for each problem the drift script introduced:

```
serving  3 anomalies
  - payment_type: Unexpected string values
  - surge_multiplier: New column
  - trip_start_day: Column dropped
```

In the run's lineage graph from `python lineage.py graph`, solid blue boxes are steps that ran and dashed boxes are steps reused from the cache:

![Lineage graph of the drifted run](lineage_graph.png)

`python lineage.py trace` follows the serving anomaly report back to the raw data it came from. The serving statistics lead to the drifted file, and the schema leads to the training data from the first run:

```
Anomalies #12 (serving, 3 anomalies)  outputs/run-20261206-222940/serving_anomalies.pbtxt
  <- made by ExampleValidator #18 [COMPLETE] in run-20261206-222940
    statistics: Statistics #11 (serving)  outputs/run-20261206-222940/serving_stats.pbtxt
      <- made by StatisticsGen #15 [COMPLETE] in run-20261206-222940
        examples: DataSet #10 (serving, v1, 100 rows, sha256 79ce4104)  data/serving_drifted/data.csv
    schema: Schema #7 (v1, 18 features)  outputs/run-20261206-222802/schema.pbtxt
      <- made by SchemaGen #4 [COMPLETE] in run-20261206-222802
        statistics: Statistics #4 (train)  outputs/run-20261206-222802/train_stats.pbtxt
          <- made by StatisticsGen #1 [COMPLETE] in run-20261206-222802
            examples: DataSet #1 (train, v1, 10,000 rows, sha256 8876d344)  data/train/data.csv
```

In a real system, this is how you would find which upstream data caused a bad validation result.

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | Runs the pipeline and records its lineage |
| `lineage.py` | Queries the lineage and draws the graph |
| `mlmd_utils.py` | Shared store connection, type definitions and helpers |
| `make_drifted_serving.py` | Creates the drifted serving data for the experiment |
| `lineage_graph.png` | Lineage graph of the drifted-data run |
| `C2_W3_Lab_1_MLMetadata.ipynb` | The original lab notebook, unchanged |
| `schema.pbtxt` | The schema produced by the original notebook, kept for reference |
| `data/` | Chicago Taxi train (10,000 rows), eval (5,000 rows) and serving (100 rows, no `tips`) data |

The pipeline writes run outputs to `outputs/<run name>/` and the metadata store to `mlmd/`. Both are excluded from Git.

## How to run

ml-metadata and TFDV publish wheels for Python 3.10 to 3.13, so use one of those versions (3.12 recommended):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the pipeline, rerun it unchanged, then run it on drifted serving data:

```bash
python pipeline.py --note "baseline"
python pipeline.py --note "rerun, nothing changed"
python make_drifted_serving.py
python pipeline.py --serving data/serving_drifted/data.csv --note "drifted serving data"
```

Explore the lineage:

```bash
python lineage.py runs
python lineage.py trace
python lineage.py downstream --uri data/train/data.csv
python lineage.py problems
python lineage.py graph
```

To start over with an empty metadata store, delete the `mlmd/` and `outputs/` folders.

## Credits

Based on the MLMD Lab 1 notebook in [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps), which uses the Chicago Taxi dataset and the [ML Metadata](https://github.com/google/ml-metadata) and [TensorFlow Data Validation](https://github.com/tensorflow/data-validation) libraries.
