"""
Explore the lineage that pipeline.py recorded in the ML Metadata store.

  python lineage.py runs          every pipeline run, with computed/cached steps and anomalies
  python lineage.py trace         trace the newest serving anomaly report back to its raw data
  python lineage.py trace --artifact-id 7
  python lineage.py downstream    everything derived from data/train/data.csv
  python lineage.py downstream --uri data/serving/data.csv
  python lineage.py problems      anomaly reports that found something (an MLMD filter query)
  python lineage.py graph         draw the newest run's lineage graph to lineage_graph.png
  python lineage.py graph --run run-20261206-153000 --out my_graph.png
"""

import argparse

from ml_metadata.metadata_store import metadata_store
from ml_metadata.proto import metadata_store_pb2 as mlmd_pb2

import mlmd_utils as mu

COMPLETE = mlmd_pb2.Execution.COMPLETE
CACHED = mlmd_pb2.Execution.CACHED
FAILED = mlmd_pb2.Execution.FAILED


class Lineage:
    """Small helpers for walking events between artifacts and executions."""

    def __init__(self, store):
        self.store = store
        self.artifact_types = {t.id: t.name for t in store.get_artifact_types()}
        self.execution_types = {t.id: t.name for t in store.get_execution_types()}
        self.run_type_id = store.get_context_type("PipelineRun").id

    def artifact(self, artifact_id):
        found = self.store.get_artifacts_by_id([artifact_id])
        if not found:
            raise SystemExit(f"No artifact with id {artifact_id}.")
        return found[0]

    def runs_of_execution(self, execution_id):
        return [c.name for c in self.store.get_contexts_by_execution(execution_id)
                if c.type_id == self.run_type_id]

    def runs_of_artifact(self, artifact_id):
        return [c.name for c in self.store.get_contexts_by_artifact(artifact_id)
                if c.type_id == self.run_type_id]

    def producer(self, artifact_id):
        """The execution that created an artifact. Cached executions only reused it."""
        events = self.store.get_events_by_artifact_ids([artifact_id])
        ids = [e.execution_id for e in events if e.type in mu.OUTPUT_EVENTS]
        if not ids:
            return None  # raw data: registered directly, not produced by a step
        executions = self.store.get_executions_by_id(ids)
        return min(executions, key=lambda ex: (ex.last_known_state == CACHED, ex.id))

    def io(self, execution_id, event_types):
        """[(role, artifact)] for an execution's inputs or outputs."""
        events = [e for e in self.store.get_events_by_execution_ids([execution_id])
                  if e.type in event_types]
        if not events:
            return []
        by_id = {a.id: a for a in self.store.get_artifacts_by_id([e.artifact_id for e in events])}
        return [(mu.event_key(e), by_id[e.artifact_id]) for e in events]

    def upstream_datasets(self, art):
        """The raw DataSet artifacts an artifact ultimately came from."""
        ex = self.producer(art.id)
        if ex is None:
            return [art]
        found = {}
        for _, parent in self.io(ex.id, mu.INPUT_EVENTS):
            for dataset in self.upstream_datasets(parent):
                found[dataset.id] = dataset
        return list(found.values())

    def downstream(self, artifact_id):
        """Every artifact derived, directly or indirectly, from this one."""
        seen, queue, found = {artifact_id}, [artifact_id], []
        while queue:
            events = self.store.get_events_by_artifact_ids([queue.pop(0)])
            for ex_id in sorted({e.execution_id for e in events if e.type in mu.INPUT_EVENTS}):
                for _, child in self.io(ex_id, mu.OUTPUT_EVENTS):
                    if child.id not in seen:
                        seen.add(child.id)
                        found.append(child)
                        queue.append(child.id)
        return found

    def describe(self, art):
        type_name = self.artifact_types[art.type_id]
        details = []
        if mu.prop(art, "split"):
            details.append(mu.prop(art, "split"))
        if type_name in ("DataSet", "Schema"):
            details.append(f"v{mu.prop(art, 'version')}")
        if type_name == "DataSet":
            details.append(f"{mu.prop(art, 'row_count', 0):,} rows")
            details.append(f"sha256 {mu.prop(art, 'sha256', '')[:8]}")
        if type_name == "Schema":
            details.append(f"{mu.prop(art, 'num_features')} features")
        if type_name == "Anomalies":
            details.append(f"{mu.prop(art, 'anomaly_count')} anomalies")
        return f"{type_name} #{art.id} ({', '.join(details)})  {art.uri}"

    def describe_execution(self, ex):
        runs = ", ".join(self.runs_of_execution(ex.id)) or "no run"
        return f"{self.execution_types[ex.type_id]} #{ex.id} [{mu.state_name(ex)}] in {runs}"


# ---- commands --------------------------------------------------------------

def cmd_runs(lin, args):
    contexts = lin.store.get_contexts_by_type("PipelineRun")
    if not contexts:
        print("No runs recorded yet.")
        return
    header = f"{'Run':<22} {'Status':<10} {'Computed':>8} {'Cached':>7} {'Failed':>7} {'Anomalies':>9}  Note"
    print(header)
    print("-" * len(header))
    for ctx in sorted(contexts, key=lambda c: c.id):
        states = [ex.last_known_state for ex in lin.store.get_executions_by_context(ctx.id)]
        anomalies = mu.prop(ctx, "total_anomalies")
        print(f"{ctx.name:<22} {mu.prop(ctx, 'status', '?'):<10} {states.count(COMPLETE):>8} "
              f"{states.count(CACHED):>7} {states.count(FAILED):>7} "
              f"{'-' if anomalies is None else anomalies:>9}  {mu.prop(ctx, 'note', '')}")


def print_upstream(lin, art, depth=0, role=None):
    pad = "    " * depth
    print(f"{pad}{role + ': ' if role else ''}{lin.describe(art)}")
    ex = lin.producer(art.id)
    if ex is None:
        return
    print(f"{pad}  <- made by {lin.describe_execution(ex)}")
    for input_role, parent in lin.io(ex.id, mu.INPUT_EVENTS):
        print_upstream(lin, parent, depth + 1, input_role)


def cmd_trace(lin, args):
    if args.artifact_id:
        art = lin.artifact(args.artifact_id)
    else:
        reports = [a for a in lin.store.get_artifacts_by_type("Anomalies")
                   if mu.prop(a, "split") == "serving"]
        if not reports:
            raise SystemExit("No serving anomaly reports yet. Run pipeline.py first.")
        art = max(reports, key=lambda a: a.id)
    print("How was this artifact made?\n")
    print_upstream(lin, art)


def cmd_downstream(lin, args):
    if args.artifact_id:
        roots = [lin.artifact(args.artifact_id)]
    else:
        roots = [a for a in lin.store.get_artifacts_by_uri(args.uri)
                 if lin.artifact_types[a.type_id] == "DataSet"]
        if not roots:
            raise SystemExit(f"No DataSet artifact with uri {args.uri}.")
    for root in sorted(roots, key=lambda a: a.id):
        print(f"Derived from {lin.describe(root)}:")
        derived = lin.downstream(root.id)
        if not derived:
            print("  (nothing yet)")
        for art in derived:
            print(f"  {lin.describe(art)}")
            print(f"      in runs: {', '.join(lin.runs_of_artifact(art.id))}")
        print()


def cmd_problems(lin, args):
    query = 'type = "Anomalies" AND properties.anomaly_count.int_value > 0'
    try:
        options = metadata_store.ListOptions(filter_query=query)
        reports = lin.store.get_artifacts(list_options=options)
        print(f"MLMD filter query: {query}\n")
    except Exception as err:  # older MLMD versions without filter queries
        print(f"(Filter query not supported here: {err}. Filtering in Python instead.)\n")
        reports = [a for a in lin.store.get_artifacts_by_type("Anomalies")
                   if mu.prop(a, "anomaly_count", 0) > 0]
    if not reports:
        print("No anomaly report has found anything.")
        return
    for art in sorted(reports, key=lambda a: a.id):
        datasets = [f"{d.uri} ({mu.prop(d, 'split')} v{mu.prop(d, 'version')})"
                    for d in sorted(lin.upstream_datasets(art), key=lambda d: d.id)]
        print(lin.describe(art))
        print(f"    features: {mu.prop(art, 'anomalous_features', '')}")
        print(f"    from:     {'; '.join(datasets)}")
        print(f"    in runs:  {', '.join(lin.runs_of_artifact(art.id))}")


def artifact_label(art, type_name):
    if type_name == "DataSet":
        return (f"DataSet #{art.id}\n{mu.prop(art, 'split')} v{mu.prop(art, 'version')}, "
                f"{mu.prop(art, 'row_count', 0):,} rows")
    if type_name == "Schema":
        return f"Schema #{art.id}\nv{mu.prop(art, 'version')}, {mu.prop(art, 'num_features')} features"
    if type_name == "Anomalies":
        return f"Anomalies #{art.id}\n{mu.prop(art, 'split')}: {mu.prop(art, 'anomaly_count')} found"
    return f"{type_name} #{art.id}\n{mu.prop(art, 'split', '')}"


def cmd_graph(lin, args):
    if args.run:
        ctx = lin.store.get_context_by_type_and_name("PipelineRun", args.run)
        if ctx is None:
            raise SystemExit(f"No run named {args.run}. See `python lineage.py runs`.")
    else:
        runs = lin.store.get_contexts_by_type("PipelineRun")
        if not runs:
            raise SystemExit("No runs recorded yet.")
        ctx = max(runs, key=lambda c: c.id)

    executions = lin.store.get_executions_by_context(ctx.id)
    events = lin.store.get_events_by_execution_ids([ex.id for ex in executions])
    artifacts = lin.store.get_artifacts_by_id(sorted({e.artifact_id for e in events}))
    split_order = {"train": 0, "eval": 1, "serving": 2}

    nodes, edges = {}, []
    for art in artifacts:
        type_name = lin.artifact_types[art.type_id]
        nodes[("a", art.id)] = {"label": artifact_label(art, type_name), "group": type_name,
                                "order": split_order.get(mu.prop(art, "split"), 3)}
    for ex in executions:
        nodes[("e", ex.id)] = {"label": f"{lin.execution_types[ex.type_id]} #{ex.id}\n{mu.state_name(ex)}",
                               "group": "execution", "state": ex.last_known_state}
    for e in events:
        if e.type in mu.INPUT_EVENTS:
            edges.append((("a", e.artifact_id), ("e", e.execution_id)))
        elif e.type in mu.OUTPUT_EVENTS:
            edges.append((("e", e.execution_id), ("a", e.artifact_id)))

    note = mu.prop(ctx, "note", "")
    draw_graph(nodes, edges, f"Lineage of {ctx.name}" + (f" ({note})" if note else ""), args.out)
    print(f"Saved the lineage graph of {ctx.name} to {args.out}")


# ---- drawing -----------------------------------------------------------------

COLORS = {"DataSet": "#cfe2f3", "Statistics": "#d9ead3", "Schema": "#fff2cc",
          "Anomalies": "#f4cccc", "execution": "#3c78d8"}


def layout(nodes, edges):
    """Left-to-right layers by longest path, rows by the average row of each node's parents."""
    parents = {n: [] for n in nodes}
    children = {n: [] for n in nodes}
    for u, v in edges:
        children[u].append(v)
        parents[v].append(u)

    depth = {n: 0 for n in nodes}
    indegree = {n: len(parents[n]) for n in nodes}
    queue = [n for n in nodes if indegree[n] == 0]
    while queue:
        u = queue.pop(0)
        for v in children[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)

    layers = {}
    for n, d in depth.items():
        layers.setdefault(d, []).append(n)

    row = {}
    for d in sorted(layers):
        members = layers[d]
        if d == 0:
            members.sort(key=lambda n: (nodes[n].get("order", 0), n))
            wanted = {n: i - (len(members) - 1) / 2 for i, n in enumerate(members)}
        else:
            wanted = {n: sum(row[p] for p in parents[n]) / len(parents[n]) for n in members}
            members.sort(key=lambda n: (wanted[n], nodes[n].get("order", 0), n))
        # Keep at least one row between nodes in a layer, then re-center on the wanted rows.
        placed = []
        for n in members:
            placed.append(wanted[n] if not placed else max(wanted[n], placed[-1] + 1))
        shift = (sum(wanted.values()) - sum(placed)) / len(placed)
        for n, r in zip(members, placed):
            row[n] = r + shift
    return depth, row


def draw_graph(nodes, edges, title, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch

    depth, row = layout(nodes, edges)
    w, h, dx = 2.5, 0.8, 3.3
    n_layers = max(depth.values()) + 1
    top, bottom = min(row.values()), max(row.values())
    fig, ax = plt.subplots(figsize=(max(8, n_layers * 2.4), max(4, (bottom - top + 1) * 1.3 + 1.5)))
    pos = {n: (depth[n] * dx, row[n]) for n in nodes}

    for u, v in edges:
        (x1, y1), (x2, y2) = pos[u], pos[v]
        ax.annotate("", xy=(x2 - w / 2, y2), xytext=(x1 + w / 2, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.1, shrinkA=0, shrinkB=1))

    for n, info in nodes.items():
        x, y = pos[n]
        is_execution = info["group"] == "execution"
        face = COLORS.get(info["group"], "#eeeeee")
        if is_execution and info["state"] == CACHED:
            face = "#a4b9dc"
        elif is_execution and info["state"] == FAILED:
            face = "#cc4125"
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor=face, edgecolor="#333333", linewidth=1,
            linestyle="--" if is_execution and info["state"] == CACHED else "-"))
        ax.text(x, y, info["label"], ha="center", va="center", fontsize=8,
                color="white" if is_execution and info["state"] != CACHED else "#222222")

    ax.set_xlim(-w / 2 - 0.3, (n_layers - 1) * dx + w / 2 + 0.3)
    ax.set_ylim(bottom + h / 2 + 0.5, top - h / 2 - 0.5)  # first row at the top
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    legend = [Patch(facecolor=COLORS[k], edgecolor="#333333", label=k)
              for k in ("DataSet", "Statistics", "Schema", "Anomalies")]
    legend += [Patch(facecolor=COLORS["execution"], edgecolor="#333333", label="Execution (computed)"),
               Patch(facecolor="#a4b9dc", edgecolor="#333333", linestyle="--", label="Execution (cached)")]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=6,
              fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Explore the lineage recorded by pipeline.py")
    parser.add_argument("--db", default=mu.DEFAULT_DB, help="path of the SQLite metadata store")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("runs", help="list pipeline runs")
    p = sub.add_parser("trace", help="trace an artifact back to its raw data")
    p.add_argument("--artifact-id", type=int)
    p = sub.add_parser("downstream", help="list everything derived from a dataset")
    p.add_argument("--uri", default="data/train/data.csv")
    p.add_argument("--artifact-id", type=int)
    sub.add_parser("problems", help="anomaly reports that found anomalies")
    p = sub.add_parser("graph", help="draw a run's lineage graph")
    p.add_argument("--run")
    p.add_argument("--out", default="lineage_graph.png")
    args = parser.parse_args()

    lin = Lineage(mu.connect(args.db, create=False))
    {"runs": cmd_runs, "trace": cmd_trace, "downstream": cmd_downstream,
     "problems": cmd_problems, "graph": cmd_graph}[args.command](lin, args)


if __name__ == "__main__":
    main()
