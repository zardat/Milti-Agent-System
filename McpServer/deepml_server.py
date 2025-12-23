"""Deep-ML FastMCP server."""

# pyright: reportMissingImports=false

import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from fastmcp import Context, FastMCP

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EXPERIMENT_FILE = DATA_DIR / "experiments.json"
PROJECT_OVERVIEW_FILE = DATA_DIR / "project_overview.md"


mcp = FastMCP(
    name="DeepML Experiment Server",
    version="0.1.0",
    instructions=(
        "Provides utilities for exploring Deep-ML vision experiments, including "
        "metrics summarization, resource listings, and planning prompts."
    ),
)


def _load_experiments() -> list[dict[str, Any]]:
    if not EXPERIMENT_FILE.exists():
        raise FileNotFoundError(
            f"Experiment data not found. Expected to locate {EXPERIMENT_FILE}"
        )

    with EXPERIMENT_FILE.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)

    experiments = payload.get("experiments", [])
    if not isinstance(experiments, list):
        raise ValueError("Invalid experiment payload; 'experiments' must be a list")

    return experiments


def _get_experiment(run_id: str) -> dict[str, Any]:
    for experiment in _load_experiments():
        if experiment.get("run_id") == run_id:
            return experiment
    raise ValueError(f"Run '{run_id}' is not present in the experiment data")


@mcp.tool
async def list_experiments(ctx: Context) -> list[dict[str, Any]]:
    """Return the available experiment runs with core metrics."""

    experiments = _load_experiments()
    await ctx.debug(f"Found {len(experiments)} experiments in the dataset")

    summary = []
    for item in experiments:
        summary.append(
            {
                "run_id": item.get("run_id"),
                "model": item.get("model"),
                "accuracy": item.get("accuracy"),
                "loss": item.get("loss"),
                "dataset": item.get("dataset"),
            }
        )

    return summary


@mcp.tool
async def summarize_metric(metric: str, ctx: Context) -> dict[str, Any]:
    """Compute summary statistics for a given metric across experiments."""

    metric = metric.lower().strip()
    valid_metrics = {"accuracy", "loss"}
    if metric not in valid_metrics:
        raise ValueError(f"Metric must be one of {sorted(valid_metrics)}")

    experiments = _load_experiments()
    values = [exp[metric] for exp in experiments if metric in exp]

    if not values:
        raise ValueError(f"No values recorded for metric '{metric}'")

    await ctx.info(f"Summarizing {metric} across {len(values)} experiments")

    return {
        "metric": metric,
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": mean(values),
        "median": median(values),
    }


@mcp.tool
async def compare_runs(run_a: str, run_b: str, ctx: Context) -> dict[str, Any]:
    """Compare two experiment runs and highlight metric deltas."""

    exp_a = _get_experiment(run_a)
    exp_b = _get_experiment(run_b)

    await ctx.debug(f"Comparing runs {run_a} and {run_b}")

    def _delta(metric: str) -> float:
        return exp_b[metric] - exp_a[metric]

    return {
        "run_a": {
            "run_id": exp_a["run_id"],
            "accuracy": exp_a["accuracy"],
            "loss": exp_a["loss"],
        },
        "run_b": {
            "run_id": exp_b["run_id"],
            "accuracy": exp_b["accuracy"],
            "loss": exp_b["loss"],
        },
        "deltas": {
            "accuracy": _delta("accuracy"),
            "loss": _delta("loss"),
        },
    }


@mcp.resource("deepml://project/overview")
async def project_overview(ctx: Context) -> str:
    """Return the project overview markdown document."""

    await ctx.debug("Serving project overview markdown")

    if not PROJECT_OVERVIEW_FILE.exists():
        raise FileNotFoundError(
            f"Project overview not found. Expected to locate {PROJECT_OVERVIEW_FILE}"
        )

    return PROJECT_OVERVIEW_FILE.read_text(encoding="utf-8")


@mcp.prompt
async def review_run_plan(run_id: str, ctx: Context) -> str:
    """Prompt template to review an experiment run and plan next steps."""

    experiment = _get_experiment(run_id)

    await ctx.debug(f"Generated review prompt for run {run_id}")

    parameters_block = json.dumps(experiment.get("parameters", {}), indent=2)

    return (
        "You are reviewing experiment {run_id} trained on {dataset} using the {model} "
        "model. The run achieved accuracy {accuracy:.3f} and loss {loss:.3f}. "
        "Parameters:\n{parameters}\n\nSummarize key learnings from this run, "
        "identify potential risk factors, and suggest two concrete follow-up experiments.".format(
            run_id=experiment["run_id"],
            dataset=experiment["dataset"],
            model=experiment["model"],
            accuracy=experiment["accuracy"],
            loss=experiment["loss"],
            parameters=parameters_block,
        )
    )


if __name__ == "__main__":
    mcp.run()

