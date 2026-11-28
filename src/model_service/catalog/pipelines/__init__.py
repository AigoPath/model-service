"""Pipeline files (`catalog/pipelines/<id>.yaml`) and what they resolve to.

A pipeline is one slide-in, results-out job: a source, steps (`{model: <id>}`
calls a model, `{use: <step>}` a component) and sinks, through which one
value flows. Loading checks the tile geometry against the first model step,
checks that each step takes what the one before it gives, checks the context
and frame fields sinks read and binds options to the file's `parameters`. `resolve_run` turns one into the document a run
executes, and `load_resolved` reads that document back on the runner.
"""

from model_service.catalog.pipelines.declaration import Pipeline
from model_service.catalog.pipelines.document import (
    FOLDER,
    build_pipeline,
    pipeline_schema,
)
from model_service.catalog.pipelines.parameters import (
    Binding,
    InvalidParameters,
    Parameter,
)
from model_service.catalog.pipelines.resolved import (
    ResolvedPipeline,
    ResolvedPipelineInvalid,
    load_resolved,
    resolve_run,
)
from model_service.catalog.pipelines.steps import (
    ComponentStep,
    ModelStep,
    PipelineStep,
)


__all__ = [
    "FOLDER",
    "Binding",
    "ComponentStep",
    "InvalidParameters",
    "ModelStep",
    "Parameter",
    "Pipeline",
    "PipelineStep",
    "ResolvedPipeline",
    "ResolvedPipelineInvalid",
    "build_pipeline",
    "load_resolved",
    "pipeline_schema",
    "resolve_run",
]
