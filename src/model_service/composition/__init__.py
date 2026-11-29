"""The composition roots: the only modules that name the providers.

Each process has its own, so the pipeline runner never loads control-plane
code:

- control_plane.py: `app`, what uvicorn runs: the control plane with every
  provider's contribution.
- pipeline_runner.py: `app`, the Serve application the chart deploys: the
  runner with every provider's input access.

A new provider adds a `control_plane` and a `runner` module under
`providers/<name>/` and is wired into both roots here.
"""
