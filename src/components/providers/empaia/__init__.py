"""Components that offer a pipeline as an EMPAIA app.

- converters/: turn an EMPAIA input type into a run input;
- publishers/: carry a stored output into EMPAIA as an output type.

The EAD type declared in the catalog picks one; see `model_service.registry.empaia`.
They adapt the EMPAIA provider, so unlike the rest of `components` they
import its gateway types from `model_service.providers.empaia`.
"""
