"""A pipeline's parameters: what a caller may change, and the options that follow.

A pipeline file declares each parameter with its default and binds options of
its components to it:

```yaml
parameters:
  stride: {default: 0.5}
steps:
  - {use: tiles, stride_fraction: {parameter: stride}}
```

The `Binder` fills a bound option with the parameter's value while the file
loads and records where every parameter is bound. The value is the default,
or the caller's: `Pipeline.with_parameters` loads the file again with the
caller's values, so every load-time check runs on what the run uses. The
parameter's schema is merged from the options bound to it, so one parameter
can serve several components.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from model_service.catalog.errors import render_path
from model_service.catalog.schema import ParameterRef
from model_service.catalog.validation import problems


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from components import Component
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.errors import CatalogError, YamlPath


NAME = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")
PATH: YamlPath = ("parameters",)
# Schema keys that narrow a value; the bounds of options bound together add up.
LOWER = ("minimum", "exclusiveMinimum", "minLength", "minItems")
UPPER = ("maximum", "exclusiveMaximum", "maxLength", "maxItems")
# What must agree for two options to share a parameter.
SHAPE = ("type", "anyOf", "enum", "const", "format")


class ParameterFields(BaseModel):
    """One entry of `parameters:`."""

    model_config = ConfigDict(extra="forbid", title="parameter")

    default: Any = Field(
        description="The value a run uses unless a caller or a provider sets one."
    )


class InvalidParameters(ValueError):
    """A caller's parameters the pipeline does not take, or whose values do not fit."""


@dataclass(frozen=True)
class Binding:
    """One option bound to a parameter.

    Attributes:
        path: Where the component sits in the pipeline file.
        option: The option's name.
    """

    path: YamlPath
    option: str


@dataclass(frozen=True)
class Parameter:
    """A declared parameter, with the options it sets.

    Attributes:
        default: The file's value, patched by the environment.
        value: The value this run uses: the default, or the caller's.
        schema: The JSON Schema of its values, merged from the bound options.
        bindings: The options it sets, in file order.
    """

    default: Any
    value: Any
    schema: dict[str, Any] = field(compare=False)
    bindings: tuple[Binding, ...]


@dataclass(frozen=True)
class _Use:
    """A binding with the component class it was found in."""

    binding: Binding
    component: type[Component]


class Binder:
    """Binds options to declared parameters as the components of one file resolve.

    The context calls `bind` for each component with the options as the file
    wrote them. `parameters` is called once every component has been seen.
    """

    def __init__(
        self,
        ctx: ResolveContext,
        declared: Mapping[str, Any],
        failed: Collection[str] = (),
        values: Mapping[str, Any] | None = None,
    ) -> None:
        """Start with the declared parameters.

        Args:
            ctx: Collects errors.
            declared: Each parameter's name and default.
            failed: Parameters whose declaration was reported as wrong; bindings
                to them are not reported again.
            values: The caller's value for a parameter, instead of its default.
        """
        self._ctx = ctx
        self._declared = declared
        self._supplied = frozenset(values or {})
        self._values = {**declared, **(values or {})}
        self._failed = frozenset(failed)
        self._named: set[str] = set()
        self._uses: dict[str, list[_Use]] = {}

    def bind(
        self, component: type[Component], options: dict[str, Any], path: YamlPath
    ) -> dict[str, Any] | None:
        """Replace each `{parameter: <name>}` option with the parameter's value.

        Args:
            component: The component the options are for.
            options: The options as the file wrote them.
            path: Where the component sits in the file.

        Returns:
            The options, or None after an error: a binding that is malformed or
            names an undeclared parameter, or a value the option refuses.
        """
        bound = dict(options)
        ok = True
        for option, value in options.items():
            if not (isinstance(value, dict) and "parameter" in value):
                continue
            where = (*path, option)
            try:
                name = ParameterRef.model_validate(value).parameter
            except ValidationError as error:
                self._malformed(error, where)
                if isinstance(value["parameter"], str):
                    self._named.add(value["parameter"])
                ok = False
                continue
            self._named.add(name)
            if name in self._failed:
                ok = False
                continue
            if name not in self._declared:
                self._undeclared(name, (*where, "parameter"))
                ok = False
                continue
            if option not in component.Options.model_fields:
                continue
            self._uses.setdefault(name, []).append(
                _Use(Binding(path, option), component)
            )
            if self._refused(name, component, option, path):
                ok = False
                continue
            bound[option] = self._values[name]
        return bound if ok else None

    def parameters(self) -> dict[str, Parameter] | None:
        """The declared parameters with their schemas and bindings.

        Returns:
            Each parameter by name, or None after an error: a parameter bound
            nowhere, or options of different types bound to one parameter.
        """
        found: dict[str, Parameter] = {}
        ok = True
        for name, default in self._declared.items():
            uses = self._uses.get(name, [])
            if not uses:
                if name not in self._named:
                    self._unbound(name)
                    ok = False
                continue
            schema = self._merged(name, uses)
            if schema is None:
                ok = False
                continue
            found[name] = Parameter(
                default, self._values[name], schema, tuple(u.binding for u in uses)
            )
        return found if ok and not self._ctx.errors else None

    def _refused(
        self, name: str, component: type[Component], option: str, path: YamlPath
    ) -> bool:
        """Report a value the bound option does not take.

        Args:
            name: The parameter.
            component: The component with the option.
            option: The option.
            path: Where the component sits in the file.

        Returns:
            Whether the option refused the value.
        """
        value = self._values[name]
        try:
            component.Options.model_validate({option: value})
        except ValidationError as error:
            for loc, problem, _ in problems(
                error, component.Options, noun="option", owner=f"`{component.name}`"
            ):
                if loc == (option,):
                    default = name not in self._supplied
                    self._ctx.error(
                        (*PATH, name, "default") if default else (*path, option),
                        f"{problem.message}; it is bound to option `{option}` of "
                        f"`{component.name}` at {render_path(path)}",
                        problem.fits,
                        "change `default`" if default else "send another value",
                    )
                    return True
        return False

    def _merged(self, name: str, uses: list[_Use]) -> dict[str, Any] | None:
        """One schema for the options bound to a parameter.

        The first option gives the schema and description; the bounds of the
        others narrow it.

        Args:
            name: The parameter.
            uses: Its bindings, at least one.

        Returns:
            The schema, or None after reporting an option of another type.
        """
        first = uses[0]
        merged = option_schema(first.component, first.binding.option)
        for use in uses[1:]:
            schema = option_schema(use.component, use.binding.option)
            if _shape(schema) != _shape(merged):
                self._ctx.error(
                    (*use.binding.path, use.binding.option),
                    f"parameter `{name}` is bound to option "
                    f"`{first.binding.option}` of `{first.component.name}` at "
                    f"{render_path(first.binding.path)}, {_type(merged)}, and to "
                    f"option `{use.binding.option}`, {_type(schema)}",
                    "Options bound to one parameter must take one type",
                    "bind them to separate parameters",
                )
                return None
            merged = _narrowed(merged, schema)
        return merged

    def _malformed(self, error: ValidationError, path: YamlPath) -> None:
        """Report a binding with a missing, unknown or invalid key.

        Args:
            error: What validating the binding raised.
            path: Where the binding is.
        """
        for loc, problem, hint in problems(
            error, ParameterRef, noun="key", owner="a binding"
        ):
            self._ctx.error((*path, *loc), problem.message, problem.fits, hint)

    def _undeclared(self, name: str, path: YamlPath) -> None:
        """Report a binding to a parameter the file does not declare.

        Args:
            name: The name the binding gives.
            path: Where it is.
        """
        close = difflib.get_close_matches(name, self._declared, n=1)
        self._ctx.error(
            path,
            f"no parameter `{name}`",
            f"Parameters: {', '.join(self._declared) or 'none'}",
            f"did you mean `{close[0]}`?"
            if close
            else f"declare it as `parameters: {{{name}: {{default: …}}}}`",
        )

    def _unbound(self, name: str) -> None:
        """Report a declared parameter no option is bound to.

        Args:
            name: The parameter.
        """
        self._ctx.error(
            (*PATH, name),
            f"parameter `{name}` is bound to no option",
            f"Bind it with `<option>: {{parameter: {name}}}` in a step",
            "bind it or remove it",
        )


def declared(ctx: ResolveContext, value: object) -> tuple[dict[str, Any], set[str]]:
    """Read `parameters:` into each parameter's name and default.

    Args:
        ctx: Collects errors.
        value: The `parameters:` value; None when the file has none.

    Returns:
        Name to default for the parameters that are right, and the names of
        those reported as wrong.
    """
    if value is None:
        return {}, set()
    if not isinstance(value, dict):
        ctx.error(
            PATH,
            "not a mapping",
            "`parameters: {<name>: {default: <value>}, …}`",
            "write `parameters:` as a mapping of names to defaults",
        )
        return {}, set()
    found: dict[str, Any] = {}
    failed: set[str] = set()
    for name, entry in value.items():
        if not isinstance(name, str) or not NAME.fullmatch(name):
            ctx.error(
                (*PATH, name),
                f"`{name}` is not a snake_case name",
                "Names like `stride_fraction`",
                "rename the parameter",
            )
            failed.add(str(name))
            continue
        fields = ctx.fields(ParameterFields, entry, (*PATH, name))
        if fields is None:
            failed.add(name)
        else:
            found[name] = fields.default
    return found, failed


def blamed(
    parameters: Mapping[str, Parameter],
    supplied: Collection[str],
    errors: list[CatalogError],
) -> list[str]:
    """The supplied parameters a load's errors point at.

    Args:
        parameters: The pipeline's parameters, as it loaded with its defaults.
        supplied: The names of the values the caller sent.
        errors: What loading with them reported.

    Returns:
        The names whose bound component an error sits at or under, sorted; all
        the supplied names if an error sits elsewhere, e.g. at a step that
        no longer follows the one a value changed.
    """
    hit = {
        name
        for name in supplied
        for binding in parameters[name].bindings
        for error in errors
        if error.at[: len(binding.path)] == binding.path
    }
    return sorted(hit or supplied)


def option_schema(component: type[Component], option: str) -> dict[str, Any]:
    """The JSON Schema of one option, with its description.

    Args:
        component: The component.
        option: The option's name.

    Returns:
        The schema without the option's title and default; enumerations are
        written out.
    """
    schema = component.Options.model_json_schema()
    prop = dict(schema["properties"][option])
    if "$ref" in prop:
        prop |= schema["$defs"][prop.pop("$ref").rsplit("/", 1)[-1]]
    return {k: v for k, v in prop.items() if k not in {"title", "default"}}


def _shape(schema: dict[str, Any]) -> dict[str, Any]:
    """What two schemas must share to describe the same type.

    Args:
        schema: An option's schema.

    Returns:
        Its type keys.
    """
    return {k: schema[k] for k in SHAPE if k in schema}


def _type(schema: dict[str, Any]) -> str:
    """A schema's type in a few words, for an error.

    Args:
        schema: An option's schema.

    Returns:
        E.g. `an integer`, `a number`.
    """
    kind = str(schema.get("type", "a value"))
    article = "an" if kind[0] in "aeiou" else "a"
    return f"{article} {kind}" if "type" in schema else kind


def _narrowed(schema: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """The schema with the bounds of another of the same type added.

    Args:
        schema: The schema so far.
        other: Another option's schema of the same type.

    Returns:
        A copy whose lower bounds are the highest and upper bounds the lowest.
    """
    narrowed = dict(schema)
    for keys, pick in ((LOWER, max), (UPPER, min)):
        for key in keys:
            values = [s[key] for s in (schema, other) if key in s]
            if values:
                narrowed[key] = pick(values)
    if not narrowed.get("description") and other.get("description"):
        narrowed["description"] = other["description"]
    return narrowed
