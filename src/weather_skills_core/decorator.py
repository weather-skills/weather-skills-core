"""``@weather_skill`` decorator: CLI, open Dataset inputs, stamp/write outputs."""

import argparse
import functools
import inspect
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

from weather_skills_core import provenance as provenance_mod
from weather_skills_core import standard_args
from weather_skills_core import standard_dataset as std
from weather_skills_core.dataset_type import Dataset
from weather_skills_core.errors import SkillError, UsageError

# xarray, numpy, and pint load inside the functions that use them, so importing
# a skill (and ``--help`` / usage errors) stays fast.

# Accumulated by ``@weather_skill.argument`` (bottom-up); weather_skill reads it.
ARGS_ATTR = "__weather_skill_arguments__"

# The decorator opens each Dataset argument and hands the skill an xr.Dataset, so
# the skill no longer sees the path. This attr records it (ds.attrs[INPUT_PATH_ATTR]
# = the path as given on the command line) so a skill can match a dataset back to a
# file its own arguments name. In-memory only: stripped before any output is written.
INPUT_PATH_ATTR = "weather_skills_input_path"


def argv_has_option(argv: list[str], option_strings) -> bool:
    """True when one of ``option_strings`` is present (bare, space, or ``--flag=``)."""
    for flag in option_strings:
        for arg in argv:
            if arg == flag or (flag.startswith("--") and arg.startswith(f"{flag}=")):
                return True
    return False


class Argument:
    """One stacked CLI flag (same kwargs as ``argparse.add_argument``).

    ``probe=True`` is reserved: when that flag is on argv, the decorator
    drops every ``required=True`` flag (including ``-o``) and skips writing.
    ``external_input=True`` marks a file of data from outside the skills that
    the skill reads (an imported CSV or NetCDF): it is hashed and recorded as
    an input with no history, so figures made from it carry no provenance stamp.
    """

    def __init__(self, *option_strings, **kwargs):
        if not option_strings:
            raise ValueError("Argument requires at least one option string or positional name")
        kwargs = dict(kwargs)
        self.probe = bool(kwargs.pop("probe", False))
        self.external_input = bool(kwargs.pop("external_input", False))
        self.option_strings = option_strings
        self.kwargs = kwargs
        self.dataset_type: Dataset | None = None
        type_kw = self.kwargs.get("type")
        if isinstance(type_kw, Dataset):
            self.dataset_type = type_kw

    @property
    def dest(self) -> str:
        if "dest" in self.kwargs:
            return self.kwargs["dest"]
        flag = next(
            (f for f in self.option_strings if f.startswith("--")),
            self.option_strings[0],
        )
        return flag.lstrip("-").replace("-", "_")


def _history_json_default(obj):
    """Record objects with ``to_dict()`` (e.g. a parsed spec) as dicts, not their ``str``."""
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return str(obj)


def _run_dir_path(value):
    """A recorded arg with a file path made relative to the run folder.

    An absolute or ``~`` path to an existing file (alone, or as PATH in
    PATH=NAME) is rewritten relative to the working directory; anything else is
    returned as given. Lists are rewritten item by item.
    """
    if isinstance(value, list):
        return [_run_dir_path(v) for v in value]
    if not isinstance(value, str):
        return value
    path, sep, name = value.rpartition("=")
    if not sep:
        path, name = value, ""
    if not path.startswith(("/", "~")):
        return value
    try:
        found = Path(path).expanduser().exists()
    except OSError:  # not a path (too long, bad characters)
        found = False
    return os.path.relpath(Path(path).expanduser()) + sep + name if found else value


def build_history(name, version, args, params, input_paths, upstream, revision=None):
    """Record this skill as the newest step of a flat provenance history.

    The history is every parent's steps (each distinct step once, see
    ``provenance.flatten_history``) followed by this step. Each input names the
    parent's newest step as ``node``; an input with no history has none. One
    input is an object, several are a list. ``revision`` is the git identity of
    the skill that ran (commit / repo / dirty).

    ``args`` keeps every flag but ``--output``, inputs included, so each file
    a step read is named in its args by the path it was passed, relative to the
    run folder.
    """
    entry_args = {k: v for k, v in vars(args).items() if k != "output"}
    for dest in ("date", "start_time", "end_time"):
        value = params.get(dest)
        if isinstance(value, list):
            entry_args[dest] = [d.isoformat() for d in value]
        elif value is not None:
            entry_args[dest] = value.isoformat()
    entry_args = json.loads(json.dumps(entry_args, default=_history_json_default))
    entry_args = {k: _run_dir_path(v) for k, v in entry_args.items()}

    parents = [provenance_mod.flatten_history(hist) for hist in upstream]
    refs = []
    for path, steps in zip(input_paths, parents, strict=True):
        ref = provenance_mod.input_ref(path)
        if steps and isinstance(steps[-1], dict):
            ref["node"] = steps[-1]["id"]
        refs.append(ref)
    input_field = refs if len(refs) > 1 else (refs[0] if refs else None)

    entry = provenance_mod.build_entry(name, version, entry_args, input_field, revision=revision)
    # Merging flat lists keeps the first copy of each step; this step goes last.
    merged = provenance_mod.flatten_history([step for steps in parents for step in steps])
    return merged + [{"id": provenance_mod.step_id(entry), **entry}]


def prepare_dataset_output(ds, *, first_ds=None):
    """Normalize coords/units metadata every skill writes.

    - GRIB-style ``kg m**-2`` → pint/CF strings
    - precip amount units → amount CF ``standard_name``
    - ``step`` timedelta → ``timedelta64[ns]``
    - lat/lon coords → 5 decimal places, ``float32``
    - descending latitude dim → ascending (south to north)
    - fill attrs stripped by geometry ops from the first input (same var names)
    - drop CF reference attrs naming variables the output lacks
    """
    from weather_skills_core.cf import drop_dangling_cf_refs
    from weather_skills_core.standard_utils import (
        ensure_ascending_latitude,
        fill_missing_data_var_attrs,
        normalize_latlon_coords,
        normalize_step_coord,
    )
    from weather_skills_core.units import (
        dequantify_dataset,
        normalize_unit_strings,
        stamp_precip_amounts,
    )

    if first_ds is not None:
        ref = first_ds
        if any(getattr(first_ds[v].pint, "units", None) is not None for v in first_ds.data_vars):
            ref = dequantify_dataset(first_ds)
        ds = fill_missing_data_var_attrs(ref, ds)
    ds = normalize_unit_strings(ds)
    ds = stamp_precip_amounts(ds)
    ds = normalize_step_coord(ds)
    ds = drop_dangling_cf_refs(ds)
    ds = normalize_latlon_coords(ds)
    return ensure_ascending_latitude(ds)


def write_output(value, out_path, history, first_ds):
    """Write one skill result: stamp a returned Path, or ``to_zarr`` a Dataset."""
    if isinstance(value, (str, Path)):
        written = Path(value)
        if written.resolve() != out_path.resolve():
            raise SkillError(f"returned path {written} does not match --output {out_path}")
        if written.is_dir():
            import xarray as xr

            provenance_mod.restamp_zarr(written, history)
            print(f"Wrote: {out_path} ({_variable_list(xr.open_zarr(written))})", file=sys.stderr)
        else:
            provenance_mod.stamp_figure(written, history)
            print(f"Wrote: {out_path}", file=sys.stderr)
        return

    if not hasattr(value, "dims"):
        raise SkillError(f"skill returned {type(value).__name__}; expected xr.Dataset or Path")

    if hasattr(value, "pint"):
        from weather_skills_core.units import dequantify_dataset

        value = dequantify_dataset(value)
    value = prepare_dataset_output(value, first_ds=first_ds)
    if first_ds is not None:
        value.attrs = {**first_ds.attrs, **value.attrs}
    value.attrs.pop(INPUT_PATH_ATTR, None)
    provenance_mod.stamp_zarr(value, history)
    # The wrapper already checked that an existing --output is ours to replace.
    if out_path.is_dir():
        shutil.rmtree(out_path)
    elif out_path.exists():
        out_path.unlink()
    try:
        # Zarr warns that v3 consolidated metadata is outside the spec; reads rely on it.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part")
            value.to_zarr(out_path, mode="w", consolidated=True)
    except Exception:
        if out_path.exists():
            shutil.rmtree(out_path)
        raise
    print(f"Wrote: {out_path} ({_variable_list(value)})", file=sys.stderr)


def _variable_list(ds):
    """The data variables and their units, as the Wrote line names them: ``precip mm day-1``."""
    names = [f"{name} {ds[name].attrs.get('units', '')}".strip() for name in ds.data_vars]
    return ", ".join(names) or "no data variables"


def _open_zarr(path, io_spec=None):
    """Open, validate, and quantify one Zarr store."""
    if not path.exists():
        raise UsageError(f"input not found: {path}")
    import xarray as xr

    from weather_skills_core.standard_utils import normalize_latlon_coords, normalize_step_coord
    from weather_skills_core.units import normalize_unit_strings, quantify_dataset

    if path.is_file():
        import zipfile

        if not zipfile.is_zipfile(path):
            with path.open("rb") as f:
                magic = f.read(4)
            if magic in (b"CDF\x01", b"CDF\x02", b"\x89HDF"):
                raise UsageError(
                    f"{path} is a NetCDF file, not a Zarr store; convert it to a Zarr first"
                )
            raise UsageError(f"{path} is a file, not a Zarr store (a folder or a zipped Zarr)")
        store, group = provenance_mod.zipped_zarr(path)
        # Unconsolidated: consolidated reads miss a store one folder down in the zip.
        ds = xr.open_zarr(store, group=group, consolidated=False)
    else:
        # Unconsolidated: a copied or externally written store may lack consolidated metadata.
        ds = xr.open_zarr(path, consolidated=False)
    if io_spec is not None:
        std.validate_input(ds, io_spec, str(path))
    ds = normalize_unit_strings(ds)
    ds = normalize_step_coord(ds)
    # Same lat/lon snap as on write, so a Zarr written before float32 coords
    # still joins cell-for-cell with a new one.
    ds = normalize_latlon_coords(ds)
    try:
        return quantify_dataset(ds)
    except UsageError as exc:
        raise UsageError(f"{path}: {exc}") from None


def open_dataset_params(params, arguments):
    """Replace Dataset-typed Path values with opened/validated/quantified datasets.

    Values (or list items) that expose ``zarr_paths() -> list[Path]`` are also
    opened and hashed. Identical paths are opened once and reused. Each holder
    gets ``.ds`` (one path) or ``.datasets`` (several).
    """
    input_paths: list[Path] = []
    upstream: list = []
    cache: dict = {}

    def open_one(path, io_spec=None):
        path = Path(path)
        resolved = path.resolve()
        if resolved not in cache:
            cache[resolved] = _open_zarr(path, io_spec)
            input_paths.append(path)
            upstream.append(provenance_mod.load_history(path))
        ds = cache[resolved]
        ds.attrs[INPUT_PATH_ATTR] = str(path)
        return ds

    for arg in arguments:
        raw = params.get(arg.dest)
        if arg.dataset_type is None or raw is None:
            continue
        if isinstance(raw, (list, tuple)):
            params[arg.dest] = [open_one(p, arg.dataset_type.io_spec) for p in raw]
        else:
            params[arg.dest] = open_one(raw, arg.dataset_type.io_spec)

    seen: set[int] = set()
    for raw in list(params.values()):
        for holder in raw if isinstance(raw, (list, tuple)) else (raw,):
            if not callable(getattr(holder, "zarr_paths", None)) or id(holder) in seen:
                continue
            seen.add(id(holder))
            opened = [open_one(p) for p in holder.zarr_paths() or []]
            if len(opened) == 1:
                holder.ds = opened[0]
            elif opened:
                holder.datasets = opened

    for arg in arguments:
        raw = params.get(arg.dest)
        if not arg.external_input or raw is None:
            continue
        for path in raw if isinstance(raw, (list, tuple)) else (raw,):
            input_paths.append(Path(path))
            upstream.append([])

    datasets = list(cache.values())
    first_ds = None
    if datasets:
        # Output refills global attrs from first_ds: every input's attrs, except one whose
        # value differs between inputs (a source name), which describes only part of it.
        attrs, conflicts = {}, set()
        for d in datasets:
            for k, v in d.attrs.items():
                if k in attrs and attrs[k] != v:
                    conflicts.add(k)
                attrs.setdefault(k, v)
        first_ds = datasets[0].copy(deep=False)
        first_ds.attrs = {k: v for k, v in attrs.items() if k not in conflicts}
    return params, input_paths, upstream, first_ds


def argument(*option_strings, **kwargs):
    """Declare a CLI flag under ``@weather_skill`` (argparse-style)."""
    arg = Argument(*option_strings, **kwargs)

    def decorate(fn):
        existing = list(getattr(fn, ARGS_ATTR, []))
        existing.insert(0, arg)
        setattr(fn, ARGS_ATTR, existing)
        return fn

    return decorate


def weather_skill(
    *,
    name,
    version,
    output: bool = True,
):
    """Turn a function into a weather skill CLI with validated I/O and provenance.

    Stack ``@weather_skill.argument`` for flags. Use ``type=Dataset(...)`` for
    Zarr inputs (opened and dim-checked before the skill runs). Dataset
    ``--input`` is passed to the skill as ``ds`` (a list when ``action="append"``).
    Converted values that expose ``zarr_paths() -> list[Path]`` are opened and
    hashed the same way (identical paths are reused); each holder gets ``.ds``
    or ``.datasets``.

    When ``output=True`` (default), the decorator owns ``-o/--output``
    (repeatable). It injects ``output`` as a ``Path`` (one path) or
    ``list[Path]`` (several). Returning an ``xr.Dataset`` writes Zarr there;
    returning a ``Path`` stamps that file; returning a sequence writes one
    artifact per ``--output``. The number of returned values must match the
    number of ``--output`` paths. Returning ``None`` skips decorator write
    (skill already wrote). Set ``output=False`` for inspect-only skills.
    ``probe=True`` on an argument drops required flags and skips writing.

    Skills open precip rates and amounts alike. The operation that cannot take
    amounts is ``rate_to_total`` (used by ``convert-to-totals``): multiplying
    an amount by ``aggregation_period`` would double-count.

    On every Dataset write the decorator also normalizes GRIB unit strings,
    stamps precip-amount CF names when units are amounts, casts ``step`` to
    ``timedelta64[ns]``, rounds lat/lon to 5 decimal places as ``float32``,
    and fills data-var attrs stripped by the skill from the first input
    (same variable names). Global attrs the skill dropped are refilled from
    every input, except those whose value differs between inputs. Value conversion (``to_standard_units``) stays
    skill-owned.
    """

    def decorator(fn):
        arguments = list(getattr(fn, ARGS_ATTR, []))
        for arg in arguments:
            if not isinstance(arg, Argument):
                raise TypeError(
                    f"skill {name!r}: stacked arguments must be Argument instances; "
                    f"got {type(arg).__name__}"
                )
            flags = set(arg.option_strings)
            if output and (flags & {"-o", "--output"} or arg.dest == "output"):
                raise ValueError(
                    f"skill {name!r}: do not declare -o/--output; the decorator owns it "
                    "(pass output=False to opt out)"
                )

        if not any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in inspect.signature(fn).parameters.values()
        ):
            raise TypeError(
                f"skill {name!r} must accept **kwargs so the decorator can pass "
                "extra runtime information"
            )

        parser = argparse.ArgumentParser(
            description=fn.__doc__,
            epilog=f"skill version: {version}",
        )
        if output:
            parser.add_argument(
                "-o",
                "--output",
                dest="output",
                action="append",
                required=True,
                metavar="PATH",
                help="Output path (repeat once per returned artifact).",
            )
        for arg in arguments:
            kwargs = dict(arg.kwargs)
            if arg.dataset_type is not None:
                label = arg.dataset_type.help_label()
                kwargs.setdefault("metavar", "PATH")
                if "help" not in arg.kwargs:
                    kwargs["help"] = f"Input Zarr ({label})."
                elif label not in str(kwargs.get("help", "")):
                    kwargs["help"] = f"{kwargs['help']} [{label}]"
            if arg.dest in standard_args.STANDARD_HELP:
                kwargs = standard_args.add_standard_help(
                    kwargs, standard_args.STANDARD_HELP[arg.dest]
                )
            parser.add_argument(*arg.option_strings, **kwargs)

        # Options taking one value (store/append), for rewrite_negative_values.
        value_options = {
            opt
            for action in parser._actions
            if action.nargs is None
            for opt in action.option_strings
        }

        @functools.wraps(fn)
        def wrapper(argv=None):
            argv = sys.argv[1:] if argv is None else list(argv)
            argv = standard_args.rewrite_negative_values(argv, value_options)

            try:
                probing = any(
                    arg.probe and argv_has_option(argv, arg.option_strings) for arg in arguments
                )
                saved_required = [(action, action.required) for action in parser._actions]
                try:
                    if probing:
                        for action in parser._actions:
                            action.required = False
                    args = parser.parse_args(argv)
                finally:
                    for action, required in saved_required:
                        action.required = required
                params = standard_args.convert_standard_args(args, arguments)
                params, input_paths, upstream, first_ds = open_dataset_params(params, arguments)
                if (
                    any(a.dataset_type is not None and a.dest == "input" for a in arguments)
                    and "input" in params
                ):
                    params["ds"] = params.pop("input")

                output_paths: list[Path] = []
                if output:
                    output_paths = [Path(p) for p in (args.output or [])]
                    # Check every --output now, before the skill runs. A bad path
                    # would otherwise only fail at write time, after a fetch that
                    # can take minutes, and the work would be lost.
                    for path in output_paths:
                        # A file somewhere above the output (e.g. -o rain.zip/out.zarr)
                        # means its folder can never be created, so to_zarr would fail.
                        blocker = next((p for p in path.parents if p.is_file()), None)
                        if blocker is not None:
                            raise UsageError(
                                f"--output {path} is inside {blocker}, which is a file, "
                                "not a folder; pass a path under a folder"
                            )
                        # Writing replaces whatever is at --output (write_output
                        # deletes it first). A mistyped -o could name the user's own
                        # folder or file, so only replace what is safe to lose: an
                        # empty folder or an earlier skill output, which carries
                        # weather_skills_history. See can_replace_output.
                        if not provenance_mod.can_replace_output(path):
                            raise UsageError(
                                f"--output {path} already exists and was not written by a "
                                "weather skill (it has no weather_skills_history), so it may "
                                "be your own data; pass a new path"
                            )
                    if not output_paths:
                        params["output"] = None
                    else:
                        params["output"] = (
                            output_paths[0] if len(output_paths) == 1 else output_paths
                        )

                result = fn(**params)
                if not output or probing or result is None:
                    return result

                results = list(result) if isinstance(result, (list, tuple)) else [result]
                if len(results) != len(output_paths):
                    raise SkillError(
                        f"skill returned {len(results)} value(s), "
                        f"but {len(output_paths)} --output path(s) were given"
                    )

                history = build_history(
                    name,
                    version,
                    args,
                    params,
                    input_paths,
                    upstream,
                    revision=provenance_mod.resolve_skill_revision(fn),
                )
                for value, out_path in zip(results, output_paths, strict=True):
                    write_output(value, out_path, history, first_ds)
                return result
            except SkillError as exc:
                msg = str(exc)
                print(msg if not exc.prefix else f"Error: {msg}", file=sys.stderr)
                sys.exit(exc.exit_code)

        wrapper.parser = parser
        return wrapper

    return decorator


weather_skill.argument = argument  # type: ignore[attr-defined]
