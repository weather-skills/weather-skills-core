"""Decorator behavior for the stacked @weather_skill.argument API."""

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from conftest import make_forecast, make_gridded
from PIL import Image

from weather_skills_core import Dataset
from weather_skills_core.decorator import argv_has_option, weather_skill, write_output
from weather_skills_core.provenance import (
    HISTORY_ATTR,
    load_figure_history,
    load_history,
    stamp_zarr,
)
from weather_skills_core.standard_args import rewrite_negative_values


def test_rewrite_negative_values():
    opts = {"--bbox", "--point", "-o"}
    assert rewrite_negative_values(["--bbox", "-10/20/-20/30"], opts) == ["--bbox=-10/20/-20/30"]
    assert rewrite_negative_values(["--point", "-1.28,36.82,NBO"], opts) == [
        "--point=-1.28,36.82,NBO"
    ]
    assert rewrite_negative_values(["--point", "-.5,36"], opts) == ["--point=-.5,36"]
    # A real flag after a value option is left for argparse to report.
    assert rewrite_negative_values(["--point", "-o", "x"], opts) == ["--point", "-o", "x"]
    # Options not taking a value are untouched.
    assert rewrite_negative_values(["--flag", "-1,2"], opts) == ["--flag", "-1,2"]


def test_negative_point_parses_without_equals(tmp_path):
    seen = {}

    @weather_skill(name="pts", version="1.0.0", output=False)
    @weather_skill.argument("--point", action="append")
    @weather_skill.argument("--bbox")
    def pts(point, bbox, **kwargs):
        seen.update(point=point, bbox=bbox)

    pts(["--point", "-1.28,36.82,NBO", "--point", "-4.04,39.67", "--bbox", "-3/39/-5/40"])
    assert seen == {"point": ["-1.28,36.82,NBO", "-4.04,39.67"], "bbox": (-3.0, 39.0, -5.0, 40.0)}


def test_parser_basic_flags():

    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    @weather_skill.argument("--bbox")
    def skill(ds, output, bbox, **kwargs):
        return ds

    dests = {a.dest for a in skill.parser._actions if a.dest != "help"}
    assert dests == {"input", "output", "bbox"}


def test_open_zarr_names_the_input_in_a_units_error(tmp_path):
    from weather_skills_core.decorator import _open_zarr
    from weather_skills_core.errors import UsageError

    path = tmp_path / "onset.zarr"
    make_gridded(name="onset", fill=40.0, units="day of year").to_zarr(path)
    with pytest.raises(UsageError, match=rf"^{path}: variable 'onset' has units"):
        _open_zarr(path)


def test_open_zarr_reads_a_store_without_consolidated_metadata(tmp_path):
    from weather_skills_core.decorator import _open_zarr

    path = tmp_path / "plain.zarr"
    make_gridded().to_zarr(path, consolidated=False)
    assert _open_zarr(path).sizes == make_gridded().sizes


def test_argv_has_option():
    flags = ("--probe-latest",)
    assert argv_has_option(["--probe-latest"], flags) is True
    assert argv_has_option(["--probe-latest", "final"], flags) is True
    assert argv_has_option(["--probe-latest=final"], flags) is True
    assert argv_has_option(["--start-time", "2026-01-01"], flags) is False
    assert argv_has_option(["--probe-latest-extra"], flags) is False


def test_parser_probe_latest_skips_required_output_and_flags(capsys):
    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("--start-time", required=True)
    @weather_skill.argument("--probe-latest", nargs="?", const="", default=None, probe=True)
    def skill(output, start_time, probe_latest, **kwargs):
        print("none")

    skill(["--probe-latest"])
    assert capsys.readouterr().out.strip() == "none"
    out_action = next(a for a in skill.parser._actions if a.dest == "output")
    start_action = next(a for a in skill.parser._actions if a.dest == "start_time")
    assert out_action.required is True
    assert start_action.required is True


def test_probe_skips_required_input_and_does_not_write(tmp_path):
    out = tmp_path / "out.zarr"

    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    @weather_skill.argument("--ping", action="store_true", probe=True)
    def skill(ds, output, ping, **kwargs):
        assert ping is True
        assert ds is None
        return make_gridded()

    result = skill(["--ping", "-o", str(out)])
    assert result is not None
    assert not out.exists()


def test_probe_equals_form_skips_required_flags(capsys):
    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("--start-time", required=True)
    @weather_skill.argument("--ident", nargs="?", const="", default=None, probe=True)
    def skill(output, start_time, ident, **kwargs):
        print(ident)

    skill(["--ident=final"])
    assert capsys.readouterr().out.strip() == "final"


def test_missing_output_still_required_without_probe():
    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("--ping", action="store_true", probe=True)
    def skill(output, ping, **kwargs):
        return make_gridded()

    with pytest.raises(SystemExit):
        skill([])


def test_parser_dates_range():

    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("--start-time", required=True)
    @weather_skill.argument("--end-time", required=True)
    def skill(output, start_time, end_time, **kwargs):
        return make_gridded()

    dests = {a.dest for a in skill.parser._actions if a.dest != "help"}
    assert "start_time" in dests and "end_time" in dests


def test_parser_variable_append():

    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("--variable", "-v", action="append", required=True)
    def skill(output, variable, **kwargs):
        return make_gridded()

    action = next(a for a in skill.parser._actions if a.dest == "variable")
    assert action.required is True
    assert action.option_strings == ["--variable", "-v"]


def test_parser_extra_argument():

    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("--smoothing", "-s", type=int, default=1)
    def skill(output, smoothing, **kwargs):
        return make_gridded()

    action = next(a for a in skill.parser._actions if a.dest == "smoothing")
    assert action.default == 1


def test_parser_requires_kwargs():
    with pytest.raises(TypeError, match="\\*\\*kwargs"):

        @weather_skill(name="s", version="1.0.0")
        def skill(ds):
            return ds


def test_parser_argument_order_matches_source():

    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("--date", required=True)
    @weather_skill.argument("--bbox", help="Study area.")
    def skill(output, date, bbox, **kwargs):
        return make_gridded()

    dests = [a.dest for a in skill.parser._actions if a.dest in ("date", "bbox")]
    assert dests == ["date", "bbox"]


def test_parser_canonical_bbox_help_appended():

    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument("--bbox", help="Study area.")
    def skill(output, bbox, **kwargs):
        return make_gridded()

    action = next(a for a in skill.parser._actions if a.dest == "bbox")
    assert "Study area." in action.help
    assert "N/W/S/E" in action.help


def test_parser_name_and_version_are_keyword_only():
    with pytest.raises(TypeError):
        weather_skill("s", "1.0.0")


def test_parser_dataset_and_comma_and():
    d = Dataset("lat, lon")
    assert d.io_spec.alternatives == (frozenset({"lat", "lon"}),)
    d2 = Dataset(["forecast", "ensemble_forecast"])
    assert len(d2.io_spec.alternatives) == 2


def test_run_loop_copy_dataset(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, output, **kwargs):
        return ds

    copy(["-i", str(src), "-o", str(out)])
    assert out.exists()
    assert load_history(out)[-1]["skill"] == "copy"


def test_run_loop_bbox_passed_as_tuple(tmp_path):
    from datetime import date

    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)
    seen = {}

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    @weather_skill.argument("--bbox", required=True)
    @weather_skill.argument("--start-time", required=True)
    @weather_skill.argument("--end-time", required=True)
    def skill(ds, output, bbox, start_time, end_time, **kwargs):
        seen["bbox"] = bbox
        seen["start_time"] = start_time
        seen["end_time"] = end_time
        return ds

    skill(
        [
            "-i",
            str(src),
            "-o",
            str(out),
            "--bbox",
            "10/20/0/30",
            "--start-time",
            "2026-01-01",
            "--end-time",
            "2026-01-10",
        ]
    )
    assert seen["bbox"] == (10.0, 20.0, 0.0, 30.0)
    assert seen["start_time"] == date(2026, 1, 1)
    assert isinstance(seen["start_time"], date)
    assert seen["end_time"] == date(2026, 1, 10)


def test_run_loop_start_after_end_exits(tmp_path):
    out = tmp_path / "out.zarr"

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--start-time", required=True)
    @weather_skill.argument("--end-time", required=True)
    def skill(output, start_time, end_time, **kwargs):
        return make_gridded()

    with pytest.raises(SystemExit) as exc:
        skill(["-o", str(out), "--start-time", "2026-01-10", "--end-time", "2026-01-01"])
    assert exc.value.code == 2


def test_run_loop_repeated_time_windows_pair_up(tmp_path):
    from datetime import date

    out = tmp_path / "out.zarr"
    seen = {}

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--start-time", action="append")
    @weather_skill.argument("--end-time", action="append")
    def skill(output, start_time, end_time, **kwargs):
        seen["windows"] = list(zip(start_time, end_time, strict=True))
        return make_gridded()

    argv = ["-o", str(out), "--start-time", "2024-01-01", "--end-time", "2024-01-31"]
    skill([*argv, "--start-time", "2025-01-01", "--end-time", "2025-01-31"])
    assert seen["windows"] == [
        (date(2024, 1, 1), date(2024, 1, 31)),
        (date(2025, 1, 1), date(2025, 1, 31)),
    ]
    entry = load_history(out)[-1]["args"]
    assert entry["start_time"] == ["2024-01-01", "2025-01-01"]
    assert entry["end_time"] == ["2024-01-31", "2025-01-31"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--start-time", "2025-01-01"],
        ["--start-time", "2025-02-01", "--end-time", "2025-01-01"],
    ],
)
def test_run_loop_repeated_time_windows_unpaired_or_reversed_exit(tmp_path, extra):
    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--start-time", action="append")
    @weather_skill.argument("--end-time", action="append")
    def skill(output, start_time, end_time, **kwargs):
        return make_gridded()

    argv = ["-o", str(tmp_path / "out.zarr"), "--start-time", "2024-01-01"]
    with pytest.raises(SystemExit) as exc:
        skill([*argv, "--end-time", "2024-01-31", *extra])
    assert exc.value.code == 2


@pytest.mark.parametrize("seed", range(60))
def test_run_loop_repeated_time_windows_random(tmp_path, seed):
    # Random counts, overlaps and flag interleavings: the Nth start pairs the
    # Nth end, or the skill exits 2.
    import random
    from datetime import date, timedelta

    rng = random.Random(seed)
    starts = [
        date(1990, 1, 1) + timedelta(days=rng.randint(0, 20000)) for _ in range(rng.randint(1, 5))
    ]
    if rng.random() < 0.7:
        ends = [s + timedelta(days=rng.randint(-3, 40)) for s in starts]
    else:
        ends = [
            date(1990, 1, 1) + timedelta(days=rng.randint(0, 20000))
            for _ in range(rng.randint(0, 5))
        ]
    flags = ["--start-time"] * len(starts) + ["--end-time"] * len(ends)
    rng.shuffle(flags)
    pending = {"--start-time": iter(starts), "--end-time": iter(ends)}
    argv = [x for flag in flags for x in (flag, next(pending[flag]).isoformat())]
    seen = {}

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--start-time", action="append")
    @weather_skill.argument("--end-time", action="append")
    def skill(output, start_time, end_time, **kwargs):
        seen["windows"] = list(zip(start_time, end_time, strict=True))
        return make_gridded()

    paired = len(starts) == len(ends) and all(s <= e for s, e in zip(starts, ends, strict=False))
    if not paired:
        with pytest.raises(SystemExit) as exc:
            skill(["-o", str(tmp_path / "out.zarr"), *argv])
        assert exc.value.code == 2
        return
    skill(["-o", str(tmp_path / "out.zarr"), *argv])
    assert seen["windows"] == list(zip(starts, ends, strict=True))


def test_run_loop_repeated_time_windows_replay_from_history(tmp_path):
    # provenance's script writes flags sorted by name, each list item repeated.
    seen = []

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--start-time", action="append")
    @weather_skill.argument("--end-time", action="append")
    def skill(output, start_time, end_time, **kwargs):
        seen.append(list(zip(start_time, end_time, strict=True)))
        return make_gridded()

    skill(
        [
            "-o",
            str(tmp_path / "a.zarr"),
            "--start-time",
            "2023-12-01",
            "--end-time",
            "2024-02-29",
            "--start-time",
            "2024-12-01",
            "--end-time",
            "2025-02-28",
        ]
    )
    argv = []
    for dest, values in sorted(load_history(tmp_path / "a.zarr")[-1]["args"].items()):
        for value in values:
            argv += ["--" + dest.replace("_", "-"), value]
    skill(["-o", str(tmp_path / "b.zarr"), *argv])
    assert seen[0] == seen[1]


@pytest.mark.parametrize("append_dest", ["start_time", "end_time"])
def test_run_loop_one_repeated_and_one_single_time_flag(tmp_path, append_dest):
    from datetime import date

    start_kwargs = {"action": "append"} if append_dest == "start_time" else {}
    end_kwargs = {"action": "append"} if append_dest == "end_time" else {}
    seen = {}

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--start-time", **start_kwargs)
    @weather_skill.argument("--end-time", **end_kwargs)
    def skill(output, start_time, end_time, **kwargs):
        seen["args"] = (start_time, end_time)
        return make_gridded()

    out = str(tmp_path / "out.zarr")
    skill(["-o", out, "--start-time", "2024-01-01", "--end-time", "2024-01-31"])
    start, end = seen["args"]
    assert (start, end) == (
        [date(2024, 1, 1)] if append_dest == "start_time" else date(2024, 1, 1),
        [date(2024, 1, 31)] if append_dest == "end_time" else date(2024, 1, 31),
    )
    # Two of the repeated flag against one of the other is unpaired.
    other = "--start-time" if append_dest == "end_time" else "--end-time"
    repeated = "--end-time" if append_dest == "end_time" else "--start-time"
    with pytest.raises(SystemExit) as exc:
        skill(["-o", out, other, "2024-01-01", repeated, "2024-01-31", repeated, "2024-02-28"])
    assert exc.value.code == 2
    # A reversed single window still exits 2.
    with pytest.raises(SystemExit) as exc:
        skill(["-o", out, "--start-time", "2024-02-01", "--end-time", "2024-01-01"])
    assert exc.value.code == 2


def test_run_loop_output_inside_a_file_exits_before_running(tmp_path, capsys):
    (tmp_path / "check.csv").write_text("a,b\n")
    ran = []

    @weather_skill(name="s", version="0.1.0")
    def skill(output, **kwargs):
        ran.append(True)
        return make_gridded()

    with pytest.raises(SystemExit) as exc:
        skill(["-o", str(tmp_path / "check.csv" / "out.zarr")])
    assert exc.value.code == 2
    assert not ran
    assert "which is a file" in capsys.readouterr().err


def test_run_loop_date_parsed(tmp_path):
    out = tmp_path / "out.zarr"
    seen = {}

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--date", required=True)
    def skill(output, date, **kwargs):
        seen["date"] = date.isoformat()
        return make_gridded()

    skill(["-o", str(out), "--date", "2026-01-15"])
    assert seen["date"] == "2026-01-15"
    assert load_history(out)[-1]["args"]["date"] == "2026-01-15"


def test_run_loop_repeated_date_parsed(tmp_path):
    out = tmp_path / "out.zarr"
    seen = {}

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--date", action="append")
    def skill(output, date, **kwargs):
        seen["dates"] = [d.isoformat() for d in date]
        return make_gridded()

    skill(["-o", str(out), "--date", "2024-01-15", "--date", "2025-01-15"])
    assert seen["dates"] == ["2024-01-15", "2025-01-15"]
    assert load_history(out)[-1]["args"]["date"] == ["2024-01-15", "2025-01-15"]


def test_run_loop_two_inputs(tmp_path):
    a = tmp_path / "a.zarr"
    b = tmp_path / "b.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(a, mode="w", consolidated=True)
    make_gridded(fill=2.0).to_zarr(b, mode="w", consolidated=True)

    @weather_skill(name="s", version="1.0.0")
    @weather_skill.argument(
        "-i", "--input", type=Dataset("observations"), action="append", required=True
    )
    def skill(ds, output, **kwargs):
        seen["n"] = len(ds)
        return ds[0]

    seen = {}
    skill(["-i", str(a), "-i", str(b), "-o", str(out)])
    assert seen["n"] == 2
    assert out.exists()


def test_run_loop_path_input_not_dataset(tmp_path):
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"abc")
    out = tmp_path / "out.zarr"

    @weather_skill(name="wrap", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Path, required=True)
    def wrap(input, output, **kwargs):
        assert input == raw
        return make_gridded()

    wrap(["-i", str(raw), "-o", str(out)])
    assert out.exists()


def test_run_loop_figure_output(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "plot.png"
    make_gridded().to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="plot", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def plot(ds, output, **kwargs):
        Image.new("RGB", (8, 8), color=(1, 2, 3)).save(output)
        return output

    plot(["-i", str(src), "-o", str(out)])
    assert out.exists()
    assert load_figure_history(out)[-1]["skill"] == "plot"


def test_run_loop_figure_stamp_needs_history_on_every_input(tmp_path):
    with_history = tmp_path / "fetched.zarr"
    bare = tmp_path / "bare.zarr"
    table = tmp_path / "points.csv"
    table.write_text("id,lat,lon\n1,0,0\n")
    ds = make_gridded()
    stamp_zarr(ds, [{"skill": "fetch", "version": "1", "args": {}, "input": None}])
    ds.to_zarr(with_history, mode="w", consolidated=True)
    make_gridded().to_zarr(bare, mode="w", consolidated=True)

    @weather_skill(name="plot", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("any"), action="append")
    @weather_skill.argument("--points", type=Path, external_input=True)
    def plot(output, **kwargs):
        Image.new("RGB", (400, 300), color=(220, 220, 220)).save(output)
        return output

    def stamped(*argv):
        out = tmp_path / f"plot{len(list(tmp_path.glob('plot*')))}.png"
        plot([*argv, "-o", str(out)])
        corner = Image.open(out).convert("RGB").crop((320, 250, 400, 300)).getcolors()
        return corner != [(80 * 50, (220, 220, 220))]

    assert stamped("-i", str(with_history))
    assert not stamped("-i", str(bare))
    assert not stamped("-i", str(with_history), "-i", str(bare))
    assert not stamped("-i", str(with_history), "--points", str(table))
    out = next(tmp_path.glob("plot3.png"))
    inputs = load_figure_history(out)[-1]["input"]
    assert inputs[1]["basename"] == "points.csv" and "node" not in inputs[1]


def test_run_loop_figure_wrong_path_exits(tmp_path):
    out = tmp_path / "plot.png"
    wrong = tmp_path / "other.png"

    @weather_skill(name="plot", version="0.1.0")
    def plot(output, **kwargs):
        Image.new("RGB", (4, 4)).save(wrong)
        return wrong

    with pytest.raises(SystemExit) as exc:
        plot(["-o", str(out)])
    assert exc.value.code == 1


def test_run_loop_output_kwarg_single(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)
    seen = {}

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, output, **kwargs):
        seen["output"] = output
        return ds

    copy(["-i", str(src), "-o", str(out)])
    assert seen["output"] == out


def test_run_loop_refuses_plain_file_output(tmp_path, capsys):
    src = tmp_path / "in.zarr"
    out = tmp_path / "notes.txt"
    make_gridded().to_zarr(src, mode="w", consolidated=True)
    out.write_text("keep me")

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, **kwargs):
        return ds

    with pytest.raises(SystemExit) as exc:
        copy(["-i", str(src), "-o", str(out)])
    assert exc.value.code == 2
    assert "not written by a weather skill" in capsys.readouterr().err
    assert out.read_text() == "keep me"


def test_run_loop_refuses_a_folder_that_is_not_a_zarr(tmp_path, capsys):
    src = tmp_path / "in.zarr"
    out = tmp_path / "Documents"
    make_gridded().to_zarr(src, mode="w", consolidated=True)
    out.mkdir()
    (out / "notes.txt").write_text("keep me")

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, **kwargs):
        return ds

    with pytest.raises(SystemExit) as exc:
        copy(["-i", str(src), "-o", str(out)])
    assert exc.value.code == 2
    assert "not written by a weather skill" in capsys.readouterr().err
    assert (out / "notes.txt").read_text() == "keep me"


def test_run_loop_refuses_a_zarr_without_history(tmp_path, capsys):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)
    make_gridded(n_time=1).to_zarr(out, mode="w")

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, **kwargs):
        return ds

    with pytest.raises(SystemExit) as exc:
        copy(["-i", str(src), "-o", str(out)])
    assert exc.value.code == 2
    assert "not written by a weather skill" in capsys.readouterr().err
    assert xr.open_zarr(out).sizes["time"] == 1


@pytest.mark.parametrize("earlier", ["skill output", "empty folder"])
def test_run_loop_replaces_an_earlier_output_or_empty_folder(tmp_path, earlier):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, **kwargs):
        return ds

    if earlier == "empty folder":
        out.mkdir()
    else:
        copy(["-i", str(src), "-o", str(out)])
    copy(["-i", str(src), "-o", str(out)])
    assert xr.open_zarr(out).sizes["time"] == make_gridded().sizes["time"]


def test_run_loop_refuses_a_file_before_the_skill_writes_it(tmp_path, capsys):
    out = tmp_path / "map.png"
    Image.new("RGB", (4, 4)).save(out)
    ran = []

    @weather_skill(name="plot", version="0.1.0")
    def plot(output, **kwargs):
        ran.append(True)
        Image.new("RGB", (8, 8)).save(output)
        return output

    with pytest.raises(SystemExit) as exc:
        plot(["-o", str(out)])
    assert exc.value.code == 2
    assert "not written by a weather skill" in capsys.readouterr().err
    assert not ran
    with Image.open(out) as img:
        assert img.size == (4, 4)

    out.unlink()
    plot(["-o", str(out)])
    plot(["-o", str(out)])
    assert len(ran) == 2


def test_run_loop_no_artifact(tmp_path):
    src = tmp_path / "in.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="inspect", version="0.1.0", output=False)
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def inspect(ds, **kwargs):
        return {"n": int(ds.sizes["time"])}

    assert inspect(["-i", str(src)]) == {"n": 2}


def test_run_loop_rejects_manual_output_flag():
    with pytest.raises(ValueError, match="do not declare -o/--output"):

        @weather_skill(name="s", version="0.1.0")
        @weather_skill.argument("-o", "--output", type=Path, required=True)
        def skill(output, **kwargs):
            return make_gridded()


def test_run_loop_multi_output_writes_both(tmp_path):
    src = tmp_path / "in.zarr"
    a = tmp_path / "a.zarr"
    b = tmp_path / "b.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="split", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def split(ds, output, **kwargs):
        assert output == [a, b]
        return (ds, ds)

    split(["-i", str(src), "-o", str(a), "-o", str(b)])
    assert a.exists() and b.exists()


def test_run_loop_output_count_mismatch_exits(tmp_path):
    src = tmp_path / "in.zarr"
    a = tmp_path / "a.zarr"
    b = tmp_path / "b.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, output, **kwargs):
        return ds

    with pytest.raises(SystemExit) as exc:
        copy(["-i", str(src), "-o", str(a), "-o", str(b)])
    assert exc.value.code == 1


def test_run_loop_any_accepts_shapes(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("any"), required=True)
    def skill(ds, output, **kwargs):
        return ds

    skill(["-i", str(src), "-o", str(out)])
    assert out.exists()


def test_run_loop_variadic_inputs(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.zarr"
        make_gridded(fill=float(i)).to_zarr(p, mode="w", consolidated=True)
        paths.append(p)
    out = tmp_path / "out.zarr"
    seen = {}

    @weather_skill(name="cat", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("any"), action="append", required=True)
    def cat(ds, output, **kwargs):
        seen["n"] = len(ds)
        return ds[0]

    argv = [token for p in paths for token in ("-i", str(p))] + ["-o", str(out)]
    cat(argv)
    assert seen["n"] == 3


def test_run_loop_multi_input_records_flat_join_and_commit(tmp_path):
    from weather_skills_core.decorator import build_history
    from weather_skills_core.provenance import origin_skill

    a = tmp_path / "a.zarr"
    b = tmp_path / "b.zarr"
    out = tmp_path / "out.zarr"
    a_hist = [{"skill": "chirps-fetch", "version": "0.1.0", "args": {}, "input": None}]
    b_hist = [{"skill": "dynamical-fetch", "version": "0.1.0", "args": {}, "input": None}]
    ds_a = make_gridded(fill=1.0)
    stamp_zarr(ds_a, a_hist)
    ds_a.to_zarr(a, mode="w", consolidated=True)
    ds_b = make_gridded(fill=2.0)
    stamp_zarr(ds_b, b_hist)
    ds_b.to_zarr(b, mode="w", consolidated=True)

    @weather_skill(name="cat", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("any"), action="append", required=True)
    def cat(ds, output, **kwargs):
        return ds[0]

    cat(["-i", str(a), "-i", str(b), "-o", str(out)])
    history = load_history(out)
    assert [step["skill"] for step in history] == ["chirps-fetch", "dynamical-fetch", "cat"]
    parents = history[-1]["input"]
    assert [p["basename"] for p in parents] == ["a.zarr", "b.zarr"]
    assert [p["node"] for p in parents] == [history[0]["id"], history[1]["id"]]
    assert all("history" not in p for p in parents)
    assert origin_skill(history) == "chirps-fetch"
    assert isinstance(history[-1].get("commit"), str) and history[-1]["commit"]

    # Direct helper: a step both parents share is kept once.
    class _Args:
        extra = True

    joined = build_history(
        "cat",
        "0.1.0",
        _Args(),
        {},
        [a, b],
        [a_hist, a_hist + b_hist],
        revision={"commit": "deadbeef"},
    )
    assert [step["skill"] for step in joined] == ["chirps-fetch", "dynamical-fetch", "cat"]
    assert joined[-1]["commit"] == "deadbeef"


def test_run_loop_negative_bbox_latitude(tmp_path):
    out = tmp_path / "out.zarr"
    seen = {}

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--bbox", required=True)
    def skill(output, bbox, **kwargs):
        seen["bbox"] = bbox
        return make_gridded()

    skill(["-o", str(out), "--bbox", "-10/20/-20/30"])
    assert seen["bbox"] == (-10.0, 20.0, -20.0, 30.0)


def test_run_loop_history_args_json(tmp_path):
    out = tmp_path / "out.zarr"

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("--variable", "-v", action="append", required=True)
    def skill(output, variable, **kwargs):
        return make_gridded()

    skill(["-o", str(out), "-v", "precip", "-v", "temp"])
    entry = load_history(out)[-1]
    assert entry["args"]["variable"] == ["precip", "temp"]
    assert "output" not in entry["args"]
    json.dumps(entry)


def test_run_loop_attrs_merge_from_input(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    ds = make_gridded()
    ds.attrs["weather_skills_source"] = "test-src"
    ds.to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, output, **kwargs):
        return ds.assign(precip=ds["precip"] * 2)

    copy(["-i", str(src), "-o", str(out)])
    written = xr.open_zarr(out, consolidated=True)
    assert written.attrs.get("weather_skills_source") == "test-src"
    assert HISTORY_ATTR in written.attrs


def test_run_loop_refill_drops_only_conflicting_attrs(tmp_path):
    srcs = []
    for i, label in enumerate(("final", "preliminary")):
        ds = make_gridded()
        ds.attrs.update(weather_skills_source=label, license="CC-BY", fill=float("nan"))
        if i == 0:
            ds.attrs["products"] = "final, preliminary"
        else:
            ds.attrs["climatology"] = "1991-2020"
        srcs.append(tmp_path / f"in{i}.zarr")
        ds.to_zarr(srcs[-1], mode="w", consolidated=True)
    out = tmp_path / "out.zarr"

    @weather_skill(name="first", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("any"), action="append", required=True)
    def first(ds, output, **kwargs):
        return ds[0].drop_attrs()

    first(["-i", str(srcs[0]), "-i", str(srcs[1]), "-o", str(out)])
    written = xr.open_zarr(out, consolidated=True)
    assert "weather_skills_source" not in written.attrs
    assert written.attrs["license"] == "CC-BY"
    # An attr only one input has still describes the output.
    assert written.attrs["products"] == "final, preliminary"
    assert written.attrs["climatology"] == "1991-2020"
    assert np.isnan(written.attrs["fill"])  # NaN on every input is not a conflict


def test_run_loop_write_normalizes_step_and_fills_stripped_units(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    ds = make_forecast(n_number=0, n_step=3)
    ds = ds.assign_coords(step=ds["step"].values.astype("timedelta64[us]"))
    ds.to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="strip", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("forecast"), required=True)
    def strip(ds, output, **kwargs):
        out_ds = ds.copy(deep=True)
        for name in out_ds.data_vars:
            out_ds[name].attrs.pop("units", None)
        return out_ds

    strip(["-i", str(src), "-o", str(out)])
    written = xr.open_zarr(out, consolidated=True)
    assert written["step"].dtype == np.dtype("timedelta64[ns]")
    assert "units" in written["tp"].attrs
    assert written["tp"].attrs["units"] in ("mm day-1", "millimeter / day")


def test_run_loop_write_stamps_amount_standard_name(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    ds = make_gridded(name="tp", units="kg m-2")
    ds["tp"].attrs["standard_name"] = "lwe_precipitation_rate"
    ds.to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, output, **kwargs):
        return ds

    copy(["-i", str(src), "-o", str(out)])
    written = xr.open_zarr(out, consolidated=True)
    assert written["tp"].attrs["standard_name"] == "precipitation_amount"  # CF: kg m-2 is a mass


def test_run_loop_write_snaps_latlon_to_float32(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    ds = make_gridded(lats=(5.9749990996248385, -1.2750010213), lons=(33.0, 36.825))
    ds.to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, output, **kwargs):
        return ds

    copy(["-i", str(src), "-o", str(out)])
    written = xr.open_zarr(out, consolidated=True)
    assert written["latitude"].dtype == np.float32
    assert written["longitude"].dtype == np.float32
    np.testing.assert_array_equal(
        written["latitude"].values,
        np.round(np.array([-1.2750010213, 5.9749990996248385]), 5).astype(np.float32),
    )
    np.testing.assert_array_equal(
        written["longitude"].values,
        np.round(np.array([33.0, 36.825]), 5).astype(np.float32),
    )


def test_run_loop_write_puts_latitude_south_to_north(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    ds = make_gridded(lats=(3.0, 2.0, 1.0))
    ds["precip"].values[:, 0, :] = 5.0  # the northern row, first in the store
    ds.to_zarr(src, mode="w", consolidated=True)

    @weather_skill(name="copy", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def copy(ds, output, **kwargs):
        return ds

    copy(["-i", str(src), "-o", str(out)])
    written = xr.open_zarr(out, consolidated=True)
    np.testing.assert_array_equal(written["latitude"].values, [1.0, 2.0, 3.0])
    assert (written["precip"].sel(latitude=3.0) == 5.0).all()
    assert (written["precip"].sel(latitude=1.0) == 1.0).all()


def test_run_loop_none_return_skips_write(tmp_path):
    out = tmp_path / "out.txt"

    @weather_skill(name="compose", version="0.1.0")
    def compose(output, **kwargs):
        output.write_text("ok")

    compose(["-o", str(out)])
    assert out.read_text() == "ok"


class _LayerHolder:
    """Minimal zarr_paths() holder for decorator tests."""

    def __init__(self, path):
        self.path = Path(path)
        self.ds = None
        self.raw = f"heatmap:{path}"

    def zarr_paths(self):
        return [self.path]

    def __str__(self):
        return self.raw


def test_zarr_paths_holder_is_opened_and_hashed(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)
    seen = {}

    @weather_skill(name="layered", version="0.1.0")
    @weather_skill.argument("--layer", action="append", type=_LayerHolder)
    def layered(output, layer, **kwargs):
        seen["ds"] = layer[0].ds
        return layer[0].ds

    layered(["--layer", str(src), "-o", str(out)])
    assert seen["ds"] is not None
    assert "precip" in seen["ds"]
    history = load_history(out)
    assert history[-1]["skill"] == "layered"
    assert history[-1]["input"]["basename"] == "in.zarr"


def test_zarr_paths_dedupes_identical_paths(tmp_path):
    src = tmp_path / "in.zarr"
    out = tmp_path / "out.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)
    seen = {}

    @weather_skill(name="layered", version="0.1.0")
    @weather_skill.argument("--layer", action="append", type=_LayerHolder)
    def layered(output, layer, **kwargs):
        seen["layers"] = layer
        return layer[0].ds

    layered(["--layer", str(src), "--layer", str(src), "-o", str(out)])
    assert seen["layers"][0].ds is seen["layers"][1].ds
    history = load_history(out)
    inp = history[-1]["input"]
    assert inp["basename"] == "in.zarr"


def test_float64_input_joins_float32_output(tmp_path):
    """A pre-float32 Zarr still aligns cell-for-cell with a new float32 one."""
    lats = tuple(np.round(np.arange(-4.975, 5.0, 0.05), 3))
    old = tmp_path / "old.zarr"
    new = tmp_path / "new.zarr"
    out = tmp_path / "out.zarr"
    make_gridded(lats=lats).to_zarr(old, mode="w", consolidated=True)
    seen = {}

    @weather_skill(name="passthrough", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("observations"), required=True)
    def passthrough(ds, output, **kwargs):
        return ds

    @weather_skill(name="pair", version="0.1.0")
    @weather_skill.argument(
        "-i", "--input", action="append", type=Dataset("observations"), required=True
    )
    def pair(ds, output, **kwargs):
        seen["joined"] = xr.align(ds[0], ds[1], join="inner")[0]
        return ds[0]

    passthrough(["-i", str(old), "-o", str(new)])
    pair(["-i", str(new), "-i", str(old), "-o", str(out)])
    assert seen["joined"].sizes["latitude"] == len(lats)


def _zip_dir(src: Path, dest: Path, under: str | None) -> Path:
    import zipfile

    with zipfile.ZipFile(dest, "w") as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src).as_posix()
                zf.write(p, f"{under}/{rel}" if under else rel)
    return dest


@pytest.mark.parametrize("under", [None, "sample.zarr"])
def test_zipped_zarr_input_is_read(tmp_path, under):
    """A zip of a Zarr store opens, whether the store sits at the root or one folder down."""
    src = tmp_path / "sample.zarr"
    make_gridded().to_zarr(src, consolidated=True)
    zipped = _zip_dir(src, tmp_path / "sample.zarr.zip", under)
    seen = {}

    @weather_skill(name="s", version="1.0.0", output=False)
    @weather_skill.argument("-i", "--input", type=Dataset("any"), required=True)
    def skill(ds, **kwargs):
        seen["vars"] = sorted(ds.data_vars)

    skill(["-i", str(zipped)])
    assert seen["vars"] == sorted(make_gridded().data_vars)


def test_netcdf_input_says_it_is_netcdf(tmp_path, capsys):
    nc = tmp_path / "rain.nc"
    nc.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 64)

    @weather_skill(name="s", version="1.0.0", output=False)
    @weather_skill.argument("-i", "--input", type=Dataset("any"), required=True)
    def skill(ds, **kwargs):
        pass

    with pytest.raises(SystemExit) as exc:
        skill(["-i", str(nc)])
    assert exc.value.code == 2
    assert "is a NetCDF file" in capsys.readouterr().err


def test_wrote_line_names_each_variable_and_its_units(tmp_path, capsys):
    out = tmp_path / "out.zarr"
    write_output(make_gridded(), out, {}, None)
    assert f"Wrote: {out} (precip mm day-1)" in capsys.readouterr().err


def test_history_records_input_paths_relative_to_run_folder(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "data").mkdir(parents=True)
    src = run / "data" / "in.zarr"
    make_gridded().to_zarr(src, mode="w", consolidated=True)
    outline = tmp_path / "outline.geojson"  # outside the run folder
    outline.write_text("{}")
    monkeypatch.chdir(run)

    @weather_skill(name="s", version="0.1.0")
    @weather_skill.argument("-i", "--input", type=Dataset("any"), required=True)
    @weather_skill.argument("--geojson")
    @weather_skill.argument("--layer", action="append")
    @weather_skill.argument("--note")
    def skill(ds, output, **kwargs):
        return ds

    skill([
        "-i", str(src), "--geojson", str(outline), "--layer", f"{outline}=REGION",
        "--note", "/not/a/file", "-o", "out.zarr",
    ])  # fmt: skip
    args = load_history(run / "out.zarr")[-1]["args"]
    # Every file a step read is named in its args, by a path from the run folder.
    assert args["input"] == "data/in.zarr"
    assert args["geojson"] == "../outline.geojson"
    assert args["layer"] == ["../outline.geojson=REGION"]
    assert args["note"] == "/not/a/file"  # not an existing file: kept as given
    assert "output" not in args
