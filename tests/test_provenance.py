"""Provenance helpers: history load/stamp and figure metadata."""

import json
import subprocess
from pathlib import Path

import pytest
from conftest import make_gridded
from PIL import Image

from weather_skills_core import provenance
from weather_skills_core.errors import SkillError


def write_store(path, history=None, fill=1.0):
    ds = make_gridded(fill=fill)
    if history is not None:
        provenance.stamp_zarr(ds, history)
    ds.to_zarr(path, mode="w", consolidated=True)
    return path


def entry(**overrides):
    base = {"skill": "demo", "version": "0.1.0", "args": {"x": 1}, "input": None}
    base.update(overrides)
    return base


def test_stamp_and_load_roundtrip(tmp_path):
    out = write_store(tmp_path / "a.zarr", history=[entry()])
    assert provenance.load_history(out) == [entry()]


def test_stamp_and_load_restamp(tmp_path):
    out = write_store(tmp_path / "a.zarr", history=[entry()])
    new = [entry(), entry(skill="next", version="0.2.0")]
    provenance.restamp_zarr(out, new)
    assert provenance.load_history(out) == new


def test_stamp_and_load_hash_stable(tmp_path):
    a = write_store(tmp_path / "a.zarr")
    b = write_store(tmp_path / "b.zarr")
    assert provenance.hash_zarr(a) == provenance.hash_zarr(b)


def test_stamp_and_load_build_entry():
    e = provenance.build_entry("s", "1.0.0", {"k": "v"}, None)
    assert e == {"skill": "s", "version": "1.0.0", "args": {"k": "v"}, "input": None}


def test_build_entry_records_revision():
    e = provenance.build_entry(
        "s",
        "1.0.0",
        {"k": "v"},
        None,
        revision={
            "commit": "abc123def456",
            "repo": "https://github.com/rhiza-research/weather-skills",
            "dirty": True,
        },
    )
    assert e["commit"] == "abc123def456"
    assert e["repo"] == "https://github.com/rhiza-research/weather-skills"
    assert e["dirty"] is True


def test_chain_validation_accepts_commit():
    e = entry(commit="abc123", repo="https://github.com/org/repo", dirty=False)
    violations, notes = provenance.validate_chain([e], "h")
    assert violations == []
    assert notes == []


def test_chain_validation_rejects_empty_commit():
    violations, _ = provenance.validate_chain([entry(commit="")], "h")
    assert any("commit" in v for v in violations)


def test_origin_skill_walks_join():
    history = [
        {
            "skill": "concat",
            "version": "0.1.0",
            "args": {},
            "input": [
                {
                    "basename": "a.zarr",
                    "hash": "aa",
                    "history": [entry(skill="chirps-fetch")],
                },
                {
                    "basename": "b.zarr",
                    "hash": "bb",
                    "history": [entry(skill="dynamical-fetch")],
                },
            ],
        }
    ]
    assert provenance.origin_skill(history) == "chirps-fetch"


def test_normalize_repo_url_github_ssh():
    assert (
        provenance.normalize_repo_url("git@github.com:rhiza-research/weather-skills.git")
        == "https://github.com/rhiza-research/weather-skills"
    )


def test_resolve_skill_revision_from_this_checkout():
    revision = provenance.resolve_skill_revision(Path(__file__))
    assert revision is not None
    assert len(revision["commit"]) >= 7
    # Whatever this checkout's origin is (rhiza-research or weather-skills).
    origin = subprocess.run(
        ["git", "config", "--get", "remote.origin.url"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert revision["repo"] == provenance.normalize_repo_url(origin)


def test_revision_from_direct_url_off_sys_path(tmp_path):
    # Mirrors `uvx --from git+…`: the skill file lives in a site-packages that is
    # not on this interpreter's sys.path (the skill runs via `uv run --script`).
    site = tmp_path / "lib" / "site-packages"
    script = site / "skills" / "clip" / "scripts" / "clip.py"
    script.parent.mkdir(parents=True)
    script.write_text("x = 1\n", encoding="utf-8")
    info = site / "fake_skills-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: fake-skills\nVersion: 0.1.0\n")
    (info / "RECORD").write_text(
        "skills/clip/scripts/clip.py,,\nfake_skills-0.1.0.dist-info/RECORD,,\n"
    )
    (info / "direct_url.json").write_text(
        json.dumps(
            {
                "url": "https://github.com/example/skills.git",
                "vcs_info": {
                    "vcs": "git",
                    "commit_id": "abc123def456",
                    "requested_revision": "main",
                },
            }
        )
    )
    assert provenance._revision_from_direct_url(script.resolve()) == {
        "commit": "abc123def456",
        "repo": "https://github.com/example/skills",
    }
    other = tmp_path / "other.py"
    other.write_text("x = 1\n", encoding="utf-8")
    assert provenance._revision_from_direct_url(other.resolve()) is None


def test_resolve_skill_revision_marks_dirty(monkeypatch, tmp_path):
    script = tmp_path / "clip.py"
    script.write_text("x = 1\n", encoding="utf-8")

    def fake_git(args, cwd):
        if args[:2] == ["rev-parse", "--show-toplevel"]:
            return str(tmp_path)
        if args[:2] == ["rev-parse", "HEAD"]:
            return "abc123def456"
        if args[:3] == ["config", "--get", "remote.origin.url"]:
            return "git@github.com:example/skills.git"
        if args[0] == "status":
            return " M clip.py"
        return None

    monkeypatch.setattr(provenance, "_git", fake_git)
    revision = provenance.resolve_skill_revision(script)
    assert revision == {
        "commit": "abc123def456",
        "repo": "https://github.com/example/skills",
        "dirty": True,
    }


def test_chain_validation_ok():
    violations, _notes = provenance.validate_chain([entry()], "h")
    assert violations == []


def test_chain_validation_missing_skill():
    bad = entry()
    del bad["skill"]
    violations, _ = provenance.validate_chain([bad], "h")
    assert any("skill" in v for v in violations)


def test_chain_validation_chain_is_intact():
    assert provenance.chain_is_intact([entry()])
    assert not provenance.chain_is_intact([])
    assert not provenance.chain_is_intact(None)
    bad = entry()
    del bad["skill"]
    assert not provenance.chain_is_intact([bad])


def test_chain_is_intact_needs_history_on_every_input():
    ref = {"basename": "a.zarr", "hash": "h"}
    fetched = [entry(skill="fetch")]
    # A single input's history is the entries before it.
    assert provenance.chain_is_intact(fetched + [entry(input=ref)])
    assert not provenance.chain_is_intact([entry(input=ref)])
    # A join's parents each carry their own, checked at every depth.
    join = entry(input=[{**ref, "history": fetched}, {**ref, "history": fetched}])
    assert provenance.chain_is_intact([join, entry(input=ref)])
    assert not provenance.chain_is_intact([entry(input=[{**ref, "history": fetched}, ref])])
    assert not provenance.chain_is_intact([entry(input=[{**ref, "history": []}, ref])])
    inner = entry(input=[{**ref, "history": fetched}, {**ref, "history": [entry(input=ref)]}])
    assert not provenance.chain_is_intact([entry(input=[{**ref, "history": [inner]}])])


def test_visualization_png(tmp_path):
    path = tmp_path / "x.png"
    Image.new("RGB", (4, 4)).save(path)
    chain = [entry()]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain


def test_visualization_html(tmp_path):
    path = tmp_path / "x.html"
    path.write_text("<html><head></head><body></body></html>", encoding="utf-8")
    chain = [entry()]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain
    assert "weather_skills_history" in path.read_text(encoding="utf-8")


def test_visualization_html_official_mark_when_intact(tmp_path):
    path = tmp_path / "x.html"
    path.write_text("<html><head></head><body><div></div></body></html>", encoding="utf-8")
    provenance.stamp_figure(path, [entry()])
    provenance.stamp_figure(path, [entry(), entry()])
    text = path.read_text(encoding="utf-8")
    assert text.count('id="weather_skills_stamp"') == 1
    assert text.index('id="weather_skills_stamp"') < text.index("</body>")
    assert "<script" not in text
    assert provenance.load_figure_history(path) == [entry(), entry()]
    provenance.stamp_figure(path, [])
    assert "weather_skills_stamp" not in path.read_text(encoding="utf-8")


def test_visualization_html_non_ascii_payload(tmp_path):
    """A title like 'Rain — week 1' is JSON-escaped to \\u2014 in the payload."""
    path = tmp_path / "x.html"
    path.write_text("<html><head></head><body></body></html>", encoding="utf-8")
    chain = [{**entry(), "args": {"title": "Rain \u2014 week 1", "path": "C:\\data"}}]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain
    # Restamping replaces the existing meta tag through the same path.
    chain2 = [*chain, entry()]
    provenance.stamp_figure(path, chain2)
    assert provenance.load_figure_history(path) == chain2
    assert path.read_text(encoding="utf-8").count('name="weather_skills_history"') == 1


def test_visualization_pdf(tmp_path):
    path = tmp_path / "x.pdf"
    Image.new("RGB", (40, 30), color=(200, 200, 200)).save(path)
    chain = [{**entry(), "args": {"title": "Rain — week 1"}}]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain
    # Restamping replaces the key rather than adding a second one.
    chain2 = [*chain, entry()]
    provenance.stamp_figure(path, chain2)
    assert provenance.load_figure_history(path) == chain2


def test_visualization_svg(tmp_path):
    path = tmp_path / "x.svg"
    path.write_text(
        '<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4">'
        '<rect width="4" height="4"/></svg>',
        encoding="utf-8",
    )
    chain = [{**entry(), "args": {"title": "Rain <b>—</b> & week 1"}}]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain
    chain2 = [*chain, entry()]
    provenance.stamp_figure(path, chain2)
    assert provenance.load_figure_history(path) == chain2
    text = path.read_text(encoding="utf-8")
    assert text.count("<metadata") == 1
    import xml.etree.ElementTree as ET

    ET.fromstring(text.split("?>", 1)[1])  # still well-formed XML


def test_visualization_pdf_official_mark_when_intact(tmp_path):
    from pypdf import PdfReader

    path = tmp_path / "marked.pdf"
    Image.new("RGB", (400, 300), color=(220, 220, 220)).save(path)
    header = PdfReader(path).pdf_header
    provenance.stamp_figure(path, [entry()])
    reader = PdfReader(path)
    # The stamp is drawn over the page in the stamp ink; the PDF version is kept.
    ink = " ".join(f"{c / 255:.3f}" for c in provenance._MARK_INK[:3]).encode()
    assert ink + b" RG" in reader.pages[0].get_contents().get_data()
    assert reader.pdf_header == header

    path = tmp_path / "invalid.pdf"
    Image.new("RGB", (400, 300), color=(220, 220, 220)).save(path)
    provenance.stamp_figure(path, [{"skill": "", "version": "0", "args": {}, "input": None}])
    assert ink not in PdfReader(path).pages[0].get_contents().get_data()


def test_visualization_pdf_restamp_replaces_mark(tmp_path):
    from pypdf import PdfReader

    path = tmp_path / "restamp.pdf"
    Image.new("RGB", (400, 300), color=(220, 220, 220)).save(path)
    for _ in range(3):
        provenance.stamp_figure(path, [entry()])
    data = PdfReader(path).pages[0].get_contents().get_data()
    assert data.count(b"/weather_skills_stamp BMC") == 1
    # A broken chain removes the stamp but keeps the history.
    provenance.stamp_figure(path, [{"skill": "", "version": "0", "args": {}, "input": None}])
    assert b"weather_skills_stamp" not in PdfReader(path).pages[0].get_contents().get_data()
    assert provenance.load_figure_history(path) is not None


def test_visualization_svg_official_mark_when_intact(tmp_path):
    path = tmp_path / "marked.svg"
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" '
        'viewBox="0 0 400 300"><rect width="400" height="300"/></svg>',
        encoding="utf-8",
    )
    provenance.stamp_figure(path, [entry()])
    provenance.stamp_figure(path, [entry()])
    text = path.read_text(encoding="utf-8")
    # One stamp after a restamp, drawn last so it sits on top.
    assert text.count('id="weather_skills_stamp"') == 1
    assert text.index('id="weather_skills_stamp"') > text.index("<rect")
    # A broken chain removes the stamp but keeps the history.
    provenance.stamp_figure(path, [{"skill": "", "version": "0", "args": {}, "input": None}])
    text = path.read_text(encoding="utf-8")
    assert "weather_skills_stamp" not in text
    assert provenance.load_figure_history(path) is not None


def test_visualization_svg_official_mark_without_viewbox(tmp_path):
    path = tmp_path / "plain.svg"
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400px" height="300">'
        '<rect width="400" height="300"/></svg>',
        encoding="utf-8",
    )
    provenance.stamp_figure(path, [entry()])
    assert path.read_text(encoding="utf-8").count('id="weather_skills_stamp"') == 1


def test_visualization_jpeg(tmp_path):
    path = tmp_path / "x.jpg"
    Image.new("RGB", (4, 4)).save(path, quality=90)
    chain = [entry()]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain


def test_visualization_gif_keeps_frames_and_timing(tmp_path):
    path = tmp_path / "x.gif"
    frames = [Image.new("RGB", (400, 300), color=(c, c, c)) for c in (40, 200)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=300, loop=0)
    chain = [entry()]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain
    with Image.open(path) as img:
        assert img.n_frames == 2
        assert img.info["duration"] == 300
        assert img.info["loop"] == 0
        # The seal sits on every frame.
        for i in range(2):
            img.seek(i)
            corner = img.convert("RGB").crop((340, 250, 400, 300)).getcolors(10_000)
            assert len(corner) > 1


# 251 colours leaves the mark a free palette slot; 256 makes it reuse the nearest colour.
@pytest.mark.parametrize("n_own", [50, 55])
def test_visualization_gif_stamp_changes_only_the_mark(tmp_path, n_own):
    import numpy as np
    from PIL import ImageChops

    path = tmp_path / "x.gif"
    # A 200-colour ramp (a colorbar) beside colours of each frame's own: nearly
    # the whole palette, so re-picking it would recolour the ramp.
    ramp = np.repeat(np.arange(200, dtype=np.uint8), 2)[:, None]
    frames = []
    for f in range(3):
        rgb = np.full((400, 300, 3), 255, np.uint8)
        rgb[:, :100] = np.stack([ramp, 255 - ramp, ramp // 2], -1)
        own = (np.arange(400) * n_own // 400).astype(np.uint8)[:, None]
        rgb[:, 100:200] = np.stack([own + 60 * f, own, 255 - own], -1)
        frames.append(Image.fromarray(rgb))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=300, loop=0)
    with Image.open(path) as img:
        frames = []
        for i in range(img.n_frames):
            img.seek(i)
            frames.append(img.convert("RGB"))
    provenance.stamp_figure(path, [entry()])
    cx, cy, r, stroke, _ = provenance._stamp_shape(300, 400)
    with Image.open(path) as img:
        for i, before in enumerate(frames):
            img.seek(i)
            x0, y0, x1, y1 = ImageChops.difference(before, img.convert("RGB")).getbbox()
            # Only pixels under the mark changed.
            assert cx - r - stroke - 1 <= x0 and x1 <= cx + r + stroke + 2
            assert cy - r - stroke - 1 <= y0 and y1 <= cy + r + stroke + 2


def test_visualization_png_official_mark_when_intact(tmp_path):
    path = tmp_path / "marked.png"
    Image.new("RGB", (400, 300), color=(220, 220, 220)).save(path)
    before = list(Image.open(path).crop((320, 250, 400, 300)).get_flattened_data())
    chain = [entry()]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain
    after = list(Image.open(path).crop((320, 250, 400, 300)).get_flattened_data())
    assert before != after


def test_visualization_png_no_mark_when_empty_or_invalid(tmp_path):
    for name, history in (
        ("empty.png", []),
        ("invalid.png", [{"skill": "", "version": "0", "args": {}, "input": None}]),
    ):
        path = tmp_path / name
        Image.new("RGB", (400, 300), color=(220, 220, 220)).save(path)
        before = list(Image.open(path).crop((320, 250, 400, 300)).get_flattened_data())
        provenance.stamp_figure(path, history)
        after = list(Image.open(path).crop((320, 250, 400, 300)).get_flattened_data())
        assert before == after


def test_visualization_png_palette_keeps_distinct_fills(tmp_path):
    """BoM IOD graphs are 8-bit colormaps; stamping must not merge pastel fills."""
    pink = (255, 234, 234)
    blue = (226, 226, 255)
    img = Image.new("P", (400, 300))
    palette = [0] * (256 * 3)
    palette[0:3] = pink
    palette[3:6] = blue
    palette[6:9] = (255, 255, 255)
    img.putpalette(palette)
    pixels = img.load()
    for y in range(300):
        index = 0 if y < 150 else 1
        for x in range(400):
            pixels[x, y] = index
    path = tmp_path / "palette.png"
    img.save(path)

    provenance.stamp_figure(path, [entry()])

    out = Image.open(path).convert("RGB")
    assert out.getpixel((20, 20)) == pink
    assert out.getpixel((20, 280)) == blue


def test_visualization_jpeg_official_mark_when_intact(tmp_path):
    path = tmp_path / "marked.jpg"
    Image.new("RGB", (400, 300), color=(220, 220, 220)).save(path, quality=95)
    before = list(Image.open(path).crop((320, 250, 400, 300)).get_flattened_data())
    chain = [entry()]
    provenance.stamp_figure(path, chain)
    assert provenance.load_figure_history(path) == chain
    after = list(Image.open(path).crop((320, 250, 400, 300)).get_flattened_data())
    assert before != after


def test_geojson_history_is_a_top_level_member(tmp_path):
    path = tmp_path / "region.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    chain = [entry()]
    provenance.stamp_figure(path, chain)
    doc = json.loads(path.read_text())
    assert doc["type"] == "FeatureCollection"
    assert json.loads(doc[provenance.HISTORY_ATTR]) == chain
    assert provenance.load_figure_history(path) == chain


def test_json_list_output_is_refused(tmp_path):
    path = tmp_path / "values.json"
    path.write_text("[1, 2, 3]")
    with pytest.raises(SkillError, match="not an object"):
        provenance.stamp_figure(path, [entry()])
    assert path.read_text() == "[1, 2, 3]"


@pytest.mark.parametrize("name", ["table.csv", "table.xlsx"])
def test_table_history_lives_in_a_sidecar_tied_to_its_hash(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"time,precip\n2026-01-01,1.0\n")
    chain = [entry()]
    provenance.stamp_figure(path, chain)
    assert path.read_bytes() == b"time,precip\n2026-01-01,1.0\n"
    assert provenance.history_sidecar(path).name == f"{name}.history.json"
    assert provenance.load_figure_history(path) == chain

    # Edited after the skill wrote it: the history no longer describes it.
    path.write_bytes(b"time,precip\n2026-01-01,2.0\n")
    assert provenance.load_figure_history(path) is None
    assert not provenance.can_replace_output(path)


def test_can_replace_output(tmp_path):
    assert provenance.can_replace_output(tmp_path / "missing.png")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert provenance.can_replace_output(empty)

    mine = tmp_path / "notes.csv"
    mine.write_text("a,b\n")
    assert not provenance.can_replace_output(mine)
    provenance.stamp_figure(mine, [entry()])
    assert provenance.can_replace_output(mine)

    not_an_image = tmp_path / "fake.png"
    not_an_image.write_text("hello")
    assert not provenance.can_replace_output(not_an_image)

    bad_geojson = tmp_path / "bad.geojson"
    bad_geojson.write_text("{")
    assert not provenance.can_replace_output(bad_geojson)

    folder = tmp_path / "Documents"
    folder.mkdir()
    (folder / "notes.txt").write_text("keep")
    assert not provenance.can_replace_output(folder)


def _doubling_nested(rounds):
    """``difference(prev, prev)`` repeated in the nested format: each round copies the last."""
    history = [entry(skill="fetch")]
    for n in range(rounds):
        ref = {"basename": f"r{n}.zarr", "hash": f"h{n}", "history": history}
        history = [entry(skill="difference", args={"round": n}, input=[ref, ref])]
    return history


def test_flatten_history_keeps_each_step_once():
    nested = _doubling_nested(12)
    assert len(json.dumps(nested)) > 1_000_000

    flat = provenance.flatten_history(nested)

    assert [s["skill"] for s in flat] == ["fetch"] + ["difference"] * 12
    for prev, step in zip(flat, flat[1:], strict=False):
        assert [i["node"] for i in step["input"]] == [prev["id"], prev["id"]]
        assert all("history" not in i for i in step["input"])
    assert all(s["id"] == provenance.step_id(s) for s in flat)
    assert provenance.flatten_history(flat) == flat
    assert provenance.validate_chain(flat, "h") == ([], [])
    assert provenance.chain_is_intact(flat)


def test_flatten_history_links_single_input_to_previous_step():
    external = {"basename": "mine.zarr", "hash": "h0"}
    nested = [
        entry(skill="clip", input=external),
        entry(skill="select", input={"basename": "clip.zarr", "hash": "h1"}),
    ]

    flat = provenance.flatten_history(nested)

    assert "node" not in flat[0]["input"]
    assert flat[1]["input"]["node"] == flat[0]["id"]
    assert not provenance.chain_is_intact(flat)


def test_validate_flat_history_checks_ids_and_nodes():
    fetch = {"id": "a1", **entry(skill="fetch")}
    bad_node = {"id": "b2", **entry(input={"basename": "x.zarr", "hash": "h", "node": "zz"})}
    repeat = {"id": "a1", **entry(skill="other")}

    violations, notes = provenance.validate_chain([fetch, bad_node, repeat], "h")

    assert violations == [
        "h[1].input.node: names no earlier step's id",
        "h[2].id: repeats an earlier step's id",
    ]
    assert notes == []


def _shape(prov):
    """Each step as (n, skill, args, [(basename, parent n or None)])."""
    return [
        (s.n, s.skill, s.args, [(i.basename, i.step.n if i.step else None) for i in s.inputs])
        for s in prov.steps
    ]


def _shared_fetch_nested():
    fetch = entry(skill="fetch")
    clip = entry(skill="clip", input={"basename": "f.zarr", "hash": "h1"})
    return [
        entry(
            skill="difference",
            input=[
                {"basename": "c.zarr", "hash": "h2", "history": [fetch, clip]},
                {"basename": "f.zarr", "hash": "h1", "history": [fetch]},
                {"basename": "mine.zarr", "hash": "h3", "history": []},
            ],
        )
    ]


def test_read_provenance_gives_the_same_steps_for_nested_flat_and_mixed(tmp_path):
    nested = _shared_fetch_nested()
    flat = provenance.flatten_history(nested)
    # An older core adding one step on top of a flat history leaves both forms in one list.
    mixed = flat + [entry(skill="plot", input={"basename": "d.zarr", "hash": "h4"})]

    read = {
        name: provenance.read_provenance(write_store(tmp_path / f"{name}.zarr", h))
        for name, h in (("nested", nested), ("flat", flat), ("mixed", mixed))
    }

    expected = [
        (1, "fetch", {"x": 1}, []),
        (2, "clip", {"x": 1}, [("f.zarr", 1)]),
        (3, "difference", {"x": 1}, [("c.zarr", 2), ("f.zarr", 1), ("mine.zarr", None)]),
    ]
    assert _shape(read["nested"]) == expected
    assert _shape(read["flat"]) == expected
    assert _shape(read["mixed"]) == expected + [(4, "plot", {"x": 1}, [("d.zarr", 3)])]
    prov = read["flat"]
    assert prov.final.skill == "difference"
    assert [s.skill for s in prov.final.parents] == ["clip", "fetch"]
    assert prov.final.parents[1] is prov.steps[1].parents[0]
    assert [s.skill for s in prov.sources()] == ["fetch"]
    assert prov.to_json() == flat


def test_read_provenance_handles_missing_and_malformed_history(tmp_path, capsys):
    assert provenance.read_provenance(write_store(tmp_path / "bare.zarr")) is None
    ds = make_gridded()
    ds.attrs[provenance.HISTORY_ATTR] = '{"not": "a list"}'
    ds.to_zarr(tmp_path / "bad.zarr", mode="w", consolidated=True)
    assert provenance.read_provenance(tmp_path / "bad.zarr") is None

    out = write_store(tmp_path / "odd.zarr", ["oops", entry(skill="fetch")])
    prov = provenance.read_provenance(out)

    assert [s.skill for s in prov.steps] == ["fetch"]
    assert "malformed" in capsys.readouterr().err


def test_read_provenances_reads_labelled_png_histories(tmp_path):
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text(provenance.HISTORY_ATTR, json.dumps([entry(skill="plot")]))
    info.add_text(f"{provenance.HISTORY_ATTR}_forecast", json.dumps([entry(skill="fetch")]))
    out = tmp_path / "fig.png"
    Image.new("RGB", (10, 10)).save(out, pnginfo=info)

    found = provenance.read_provenances(out)

    assert {label: p.final.skill for label, p in found.items()} == {"": "plot", "forecast": "fetch"}
    assert provenance.read_provenance(out).final.skill == "plot"
