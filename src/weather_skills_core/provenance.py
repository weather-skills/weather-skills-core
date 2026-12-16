"""Provenance for weather-skill artifacts: stamping it on outputs and reading it back.

``weather_skills_history`` is a JSON-encoded flat array of distinct steps, oldest
first, the step that made the file last. Each step has an ``id`` and each input
names the step that made it as ``node``; each step also records the git
``commit`` (and optional ``repo`` / ``dirty``) of the skill that ran. Readers use
``read_provenance``, which returns the same objects whatever form the history
is stored in.
"""

import hashlib
import html
import inspect
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

HISTORY_ATTR = "weather_skills_history"
SOURCE_ATTR = "weather_skills_source"
# Tables keep their history in a sidecar file (see history_sidecar).
TABLE_SUFFIXES = (".csv", ".xlsx", ".xlsm")

_EXIF_USER_COMMENT = 0x9286  # EXIF UserComment tag
_HTML_META_RE = re.compile(
    rf'<meta\s+name=["\']{re.escape(HISTORY_ATTR)}["\']\s+content=["\'](.*?)["\']\s*/?>',
    re.IGNORECASE | re.DOTALL,
)
_SVG_META_RE = re.compile(
    rf'<metadata\s+id=["\']{re.escape(HISTORY_ATTR)}["\']\s*>(.*?)</metadata>', re.DOTALL
)
_SVG_STAMP_RE = re.compile(r'<g\s+id="weather_skills_stamp".*?</g>', re.DOTALL)
_HTML_STAMP_RE = re.compile(r'<div\s+id="weather_skills_stamp".*?</div>\n?', re.DOTALL)
# The PDF stamp is a marked-content block, so a restamp can find and drop it.
_PDF_STAMP_RE = re.compile(rb"/weather_skills_stamp BMC\b.*?\bEMC\s*", re.DOTALL)

# The provenance stamp: a ring around a star, bottom-right, drawn on a figure
# whose history chain is intact. One shape, drawn as pixels (PNG, JPEG, GIF
# frames) or as vector shapes (SVG, PDF), in rubber-stamp crimson (RGBA).
_MARK_INK = (165, 15, 45, 235)


def hash_zarr(zarr_path: Path) -> str:
    """Stable sha256 of a zarr directory's relative paths + file bytes.

    A single file (a zipped Zarr, a table) hashes its bytes.
    """
    zarr_path = Path(zarr_path)
    if zarr_path.is_file():
        with zarr_path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    h = hashlib.sha256()
    for p in sorted(zarr_path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(zarr_path)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def parse_chain(raw: str) -> list:
    """Strictly parse ``weather_skills_history`` JSON into a list."""
    try:
        chain = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        raise ValueError("value is not valid JSON") from None
    if not isinstance(chain, list):
        raise ValueError("value is not a JSON array")  # noqa: TRY004
    return chain


def coerce_chain(raw: str, label: str) -> list | None:
    """Lenient parse for render paths; warns and returns None if malformed."""
    try:
        chain = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        chain = None
    if not isinstance(chain, list):
        print(
            f"ignoring malformed weather_skills_history on {label}; "
            "run `provenance --check` for details",
            file=sys.stderr,
        )
        return None
    return chain


_ENTRY_KNOWN_KEYS = {"id", "skill", "version", "args", "input", "commit", "repo", "dirty"}
_INPUT_ITEM_KNOWN_KEYS = {"basename", "hash", "history", "node"}
_GIT_TIMEOUT_SECONDS = 2
_GITHUB_REMOTE_RE = re.compile(
    r"^(?:git@github\.com:|https://github\.com/)([^/]+)/(.+?)(?:\.git)?/?$"
)


def _validate_input(value, loc: str, violations: list, notes: list, ids: set) -> None:
    if value is None:
        return

    def _check_item(item, item_loc: str) -> None:
        if not isinstance(item, dict):
            violations.append(f"{item_loc}: input entry is not an object")
            return
        if "basename" not in item:
            violations.append(f"{item_loc}: missing required key 'basename'")
        elif not isinstance(item["basename"], str):
            violations.append(f"{item_loc}.basename: must be a string")
        if "hash" not in item:
            violations.append(f"{item_loc}: missing required key 'hash'")
        elif not isinstance(item["hash"], str):
            violations.append(f"{item_loc}.hash: must be a string")
        if "history" in item:
            _validate_chain(item["history"], f"{item_loc}.history", violations, notes)
        if "node" in item and item["node"] not in ids:
            violations.append(f"{item_loc}.node: names no earlier step's id")
        for key in item:
            if key not in _INPUT_ITEM_KNOWN_KEYS:
                notes.append(f"{item_loc}: unknown key {key!r}")

    if isinstance(value, list):
        for j, item in enumerate(value):
            _check_item(item, f"{loc}[{j}]")
        return
    if isinstance(value, dict):
        _check_item(value, loc)
        return
    violations.append(f"{loc}: must be null, an object, or an array of objects")


def _validate_chain(chain, loc: str, violations: list, notes: list) -> None:
    if not isinstance(chain, list):
        violations.append(f"{loc}: value is not a JSON array")
        return
    ids: set = set()
    for i, entry in enumerate(chain):
        eloc = f"{loc}[{i}]"
        if not isinstance(entry, dict):
            violations.append(f"{eloc}: entry is not an object")
            continue
        if "skill" not in entry:
            violations.append(f"{eloc}: missing required key 'skill'")
        elif not isinstance(entry["skill"], str):
            violations.append(f"{eloc}.skill: must be a string")
        elif not entry["skill"]:
            violations.append(f"{eloc}.skill: must be a non-empty string")
        if "version" not in entry:
            violations.append(f"{eloc}: missing required key 'version'")
        elif not isinstance(entry["version"], str):
            violations.append(f"{eloc}.version: must be a string")
        if "args" not in entry:
            violations.append(f"{eloc}: missing required key 'args'")
        elif not isinstance(entry["args"], dict):
            violations.append(f"{eloc}.args: must be an object")
        if "input" not in entry:
            violations.append(f"{eloc}: missing required key 'input'")
        else:
            _validate_input(entry["input"], f"{eloc}.input", violations, notes, ids)
        if "id" in entry:
            if not (isinstance(entry["id"], str) and entry["id"]):
                violations.append(f"{eloc}.id: must be a non-empty string")
            elif entry["id"] in ids:
                violations.append(f"{eloc}.id: repeats an earlier step's id")
            else:
                ids.add(entry["id"])
        for key in ("commit", "repo"):
            if key in entry and not (isinstance(entry[key], str) and entry[key]):
                violations.append(f"{eloc}.{key}: must be a non-empty string")
        if "dirty" in entry and not isinstance(entry["dirty"], bool):
            violations.append(f"{eloc}.dirty: must be a boolean")
        for key in entry:
            if key not in _ENTRY_KNOWN_KEYS:
                notes.append(f"{eloc}: unknown key {key!r}")


def validate_chain(chain, loc: str) -> tuple[list, list]:
    """Validate a parsed history chain. Returns ``(violations, notes)``."""
    violations: list = []
    notes: list = []
    _validate_chain(chain, loc, violations, notes)
    return violations, notes


def chain_is_intact(history) -> bool:
    """True if ``history`` is a non-empty schema-valid chain whose every input, at
    any depth, carries its own history.

    An input with no history came from outside the skills (a Zarr made elsewhere,
    an imported CSV or NetCDF file). GeoJSON outlines are not recorded as inputs,
    so they never break the chain.
    """
    if not isinstance(history, list) or not history:
        return False
    violations, _notes = validate_chain(history, HISTORY_ATTR)
    if violations:
        return False
    for entry in flatten_history(history):
        parents = entry["input"]
        for item in parents if isinstance(parents, list) else [parents] if parents else []:
            if "node" not in item:
                return False
    return True


def step_id(entry: dict) -> str:
    """First 16 hex digits of the sha256 of ``entry`` (without its ``id``) as sorted JSON."""
    body = {k: v for k, v in entry.items() if k != "id"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def flatten_history(chain: list) -> list:
    """The history as a flat list of distinct steps, oldest first and newest last.

    Each step carries an ``id``; each input that a recorded step made carries
    that step's id as ``node``. A step reached through several inputs appears
    once. A nested history (each input holding its parent's steps under
    ``history``, a single input following the step before it) is converted; a
    flat one comes back unchanged.
    """
    out: list = []
    seen: set = set()

    def walk(steps) -> str | None:
        prev = None
        for entry in steps if isinstance(steps, list) else []:
            if not isinstance(entry, dict):
                out.append(entry)
                prev = None
                continue
            if "id" in entry:
                if entry["id"] not in seen:
                    seen.add(entry["id"])
                    out.append(entry)
                prev = entry["id"]
                continue
            value = entry.get("input")
            items = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
            refs = []
            for item in items:
                if not isinstance(item, dict):
                    refs.append(item)
                    continue
                ref = {k: v for k, v in item.items() if k != "history"}
                node = walk(item["history"]) if item.get("history") else None
                if "history" not in item and not isinstance(value, list):
                    node = prev
                if node is not None:
                    ref["node"] = node
                refs.append(ref)
            step = {
                **entry,
                "input": refs if isinstance(value, list) else (refs[0] if refs else value),
            }
            prev = step_id(step)
            if prev not in seen:
                seen.add(prev)
                out.append({"id": prev, **step})
        return prev

    walk(chain)
    return out


def _stamp_shape(width: float, height: float, px: float = 1.0):
    """Ring and star of the stamp in the figure's own units, y down.

    ``px`` is figure units per pixel (0.75 for PDF points). Returns
    ``(cx, cy, ring_radius, stroke, star_points)``, or ``None`` when the
    figure is under 96 px on its short side.
    """
    import math

    w, h = width / px, height / px
    if min(w, h) < 96:
        return None
    # About 3.5% of the short side, 24-28 px across.
    diameter = max(24, min(int(min(w, h) * 0.035), 28))
    margin = max(4, int(min(w, h) * 0.015))
    outer_r = diameter / 2 - 1
    stroke = max(2, diameter / 22)
    cx, cy = w - margin - diameter / 2, h - margin - diameter / 2
    star = []
    for i in range(10):
        r = outer_r * 0.48 if i % 2 == 0 else outer_r * 0.48 * 0.42
        # Turned 6 degrees clockwise so it looks hand-inked rather than UI chrome.
        a = -math.pi / 2 + i * math.pi / 5 + math.radians(6)
        star.append(((cx + r * math.cos(a)) * px, (cy + r * math.sin(a)) * px))
    return cx * px, cy * px, (outer_r - stroke / 2) * px, stroke * px, star


def _draw_official_mark(img):
    """Return a copy of ``img`` with the stamp composited on (unchanged if too small)."""
    from PIL import Image, ImageDraw

    shape = _stamp_shape(*img.size)
    if shape is None:
        return img.copy()
    cx, cy, r, stroke, star = shape

    # Draw at 4x on a small tile around the stamp, then shrink it, for smooth edges.
    scale = 4
    x0, y0 = int(cx - r - stroke), int(cy - r - stroke)
    size = int(2 * (r + stroke)) + 2
    tile = Image.new("RGBA", (size * scale, size * scale), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tile)
    tx, ty, outer = (cx - x0) * scale, (cy - y0) * scale, (r + stroke / 2) * scale
    draw.ellipse(
        (tx - outer, ty - outer, tx + outer, ty + outer),
        outline=_MARK_INK,
        width=round(stroke * scale),
    )
    draw.polygon([((x - x0) * scale, (y - y0) * scale) for x, y in star], fill=_MARK_INK)
    tile = tile.resize((size, size), resample=Image.Resampling.LANCZOS)

    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay.paste(tile, (x0, y0), tile)
    marked = Image.alpha_composite(base, overlay)
    if img.mode == "RGBA":
        return marked
    # Stay in RGB after compositing. Converting a palette image back to ``P``
    # requantizes and can merge nearby fills (BoM IOD pink / blue both become
    # one purple).
    return marked.convert("RGB")


def zipped_zarr(path: Path):
    """``(store, group)`` for a zipped Zarr: the store at the zip root, or in one top folder.

    Zipping a ``name.zarr`` folder usually puts the store under ``name.zarr/``
    inside the archive, so a root without Zarr metadata looks one level down.
    """
    import zipfile

    import zarr

    from weather_skills_core.errors import UsageError

    markers = ("zarr.json", ".zgroup", ".zmetadata")
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    if any(n in markers for n in names):
        return zarr.storage.ZipStore(path, mode="r"), None
    tops = sorted(
        {n.split("/")[0] for n in names if n.count("/") == 1 and n.split("/")[1] in markers}
    )
    if len(tops) == 1:
        return zarr.storage.ZipStore(path, mode="r"), tops[0]
    found = ", ".join(tops) if tops else "none"
    raise UsageError(
        f"{path} is a zip but holds no single Zarr store at its root or one folder down "
        f"(Zarr folders found: {found}); zip one .zarr folder, or upload NetCDF instead"
    )


def _svg_official_mark(text: str, mark: bool) -> str:
    """Drop any stamp from SVG ``text``; when ``mark``, add one as the last element."""
    text = _SVG_STAMP_RE.sub("", text)
    root = re.search(r"<svg\b[^>]*>", text)
    root = root[0] if root else ""
    size = re.search(r'viewBox="[-\d.]+[ ,]+[-\d.]+[ ,]+([\d.]+)[ ,]+([\d.]+)"', root)
    if size is None:
        # No viewBox: user units are the pixel width and height.
        width = re.search(r'\swidth="([\d.]+)(?:px)?"', root)
        height = re.search(r'\sheight="([\d.]+)(?:px)?"', root)
        size = (None, width[1], height[1]) if width and height else None
    shape = _stamp_shape(float(size[1]), float(size[2])) if mark and size else None
    if shape is None:
        return text
    cx, cy, r, stroke, star = shape
    ink = "rgb({}, {}, {})".format(*_MARK_INK[:3])
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in star)
    stamp = (
        f'<g id="weather_skills_stamp" opacity="{_MARK_INK[3] / 255:.2f}">'
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="none" '
        f'stroke="{ink}" stroke-width="{stroke:.2f}"/>'
        f'<polygon points="{points}" fill="{ink}"/></g>'
    )
    # Drawn last, so it sits on top of the figure.
    end = text.rindex("</svg>")
    return text[:end] + stamp + text[end:]


def _pdf_official_mark(page, mark: bool) -> None:
    """Drop any stamp from a pypdf ``page``; when ``mark``, draw one over it."""
    from pypdf import PageObject
    from pypdf.generic import DecodedStreamObject, NameObject

    contents = page.get_contents()
    if contents is not None:
        data = contents.get_data()
        stripped = _PDF_STAMP_RE.sub(b"", data)
        if stripped != data:
            contents.set_data(stripped)
            page.replace_contents(contents)

    box = page.mediabox
    shape = _stamp_shape(float(box.width), float(box.height), px=0.75) if mark else None
    if shape is None:
        return
    cx, cy, r, stroke, star = shape
    # Ring as four Bezier arcs and a filled star, in PDF's y-up page space.
    x0, top = float(box.left), float(box.top)
    cx, cy = x0 + cx, top - cy
    k = 0.5523 * r
    ink = " ".join(f"{c / 255:.3f}" for c in _MARK_INK[:3])
    ops = [
        f"/weather_skills_stamp BMC q {ink} RG {ink} rg {stroke:.2f} w",
        f"{cx + r:.2f} {cy:.2f} m",
        f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c",
        f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c",
        f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c",
        f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c S",
    ]
    for i, (x, y) in enumerate(star):
        ops.append(f"{x0 + x:.2f} {top - y:.2f} {'m' if i == 0 else 'l'}")
    ops.append("h f Q EMC")
    content = DecodedStreamObject()
    content.set_data("\n".join(ops).encode())
    overlay = PageObject.create_blank_page(width=box.width, height=box.height)
    overlay[NameObject("/Contents")] = content
    page.merge_page(overlay)


def load_history(zarr_path: Path) -> list:
    """Read a zarr store's history chain; empty on miss or malformation."""
    zarr_path = Path(zarr_path)
    try:
        import xarray as xr

        store, group = zipped_zarr(zarr_path) if zarr_path.is_file() else (zarr_path, None)
        with xr.open_zarr(store, group=group, consolidated=False) as ds:
            raw = ds.attrs.get(HISTORY_ATTR)
    except (OSError, KeyError, ValueError):
        return []
    if not raw:
        return []
    parsed = coerce_chain(raw, str(zarr_path))
    return [] if parsed is None else parsed


def input_ref(path: Path, history=None) -> dict:
    """One parent ``input`` value: ``{basename, hash}`` plus optional ``history``."""
    path = Path(path)
    ref = {"basename": path.name, "hash": hash_zarr(path)}
    if history is not None:
        ref["history"] = list(history)
    return ref


def origin_skill(history) -> str | None:
    """Oldest skill name, walking into the first nested parent of a join."""
    if not isinstance(history, list) or not history or not isinstance(history[0], dict):
        return None
    first = history[0]
    if len(history) == 1:
        parents = first.get("input")
        for item in parents if isinstance(parents, list) else [parents]:
            if isinstance(item, dict) and (found := origin_skill(item.get("history"))):
                return found
    skill = first.get("skill")
    return skill.strip() if isinstance(skill, str) and skill.strip() else None


def normalize_repo_url(url: str) -> str:
    """Turn a git remote into an https clone URL when we recognize GitHub."""
    text = url.strip()
    match = _GITHUB_REMOTE_RE.match(text)
    if match:
        return f"https://github.com/{match[1]}/{match[2]}"
    return text.removesuffix(".git")


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _revision_from_direct_url(source_file: Path) -> dict | None:
    """Read PEP 610 ``direct_url.json`` for the installed dist that owns ``source_file``."""
    from importlib.metadata import distributions

    # Search the file's own ancestors, not sys.path: a skill launched with
    # `uv run --script` runs in a separate env that doesn't hold the dist owning it.
    for dist in distributions(path=[str(p) for p in source_file.parents]):
        try:
            owned = any(Path(f.locate()).resolve() == source_file for f in dist.files or [])
            payload = json.loads(dist.read_text("direct_url.json") or "null") if owned else None
        except (OSError, ValueError):
            continue
        commit = ((payload or {}).get("vcs_info") or {}).get("commit_id")
        if commit:
            revision = {"commit": commit}
            if payload.get("url"):
                revision["repo"] = normalize_repo_url(payload["url"])
            return revision
    return None


def resolve_skill_revision(source=None) -> dict | None:
    """Git identity of the skill that is running.

    ``source`` may be a skill function or a filesystem path. Prefers the git
    checkout that contains the file; falls back to the installed package's
    ``direct_url.json`` (``uvx --from git+…@sha``). Returns ``None`` when
    neither is available. Untracked files do not count as dirty.
    """
    if source is None:
        return None
    try:
        path = Path(source if isinstance(source, (str, Path)) else inspect.getfile(source))
        path = path.resolve()
    except (OSError, TypeError):
        return None
    root = _git(["rev-parse", "--show-toplevel"], path.parent if path.is_file() else path)
    if not root:
        return _revision_from_direct_url(path) if path.is_file() else None
    commit = _git(["rev-parse", "HEAD"], root)
    if not commit:
        return None
    revision = {"commit": commit}
    remote = _git(["config", "--get", "remote.origin.url"], root)
    if remote:
        revision["repo"] = normalize_repo_url(remote)
    if _git(["status", "--porcelain", "-uno"], root):
        revision["dirty"] = True
    return revision


def build_entry(skill: str, version: str, args: dict, input, revision=None) -> dict:
    """Assemble a provenance entry, attaching git identity (``commit``/``repo``/``dirty``)."""
    return {"skill": skill, "version": version, "args": args, "input": input, **(revision or {})}


def stamp_zarr(ds, history: list, *, source: str | None = None) -> None:
    """Stamp history (and optional source) on a dataset; clear encodings."""
    ds.attrs[HISTORY_ATTR] = json.dumps(history, sort_keys=True)
    if source is not None:
        ds.attrs[SOURCE_ATTR] = source
    for v in ds.variables:
        ds[v].encoding = {}


def restamp_zarr(zarr_path: Path, history: list) -> None:
    """Rewrite history on an already-written zarr store in place."""
    import zarr

    group = zarr.open_group(str(zarr_path), mode="r+", use_consolidated=False)
    group.attrs[HISTORY_ATTR] = json.dumps(history, sort_keys=True)
    zarr.consolidate_metadata(str(zarr_path))


def stamp_figure(path: Path, history: list) -> None:
    """Embed ``weather_skills_history`` into a PNG, JPEG, GIF, HTML, PDF, SVG, or GeoJSON/JSON
    file, or a sidecar next to a CSV or Excel table.

    When the chain is intact (see ``chain_is_intact``), also draw the
    provenance stamp (a ring around a star, bottom-right) on PNG/JPEG pixels,
    every GIF frame, SVG and PDF as vector shapes, and HTML as an inline SVG fixed to the
    bottom-right corner of the window.
    """
    from weather_skills_core.errors import SkillError

    path = Path(path)
    payload = json.dumps(history, sort_keys=True)
    suffix = path.suffix.lower()
    mark = chain_is_intact(history)

    if suffix == ".png":
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        with Image.open(path) as img:
            out = _draw_official_mark(img) if mark else img.copy()
            info = PngInfo()
            for key, value in img.info.items():
                if isinstance(value, str) and key not in (HISTORY_ATTR, "Software"):
                    info.add_text(key, value)
            info.add_text(HISTORY_ATTR, payload)
            info.add_text("Software", "weather-skills")
            out.save(path, pnginfo=info)
        return

    if suffix in (".jpg", ".jpeg"):
        from PIL import Image

        with Image.open(path) as img:
            out = _draw_official_mark(img) if mark else img.copy()
            if out.mode not in ("RGB", "L"):
                out = out.convert("RGB")
            exif = img.getexif()
            # ASCII UserComment: 8-byte charset header + payload
            exif[_EXIF_USER_COMMENT] = b"ASCII\x00\x00\x00" + payload.encode("ascii")
            out.save(path, exif=exif, quality=95)
        return

    if suffix == ".gif":
        from PIL import Image, ImageDraw, ImageSequence

        # The history goes in the GIF comment block; each frame keeps its duration.
        with Image.open(path) as img:
            frames, durations = [], []
            for frame in ImageSequence.Iterator(img):
                durations.append(frame.info.get("duration", 0))
                rgb = frame.convert("RGB")
                shape = _stamp_shape(*rgb.size)
                if mark and shape is not None:
                    # A GIF frame holds 256 colours. A smooth mark adds dozens, and Pillow
                    # would then pick a new palette and recolour the whole frame (a colorbar
                    # bands differently from frame to frame). Draw it hard-edged in one
                    # colour, the frame's nearest when its palette is full, so the frame
                    # still fits and every pixel off the mark keeps its colour.
                    cx, cy, r, stroke, star = shape
                    ink = _MARK_INK[:3]
                    colours = [c for _, c in rgb.getcolors(256) or []]
                    if len(colours) == 256 and ink not in colours:
                        ink = min(
                            colours,
                            key=lambda c: sum((a - b) ** 2 for a, b in zip(c, ink, strict=True)),
                        )
                    draw = ImageDraw.Draw(rgb)
                    outer = r + stroke / 2
                    draw.ellipse(
                        (cx - outer, cy - outer, cx + outer, cy + outer),
                        outline=ink,
                        width=round(stroke),
                    )
                    draw.polygon(star, fill=ink)
                frames.append(rgb)
            loop = img.info.get("loop", 0)
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=loop,
            comment=payload.encode("utf-8"),
        )
        return

    if suffix in (".html", ".htm"):
        text = path.read_text(encoding="utf-8")
        meta = f'<meta name="{HISTORY_ATTR}" content="{html.escape(payload, quote=True)}">'
        # Replace via a function: the JSON payload carries backslash escapes
        # (e.g. \u2014 for an em dash) that re.sub would parse as a template.
        if _HTML_META_RE.search(text):
            text = _HTML_META_RE.sub(lambda m: meta, text, count=1)
        elif re.search(r"<head[^>]*>", text, re.IGNORECASE):
            text = re.sub(
                r"(<head[^>]*>)", lambda m: f"{m.group(1)}\n{meta}", text, count=1, flags=re.I
            )
        else:
            text = meta + "\n" + text
        text = _HTML_STAMP_RE.sub("", text)
        if mark:
            # A page has no fixed pixel size: the stamp is drawn at its largest (28 px), fixed
            # to the window's bottom-right corner. It holds no script, so pages that forbid
            # scripts keep it.
            cx, cy, r, stroke, star = _stamp_shape(800, 800)
            half = r + stroke
            inset = round(800 - cx - half)
            size = round(2 * half)
            ink = "rgb({}, {}, {})".format(*_MARK_INK[:3])
            points = " ".join(f"{x - cx + half:.2f},{y - cy + half:.2f}" for x, y in star)
            stamp = (
                f'<div id="weather_skills_stamp" style="position:fixed; right:{inset}px; '
                f"bottom:{inset}px; width:{size}px; height:{size}px; pointer-events:none; "
                'z-index:1000">'
                f'<svg width="{size}" height="{size}" opacity="{_MARK_INK[3] / 255:.2f}">'
                f'<circle cx="{half:.2f}" cy="{half:.2f}" r="{r:.2f}" fill="none" '
                f'stroke="{ink}" stroke-width="{stroke:.2f}"/>'
                f'<polygon points="{points}" fill="{ink}"/></svg>'
                "</div>\n"
            )
            end = text.lower().rfind("</body>")
            text = text + stamp if end < 0 else text[:end] + stamp + text[end:]
        path.write_text(text, encoding="utf-8")
        return

    if suffix == ".pdf":
        from pypdf import PdfReader, PdfWriter

        # A custom key in the document info dictionary; viewers ignore it.
        writer = PdfWriter(clone_from=path)
        writer.pdf_header = PdfReader(path).pdf_header
        writer.add_metadata({f"/{HISTORY_ATTR}": payload})
        _pdf_official_mark(writer.pages[0], mark)
        writer.write(path)
        return

    if suffix == ".svg":
        text = path.read_text(encoding="utf-8")
        meta = f'<metadata id="{HISTORY_ATTR}">{html.escape(payload, quote=False)}</metadata>'
        if _SVG_META_RE.search(text):
            text = _SVG_META_RE.sub(lambda m: meta, text, count=1)
        else:
            text = re.sub(r"(<svg\b[^>]*>)", lambda m: f"{m.group(1)}{meta}", text, count=1)
        text = _svg_official_mark(text, mark)
        path.write_text(text, encoding="utf-8")
        return

    if suffix in (".geojson", ".json"):
        # A top-level key; in GeoJSON a foreign member, which RFC 7946 allows.
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise SkillError(
                f"{path} holds a JSON {type(doc).__name__}, not an object; "
                "history can only be stamped on a JSON object"
            )
        doc[HISTORY_ATTR] = payload
        path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
        return

    if suffix in TABLE_SUFFIXES:
        # A table has nowhere to keep it, so the history goes in a sidecar with the
        # table's hash. A table edited after the skill wrote it no longer matches.
        sidecar = {"sha256": hash_zarr(path), HISTORY_ATTR: payload}
        history_sidecar(path).write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
        return

    raise SkillError(
        f"unsupported output type {suffix!r} for {path}; expected .png, .jpg/.jpeg, .gif, "
        ".html/.htm, .pdf, .svg, .geojson/.json, .csv, or .xlsx/.xlsm"
    )


def history_sidecar(path: Path) -> Path:
    """The ``<name>.history.json`` file next to a table that holds its history."""
    path = Path(path)
    return path.with_name(f"{path.name}.history.json")


def read_raw_history(path: Path) -> str | None:
    """The raw ``weather_skills_history`` JSON text stamped on an output file, or None."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".png":
        from PIL import Image

        with Image.open(path) as img:
            return img.info.get(HISTORY_ATTR) or None

    if suffix in (".jpg", ".jpeg"):
        from PIL import Image

        with Image.open(path) as img:
            raw = img.getexif().get(_EXIF_USER_COMMENT)
        if isinstance(raw, bytes):
            if raw.startswith(b"ASCII\x00\x00\x00"):
                raw = raw[8:].decode("ascii")
            else:
                raw = raw.decode("utf-8", errors="replace")
        return raw or None

    if suffix == ".gif":
        from PIL import Image

        with Image.open(path) as img:
            raw = img.info.get("comment")
        return raw.decode("utf-8") if raw else None

    if suffix in (".html", ".htm"):
        m = _HTML_META_RE.search(path.read_text(encoding="utf-8"))
        return html.unescape(m.group(1)) if m else None

    if suffix == ".pdf":
        from pypdf import PdfReader

        raw = (PdfReader(path).metadata or {}).get(f"/{HISTORY_ATTR}")
        return str(raw) if raw else None

    if suffix == ".svg":
        m = _SVG_META_RE.search(path.read_text(encoding="utf-8"))
        return html.unescape(m.group(1)) if m else None

    if suffix in (".geojson", ".json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        return (doc.get(HISTORY_ATTR) or None) if isinstance(doc, dict) else None

    if suffix in TABLE_SUFFIXES:
        sidecar = history_sidecar(path)
        if not sidecar.is_file():
            return None
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("sha256") != hash_zarr(path):
            return None
        return meta.get(HISTORY_ATTR) or None

    return None


@dataclass(frozen=True, eq=False)
class Input:
    """A file a step read: its name, its content hash, and the step that made it."""

    basename: str
    hash: str
    step: "Step | None"  # None: a file from outside the skills


@dataclass(frozen=True, eq=False)
class Step:
    """One skill run. Each distinct step is one object, shared by every step that read it."""

    n: int  # 1..N, its position in ``Provenance.steps``
    id: str
    skill: str
    version: str
    args: dict
    inputs: tuple[Input, ...]  # empty for a fetch
    commit: str | None = None
    repo: str | None = None
    dirty: bool = False

    @property
    def parents(self) -> tuple["Step", ...]:
        """The steps this one read, in input order, each once; outside files left out."""
        return tuple(dict.fromkeys(i.step for i in self.inputs if i.step is not None))


@dataclass(frozen=True, eq=False)
class Provenance:
    """A file's history: every distinct step once, each after every step it read."""

    steps: tuple[Step, ...]
    source: str | None = None  # weather_skills_source, when the file records one
    records: list = field(default_factory=list, repr=False)

    @property
    def final(self) -> Step:
        """The step that made the file."""
        return self.steps[-1]

    def sources(self) -> tuple[Step, ...]:
        """The steps that read no file (fetches)."""
        return tuple(step for step in self.steps if not step.inputs)

    def to_json(self) -> list:
        """The history as a flat list of step objects, whatever form it was stored in."""
        return json.loads(json.dumps(self.records))


def _provenance(raw, label: str, source: str | None = None) -> Provenance | None:
    chain = coerce_chain(raw, label)
    if chain is None:
        return None
    made, steps, records = {}, [], []
    for entry in flatten_history(chain):
        if not (isinstance(entry, dict) and isinstance(entry.get("skill"), str)):
            print(f"skipping a malformed step in the history of {label}", file=sys.stderr)
            continue
        value = entry.get("input")
        items = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
        inputs = tuple(
            Input(str(i.get("basename", "?")), str(i.get("hash", "")), made.get(i.get("node")))
            for i in items
            if isinstance(i, dict)
        )
        step = Step(
            n=len(steps) + 1,
            id=entry["id"],
            skill=entry["skill"],
            version=str(entry.get("version", "")),
            args=entry["args"] if isinstance(entry.get("args"), dict) else {},
            inputs=inputs,
            commit=entry.get("commit") if isinstance(entry.get("commit"), str) else None,
            repo=entry.get("repo") if isinstance(entry.get("repo"), str) else None,
            dirty=entry.get("dirty") is True,
        )
        made[step.id] = step
        steps.append(step)
        records.append(entry)
    return Provenance(tuple(steps), source, records) if steps else None


def read_provenances(path: Path) -> dict[str, Provenance]:
    """Every history recorded on ``path``, by label.

    The file's history is under ``""``. A PNG may also hold labelled histories
    (``weather_skills_history_<label>`` text chunks), each under its label.
    Reads a Zarr (folder or zip) and every file ``read_raw_history`` reads.
    """
    path = Path(path)
    raws, source = {}, None
    if path.is_dir() or path.suffix.lower() == ".zip":
        import xarray as xr

        store, group = zipped_zarr(path) if path.is_file() else (path, None)
        with xr.open_zarr(store, group=group, consolidated=False) as ds:
            raws[""] = ds.attrs.get(HISTORY_ATTR)
            source = ds.attrs.get(SOURCE_ATTR)
    elif path.suffix.lower() == ".png":
        from PIL import Image

        with Image.open(path) as img:
            for key, value in img.info.items():
                if key == HISTORY_ATTR:
                    raws[""] = value
                elif key.startswith(f"{HISTORY_ATTR}_"):
                    raws[key[len(HISTORY_ATTR) + 1 :]] = value
    else:
        raws[""] = read_raw_history(path)
    found = {}
    for label, raw in raws.items():
        prov = _provenance(raw, f"{path.name} {label}".strip(), source) if raw else None
        if prov is not None:
            found[label] = prov
    return found


def read_provenance(path: Path) -> Provenance | None:
    """The history recorded on ``path`` as distinct, numbered steps; None if it records none."""
    return read_provenances(path).get("")


def load_figure_history(path: Path) -> list | None:
    """Read history from a stamped output file, or None if absent."""
    raw = read_raw_history(path)
    return coerce_chain(raw, Path(path).name) if raw else None


def can_replace_output(path: Path) -> bool:
    """True when a skill may write over ``path``: nothing there, an empty folder,
    or an earlier skill output (it carries a ``weather_skills_history``).

    Anything else may be the user's own data and is left alone.
    """
    path = Path(path)
    if not path.exists():
        return True
    try:
        if path.is_dir():
            return not any(path.iterdir()) or bool(load_history(path))
        return read_raw_history(path) is not None
    except Exception:  # noqa: BLE001
        # Unreadable as its type (e.g. a .png that is not an image): not ours.
        return False
