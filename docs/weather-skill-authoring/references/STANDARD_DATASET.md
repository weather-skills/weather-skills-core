# Standard dataset

A weather-skills Zarr is a [CF-compliant](https://cfconventions.org/)
store with a small, shared dimension vocabulary. Skill A can feed skill
B because both agree what `forecast` and `lat` mean.

Declare what an input must have with `type=Dataset(...)`. The decorator
opens the path, checks those dimensions, and passes the opened
`xarray.Dataset` to the skill (see [Open and write](#open-and-write)).

Units policy: [UNITS.md](UNITS.md). Flag names: [CONVENTIONS.md](CONVENTIONS.md).

## Dims are the vocabulary, types are nicknames

A **dimension** is one axis (`lat`, `time`, `member`). A **type** is a
named bundle of dimensions. These two declarations are the same check:

```python
Dataset("forecast")
Dataset("lat, lon, init_time, prediction_timedelta")
```

Prefer the type when the cube is one of the usual shapes. Spell dims
when you need a custom AND (`lat` + `member` but no time).

## Dimensions

| Name | Meaning |
| --- | --- |
| `lat` | Latitude (regular grid), ascending (south to north) |
| `lon` | Longitude (regular grid) |
| `time` | Valid time |
| `init_time` | Forecast initialization time |
| `prediction_timedelta` | Forecast lead time |
| `member` | Ensemble member |
| `vertical` | Vertical level (pressure, height, …) |
| `day_of_year` | Day of year |
| `point_id` | Station or point id |
| `x`, `y` | Irregular / projected grid axes |

Declare the **ontology** name. Incoming files often use a CF or GRIB
synonym; those still count (see [Names on disk](#names-on-disk)).

## Types

| Type (and aliases) | Required dimensions |
| --- | --- |
| `spatial`, `space` | `lat` + `lon` |
| `observations`, `obs`, `analysis`, `retrieval`, `field`, `data` | `lat` + `lon` + `time` |
| `forecast` | `lat` + `lon` + `init_time` + `prediction_timedelta` |
| `vertical_forecast` | forecast + `vertical` |
| `ensemble_forecast` | forecast + `member` |
| `point_obs`, `station` | `point_id` + `time` |
| `any` | any Zarr (skip the dim check) |

`any` still opens a Zarr. Opaque files and figures use `pathlib.Path`,
not `Dataset`.

## Names on disk

| Ontology | Also accepted |
| --- | --- |
| `lat` | `latitude` |
| `lon` | `longitude` |
| `prediction_timedelta` | `step`, `lead_time` |
| `member` | `number`, `realization` |
| `vertical` | `level`, `pressure`, `height`, `altitude`, `lev`, `isobaricInhPa` |
| `point_id` | `station_id` |
| `day_of_year` | `doy` |

Declare the ontology name, not every synonym. A file whose dim is
called `step` still satisfies `Dataset("forecast")`.

## Declaring `Dataset(...)`

| Form | Meaning | Example |
| --- | --- | --- |
| String type or dim | That type, or that one dim | `Dataset("spatial")`, `Dataset("time")` |
| Comma string | All of these (AND) | `Dataset("lat, lon")` |
| Tuple | All of these (AND) | `Dataset(("lat", "lon", "member"))` |
| List | Any one of these (OR) | `Dataset(["forecast", "ensemble_forecast"])` |
| `"any"` | Skip the dim check | `Dataset("any")` |

```python
from weather_skills_core import Dataset, weather_skill


@weather_skill(name="clip-region", version=_SKILL_VERSION)
@weather_skill.argument("-i", "--input", type=Dataset("spatial"), required=True)
def clip_region(ds, output, **kwargs):
    return ds
```

Outputs are not checked against a type: the decorator writes whatever
Dataset the skill returns.

## Provenance

The decorator records provenance for you. The only thing a skill sets is
`weather_skills_source`, and only fetchers set it:

```python
ds.attrs["weather_skills_source"] = "chirps"  # or "dynamical:<catalog-id>"
```

Plots turn this token into the short product name, so pick one that
title-cases cleanly.

Everything else is in `weather_skills_history`, a JSON list of entries.
Each entry is one skill run:

| Key | Meaning |
| --- | --- |
| `id` | The entry's id: the first 16 hex digits of the sha256 of its other keys as sorted JSON |
| `skill`, `version` | Which skill ran |
| `args` | Its CLI arguments, minus input and output paths |
| `input` | The Zarr(s) it read: `{basename, hash}`, a list of those, or `null` for a fetcher. An input a recorded run made also has `node`: that run's `id` |
| `commit`, `repo`, `dirty` | Git identity of the skill code, when known |

The list holds every run that led to the file, each once, oldest first;
the last entry made the file. A new history is the inputs' histories joined
(an entry reached through several inputs is kept once) plus the new entry.
Follow `node` to find each input's run: a fetch → clip → aggregate pipeline
is three entries, each pointing at the one before, and `difference A B`
points at the last entries of A's and B's histories.

A history whose entries have no `id` is in the nested form: each input
carries its own history under `history`, and a single input follows the
entry before it.

Figures (PNG, JPEG, GIF, HTML, PDF, SVG) and GeoJSON/JSON store the same
JSON in file metadata; CSV and Excel tables get a sidecar file. A PNG, JPEG,
GIF (every frame), PDF or SVG with a valid history also gets a small star
stamp in the corner.

### Reading history

Call `provenance.read_provenance(path)`. It reads either form and returns a
`Provenance`, or `None` when the file records no history.

```python
prov = read_provenance("out.zarr")
prov.final            # the step that made the file
prov.final.parents    # the steps it read
prov.steps            # every step once, oldest first
prov.sources()        # the fetch steps
```

| Object | Fields |
| --- | --- |
| `Provenance` | `steps`, `final`, `sources()`, `to_json()` (the flat list) |
| `Step` | `n` (1, 2, … in `steps` order), `skill`, `version`, `args`, `commit`, `repo`, `dirty`, `inputs`, `parents` |
| `Input` | `basename`, `hash`, `step` (the step that made the file; `None` for a file from outside the skills) |

## Open and write

The decorator does all Zarr I/O. Skills never call `open_zarr` or
`to_zarr` for their main input and output.

**On open**, a `Dataset` input may be a Zarr folder or a zip of one (the
store at the zip root or one folder down). Each is checked against its declared dims,
GRIB-style unit strings are normalized, `step` is cast to
`timedelta64[ns]`, lat/lon are snapped (below), and pint units are
attached from each variable's `units` attr.

**On write**, a returned Dataset is converted back to plain unit
strings and then:

- `step` is cast to `timedelta64[ns]`;
- lat/lon coords are rounded to 5 decimals and stored as `float32`, so
  grids that agree to ~1 m line up exactly when two datasets are joined;
- precipitation amounts get the amount CF `standard_name`;
- data-variable attrs the skill dropped are copied back from the first
  input (matching variable names), and global attrs are inherited from it;
- provenance is stamped, encodings are cleared, and the store is written
  with `consolidated=True`. An existing path is replaced only if it is
  an empty folder or an earlier skill output; anything else exits 2
  before the skill runs.

What the skill still owns: CF-compliant names and attrs on anything it
creates, NaN for missing values, value conversions (`to_standard_units`),
and, in fetchers, native cell geometry (`data_interval` or CF
`{dim}_bounds`; see [UNITS.md](UNITS.md#native-spacing-vs-aggregation)).
