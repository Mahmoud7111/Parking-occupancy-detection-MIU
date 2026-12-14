"""Tests for the subset selection in src/data.py.

These use synthetic label dictionaries, so they need neither the dataset nor
FiftyOne, OpenCV or a database. That is the point: CI can run them in seconds.
"""

import json
from collections import Counter
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from src import data

LOTS = ("pucpr", "ufpr04", "ufpr05")
WEATHERS = ("sunny", "cloudy", "rainy")


def day(n: int) -> str:
    """n-th day from 2013-01-01, as an ISO date string."""
    return (date(2013, 1, 1) + timedelta(days=n)).isoformat()


def make_sample(lot: str, weather: str, when: str, index: int) -> dict:
    return {
        "filepath": f"data/data_0/{lot}_{weather}_{when}_{index:03d}.jpg",
        "source": lot,
        "weather": {"label": weather},
        "date": {"$date": f"{when}T12:00:00Z"},
        "parking_spaces": {"polylines": [{"occupancy_status": "occupied"}] * 2},
    }


def make_dataset(per_day=1, days=5, lots=LOTS, weathers=WEATHERS) -> list[dict]:
    """Synthetic samples: distinct dates per weather, spread over every day."""
    samples = []
    for lot in lots:
        for w_index, weather in enumerate(weathers):
            for d in range(days):
                for _ in range(per_day):
                    when = day(w_index * days * 2 + d)
                    samples.append(make_sample(lot, weather, when, len(samples)))
    return samples


def test_weather_and_date_helpers_fall_back():
    assert data.weather_of({}) == "unknown"
    assert data.weather_of({"weather": {"label": "rainy"}}) == "rainy"
    assert data.date_of({"date": {"$date": "2013-01-02T10:00:00Z"}}) == "2013-01-02"
    assert data.date_of({}) == ""


def test_select_subset_takes_the_requested_number_per_lot():
    chosen = data.select_subset(make_dataset(per_day=10, days=5), per_lot=100)
    assert Counter(s["source"] for s in chosen) == {lot: 100 for lot in LOTS}
    assert len(chosen) == 300


def test_select_subset_covers_every_lot_and_weather():
    chosen = data.select_subset(make_dataset(per_day=5, days=5), per_lot=60)
    assert {s["source"] for s in chosen} == set(LOTS)
    assert {data.weather_of(s) for s in chosen} == set(WEATHERS)


def test_select_subset_spreads_over_days_instead_of_taking_the_first_rows():
    """One image per day per weather: 100 picks must land on 100 different days."""
    chosen = data.select_subset(make_dataset(per_day=1, days=200), per_lot=100)
    assert len({data.date_of(s) for s in chosen}) == 100


def test_select_subset_is_deterministic():
    samples = make_dataset(per_day=3, days=5)
    first = [s["filepath"] for s in data.select_subset(samples, per_lot=40)]
    second = [s["filepath"] for s in data.select_subset(samples, per_lot=40)]
    assert first == second


def test_scarce_weather_is_used_up_not_padded():
    samples = make_dataset(per_day=1, days=10, lots=("pucpr",), weathers=("sunny",))
    samples += [make_sample("pucpr", "rainy", day(100 + i), 1000 + i) for i in range(6)]

    chosen = data.select_subset(samples, per_lot=100)
    rainy = [s for s in chosen if data.weather_of(s) == "rainy"]
    assert len(rainy) == 6, "every available rainy image should be taken"
    assert len(chosen) == 16, "should not invent images that do not exist"


def test_select_subset_returns_everything_when_the_lot_is_small():
    samples = make_dataset(per_day=1, days=3, lots=("pucpr",), weathers=("sunny",))
    assert len(data.select_subset(samples, per_lot=500)) == 3


def make_frame(lot: str, weather: str, when: str, index: int, spots: int = 25):
    return SimpleNamespace(
        filepath=f"data/data_0/{lot}_{weather}_{when}_{index:03d}.jpg",
        source=lot,
        weather=SimpleNamespace(label=weather),
        date=date.fromisoformat(when),
        parking_spaces=SimpleNamespace(
            polylines=[
                SimpleNamespace(
                    points=[[[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]],
                    occupancy_status="not occupied",
                )
                for _ in range(spots)
            ]
        ),
    )


def make_frames(per_day=1, days=5, lots=LOTS, weathers=WEATHERS, spots=25):
    """Synthetic FiftyOne-style samples with ``spots`` trainable polygons each."""
    frames = []
    for lot in lots:
        for w_index, weather in enumerate(weathers):
            for d in range(days):
                for _ in range(per_day):
                    when = day(w_index * days * 2 + d)
                    frames.append(make_frame(lot, weather, when, len(frames), spots))
    return frames


def test_trainable_spots_ignores_unknown_and_empty_rings():
    ring = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
    sample = SimpleNamespace(
        parking_spaces=SimpleNamespace(
            polylines=[
                SimpleNamespace(points=[ring], occupancy_status="occupied"),
                SimpleNamespace(points=[[]], occupancy_status="not occupied"),
                SimpleNamespace(points=[ring], occupancy_status="unknown"),
                SimpleNamespace(points=[], occupancy_status="occupied"),
            ]
        )
    )

    assert data.trainable_spots(sample) == 1
    assert data.trainable_spots(SimpleNamespace()) == 0


def test_select_frames_takes_the_requested_number_per_lot():
    frames = data.select_frames(make_frames(per_day=10, days=5), per_lot=100)
    assert Counter(frame.source for frame in frames) == {lot: 100 for lot in LOTS}


def test_select_frames_skips_frames_below_the_spot_threshold():
    thin = make_frames(per_day=1, days=5, spots=24)
    assert data.select_frames(thin, per_lot=100, min_spots=25) == []

    full = make_frames(per_day=1, days=5, spots=25)
    assert len(data.select_frames(full, per_lot=100, min_spots=25)) == 45


def test_select_frames_spreads_over_days_instead_of_taking_the_first_rows():
    frames = data.select_frames(make_frames(per_day=1, days=200), per_lot=100)
    assert len({frame.date for frame in frames}) == 100


def test_select_frames_is_deterministic():
    frames = make_frames(per_day=3, days=5)
    first = [frame.filepath for frame in data.select_frames(frames, per_lot=40)]
    second = [frame.filepath for frame in data.select_frames(frames, per_lot=40)]
    assert first == second


def test_save_manifest_records_every_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "MANIFEST", tmp_path / "subset.json")
    chosen = data.select_subset(make_dataset(per_day=2, days=4), per_lot=10)

    payload = json.loads(data.save_manifest(chosen, per_lot=10).read_text(encoding="utf-8"))

    assert payload["repo_id"] == data.REPO_ID
    assert payload["per_lot"] == 10
    assert len(payload["images"]) == len(chosen)
    assert set(payload["images"][0]) == {"filepath", "source", "weather", "date", "spots"}


def test_quotas_never_exceed_availability():
    available = {"sunny": 10, "cloudy": 2, "rainy": 0}
    quota = data._quotas(available, per_lot=100)
    assert quota == {"sunny": 10, "cloudy": 2, "rainy": 0}
    assert sum(quota.values()) <= 100


def _sample_with(polylines):
    return SimpleNamespace(parking_spaces=SimpleNamespace(polylines=polylines))


def _polyline(points, status):
    return SimpleNamespace(points=[points], occupancy_status=status)


def test_spot_polygons_scales_normalised_points_to_pixels():
    sample = _sample_with(
        [_polyline([[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]], "occupied")]
    )

    assert data.spot_polygons(sample, 1280, 720) == [
        ([(0, 0), (640, 0), (640, 360), (0, 360)], "occupied")
    ]


def test_spot_polygons_rounds_and_keeps_the_status():
    sample = _sample_with([_polyline([[0.3333, 0.6667]], "unknown")])

    assert data.spot_polygons(sample, 100, 100) == [([(33, 67)], "unknown")]


def test_spot_polygons_skips_polylines_without_points():
    sample = _sample_with(
        [
            SimpleNamespace(points=[], occupancy_status="occupied"),
            SimpleNamespace(points=[[]], occupancy_status="occupied"),
            _polyline([[0.5, 0.5]], "not occupied"),
        ]
    )

    assert data.spot_polygons(sample, 10, 10) == [([(5, 5)], "not occupied")]


def test_spot_polygons_tolerates_a_sample_without_spaces():
    assert data.spot_polygons(SimpleNamespace(), 1280, 720) == []
    assert data.spot_polygons(SimpleNamespace(parking_spaces=None), 1280, 720) == []


def test_polygon_pixels_scales_and_rounds_one_ring():
    polyline = SimpleNamespace(points=[[[0.5, 0.5], [1.0, 0.25], [0.3333, 0.6667]]])

    assert data.polygon_pixels(polyline, 100, 100) == [(50, 50), (100, 25), (33, 67)]


def test_polygon_pixels_returns_none_for_an_empty_ring():
    assert data.polygon_pixels(SimpleNamespace(points=[]), 10, 10) is None
    assert data.polygon_pixels(SimpleNamespace(points=[[]]), 10, 10) is None
    assert data.polygon_pixels(SimpleNamespace(), 10, 10) is None


def make_crops(lots=LOTS, days=6, images_per_day=2, spots=3) -> pd.DataFrame:
    """Synthetic crop table: one row per spot, `images_per_day` frames a day."""
    rows = []
    for lot in lots:
        for d in range(days):
            for image in range(images_per_day):
                image_id = f"{lot}_{d}_{image}"
                for spot in range(spots):
                    rows.append(
                        {
                            "crop_path": f"data/crops/{image_id}_s{spot + 1}.png",
                            "lot": lot,
                            "date": day(d),
                            "weather": "sunny",
                            "label": (d + spot) % 2,
                            "image_id": image_id,
                            "spot_id": spot + 1,
                        }
                    )
    return pd.DataFrame(rows)


def image_keys(frame) -> set:
    """(lot, image_id) pairs, the unit that must never cross the split."""
    return set(zip(frame["lot"], frame["image_id"]))


def test_get_split_selects_by_lot_and_keeps_every_row():
    df = make_crops()

    train, test = data.get_split(df, "pucpr", "ufpr04")

    assert set(train["lot"]) == {"pucpr"}
    assert set(test["lot"]) == {"ufpr04"}
    assert len(train) + len(test) == len(df[df["lot"].isin(["pucpr", "ufpr04"])])


def test_get_split_never_shares_an_image_between_sides():
    df = make_crops()

    for name in data.RUNS:
        train, test = data.get_run(df, name)
        assert image_keys(train).isdisjoint(image_keys(test)), name


def test_runs_match_the_readme_presets():
    assert data.RUNS["R1"] == {"train_lots": ["pucpr"], "test_lots": ["ufpr04"]}
    assert data.RUNS["R2"] == {"train_lots": ["pucpr"], "test_lots": ["ufpr05"]}
    assert data.RUNS["R3"] == {"train_lots": ["ufpr04"], "test_lots": ["pucpr"]}
    assert data.RUNS["R4"] == {"train_lots": ["ufpr05"], "test_lots": ["pucpr"]}
    assert data.RUNS["R5"] == {"lot": "pucpr", "train_fraction": 0.7}


def test_get_split_r5_splits_by_whole_days_in_date_order():
    df = make_crops(days=10)

    train, test = data.get_split(df, lot="pucpr", train_fraction=0.7)

    assert train["date"].nunique() == 7
    assert test["date"].nunique() == 3
    assert train["date"].max() < test["date"].min()
    whole = df.loc[df["lot"] == "pucpr", "date"]
    assert set(train["date"]) | set(test["date"]) == set(whole)


def test_get_split_r5_keeps_the_lot_and_is_deterministic():
    df = make_crops()

    first = data.get_split(df, lot="pucpr")
    second = data.get_split(df, lot="pucpr")

    assert set(first[0]["lot"]) == {"pucpr"}
    assert set(first[1]["lot"]) == {"pucpr"}
    assert len(first[0]) + len(first[1]) == len(df[df["lot"] == "pucpr"])
    assert first[0].equals(second[0])
    assert first[1].equals(second[1])


def test_get_run_r5_matches_the_explicit_call():
    df = make_crops()

    preset = data.get_run(df, "R5")
    explicit = data.get_split(df, lot="pucpr", train_fraction=0.7)

    assert preset[0].equals(explicit[0])
    assert preset[1].equals(explicit[1])


def test_get_split_rejects_overlapping_or_unknown_lots():
    df = make_crops()

    with pytest.raises(ValueError, match="overlap"):
        data.get_split(df, ["pucpr"], ["pucpr"])
    with pytest.raises(ValueError, match="unknown lot"):
        data.get_split(df, ["pucpr"], ["ufpr99"])


def test_get_split_rejects_missing_columns():
    df = make_crops().drop(columns=["image_id"])

    with pytest.raises(ValueError, match="image_id"):
        data.get_split(df, ["pucpr"], ["ufpr04"])


def test_get_split_requires_exactly_one_mode():
    df = make_crops()

    with pytest.raises(ValueError, match="either"):
        data.get_split(df)
    with pytest.raises(ValueError, match="either"):
        data.get_split(df, ["pucpr"], ["ufpr04"], lot="pucpr")


def test_get_split_rejects_a_bad_train_fraction():
    df = make_crops()

    for fraction in (0, 1, 1.5, -0.1):
        with pytest.raises(ValueError, match="train_fraction"):
            data.get_split(df, lot="pucpr", train_fraction=fraction)


def test_get_split_needs_two_dates_for_a_by_day_split():
    df = make_crops(days=1)

    with pytest.raises(ValueError, match="two dates"):
        data.get_split(df, lot="pucpr")


def test_get_run_rejects_an_unknown_name():
    with pytest.raises(KeyError, match="R6"):
        data.get_run(make_crops(), "R6")
