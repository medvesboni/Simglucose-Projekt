"""Checks the day-based split: every day in exactly one split, every patient in every split."""
from DL.data_pipeline.loading import assign_splits


def make_day_ids(patients: int, days: int) -> list[str]:
    return [f"adult#{p:03d}|{1000 + d}" for p in range(patients) for d in range(days)]


def test_every_day_gets_exactly_one_split():
    day_ids = make_day_ids(patients=3, days=20)
    split_of_day = assign_splits(day_ids)
    assert set(split_of_day) == set(day_ids)
    assert set(split_of_day.values()) == {"train", "val", "test"}


def test_each_patient_is_in_every_split():
    split_of_day = assign_splits(make_day_ids(patients=3, days=20))
    for patient in range(3):
        prefix = f"adult#{patient:03d}|"
        splits = {split for day_id, split in split_of_day.items() if day_id.startswith(prefix)}
        assert splits == {"train", "val", "test"}


def test_split_is_reproducible():
    day_ids = make_day_ids(patients=2, days=10)
    assert assign_splits(day_ids, seed=0) == assign_splits(day_ids, seed=0)
