from datasets import Dataset, DatasetDict, load_from_disk

from summarizer.data.prepare import prepare


def test_prepare_filters_invalid_examples_and_is_reproducible(tmp_path):
    split = Dataset.from_dict({"article": ["one", "  ", "two", "three"], "highlights": ["a", "b", "c", "d"]})
    raw = DatasetDict({name: split for name in ("train", "validation", "test")})
    raw_path = tmp_path / "raw"
    raw.save_to_disk(str(raw_path))
    cfg = {"raw_dir": str(raw_path), "prepared_dir": str(tmp_path / "prepared"), "seed": 42,
           "limits": {name: 2 for name in raw}}
    first = prepare(cfg)
    saved = load_from_disk(cfg["prepared_dir"])
    assert all(len(saved[name]) == 2 for name in raw)
    assert all(row["article"].strip() for row in saved["train"])
    assert first["train"]["article"] == split.filter(lambda row: bool(row["article"].strip())).shuffle(seed=42).select(range(2))["article"]
