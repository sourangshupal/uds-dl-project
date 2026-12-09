def valid_record(record: dict) -> bool:
    """Return whether an example has usable article and summary text."""
    return all(isinstance(record.get(key), str) and record[key].strip() for key in ("article", "highlights"))
