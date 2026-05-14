from speech_understanding.config import get_settings
from speech_understanding.storage import ResultStore, TranscriptRecord


def test_add_and_get():
    store = ResultStore(get_settings().store_path)
    record = TranscriptRecord(
        source="unit",
        duration=1.5,
        text="hello world",
        segments=[{"start": 0.0, "end": 1.5, "text": "hello world"}],
    )
    store.add(record)
    fetched = store.get(record.id)
    assert fetched is not None
    assert fetched.text == "hello world"
    assert fetched.duration == 1.5


def test_list_order_recent_first():
    store = ResultStore(get_settings().store_path)
    ids = []
    for i in range(3):
        record = TranscriptRecord(source=f"r{i}", text=f"text {i}", duration=float(i))
        store.add(record)
        ids.append(record.id)
    listed = store.list(limit=10)
    assert listed[0].source == "r2"
    assert listed[-1].source == "r0"


def test_export_jsonl(tmp_path):
    store = ResultStore(get_settings().store_path)
    store.add(TranscriptRecord(text="alpha"))
    store.add(TranscriptRecord(text="beta"))
    out = tmp_path / "dump.jsonl"
    count = store.export_jsonl(out)
    assert count == 2
    assert out.exists()
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
