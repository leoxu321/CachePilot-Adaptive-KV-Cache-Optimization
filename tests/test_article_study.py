from pathlib import Path

import pytest


def test_article_boundaries_preserve_subsections(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from article_study import article_spans
    rows = ["", " = Alpha = \n", "", "one", " = = History = = \n", "two", " = Beta = \n", "three"]
    joined = "\n\n".join(rows)
    result = [(idx, title, joined[start:end]) for idx, start, end, title in article_spans(rows)]
    assert result == [(1, "Alpha", "\n\n".join(rows[1:6])), (6, "Beta", "\n\n".join(rows[6:]))]


def test_article_sampling_excludes_entire_intersecting_article(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import article_study as study
    monkeypatch.setattr(study, "COUNT", 2)
    monkeypatch.setattr(study, "TARGETS", 8)
    monkeypatch.setattr(study, "PREFIX_LENGTH", 9)
    rows = [" = A = ", "123456789", " = B = ", "123456789", " = C = ", "abcdefghi"]

    class Characters:
        def __call__(self, text, **kwargs):
            return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def encode(self, text, **kwargs):
            return list(map(ord, text))

    pairs, sampling = study.passages(rows, Characters())
    assert sampling["eligible_articles"] == 2
    assert {meta["title"] for meta, _ in pairs} == {"B", "C"}
    assert all(len(ids) == 9 for _, ids in pairs)
    assert (pairs, sampling) == study.passages(rows, Characters())


def test_duplicate_article_cannot_count_twice(monkeypatch):
    import json
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from article_study import losses
    data = json.loads((root / "examples/rtx3060ti-articles/fp16.json").read_text(encoding="utf-8"))
    data["passages"][-1] = data["passages"][0]
    with pytest.raises(ValueError, match="Repeated article"):
        losses(data, "fp16")
