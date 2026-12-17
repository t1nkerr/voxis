from __future__ import annotations

import pytest

from voxis import asr


@pytest.mark.parametrize(
    ("probes", "expected"),
    [
        # English-only speech stays English.
        ([("English", "So let's talk about technology."), ("English", "I think AI is hot.")], "English"),
        # Code-switched speech the model labels English but writes in Chinese characters is pinned to Chinese.
        (
            [("English", "Okay. So, what do you think?"), ("English", "人工智能有一天就是, um, I think 在某一些领域")],
            "Chinese",
        ),
        ([("Chinese", "我们下面聊一聊"), ("Chinese", "那个呃")], "Chinese"),
        # A stray Chinese word in English speech stays below the share and keeps English.
        ([("English", " ".join(["word"] * 40) + " 你好")], "English"),
        # Kanji in Japanese speech must not turn the file Chinese.
        ([("Japanese", "今日は天気がいいですね"), ("Japanese", "東京に行きます")], "Japanese"),
        ([("None", ""), ("English", "Hello there")], "English"),
        ([("None", ""), ("", "")], None),
        # Silent chunks come back with mlx-audio's fallback label English and no text; they must not outvote the
        # one chunk that spoke.
        ([("Japanese", "東京大学で研究しています"), ("English", ""), ("English", "  ")], "Japanese"),
        ([("English", ""), ("English", " ")], None),
    ],
)
def test_resolve_probe_language(probes: list[tuple[str, str]], expected: str | None) -> None:
    assert asr.resolve_probe_language(probes)[0] == expected


def test_resolve_probe_language_ignores_labels_the_model_does_not_support() -> None:
    probes = [("Klingon", "nuqneH"), ("Klingon", "Qapla'"), ("English", "hello there")]
    assert asr.resolve_probe_language(probes, supported=frozenset({"English", "Chinese"}))[0] == "English"
    assert asr.resolve_probe_language([("Klingon", "nuqneH")], supported=frozenset({"English"}))[0] is None


def test_resolve_probe_language_reports_chinese_share() -> None:
    _, share = asr.resolve_probe_language([("English", "hello world 你好")])
    assert share == pytest.approx(2 / 4)


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, []),
        (1, [0]),
        (8, list(range(8))),
        (9, [0, 1, 2, 3, 5, 6, 7, 8]),
        (390, [0, 56, 111, 167, 222, 278, 333, 389]),
    ],
)
def test_probe_indices_spread_over_the_whole_file(count: int, expected: list[int]) -> None:
    assert asr._probe_indices(count, 8) == expected


def test_probed_chinese_and_english_pin_as_cli_codes() -> None:
    assert asr.PROMPT_CODES == {"Chinese": "zh", "English": "en"}
