from loop_breaker.similarity import canonical, loose, normalise, numbers, preview, similarity


def test_canonical_is_order_and_case_insensitive():
    assert canonical({"b": "Hello  World", "a": 1}) == canonical({"a": 1, "b": "hello world"})


def test_json_string_args_are_parsed():
    assert canonical('{"q": "X", "n": 2}') == canonical({"n": 2, "q": "x"})
    assert canonical("{not json}") == '"{not json}"'


def test_floats_are_rounded_and_nan_is_safe():
    assert canonical({"x": 0.1 + 0.2}) == canonical({"x": 0.3})
    assert canonical({"x": float("nan")}) == '{"x":"nan"}'


def test_ignore_keys():
    assert canonical({"a": 1, "ts": 5}, ["ts"]) == canonical({"a": 1})


def test_memory_addresses_are_stripped_from_reprs():
    class T:
        pass

    assert canonical(T()) == canonical(T())


def test_similarity_bounds():
    assert similarity("abc", "abc") == 1.0
    assert similarity('{"q":"weather in paris"}', '{"q":"flights to lyon"}') < 0.3
    a, b = canonical({"q": "weather in paris france"}), canonical({"q": "weather in paris, france"})
    assert 0.5 < similarity(a, b) < 1.0  # exact text differs...
    assert loose(normalise({"q": "weather in paris france"})) == loose(normalise({"q": "Weather in Paris, France?"}))


def test_numbers_signature_tracks_numbers_by_path():
    assert numbers(normalise({"page": 1, "q": "x"})) != numbers(normalise({"page": 2, "q": "x"}))
    assert numbers(normalise({"q": "x"})) == numbers(normalise({"q": "y"}))
    assert numbers(normalise({"flag": True})) != numbers(normalise({"flag": False}))


def test_preview_truncates_and_flattens():
    assert preview("a\n\nb") == "a b"
    assert preview("x" * 200, 20).endswith("...") and len(preview("x" * 200, 20)) == 20
    assert preview({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'
