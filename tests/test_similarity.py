from loop_breaker.similarity import canonical, loose, normalise, numbers, preview, similarity


def test_canonical_is_order_insensitive_but_keeps_case():
    assert canonical({"b": "Hello World", "a": 1}) == canonical({"a": 1, "b": "Hello World"})
    assert canonical({"p": "src/Config.py"}) != canonical({"p": "src/config.py"})


def test_loose_text_ignores_case_spacing_and_punctuation_in_prose_only():
    assert loose(normalise({"q": "Hello,  World!"})) == loose(normalise({"q": "hello world"}))
    assert loose(normalise({"p": "src/Config.py"})) != loose(normalise({"p": "src/config.py"}))


def test_json_string_args_are_parsed():
    assert canonical('{"q": "x", "n": 2}') == canonical({"n": 2, "q": "x"})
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


def test_digit_runs_inside_strings_count_as_numbers():
    a = numbers(normalise({"url": "https://api.example.com/items?page=2&per_page=100"}))
    b = numbers(normalise({"url": "https://api.example.com/items?page=3&per_page=100"}))
    assert a != b
    assert numbers(normalise({"p": "007"})) == numbers(normalise({"p": "7"}))


def test_word_swaps_vs_word_forms():
    from loop_breaker.similarity import no_word_swapped, words

    def w(s):
        return words(loose(normalise({"q": s})))

    assert no_word_swapped(w("quarterly figures for acme corporation"), w("quarterly figure for acme corp"))
    assert no_word_swapped(w("weather in paris"), w("the weather in paris today"))
    assert no_word_swapped(w("wether in paris"), w("weather in paris"))
    assert not no_word_swapped(w("where country = 'FR'"), w("where country = 'DE'"))
    assert not no_word_swapped(w("lyon weather"), w("nice weather"))


def test_non_string_keys_do_not_collide_and_deep_values_count():
    assert canonical({1: "a", "1": "b"}) != canonical({1: "b", "1": "b"})
    deep_a, deep_b = "a", "b"
    for _ in range(30):
        deep_a, deep_b = {"k": deep_a}, {"k": deep_b}
    assert canonical(deep_a) != canonical(deep_b)


def test_bad_repr_and_huge_strings_are_safe():
    class Bad:
        def __repr__(self):
            raise RuntimeError("no")

    assert "Bad" in canonical(Bad())
    assert "Bad" in preview({"x": Bad()})
    big = canonical("x" * 3_000_000)
    assert len(big) < 10_000 and canonical("x" * 3_000_000 + "y") != big
