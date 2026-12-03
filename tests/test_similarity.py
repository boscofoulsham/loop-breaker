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


def test_long_strings_keep_a_hash_that_masking_leaves_alone():
    # review5 Low 3: the hash used to be lowercase hex, which mask_volatile
    # masks as an id, so only the head and the length were compared.
    from loop_breaker.similarity import mask_digits, mask_times, mask_volatile, normalise_result

    a, b = canonical("x" * 9000 + "a"), canonical("x" * 9000 + "b")
    assert a != b and mask_volatile(a) != mask_volatile(b) and mask_times(a) != mask_times(b)
    # answers: whole text compared after masking, digits blind in mask_digits
    log = lambda took, n: "PASSED\n" * 2000 + f"{n} failed in {took}"  # noqa: E731
    r = lambda text: mask_volatile(canonical(normalise_result(text)))  # noqa: E731
    assert r(log("0.43s", 1)) == r(log("0.47s", 1))
    assert r(log("0.43s", 1)) != r(log("0.43s", 2))
    assert mask_digits(r(log("0.43s", 1))) == mask_digits(r(log("0.43s", 2)))
    assert mask_digits(r(log("0.43s", 1) + " ok")) != mask_digits(r(log("0.43s", 1) + " no"))


def test_mask_times_reads_a_unix_time_only_from_its_context():
    # review5 Low 1: 10- and 13-digit numbers starting with 1 are also ISBN-10s,
    # book ASINs and Date.now()-style ids. Only a time-like key or word makes
    # one a time in arguments.
    from loop_breaker.similarity import mask_times

    for text in ('{"at":1764755000}', '{"created_at":"1764755000"}', '{"startTime":1764755000123}',
                 '{"thread_ts":"1764755000"}', '{"q":"since 1764755000"}', "log --until=1764755000"):
        assert "<time>" in mask_times(text), text
    for text in ('{"isbn":"1491950358"}', '{"asin":"1617295857"}', '{"id":1764755000123}',
                 '{"q":"isbn 1491950358"}', '{"phone":"1415555012"}'):
        assert mask_times(text) == text, text


# ------------------------------------------------------ round 3: masking, sleeps


def test_mask_volatile_hides_times_durations_and_ids_but_not_plain_numbers():
    from loop_breaker.similarity import mask_digits, mask_volatile

    a = "[2026-12-01T10:03:07Z] 1 failed, 11 passed in 0.43s (req_00a7f3b2, 3f2b1c9e-1d2a-4b5c-8d9e-0a1b2c3d4e5f)"
    b = "[2026-12-01T10:04:51Z] 1 failed, 11 passed in 0.47s (req_00b8a1c4, 7a2b1c9e-1d2a-4b5c-8d9e-0a1b2c3d4e5f)"
    assert mask_volatile(a) == mask_volatile(b)
    assert "1 failed, 11 passed" in mask_volatile(a)
    # a progress count is real progress: plain numbers stay
    assert mask_volatile('{"completed": 5}') != mask_volatile('{"completed": 6}')
    assert mask_volatile("sent <1eef@mail>") == mask_volatile("sent <2ffa@mail>")
    assert mask_volatile("at 1764583387") == mask_volatile("at 1764583399")
    # mask_digits is the extra step the exact-repeat cap uses
    assert mask_digits("issue #812") == mask_digits("issue #813") == "issue ##"


def test_shell_sleep_is_found_only_in_commands():
    from loop_breaker.similarity import has_shell_sleep

    assert has_shell_sleep(normalise({"command": "sleep 30 && gh run view 9921", "description": "Check CI"}))
    assert has_shell_sleep(normalise({"command": ["bash", "-lc", "sleep 10; kubectl get pods"]}))  # Codex argv
    assert has_shell_sleep(normalise({"code": "import time; time.sleep(5); print(status())"}))
    assert has_shell_sleep(normalise("Start-Sleep -Seconds 5; Get-Job"))
    assert has_shell_sleep(normalise({"cmd": "timeout /t 5 && dir"}))
    # writing code that sleeps is not a wait
    assert not has_shell_sleep(normalise({"path": "worker.py", "content": "time.sleep(1)\n"}))
    assert not has_shell_sleep(normalise({"file_path": "a.js", "new_string": "setTimeout(f, 10)"}))
    # words that merely contain "sleep"
    assert not has_shell_sleep(normalise({"command": "grep -r sleepy src"}))
    assert not has_shell_sleep(normalise({"command": "pytest -k test_sleep_mode"}))
