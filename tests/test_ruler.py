from gatekv.data.ruler import RulerExample, build_eval_text


def _make_example(context="ctx", question="Q?", answer_prefix="A:", answer=None):
    answer = answer or ["42"]
    prompt = f"{context}\n\n{question}\n\n{answer_prefix}"
    return RulerExample(
        example_id="ruler-test-0",
        task="niah_single_1",
        context=context,
        question=question,
        answer_prefix=answer_prefix,
        answer=answer,
        prompt=prompt,
        num_tokens=10,
    )


def test_build_eval_text_appends_first_answer():
    ex = _make_example(answer=["42", "forty-two"])
    full_text, start, end = build_eval_text(ex)
    assert full_text == f"{ex.prompt} 42"
    assert full_text[start:end] == "42"


def test_build_eval_text_answer_span_is_after_prompt():
    ex = _make_example()
    full_text, start, end = build_eval_text(ex)
    assert start == len(ex.prompt) + 1
    assert full_text.startswith(ex.prompt)
