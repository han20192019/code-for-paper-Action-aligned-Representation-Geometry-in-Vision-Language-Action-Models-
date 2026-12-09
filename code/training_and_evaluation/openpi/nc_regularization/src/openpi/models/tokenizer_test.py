# ruff: noqa: SLF001

import numpy as np

from openpi.models import tokenizer as _tokenizer


def test_tokenize():
    tokenizer = _tokenizer.PaligemmaTokenizer(max_len=10)
    tokens, masks = tokenizer.tokenize("Hello, world!")

    assert tokens.shape == (10,)
    assert masks.shape == (10,)


def test_fast_tokenizer():
    prompt = "Hello, world!"
    state = np.random.rand(5).astype(np.float32)
    action = np.random.rand(3, 2).astype(np.float32)
    tokenizer = _tokenizer.FASTTokenizer(max_len=256)
    tokens, token_masks, ar_masks, loss_masks = tokenizer.tokenize(prompt, state, action)

    assert tokens.shape == (256,)
    assert token_masks.shape == (256,)
    assert ar_masks.shape == (256,)
    assert loss_masks.shape == (256,)

    act = tokenizer.extract_actions(tokens, 3, 2)
    assert act.shape == (3, 2)


def test_fast_tokenizer_returns_aligned_action_token_metadata():
    class FakePaligemmaTokenizer:
        def encode(self, text, *, add_bos=False, add_eos=False):
            if text.startswith("Task: "):
                return [2, 3] if add_bos else [3]
            if text == "Action: ":
                return [4]
            if text == "|":
                return [5, 1] if add_eos else [5]
            raise AssertionError(f"Unexpected text: {text!r}")

        def vocab_size(self):
            return 1_000

    class FakeFASTProcessor:
        def __call__(self, actions):
            assert actions.shape == (1, 2, 1)
            return np.asarray([[3, 7]], dtype=np.int32)

    tokenizer = object.__new__(_tokenizer.FASTTokenizer)
    tokenizer._max_len = 10
    tokenizer._paligemma_tokenizer = FakePaligemmaTokenizer()
    tokenizer._fast_tokenizer = FakeFASTProcessor()
    tokenizer._fast_skip_tokens = 128

    outputs = tokenizer.tokenize(
        "move",
        np.asarray([0.0], dtype=np.float32),
        np.asarray([[0.1], [0.2]], dtype=np.float32),
        return_action_tokens=True,
    )
    tokens, token_mask, ar_mask, loss_mask, action_token_ids, action_token_mask = outputs

    np.testing.assert_array_equal(tokens, [2, 3, 4, 868, 864, 5, 1, 0, 0, 0])
    np.testing.assert_array_equal(action_token_ids, [-1, -1, -1, 3, 7, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(
        action_token_mask, [False, False, False, True, True, False, False, False, False, False]
    )
    np.testing.assert_array_equal(token_mask, [True, True, True, True, True, True, True, False, False, False])
    np.testing.assert_array_equal(ar_mask, [0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(loss_mask, [False, False, True, True, True, True, True, False, False, False])
