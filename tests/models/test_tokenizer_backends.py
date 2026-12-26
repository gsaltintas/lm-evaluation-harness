import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from lm_eval.models.huggingface import (
    HFLM,
    TekkenHFWrapper,
    TikTokenHFWrapper,
    TokenMonsterHFWrapper,
    _NonHFTokenizerWrapper,
)


class _MergeAcrossBoundaryTokenizer:
    """Stub tokenizer simulating non-prefix-stable merging across word boundaries."""

    vocab_size = 1000

    def tokenize(self, text: str) -> list[int]:
        if text == "This is":
            return [10]
        if text == " a test.":
            return [20, 21]
        # Merged context+continuation drops the context token prefix
        return [99, 21]

    def decode(self, tokens: list[int]) -> str:
        mapping = {10: "This is", 20: " a", 21: " test.", 99: "This is a"}
        return "".join(mapping[t] for t in tokens)


class _DummyHFLM(HFLM):
    """Lightweight HFLM harness avoiding heavyweight model downloads."""

    def __init__(self, wrapper: _NonHFTokenizerWrapper, add_bos_token=None):
        self._rank = 0
        self._world_size = 1
        self._device = None
        self.backend = "causal"
        self.tokenizer = wrapper
        self.add_bos_token = add_bos_token
        self.custom_prefix_token_id = None
        self.tokenizer_prefix_stable = getattr(wrapper, "is_prefix_stable", True)
        self._model = SimpleNamespace(config=SimpleNamespace(vocab_size=len(wrapper)))

    @property
    def eot_token_id(self) -> int:
        return self.tokenizer.eos_token_id or 0


def test_encode_pair_non_prefix_stable_roundtrip_and_trailing_space_shift(monkeypatch):
    fake_tm = MagicMock()
    fake_tm.load.return_value = _MergeAcrossBoundaryTokenizer()
    monkeypatch.setitem(sys.modules, "tokenmonster", fake_tm)

    wrapper = TokenMonsterHFWrapper("englishcode-32000-consistent-v1")
    lm = _DummyHFLM(wrapper)
    assert lm.tokenizer_prefix_stable is False
    assert lm.tokenizer_name == "englishcode-32000-consistent-v1"

    context_enc, continuation_enc = lm._encode_pair("This is ", "a test.")
    assert context_enc == [10]
    assert continuation_enc == [20, 21]
    assert wrapper.decode(context_enc + continuation_enc) == "This is a test."


def test_encode_pair_prefix_stable_uses_joint_slice():
    wrapper = TikTokenHFWrapper("cl100k_base")
    lm = _DummyHFLM(wrapper)
    assert lm.tokenizer_prefix_stable is True
    assert lm.tokenizer_name == "cl100k_base"

    context_enc, continuation_enc = lm._encode_pair("Hello ", "world")
    assert wrapper.decode(context_enc + continuation_enc) == "Hello world"
    assert continuation_enc == wrapper.encode(" world")


def test_tiktoken_wrapper_encoding_and_model_fallback():
    by_name = TikTokenHFWrapper("cl100k_base")
    assert by_name.tokenizer_name == "cl100k_base"
    assert by_name.decode(by_name.encode("hello")) == "hello"

    by_model = TikTokenHFWrapper("gpt-4o")
    assert by_model.tokenizer_name == "gpt-4o"
    assert len(by_model) > 0


def test_non_hf_wrapper_attributes_batch_special_tokens_and_chat_template():
    seen_flags: list[bool] = []

    class _SpyWrapper(_NonHFTokenizerWrapper):
        name_or_path = "org/custom-tok"

        def __len__(self) -> int:
            return 100

        def encode(self, string: str, add_special_tokens: bool = False, **kwargs):
            seen_flags.append(add_special_tokens)
            return list(range(1, len(string) + 1))

        def decode(self, tokens, skip_special_tokens: bool = True, **kwargs):
            return "ok"

    wrapper = _SpyWrapper()
    assert wrapper.tokenizer_name == "org__custom-tok"
    rendered = wrapper.apply_chat_template(
        [{"role": "user", "content": "hi"}], tokenize=False
    )
    assert "user: hi" in rendered
    assert "assistant:" in rendered

    batch = wrapper(["abc", "de"], add_special_tokens=True, return_tensors=None)
    assert seen_flags == [True, True]
    assert batch["input_ids"] == [[1, 2, 3], [0, 1, 2]]


def test_tekken_wrapper_respects_model_and_encodes_without_eos(monkeypatch):
    raw_tok = MagicMock()
    raw_tok.n_words = 131072
    raw_tok.bos_id = 1
    raw_tok.eos_id = 2
    raw_tok.encode.return_value = [1, 42]
    instruct = SimpleNamespace(tokenizer=raw_tok)
    mistral_tok = SimpleNamespace(instruct_tokenizer=instruct)

    mock_mistral_cls = MagicMock()
    mock_mistral_cls.from_hf_hub.return_value = mistral_tok
    mock_mistral_mod = SimpleNamespace(MistralTokenizer=mock_mistral_cls)
    monkeypatch.setitem(
        sys.modules, "mistral_common.tokens.tokenizers.mistral", mock_mistral_mod
    )

    wrapper = TekkenHFWrapper("mistralai/Mistral-Small-24B-Instruct-2501")
    mock_mistral_cls.from_hf_hub.assert_called_once_with(
        "mistralai/Mistral-Small-24B-Instruct-2501"
    )
    assert wrapper.tokenizer_name == "mistralai__Mistral-Small-24B-Instruct-2501"

    tokens = wrapper.encode("Hello", add_special_tokens=True)
    raw_tok.encode.assert_called_once_with("Hello", bos=True, eos=False)
    assert tokens == [1, 42]
