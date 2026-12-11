from types import SimpleNamespace
import pytest
import torch
from transformers import BatchEncoding
from summarizer.inference import predictor

class Tokenizer:
    def encode(self, text, **kwargs):
        return [99] if text == 'summarize: ' else list(range(1, int(text) + 1))
    def num_special_tokens_to_add(self, pair=False): return 1
    def prepare_for_model(self, ids, **kwargs):
        return BatchEncoding({'input_ids': torch.tensor(ids + [0])})
    def decode(self, ids, **kwargs): return 'summary'

class Model:
    config = SimpleNamespace(model_type='t5')
    def __init__(self): self.inputs = []; self.kwargs = []
    def to(self, device): return self
    def eval(self): return self
    def generate(self, input_ids, **kwargs):
        self.inputs.append(input_ids[0].tolist())
        self.kwargs.append(kwargs)
        return torch.tensor([[1]])


def test_long_input_covers_all_tokens_without_exceeding_limit(monkeypatch):
    model = Model()
    monkeypatch.setattr(predictor.AutoTokenizer, 'from_pretrained', lambda *a, **k: Tokenizer())
    monkeypatch.setattr(predictor.AutoModelForSeq2SeqLM, 'from_pretrained', lambda *a, **k: model)
    summarizer = predictor.Summarizer('test', max_input_tokens=5)
    result = summarizer.summarize('8')
    assert result['chunk_count'] == 3
    assert result['input_tokens'] == 8
    assert result['summary'] == 'summary summary summary'
    assert model.inputs == [[99, 1, 2, 3, 0], [99, 4, 5, 6, 0], [99, 7, 8, 0]]
    assert all(k['no_repeat_ngram_size'] == 3 and k['repetition_penalty'] == 1.2 for k in model.kwargs)
    with pytest.raises(predictor.InvalidInput): summarizer.summarize(' ')
