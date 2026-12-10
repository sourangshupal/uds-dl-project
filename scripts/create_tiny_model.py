"""Create a random local model for container contract tests, not for quality testing."""
import sys
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

output = sys.argv[1]
tokenizer = Tokenizer(WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2, "summarize": 3, ":": 4, "hello": 5, "world": 6}, unk_token="<unk>"))
tokenizer.pre_tokenizer = Whitespace()
wrapped = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
wrapped.save_pretrained(output)
model = T5ForConditionalGeneration(T5Config(vocab_size=len(wrapped), d_model=16, d_ff=32, num_layers=1, num_decoder_layers=1, num_heads=2, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))
model.save_pretrained(output)
