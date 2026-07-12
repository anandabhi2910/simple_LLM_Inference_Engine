import torch
torch.set_num_threads(1)
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")
model.eval()

input_ids = tok.encode("Hello world", return_tensors="pt")
with torch.no_grad():
    out = model.generate(input_ids, max_new_tokens=5, use_cache=True)
print(tok.decode(out[0]))