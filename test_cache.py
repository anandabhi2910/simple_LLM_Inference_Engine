import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

input_ids = tok.encode("Hello world", return_tensors="pt")

with torch.no_grad():
    out1 = model(input_ids=input_ids, use_cache=True)
    print("first pass ok, cache type:", type(out1.past_key_values))

    next_token = torch.argmax(out1.logits[:, -1, :], dim=-1, keepdim=True)

    out2 = model(input_ids=next_token, past_key_values=out1.past_key_values, use_cache=True)
    print("second pass ok")