import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "../models/Qwen3-8B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True,local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,local_files_only=True)
model.eval()

def generate_text(prompt, max_new_tokens=512):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def keyword_extraction(case_text, prompt_template):
    prompt = prompt_template.format(case_text=case_text)
    return generate_text(prompt)

def summarize_case(case_text, prompt_template):
    prompt = prompt_template.format(case_text=case_text)
    return generate_text(prompt, max_new_tokens=800)