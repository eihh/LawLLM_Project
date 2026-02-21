import json
from inference import keyword_extraction, summarize_case

# 读取 Prompt
with open("../data/prompts/keyword_prompt.txt", "r", encoding="utf-8") as f:
    KEYWORD_PROMPT = f.read()

with open("../data/prompts/summary_prompt.txt", "r", encoding="utf-8") as f:
    SUMMARY_PROMPT = f.read()

# 读取测试数据
keyword_cases = [json.loads(l) for l in open("../data/processed/keyword_cases.jsonl")]
summary_cases = [json.loads(l) for l in open("../data/processed/summary_cases.jsonl")]

# 关键词提取实验
with open("../results/keyword_extraction/legal_prompt.jsonl", "w", encoding="utf-8") as fout:
    for case in keyword_cases:
        output = keyword_extraction(case["text"], KEYWORD_PROMPT)
        fout.write(json.dumps({"input": case["text"], "output": output}, ensure_ascii=False) + "\n")

# 案例摘要实验
with open("../results/summary/legal_prompt.txt", "w", encoding="utf-8") as fout:
    for case in summary_cases:
        summary = summarize_case(case["text"], SUMMARY_PROMPT)
        fout.write(f"案件: {case['text']}\n摘要:\n{summary}\n\n")