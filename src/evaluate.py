import json

def evaluate_keywords(pred_file, gold_file):
    """简单 F1 统计，本科模板可人工标注"""
    # 读取JSONL
    pred = [json.loads(l) for l in open(pred_file)]
    gold = [json.loads(l) for l in open(gold_file)]
    # 这里只返回总数统计，人工可改为 Precision/Recall/F1
    total = len(gold)
    correct = sum(1 for p,g in zip(pred,gold) if p==g)
    print(f"准确率: {correct}/{total} = {correct/total:.2f}")

def evaluate_summary(pred_file, gold_file):
    """人工评估模板"""
    print("请人工评估摘要内容，检查事实一致性、法律逻辑、专业性")