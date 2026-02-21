from huggingface_hub import snapshot_download
import os

def download_model(repo_id="Qwen/Qwen3-8B", local_dir="../models/Qwen3-8B", mirror="https://hf-mirror.com"):
    print(f"🚀 下载模型 {repo_id}")
    model_dir = snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True,
        endpoint=mirror
    )
    print(f"✅ 模型下载完成：{model_dir}")
    return model_dir

if __name__ == "__main__":
    download_model()