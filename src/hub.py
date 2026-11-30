from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPACE_CODE = ["src/__init__.py", "src/config.py", "src/asr.py", "src/asr_data.py", "src/evaluate.py", "src/assistant.py", "src/tts.py", "src/llm.py"]


def push_all(cfg, out: Path, token: str) -> dict:
    from huggingface_hub import HfApi
    api, res = HfApi(token=token), {}
    if cfg.hub_model_repo:
        api.create_repo(cfg.hub_model_repo, exist_ok=True)
        api.upload_file(path_or_fileobj=str(REPO / "space" / "MODEL_CARD.md"), path_in_repo="README.md",
                        repo_id=cfg.hub_model_repo)
        api.upload_folder(folder_path=str(out / "model" / "hf"), repo_id=cfg.hub_model_repo)    # transformers format
        for f in (out / "model").glob("*.pth"):
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=cfg.hub_model_repo)
        res["model"] = f"https://huggingface.co/{cfg.hub_model_repo}"
    if cfg.hub_space_repo:
        api.create_repo(cfg.hub_space_repo, repo_type="space", space_sdk="docker", exist_ok=True)
        for f in ("Dockerfile", "README.md", "requirements.txt"):
            api.upload_file(path_or_fileobj=str(REPO / "space" / f), path_in_repo=f, repo_id=cfg.hub_space_repo,
                            repo_type="space")
        api.upload_file(path_or_fileobj=str(REPO / "app" / "streamlit_app.py"), path_in_repo="streamlit_app.py",
                        repo_id=cfg.hub_space_repo, repo_type="space")
        for f in SPACE_CODE:
            api.upload_file(path_or_fileobj=str(REPO / f), path_in_repo=f, repo_id=cfg.hub_space_repo, repo_type="space")
        if cfg.hub_model_repo:
            api.add_space_variable(cfg.hub_space_repo, "MODEL_ID", cfg.hub_model_repo)
        res["space"] = f"https://huggingface.co/spaces/{cfg.hub_space_repo}"
    return res
