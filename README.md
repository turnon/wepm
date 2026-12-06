# Wepm

Setup environment

```sh
uv init
uv python pin 3.14
uv add huggingface_hub
uv add 'httpx[socks]'
uv run hf download tencent/WePocketModel1.0-4B-MLX --local-dir WePocketModel1.0-4B-MLX
uv add -r WePocketModel1.0-4B-MLX/requirements.txt
```