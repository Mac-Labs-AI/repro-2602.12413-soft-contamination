# Platform notes

Training and evaluation ran on Modal, one preemptible H100 80GB, `max_containers=1`.
Image: Transformers 5.0.0, TRL 0.27.1, PEFT 0.18.1, torch 2.10.0 (train); vLLM 0.15.1 (eval).
Base model: `allenai/Olmo-3-7B-Instruct` at revision `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`.
The cosine-neighbor scan (not finished) used an L4 and `BAAI/bge-small-en-v1.5`.
