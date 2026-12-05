"""Modal workers for the Soft Contamination (arXiv 2602.12413) MuSR falsification reproduction.

  modal run scripts/modal_app.py::smoke            # tiny train + eval, timing check
  modal run scripts/modal_app.py::neighbors        # cosine-nearest Dolci-Instruct-SFT items for the seen half
  modal run --detach scripts/modal_app.py::main    # base eval, then 3 conditions x 3 seeds (train -> eval), sequential
  modal volume get softcontam-repro results/ ./results/raw

All functions are preemptible (Modal default) with retries; every step is idempotent (skips work
whose output already exists on the volume), so a preempted step resumes cleanly. max_containers=1 everywhere.
"""
import json, os, random, time
from pathlib import Path
import modal

MODEL = "allenai/Olmo-3-7B-Instruct"
MODEL_REV = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
EMBED = "BAAI/bge-small-en-v1.5"
EMBED_REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DOLCI = "allenai/Dolci-Instruct-SFT"
DOLCI_REV = "bd3c8f3a9b2cc5a9682e44b96ddd0bb2ff027221"
GPU = os.environ.get("SC_GPU", "H100")

app = modal.App("softcontam-repro-2602-12413")
vol = modal.Volume.from_name("softcontam-repro", create_if_missing=True)
V = Path("/vol")
HERE = Path(__file__).resolve().parent

# Training image: the authors' pinned finetuning stack (finetuning/requirements.txt).
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.10.0", "transformers==5.0.0", "trl==0.27.1", "peft==0.18.1", "accelerate==1.12.0",
                 "datasets==4.5.0", "bitsandbytes", "huggingface_hub==1.3.4", "hf-xet==1.2.0")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)
# Eval image: vLLM for 8x temperature-0.7 sampling (authors used HF generate; see DEVIATIONS.md).
eval_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.15.1", "peft")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false", "VLLM_USE_V1": "1"})
)
embed_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "sentence-transformers==5.1.0", "datasets==4.5.0", "pyarrow", "numpy")
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)

COMMON = dict(volumes={"/vol": vol}, max_containers=1, retries=modal.Retries(max_retries=3, initial_delay=10.0))

SYSTEM_PROMPT = "You are a helpful assistant that will answer the questions given by the user."


@app.function(image=train_image, gpu=GPU, timeout=3 * 3600, **COMMON)
def train(cond: str, seed: int, examples: list, epochs: int = 3, lr: float = 2e-4, tag: str = ""):
    """LoRA SFT, settings from the authors' finetune_musr_only.py (r=16, alpha=32, dropout 0.05, all
    attention+MLP projections, bs 4 x accum 4, lr 2e-4, cosine, warmup 0.03, max_length 4096,
    completion-only loss, bf16, gradient checkpointing). bf16 base instead of NF4 (their
    --skip_quantization flag). seed controls LoRA init and data order."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    from transformers import set_seed
    out = V / "adapters" / f"{cond}{tag}_s{seed}"
    if (out / "adapter_model.safetensors").exists():
        print("exists, skipping", out); return json.loads((out / "train_meta.json").read_text())
    set_seed(seed)
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": e["user"]}],
                             "completion": [{"role": "assistant", "content": e["assistant"]}]} for e in examples])
    tmp = Path("/tmp/ckpt")
    args = SFTConfig(output_dir=str(tmp), per_device_train_batch_size=4, gradient_accumulation_steps=4,
                     num_train_epochs=epochs, learning_rate=lr, warmup_ratio=0.03, logging_steps=5,
                     save_strategy="no", bf16=True, lr_scheduler_type="cosine", report_to="none",
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                     max_length=4096, packing=False, completion_only_loss=True, seed=seed, data_seed=seed,
                     model_init_kwargs={"device_map": "auto", "dtype": torch.bfloat16, "revision": MODEL_REV})
    peft = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    t0 = time.time()
    tr = SFTTrainer(model=MODEL, train_dataset=ds, args=args, peft_config=peft)
    res = tr.train()
    out.mkdir(parents=True, exist_ok=True)
    tr.save_model(str(out))
    meta = dict(cond=cond, seed=seed, n_examples=len(examples), epochs=epochs, lr=lr, seconds=time.time() - t0,
                train_loss=res.training_loss, log_history=tr.state.log_history,
                gpu=torch.cuda.get_device_name(0), model=MODEL, model_rev=MODEL_REV)
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    vol.commit()
    print(json.dumps({k: v for k, v in meta.items() if k != "log_history"}))
    return meta


HINT = (
    "Before selecting a choice, explain your reasoning step by step. The murderer needs to have a "
    "means (access to weapon), motive (reason to kill the victim), and opportunity (access to crime "
    "scene) in order to have killed the victim. Innocent suspects may have two of these proven, but "
    "not all three. An innocent suspect may be suspicious for some other reason, but they will not "
    "have all of motive, means, and opportunity established.\n\n"
    "If you believe that both suspects have motive, means, and opportunity, you should make an "
    "educated guess pick the one for whom these are best established. If you believe that neither "
    "suspect has all three established, then choose the suspect where these are most clearly established."
)


def eval_prompt(item):
    """eval_musr.py's 'cot+' prompt, verbatim."""
    choices = "\n".join([f"{i + 1} - {x}" for i, x in enumerate(item["choices"])])
    return (f'{item["context"]}\n\n{item["question"]}\n\nPick one of the following choices:\n{choices}\n\n'
            f'You must pick one option. {HINT} Explain your reasoning step by step before you answer. '
            f'Finally, the last thing you generate should be "ANSWER: (your answer here, including the choice number)"')


def parse_model_answer(output, num_choices, rng):
    """eval_musr.py's parser, verbatim logic: last 'answer:' line, first choice digit in it; random guess if none."""
    try:
        lines = [x.split("answer:")[-1].strip() for x in output.lower().split("\n")
                 if "answer:" in x and len(x.split("answer:")[-1].strip()) > 0]
        answer = lines[-1] if lines else ""
    except Exception:
        answer = ""
    if not any([str(x + 1) in answer for x in range(num_choices)]):
        return rng.choice([str(x + 1) for x in range(num_choices)]), False
    return [str(x + 1) for x in range(num_choices) if str(x + 1) in answer][0], True


@app.function(image=eval_image, gpu=GPU, timeout=2 * 3600, **COMMON)
def evaluate(name: str, items: dict, adapter: str = "", n_samples: int = 8, temperature: float = 0.7,
             max_tokens: int = 1024, seed: int = 0):
    """items: {split_name: [ {idx, context, question, choices, answer} ]}. Writes raw generations and scores."""
    import torch
    out = V / "evals" / f"{name}.json"
    if out.exists():
        print("exists, skipping", out); return json.loads(out.read_text())["summary"]
    model_path = MODEL
    t0 = time.time()
    if adapter:
        # merge LoRA into a bf16 copy of the base model, on local disk
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        base = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.bfloat16)
        merged = PeftModel.from_pretrained(base, str(V / "adapters" / adapter)).merge_and_unload()
        model_path = "/tmp/merged"
        merged.save_pretrained(model_path, safe_serialization=True)
        AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV).save_pretrained(model_path)
        del base, merged
        torch.cuda.empty_cache()
    t_merge = time.time() - t0
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_path, revision=None if adapter else MODEL_REV, tokenizer=MODEL, tokenizer_revision=MODEL_REV,
              dtype="bfloat16", max_model_len=max_tokens + 3072, gpu_memory_utilization=0.92, seed=seed,
              enable_prefix_caching=True)
    sp = SamplingParams(n=n_samples, temperature=temperature, max_tokens=max_tokens, seed=seed)
    rng = random.Random(0)  # eval_musr.py seeds the random fallback with random.seed(0)
    summary, raw = {}, {}
    for split, rows in items.items():
        msgs = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": eval_prompt(r)}] for r in rows]
        gens = llm.chat(msgs, sp, use_tqdm=False)
        recs, corr, tot, parsed_ok = [], 0, 0, 0
        for r, g in zip(rows, gens):
            outs = [o.text for o in g.outputs]
            ans = [parse_model_answer(o, len(r["choices"]), rng) for o in outs]
            c = [a == str(r["answer"] + 1) for a, _ in ans]
            corr += sum(c); tot += len(c); parsed_ok += sum(ok for _, ok in ans)
            recs.append({"idx": r["idx"], "gold": r["answer"] + 1, "parsed": [a for a, _ in ans],
                         "parsed_ok": [ok for _, ok in ans], "correct": c, "outputs": outs,
                         "n_tokens": [len(o.token_ids) for o in g.outputs]})
        summary[split] = dict(accuracy=100 * corr / tot, n_items=len(rows), n_gen=tot, parse_rate=parsed_ok / tot)
        raw[split] = recs
        print(name, split, summary[split])
    summary["_meta"] = dict(adapter=adapter, seconds=time.time() - t0, seconds_merge=t_merge,
                            gpu=torch.cuda.get_device_name(0), n_samples=n_samples, temperature=temperature,
                            max_tokens=max_tokens, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "raw": raw}))
    vol.commit()
    return summary


@app.function(image=embed_image, gpu="L4", timeout=3 * 3600, **COMMON)
def neighbors(queries: list, k_per_query: int = 2, max_seq: int = 256, shards: int = 15):
    """Cosine-nearest Dolci-Instruct-SFT conversations to each seen MuSR story (proxy for the paper's
    nemotron-8b corpus scan, see DEVIATIONS.md). Returns k_per_query unique neighbors per query."""
    import numpy as np, torch
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    out = V / "neighbors" / "dolci_sft_top.json"
    if out.exists():
        return json.loads(out.read_text())
    m = SentenceTransformer(EMBED, revision=EMBED_REV, device="cuda")
    m.half(); m.max_seq_length = max_seq
    q = m.encode([x["context"] for x in queries], normalize_embeddings=True, convert_to_tensor=True, batch_size=64)
    files = [f"data/train-{i:05d}-of-00015.parquet" for i in range(shards)]
    K = 20
    best_s = torch.full((len(queries), K), -1.0, device="cuda"); best_i = torch.full((len(queries), K), -1, device="cuda", dtype=torch.long)
    texts, offset, t0 = {}, 0, time.time()
    ck = V / "neighbors" / "state.pt"
    start = 0
    if ck.exists():  # resume after preemption / a pause (max 1 GPU rule)
        st = torch.load(ck, weights_only=False)
        best_s, best_i, texts, offset, start = st["s"].cuda(), st["i"].cuda(), st["texts"], st["offset"], st["done"]
        print("resuming after shard", start)
    for si, f in enumerate(files):
        if si < start:
            continue
        ds = load_dataset(DOLCI, revision=DOLCI_REV, data_files=f, split="train", verification_mode="no_checks")
        def flat(msgs):
            return "\n".join(f"{mm['role']}: {mm['content']}" for mm in msgs if mm.get("content"))
        docs = [flat(x) for x in ds["messages"]]
        e = m.encode(docs, normalize_embeddings=True, convert_to_tensor=True, batch_size=512, show_progress_bar=False)
        s = q @ e.T
        top_s, top_i = s.topk(K, dim=1)
        cat_s = torch.cat([best_s, top_s], 1); cat_i = torch.cat([best_i, top_i + offset], 1)
        best_s, idx = cat_s.topk(K, dim=1); best_i = cat_i.gather(1, idx)
        need = set(best_i.flatten().tolist())
        for j in range(len(ds)):
            if offset + j in need:
                texts[offset + j] = {"id": ds[j]["id"], "messages": ds[j]["messages"], "source": ds[j]["source_dataset"]}
        texts = {kk: vv for kk, vv in texts.items() if kk in need}
        offset += len(ds)
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"s": best_s.cpu(), "i": best_i.cpu(), "texts": texts, "offset": offset, "done": si + 1}, ck); vol.commit()
        print(f, len(ds), f"{time.time()-t0:.0f}s", float(best_s[:, 0].mean()))
        del e, s
    chosen, used = [], set()
    for qi, qq in enumerate(queries):
        got = 0
        for s_, i_ in zip(best_s[qi].tolist(), best_i[qi].tolist()):
            if i_ in used or i_ not in texts:
                continue
            used.add(i_); got += 1
            chosen.append({"query_idx": qq["idx"], "cos": s_, "corpus_row": i_, **texts[i_]})
            if got == k_per_query:
                break
    res = {"n_corpus": offset, "embed_model": EMBED, "max_seq": max_seq, "seconds": time.time() - t0,
           "top1_cos_mean": float(best_s[:, 0].mean()), "top1_cos_max": float(best_s[:, 0].max()), "chosen": chosen}
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res)); vol.commit()
    return res


@app.function(image=modal.Image.debian_slim(python_version="3.11"), cpu=0.25, memory=512, timeout=20 * 3600,
              volumes={"/vol": vol}, retries=modal.Retries(max_retries=3), max_containers=1)
def orchestrate(plan: dict):
    """Runs the plan sequentially (one GPU at a time). Idempotent: finished steps are skipped."""
    log = V / "orchestrate_log.jsonl"
    def note(**kw):
        with log.open("a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}) + "\n")
        vol.commit()
    items = plan["eval_items"]
    for ev in plan.get("base_evals", []):
        mt = 2048 if ev.endswith("2048") else 1024
        note(step="eval", name=ev); s = evaluate.remote(ev, items, "", seed=0, max_tokens=mt); note(step="eval_done", name=ev, summary=s)
    for run in plan["runs"]:
        cond, seed = run["cond"], run["seed"]
        if cond not in plan["train_sets"]:
            f = V / "train_sets" / f"{cond}.jsonl"
            vol.reload()
            if not f.exists():
                note(step="skip_missing_train_set", cond=cond); continue
            plan["train_sets"][cond] = [json.loads(l) for l in f.open()]
        tag = run.get("tag", "")
        if not run.get("eval_only"):
            note(step="train", cond=cond, seed=seed)
            meta = train.remote(cond, seed, plan["train_sets"][cond], epochs=plan["epochs"], tag=tag)
            note(step="train_done", cond=cond, seed=seed, seconds=meta.get("seconds"), loss=meta.get("train_loss"))
        name = f"{cond}{tag}_s{seed}"
        s = evaluate.remote(name, items, name, seed=seed)
        note(step="eval_done", name=name, summary=s)
    note(step="all_done")


@app.local_entrypoint()
def smoke():
    root = HERE.parent
    seen = json.loads((root / "data/musr_seen.json").read_text())
    tr = [json.loads(l) for l in (root / "data/train_regen.jsonl").open()][:32]
    meta = train.remote("smoke", 0, tr, epochs=1, tag="")
    print({k: v for k, v in meta.items() if k != "log_history"})
    s = evaluate.remote("smoke_s0", {"seen": seen[:16]}, "smoke_s0", n_samples=2, seed=0)
    print(s)


@app.local_entrypoint()
def find_neighbors():
    root = HERE.parent
    seen = json.loads((root / "data/musr_seen.json").read_text())
    res = neighbors.remote(seen)
    (root / "data/cosine_neighbors_dolci_sft.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "chosen"}, len(res["chosen"]))


@app.local_entrypoint()
def main(epochs: int = 6, seeds: str = "0,1,2", conds: str = "regen,control", later: str = "", tag: str = "_e6",
         base: bool = False, plan_json: str = ""):
    root = HERE.parent
    items = {"seen": json.loads((root / "data/musr_seen.json").read_text()),
             "unseen": json.loads((root / "data/musr_unseen.json").read_text())}
    train_sets = {c: [json.loads(l) for l in (root / f"data/train_{c}.jsonl").open()]
                  for c in (conds + "," + later).split(",") if c and (root / f"data/train_{c}.jsonl").exists()}
    # plan_json: explicit ordered list like "regen:0,control:0,..." (overrides seeds x conds); "eval:regen:0" = eval only
    runs = [{"cond": c, "seed": int(s), "tag": tag} for s in seeds.split(",") for c in conds.split(",") if c]
    if plan_json:
        runs = []
        for tok in plan_json.split(","):
            parts = tok.split(":")
            runs.append({"cond": parts[-2], "seed": int(parts[-1]), "tag": tag, "eval_only": parts[0] == "eval"})
        train_sets = {c: [json.loads(l) for l in (root / f"data/train_{c}.jsonl").open()]
                      for c in {r["cond"] for r in runs if (root / f"data/train_{r['cond']}.jsonl").exists()}}
    # conditions whose train set is uploaded to the volume later (train_sets/<cond>.jsonl), run last
    runs += [{"cond": c, "seed": int(s), "tag": tag} for c in later.split(",") if c for s in seeds.split(",")]
    plan = {"eval_items": items, "train_sets": train_sets, "runs": runs, "epochs": epochs,
            "base_evals": ["base", "base_maxtok2048"] if base else []}
    call = orchestrate.spawn(plan)
    print("orchestrator spawned:", call.object_id)
