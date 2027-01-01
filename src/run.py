import os, json, time, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from lime.lime_text import LimeTextExplainer

OUT = "/kaggle/working/results"
os.makedirs(OUT + "/figs", exist_ok=True)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "Quelle est la capitale du Maroc ? Est-ce Rabat ou Casablanca ? La capitale est"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    torch_dtype=DTYPE,
    attn_implementation="eager",
).to(DEVICE)
model.eval()

inputs = tok(PROMPT, return_tensors="pt").to(DEVICE)
input_ids = inputs["input_ids"][0]
tokens = [tok.decode([int(i)], clean_up_tokenization_spaces=False) for i in input_ids]
token_ids = [int(i) for i in input_ids]
print("n_tokens", len(tokens))
print("tokens", tokens)

with torch.no_grad():
    out = model(**inputs, output_attentions=True, use_cache=True)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    # warm-up then average single-pass attention timing
    for _ in range(5):
        _ = model(**inputs, output_attentions=True, use_cache=True)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    times_attn = []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = model(**inputs, output_attentions=True, use_cache=True)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        times_attn.append(time.perf_counter() - t0)
    attn_time = float(np.mean(times_attn))
    attn_time_std = float(np.std(times_attn))
logits = out.logits[0, -1, :].float()
probs = torch.softmax(logits, dim=-1)
top5 = torch.topk(probs, 5)
top_tokens = [{"token": tok.decode([int(i)]), "token_id": int(i), "prob": float(p)} for p, i in zip(top5.values, top5.indices)]
target_id = int(top5.indices[0])
target_token = tok.decode([target_id])

# shapes
attn_shapes = [list(a.shape) for a in out.attentions]
# last layer last token attention averaged over heads
last_attn = out.attentions[-1][0, :, -1, :].float().cpu()  # (heads, seq)
attn_mean_heads = last_attn.mean(dim=0).numpy()
attn_per_token = [{"idx": i, "token": tokens[i], "attention": float(attn_mean_heads[i])} for i in range(len(tokens))]

# KV cache shapes robustly
kv = out.past_key_values
kv_shapes = []
try:
    if hasattr(kv, "layers"):
        for i, layer in enumerate(kv.layers):
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None: k = getattr(layer, "key_cache", None)
            if v is None: v = getattr(layer, "value_cache", None)
            kv_shapes.append({"layer": i, "key": list(k.shape), "value": list(v.shape)})
    elif hasattr(kv, "key_cache"):
        for i, (k, v) in enumerate(zip(kv.key_cache, kv.value_cache)):
            kv_shapes.append({"layer": i, "key": list(k.shape), "value": list(v.shape)})
    else:
        for i in range(len(kv)):
            k, v = kv[i][0], kv[i][1]
            kv_shapes.append({"layer": i, "key": list(k.shape), "value": list(v.shape)})
except Exception as e:
    kv_shapes = [{"error": str(e), "type": str(type(kv)), "attrs": [a for a in dir(kv) if not a.startswith("_")][:40]}]

# attention bar chart
fig, ax = plt.subplots(figsize=(12, 4.5))
labels = [t.replace("\n", "\\n") for t in tokens]
colors = plt.cm.Blues(0.35 + 0.65 * (attn_mean_heads - attn_mean_heads.min()) / (attn_mean_heads.ptp() + 1e-12)) if hasattr(attn_mean_heads, 'ptp') else None
ax.bar(range(len(tokens)), attn_mean_heads, color="#2f6f9f")
ax.set_xticks(range(len(tokens)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Attention moyenne (dernière couche, dernier token)")
ax.set_title("Attention portée aux tokens du prompt (dernière couche, moyenne des têtes)")
ax.grid(True, axis="y", alpha=.3)
plt.tight_layout()
attn_png = OUT + "/figs/attention.png"
fig.savefig(attn_png, dpi=170, bbox_inches="tight")
plt.close(fig)

# LIME
call_count = {"sequences": 0, "calls": 0}
def predict_proba(texts):
    call_count["calls"] += 1
    res = []
    batch_size = 16
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start+batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        with torch.no_grad():
            logits_b = model(**enc).logits[:, -1, :].float()
            p = torch.softmax(logits_b, dim=-1)[:, target_id].cpu().numpy()
        call_count["sequences"] += len(batch)
        call_count["forward_passes"] = call_count.get("forward_passes", 0) + 1
        res.extend(p.tolist())
    arr = np.array(res)
    return np.column_stack([1.0 - arr, arr])

explainer = LimeTextExplainer(class_names=["autre", target_token.strip() or target_token])
t0 = time.perf_counter()
exp = explainer.explain_instance(
    PROMPT,
    predict_proba,
    num_features=len(PROMPT.split()),
    num_samples=100,
    labels=(1,),
)
lime_time = time.perf_counter() - t0
lime_items = exp.as_list(label=1)
lime_weights = [{"feature": str(f), "weight": float(w)} for f, w in lime_items]
print("LIME items", lime_items)
print("LIME time", lime_time, "call_count", call_count)

# LIME bar chart
fig, ax = plt.subplots(figsize=(10, 4.5))
feats = [w[0] for w in lime_items][::-1]
vals = [w[1] for w in lime_items][::-1]
colors = ["#2f6f9f" if v >= 0 else "#b3543c" for v in vals]
ax.barh(range(len(feats)), vals, color=colors)
ax.set_yticks(range(len(feats)))
ax.set_yticklabels(feats, fontsize=9)
ax.set_xlabel("Poids LIME (contribution à la probabilité du token cible)")
ax.set_title("LIME - mots influençant la prédiction du token cible")
ax.grid(True, axis="x", alpha=.3)
ax.axvline(0, color="black", linewidth=.8)
plt.tight_layout()
lime_png = OUT + "/figs/lime.png"
fig.savefig(lime_png, dpi=170, bbox_inches="tight")
plt.close(fig)

# verify reconstruction / original prob
orig_prob = float(probs[target_id])
res = {
    "model": MODEL,
    "prompt": PROMPT,
    "device": DEVICE,
    "dtype": str(DTYPE),
    "n_tokens": len(tokens),
    "tokens": tokens,
    "token_ids": token_ids,
    "top5": top_tokens,
    "target_token": target_token,
    "target_token_id": target_id,
    "target_prob": orig_prob,
    "attn_time_std_s": attn_time_std,
    "attn_shapes": attn_shapes,
    "kv_cache_num_layers": len(kv_shapes),
    "kv_cache_shapes_first_last": [kv_shapes[0], kv_shapes[-1]] if kv_shapes else [],
    "kv_cache_all_layers": kv_shapes,
    "attn_time_s": attn_time,
    "attn_per_token": attn_per_token,
    "lime_time_s": lime_time,
    "lime_call_count": call_count,
    "lime_weights": lime_weights,
    "attn_png": attn_png,
    "lime_png": lime_png,
}
with open(OUT + "/xai_tp1_results.json", "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
print(json.dumps({k:v for k,v in res.items() if k not in ("kv_cache_all_layers","attn_per_token","tokens","token_ids","top5")}, indent=1, ensure_ascii=False)[:3000])
print("DONE")
