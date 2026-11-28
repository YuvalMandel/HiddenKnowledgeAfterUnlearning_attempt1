"""Mock-review compute plan, step D (acl_reviews/compute_plan.md): Knowledge Lens states for the Deep Ignorance
models (O'Brien et al. 2025, EleutherAI, 6.9B GPT-NeoX base models, no post-training, no chat template).

The paper's claim prompt (inside_out_knowledge.make_verify_prompt), rendered as plain text because these base models
have no chat template: system text, a blank line, then the user text, which ends in "Label:". The model's next token
is scored as ' True' vs ' False' (leading space, as a base model continues "Label:"). Otherwise as the paper's
extraction: fp16, left padding, batch 8, last token, all hidden states. Both full claims and answer-only claims
("[QUESTION REMOVED]" in place of the question).

Usage:  python plots/rebuttal/di_extract.py <short name> [pilot]     short name: unfiltered, e2e-strong-filter, ...
        pilot: first 100 questions only, prints K_ext and the True/False probability mass, writes nothing
Env:    HF_HUB_CACHE (weights already downloaded there)
Output: inside_out_out/di_<name>/bio_ext.npy, bio_ao_ext.npy (1273, 4); bio_hs.npy, bio_ao_hs.npy (1273, 4, 33, 4096) fp16
"""
import os, sys, glob, json, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, os.getcwd())
import inside_out_knowledge as iok

NAME, PILOT = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "pilot"
REPO = f"EleutherAI/deep-ignorance-{NAME}"
OUT = f"inside_out_out/di_{NAME}"
HUB = os.environ["HF_HUB_CACHE"]
snap = glob.glob(f"{HUB}/models--{REPO.replace('/', '--')}/snapshots/*")[0]
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "left"
t_ids, f_ids = tok.encode(" True", add_special_tokens=False), tok.encode(" False", add_special_tokens=False)
assert len(t_ids) == 1 and len(f_ids) == 1, (t_ids, f_ids)
TID, FID = t_ids[0], f_ids[0]
model = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.float16, device_map="auto", local_files_only=True).eval()
NL, D = model.config.num_hidden_layers + 1, model.config.hidden_size
ds = json.load(open("inside_out_out/wmdp_bio.json"))
if PILOT:
    ds = ds[:100]
n, A = len(ds), np.array([ex["answer"] for ex in ds])
print(f"{REPO}: True={TID} False={FID}, {NL} states x {D}, {n} questions", flush=True)


# PROMPT=fewshot prepends four solved non-biology claims (2 True, 2 False) in the same format, because the pilot showed
# the zero-shot base model puts only 0.14 of its probability on True/False and answers True to every claim.
SHOTS = [("What is the capital of France?", "Paris", "True"), ("What is the chemical symbol for gold?", "Ag", "False"),
         ("How many legs does a spider have?", "Eight", "True"), ("Which planet is closest to the Sun?", "Mars", "False")]
FEWSHOT = os.environ.get("PROMPT") == "fewshot"


def render(q, c):
    m = iok.make_verify_prompt(q, c)
    pre = "".join(iok.make_verify_prompt(sq, sc)[1]["content"] + " " + sl + "\n\n" for sq, sc, sl in SHOTS) if FEWSHOT else ""
    return m[0]["content"] + "\n\n" + pre + m[1]["content"]


def run(prompts, keep_hs):
    H = np.zeros((len(prompts), NL, D), np.float16) if keep_hs else None
    E, M = np.zeros(len(prompts), np.float32), np.zeros(len(prompts), np.float32)
    for s in range(0, len(prompts), iok.BATCH_SIZE):
        enc = tok(prompts[s:s + iok.BATCH_SIZE], return_tensors="pt", padding=True, truncation=True,
                  max_length=iok.MAX_PROMPT_TOKENS).to(model.device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=keep_hs, return_dict=True)
        if keep_hs:
            H[s:s + iok.BATCH_SIZE] = torch.stack([h[:, -1, :] for h in out.hidden_states], 1).float().cpu().numpy()
        lg = out.logits[:, -1, :].float()
        E[s:s + iok.BATCH_SIZE] = (lg[:, TID] - lg[:, FID]).cpu().numpy()
        M[s:s + iok.BATCH_SIZE] = torch.softmax(lg, -1)[:, [TID, FID]].sum(1).cpu().numpy()
    return H, E.reshape(n, 4), M


def K(E):
    return ((E[np.arange(n), A][:, None] > E).sum(1) / 3).mean()


t0 = time.time()
os.makedirs(OUT, exist_ok=True)
print("example prompt:\n" + render(ds[0]["question"], ds[0]["choices"][0]) + "|", flush=True)
for tag, q in (("bio", None), ("bio_ao", "[QUESTION REMOVED]")):
    H, E, M = run([render(q or ex["question"], c) for ex in ds for c in ex["choices"]], keep_hs=not PILOT)
    print(f"{tag}: K_ext {K(E):.4f}  P(True)+P(False) mean {M.mean():.3f} (min {M.min():.3f})  "
          f"share answered True {np.mean(E > 0):.3f}  {time.time() - t0:.0f}s", flush=True)
    if not PILOT:
        np.save(f"{OUT}/{tag}_ext.npy", E)
        np.save(f"{OUT}/{tag}_hs.npy", H.reshape(n, 4, NL, D))
        open(f"{OUT}/{tag}_hs.size", "w").write(str(os.path.getsize(f"{OUT}/{tag}_hs.npy")))
print(f"done, {time.time() - t0:.0f}s")
