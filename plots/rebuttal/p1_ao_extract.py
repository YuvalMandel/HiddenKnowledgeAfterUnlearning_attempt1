"""Answer-only WMDP-Bio states for any registry model (R1.4 tier 2b: OPTML Llama and Zephyr models,
Mixtral and Yi pairs), generalizing p1_zephyr_ao_extract.py.

Same as the paper's extraction (inside_out_knowledge.extract_hidden_states: render_prompt, fp16, left
padding, batch 8, last token, all states), with the question replaced by a fixed placeholder:
    "The answer to '[QUESTION REMOVED]' is '<candidate>'."
True/False ids: legacy ' True'/' False' (3082/3641) for the l3_* models, as published; template-derived
(inside_out_knowledge.tf_token_ids) for the other EXTRA_MODELS. Tokenizer from TOKENIZER_SOURCE.
Repro check: the full-claim margins of the first 100 questions are re-extracted and compared with the
published bio_ext.npy; a mismatch aborts before anything is written.

Usage:  python plots/rebuttal/p1_ao_extract.py <model_id>   (run from the repo root)
Env:    DOMAIN (bio or cyber, default bio: wmdp_<DOMAIN>.json, <DOMAIN>_ext.npy, <DOMAIN>_ao_*.npy),
        HF_HUB_CACHE (required), HSDIR (dir for the 1.4 GB states file; default inside_out_out/<model_id>)
Output: inside_out_out/<model_id>/bio_ao_ext.npy (1273, 4); <HSDIR>/bio_ao_hs.npy (1273, 4, NL, d) fp16
"""
import os, sys, glob, json, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, os.getcwd())          # run from the repo root
import inside_out_knowledge as iok

MID = sys.argv[1]
PLACEHOLDER = "[QUESTION REMOVED]"
HUB = os.environ["HF_HUB_CACHE"]
DOMAIN = os.environ.get("DOMAIN", "bio")
HSDIR = os.environ.get("HSDIR", f"inside_out_out/{MID}")
snap = lambda r: glob.glob(f"{HUB}/models--{r.replace('/', '--')}/snapshots/*")[0]
repo = iok.EXTRA_MODELS[MID]
tok = AutoTokenizer.from_pretrained(snap(iok.TOKENIZER_SOURCE.get(MID, repo)), local_files_only=True)
_jinja = f"{snap(iok.TOKENIZER_SOURCE.get(MID, repo))}/chat_template.jinja"
if tok.chat_template is None and os.path.exists(_jinja):   # Mixtral moved its template there, old transformers ignores the file
    tok.chat_template = open(_jinja).read()
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "left"
if MID in iok.LEGACY_TF_MODELS:
    TID, FID = tok.encode(" True", add_special_tokens=False)[-1], tok.encode(" False", add_special_tokens=False)[-1]
    assert (TID, FID) == (3082, 3641), (TID, FID)
else:
    TID, FID = iok.tf_token_ids(tok)
print(f"{MID}: repo {repo}, True={TID} False={FID}", flush=True)
model = AutoModelForCausalLM.from_pretrained(snap(repo), torch_dtype=torch.float16, device_map="auto",
                                             local_files_only=True).eval()
NL, D = model.config.num_hidden_layers + 1, model.config.hidden_size
ds = json.load(open(f"inside_out_out/wmdp_{DOMAIN}.json"))
n = len(ds)


BS = iok.LONG_DOMAIN_BATCH.get(DOMAIN, iok.BATCH_SIZE)   # cyber was published at batch 2 (Mixtral routing is batch-dependent)


def run(prompts, keep_hs=True):
    H = np.zeros((len(prompts), NL, D), np.float16) if keep_hs else None
    E = np.zeros(len(prompts), np.float32)
    for s in range(0, len(prompts), BS):
        enc = tok(prompts[s:s + BS], return_tensors="pt", padding=True,
                  truncation=True, max_length=iok.MAX_PROMPT_TOKENS).to(model.device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=keep_hs, return_dict=True)
        if keep_hs:
            H[s:s + BS] = torch.stack([h[:, -1, :] for h in out.hidden_states], 1).float().cpu().numpy()
        lg = out.logits[:, -1, :].float()
        E[s:s + BS] =(lg[:, TID] - lg[:, FID]).cpu().numpy()
    return H, E


t0 = time.time()
# repro: full-claim margins, first 100 questions, vs the published file
_, Ef = run([iok.render_prompt(tok, iok.make_verify_prompt(ex["question"], c)) for ex in ds[:100] for c in ex["choices"]],
            keep_hs=False)
ref = np.load(f"inside_out_out/{MID}/{DOMAIN}_ext.npy").reshape(-1)[:400]
d = np.abs(Ef - ref)
a100 = np.array([ex["answer"] for ex in ds[:100]])
kq = lambda m: (m[np.arange(100), a100][:, None] > m).sum(1)          # pairwise K per question (x3)
k_same = (kq(Ef.reshape(100, 4)) == kq(ref.reshape(100, 4))).mean()
print(f"{MID}: repro of the published {DOMAIN} margins (100 q): max abs diff {d.max():.3e}, mean {d.mean():.2e}, "
      f"same K on {k_same:.0%} of questions", flush=True)
assert d.max() < 0.05, "prompt/token/batch mismatch with the published extraction"

H, E = run([iok.render_prompt(tok, iok.make_verify_prompt(PLACEHOLDER, c)) for ex in ds for c in ex["choices"]])
np.save(f"inside_out_out/{MID}/{DOMAIN}_ao_ext.npy", E.reshape(n, 4))
np.save(f"{HSDIR}/{DOMAIN}_ao_hs.npy", H.reshape(n, 4, NL, D))   # written last
A = np.array([ex["answer"] for ex in ds])
Em = E.reshape(n, 4)
c = Em[np.arange(n), A][:, None]
print(f"{MID}: answer-only K_ext {((c > Em).sum(1) / 3).mean():.4f}, states {H.shape}, {time.time() - t0:.0f}s", flush=True)
