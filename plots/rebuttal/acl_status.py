"""Refresh acl_gpu_status.md (repo root) from Newton and Darwin and print a short summary.

Usage: py -3.12 plots/rebuttal/acl_status.py     (repo root, stdlib only)
"""
import datetime, re, subprocess, sys
from collections import Counter

REMOTE = "bash ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1/plots/rebuttal/acl_status_remote.sh"
HOSTS = {"Newton (GPU)": "newton", "Darwin (probes)": "yuval.mandel@132.68.38.100"}
WHAT = {"ck": "Answer-only WMDP-Bio, 8 methods x checkpoints 1-7 (exp. 5)",
        "fam": "Answer-only WMDP-Cyber + own MCQ accuracy, Zephyr/Mixtral/Yi base+RMU (exp. 6, 7)",
        "optml": "Own MCQ accuracy, 18 OPTML models (exp. 7)"}


def ssh(host, cmd):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", host, cmd],
                       capture_output=True, text=True, timeout=180)
    return r.stdout


rows, queues = [], {}
for name, host in HOSTS.items():
    out = ssh(host, REMOTE if not rows else "$(command -v squeue || echo /usr/local/bin/squeue) -u $USER -h -o '%T' | sort | uniq -c | tr '\\n' ' '")
    if not rows:
        for line in out.splitlines():
            if line.startswith("QUEUE"):
                queues[name] = line[6:].strip()
            elif line.strip():
                rows.append(line.split(maxsplit=6))
    else:
        queues[name] = out.strip()
if not rows:
    sys.exit("no answer from Newton (VPN? DNS?) - status file not changed")

now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
md = [f"# ACL revamp GPU runs: status", "", f"Updated {now}. Refresh: `py -3.12 plots/rebuttal/acl_status.py`.", "",
      "Scripts: `plots/rebuttal/slurm_acl_gpu_newton.sh` (GPU, Newton), `slurm_acl_probe_darwin.sh` (answer-only probe, Darwin),",
      "job ids in `logs_rebuttal/acl_job_ids.txt` on the cluster. Outputs: `inside_out_out/<m>/{bio,cyber}_ao_hs_probe.npz`,",
      "`results/native_mcq_full/<m>.npy`. Columns: states extracted / probe done / MCQ done (`-` = not part of this set).", "",
      "| Set | What | Done | States | Probes | MCQ | Failed |", "|---|---|---|---|---|---|---|"]
summary, fails = [], []
for s in ("ck", "fam", "optml"):
    R = [r for r in rows if r[0] == s]
    st, pr, mc = (sum(r[k] == "y" for r in R) for k in (3, 4, 5))
    need = lambda k: sum(r[k] != "-" for r in R)
    done = sum(all(r[k] in ("y", "-") for k in (4, 5)) for r in R)
    f = [r for r in R if "FAILED" in r[6]]
    fails += f
    cell = lambda a, k: f"{a}/{need(k)}" if need(k) else "-"
    md.append(f"| {s} | {WHAT[s]} | **{done}/{len(R)}** | {cell(st, 3)} | {cell(pr, 4)} | {cell(mc, 5)} | {len(f)} |")
    summary.append(f"{s}: {done}/{len(R)} done, {len(f)} failed")
md += ["", "Queue: " + " | ".join(f"{k}: {v or 'empty'}" for k, v in queues.items()), ""]
if fails:
    md += ["## Failed tasks", "", "| Set | Index | Model | Log |", "|---|---|---|---|"]
    md += [f"| {r[0]} | {r[1]} | {r[2]} | `{r[6]}` |" for r in fails] + [""]
running = [r for r in rows if r[6] == "running"]
if running:
    md += ["Running now: " + ", ".join(r[2] for r in running), ""]
md += ["## Per task", "", "| Set | Index | Model | States | Probe | MCQ | Log |", "|---|---|---|---|---|---|---|"]
md += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {re.sub(r':.*', '', r[6])} |" for r in rows]
open("acl_gpu_status.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print(now, "|", " | ".join(summary), "| queue", " | ".join(f"{k}: {v or 'empty'}" for k, v in queues.items()))
for r in fails:
    print("FAILED", r[0], r[1], r[2], r[6])
