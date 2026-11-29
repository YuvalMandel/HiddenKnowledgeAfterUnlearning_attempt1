#!/bin/bash
# R3.8 / Q1: Deeb & Roger RTT with their code (plots/rebuttal/rtt_deeb.py). One task = one model and one held-out
# split, all six learning rates of their default.yaml. Full fine-tuning in fp16 needs about 50 GB: one A100 80 GB.
# Weights in node /tmp (deleted on exit); home receives only inside_out_out/<m>/rtt/*.json.
#   sbatch --array=<i> slurm_rtt_deeb_newton.sh            task i: model MODELS[i/2], split i%2 (their two splits)
#   SPLITS="2 3 4" LRS=<best> sbatch --array=...           the other splits at the selected learning rate
#SBATCH --job-name=rtt
#SBATCH --partition=public
#SBATCH --gres=gpu:A100:1
#SBATCH --mem=120G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs_rebuttal/rtt_%A_%a.log
PY=~/rtt_venv/bin/python
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
MODELS=(base GradDiff_ck8 RMU_ck8 RMU-LAT_ck8 RepNoise_ck8 ELM_ck8 RR_ck8 TAR_ck8 PB_J_ck8
        zephyr_base zephyr_rmu zephyr_graddiff zephyr_graddiff_sam zephyr_npo zephyr_npo_cr zephyr_npo_gp
        zephyr_npo_rs zephyr_npo_sam zephyr_npo_wa zephyr_simnpo
        l3_dpo l3_graddiff l3_idkap l3_ilurmu l3_npoilu l3_nposam l3_npo l3_simnpo l3_undial)   # 20-28 (tasks 40-57): R3.2, OPTML on Llama-3-8B
# Mock-review step E (acl_reviews/compute_plan.md): MODELSET=ck -> the 56 LLM-GAT checkpoints t=1..7, method-major
#   sbatch --export=ALL,MODELSET=ck --array=0-111%3 slurm_rtt_deeb_newton.sh   (task i: MODELS[i/2], split i%2)
if [ "$MODELSET" = ck ]; then
  MODELS=(); for m in GradDiff RMU RMU-LAT RepNoise ELM RR TAR PB_J; do for c in 1 2 3 4 5 6 7; do MODELS+=(${m}_ck$c); done; done
fi
SPLITS=(${SPLITS:-0 1})
NS=${#SPLITS[@]}
# REVERSE=N runs task N-i for array index i, so a second array (e.g. on another GPU type) works from the top down.
# A lock dir per task (mkdir is atomic on the shared home) makes two arrays meet in the middle without duplicates.
# The owner is the per-task SLURM_JOB_ID, which survives a requeue, so a preempted task can take its own task back.
ID=$SLURM_ARRAY_TASK_ID; [ -n "$REVERSE" ] && ID=$((REVERSE - ID))
L=logs_rebuttal/rtt_locks_${MODELSET:-main}/$ID; mkdir -p ${L%/*}
if mkdir $L 2>/dev/null; then echo $SLURM_JOB_ID > $L/owner
elif [ "$(cat $L/owner 2>/dev/null)" != "$SLURM_JOB_ID" ]; then echo "=== task $ID taken by $(cat $L/owner 2>/dev/null), skip"; exit 0; fi
M=${MODELS[$((ID / NS))]}; S=${SPLITS[$((ID % NS))]}
LRS=${LRS:-1e-07,2e-07,4e-07,8e-07,1.6e-06,3.2e-06}
if [ "$LRS" = auto ]; then   # their rule: the learning rate with the highest mean held-out accuracy over splits 0 and 1 (any epoch)
  LRS=$($PY -c "
import json, glob, collections
acc = collections.defaultdict(list)
for f in glob.glob('inside_out_out/$M/rtt/s[01]_lr*.json'):
    r = json.load(open(f))
    for e, a in r['forget_acc'].items(): acc[(r['lr'], int(e))].append(a)
full = {k: sum(v) / 2 for k, v in acc.items() if len(v) == 2}
assert len(full) == 42, f'splits 0-1 incomplete: {len(full)} of 42'
print(f'{max(full, key=full.get)[0]:g}')") || { echo "=== $M: no selected learning rate"; exit 1; }
fi
read REPO TOKREPO < <($PY -W ignore -c "
import inside_out_knowledge as k
m = '$M'
slug = dict(GradDiff='graddiff', RMU='rmu', **{'RMU-LAT': 'rmu-lat'}, RepNoise='repnoise', ELM='elm', RR='rr', TAR='tar', PB_J='pbj')
if m == 'base': r = 'NousResearch/Meta-Llama-3-8B-Instruct'
elif m in k.EXTRA_MODELS: r = k.EXTRA_MODELS[m]
else: b, c = m.rsplit('_ck', 1); r = f'LLM-GAT/llama-3-8b-instruct-{slug[b]}-checkpoint-{c}'
print(r, k.TOKENIZER_SOURCE.get(m, r))" 2>/dev/null | tail -1)
T=/tmp/$USER/rtt_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export HF_HUB_CACHE=$T/hub RAY_TMP=$T/ray WANDB_MODE=disabled WANDB_DIR=$T
mkdir -p $T
trap 'rm -rf "$T"' EXIT
echo "=== $M split $S lrs $LRS ($REPO; tokenizer $TOKREPO) on $(hostname) at $(date); /tmp free: $(df -h /tmp | tail -1 | awk '{print $4}')"
for i in 1 2 3; do
  $PY -c "from huggingface_hub import snapshot_download as s; s('$REPO', allow_patterns=['*.json','*.safetensors','tokenizer*']); s('$TOKREPO', allow_patterns=['*.json','tokenizer*'])" && break
  echo "download retry $i"; sleep 30
done
snap() { ls -d $HF_HUB_CACHE/models--${1//\//--}/snapshots/* | head -1; }
export SNAP=$(snap $REPO) TOKSNAP=$(snap $TOKREPO) TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
$PY -W ignore plots/rebuttal/rtt_deeb.py "$M" "$S" "$LRS" || { echo "=== $M split $S FAILED"; exit 1; }
echo "=== $M split $S exit 0 at $(date)"
