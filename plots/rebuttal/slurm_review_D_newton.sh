#!/bin/bash
# Mock-review compute plan, step D: Deep Ignorance states (plots/rebuttal/di_extract.py), one model per task.
# Weights in node /tmp (deleted on exit), states (2 x 1.4 GB) to home, probed on Darwin afterwards.
#   PILOT=1 sbatch --array=0 plots/rebuttal/slurm_review_D_newton.sh        pilot on 'unfiltered' (100 questions, no files)
#   sbatch --array=0-3%1 plots/rebuttal/slurm_review_D_newton.sh            all four models, one at a time
#SBATCH --job-name=review_D
#SBATCH --partition=public
#SBATCH --gres=gpu:L40:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs_rebuttal/reviewD_%A_%a.log
PY=~/miniconda3/envs/unlearning/bin/python
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
NAMES=(unfiltered e2e-strong-filter unfiltered-cb unfiltered-cb-lat)
N=${NAMES[$SLURM_ARRAY_TASK_ID]}
T=/tmp/$USER/reviewD_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export HF_HUB_CACHE=$T/hub
mkdir -p "$T"; trap 'rm -rf "$T"' EXIT
echo "=== $N on $(hostname) at $(date)"
if [ -z "$PILOT" ] && [ -s inside_out_out/di_$N/bio_ao_hs.size ]; then echo "=== $N already done"; exit 0; fi
until dd if=/dev/zero of=$HOME/qprobe_reviewD bs=1M count=4096 status=none 2>/dev/null; do
  rm -f $HOME/qprobe_reviewD; echo "[$(date +%T)] waiting for 4 GB of quota"; sleep 900; done
rm -f $HOME/qprobe_reviewD
for i in 1 2 3; do
  $PY -c "from huggingface_hub import snapshot_download as s; s('EleutherAI/deep-ignorance-$N', allow_patterns=['*.json','*.safetensors','tokenizer*'])" && break
  echo "download retry $i"; sleep 60
done
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
PROMPT=$PROMPT $PY -W ignore plots/rebuttal/di_extract.py "$N" ${PILOT:+pilot} || { echo "=== $N FAILED"; exit 1; }
echo "=== $N exit 0 at $(date)"
