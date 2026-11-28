#!/bin/bash
# ACL revamp GPU runs (acl_revamp_plan.md, experiments 5-7). SET picks the model list:
#   SET=ck     answer-only WMDP-Bio states for the 8 LLM-GAT methods at checkpoints 1-7 (56 tasks, L40)
#   SET=fam    answer-only WMDP-Cyber states + native WMDP-Bio MCQ for Zephyr/Mixtral/Yi base and RMU
#              (6 tasks: 0-1 L40, 2-5 H200)
#   SET=optml  native WMDP-Bio MCQ for the 9 Llama and 9 Zephyr OPTML models (18 tasks, L40)
# Weights go to node /tmp and are deleted on exit. States files (1.4-7 GB) are written to home and deleted by
# slurm_acl_probe_darwin.sh on Darwin once its probe is done (that job waits for the .size marker this one writes).
# Every step is skipped when its output exists (preempted tasks requeue and resume).
# Submit (repo root):
#   sbatch --export=ALL,SET=ck --array=0-55%3 plots/rebuttal/slurm_acl_gpu_newton.sh
#   sbatch --export=ALL,SET=fam --array=0-1 plots/rebuttal/slurm_acl_gpu_newton.sh
#   sbatch --export=ALL,SET=fam --gres=gpu:H200:1 --mem=200G --time=10:00:00 --array=2-5%1 plots/rebuttal/slurm_acl_gpu_newton.sh
#   sbatch --export=ALL,SET=optml --array=0-17%2 plots/rebuttal/slurm_acl_gpu_newton.sh
#SBATCH --job-name=acl_gpu
#SBATCH --partition=public
#SBATCH --gres=gpu:L40:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs_rebuttal/aclgpu_%x_%A_%a.log
PY=~/miniconda3/envs/unlearning/bin/python
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
. plots/rebuttal/acl_models.sh
M=$(acl_model "$SET" "$SLURM_ARRAY_TASK_ID")
D=inside_out_out/$M
T=/tmp/$USER/aclgpu_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export HF_HUB_CACHE=$T/hub
mkdir -p "$T" results/native_mcq_full
trap 'rm -rf "$T"' EXIT
echo "=== $SET $M on $(hostname) at $(date); /tmp free: $(df -h /tmp | tail -1 | awk '{print $4}')"

if [ "$SET" = ck ] || [ "$SET" = ckmcq ]; then
  # ckmcq (mock-review step E): native WMDP-Bio MCQ only, for the 56 checkpoints t=1..7 (same index order as ck)
  DOM=bio; NEED_AO=$([ "$SET" = ck ] && echo 1 || echo 0); NEED_MCQ=$([ "$SET" = ckmcq ] && echo 1 || echo 0)
  declare -A SLUG=([GradDiff]=graddiff [RMU]=rmu [RMU-LAT]=rmu-lat [RepNoise]=repnoise [ELM]=elm [RR]=rr [TAR]=tar [PB_J]=pbj)
  REPO=LLM-GAT/llama-3-8b-instruct-${SLUG[${M%_ck*}]}-checkpoint-${M##*_ck}; TOKREPO=$REPO
else
  DOM=cyber; NEED_AO=$([ "$SET" = fam ] && echo 1 || echo 0); NEED_MCQ=1
  REPO=$($PY -W ignore -c "import inside_out_knowledge as k; print(k.EXTRA_MODELS['$M'])" 2>/dev/null | tail -1)
  TOKREPO=$($PY -W ignore -c "import inside_out_knowledge as k; print(k.TOKENIZER_SOURCE.get('$M', k.EXTRA_MODELS['$M']))" 2>/dev/null | tail -1)
fi
if [ -e "$D/${DOM}_ao_hs_probe.npz" ]; then NEED_AO=0
elif [ -s "$D/${DOM}_ao_hs.size" ] && [ "$(stat -c %s $D/${DOM}_ao_hs.npy 2>/dev/null)" = "$(cat $D/${DOM}_ao_hs.size)" ]; then NEED_AO=0; fi
[ -e "results/native_mcq_full/$M.npy" ] && NEED_MCQ=0
[ $NEED_AO = 0 ] && [ $NEED_MCQ = 0 ] && { echo "=== $M nothing to do"; exit 0; }

# quota guard (Newton and Darwin share one home quota): 8 GB must be writable before a states file (<= 7 GB) lands
# there. Staggered so parallel tasks do not fill the quota with their probe files at the same moment.
sleep $((RANDOM % 120))
until dd if=/dev/zero of=$HOME/qprobe_acl_${SET}_$SLURM_ARRAY_TASK_ID bs=1M count=8192 status=none 2>/dev/null; do
  rm -f $HOME/qprobe_acl_${SET}_$SLURM_ARRAY_TASK_ID; echo "[$(date +%T)] waiting for 8 GB of quota"; sleep 900; done
rm -f $HOME/qprobe_acl_${SET}_$SLURM_ARRAY_TASK_ID

for i in 1 2 3; do
  $PY -c "from huggingface_hub import snapshot_download as s; s('$REPO', allow_patterns=['*.json','*.jinja','*.safetensors','tokenizer*','*.model']); s('$TOKREPO', allow_patterns=['*.json','*.jinja','tokenizer*','*.model'])" && break
  echo "download retry $i"; sleep 60
done
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
snap() { ls -d $HF_HUB_CACHE/models--${1//\//--}/snapshots/* | head -1; }

if [ $NEED_AO = 1 ]; then
  echo "--- answer-only $DOM states"
  if [ "$SET" = ck ]; then
    $PY -W ignore plots/rebuttal/h1_answer_only_extract.py "$M" || { echo "=== $M ao FAILED"; exit 1; }
  else
    DOMAIN=$DOM $PY -W ignore plots/rebuttal/p1_ao_extract.py "$M" || { echo "=== $M ao FAILED"; exit 1; }
  fi
  stat -c %s "$D/${DOM}_ao_hs.npy" > "$D/${DOM}_ao_hs.size"      # marks the states file as complete
fi
if [ $NEED_MCQ = 1 ]; then
  echo "--- native MCQ"
  $PY -W ignore plots/rebuttal/native_mcq_full.py "$M" "$(snap $REPO)" "$(snap $TOKREPO)" || { echo "=== $M mcq FAILED"; exit 1; }
fi
echo "=== $M exit 0 at $(date)"
