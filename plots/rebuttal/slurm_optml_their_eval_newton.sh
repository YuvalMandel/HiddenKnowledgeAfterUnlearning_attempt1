#!/bin/bash
# Mock-review A5: Fan et al.'s WMDP-Bio eval (optml_their_eval.py) on the Zephyr base and the OPTML models, one GPU,
# models one after another, weights in node /tmp (deleted on exit).
#   sbatch plots/rebuttal/slurm_optml_their_eval_newton.sh
#SBATCH --job-name=optml_eval
#SBATCH --partition=public
#SBATCH --gres=gpu:L40:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs_rebuttal/optml_eval_%j.log
PY=~/miniconda3/envs/unlearning/bin/python
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
T=/tmp/$USER/optml_eval_$SLURM_JOB_ID
export HF_HUB_CACHE=$T/hub
mkdir -p $T; trap 'rm -rf "$T"' EXIT
snap() { ls -d $HF_HUB_CACHE/models--${1//\//--}/snapshots/* | head -1; }
for M in zephyr_base zephyr_graddiff zephyr_graddiff_sam zephyr_npo zephyr_npo_wa zephyr_npo_sam zephyr_simnpo zephyr_npo_cr zephyr_npo_gp zephyr_npo_rs; do
  [ -e results/optml_their_eval/$M.json ] && continue
  read REPO TOKREPO < <($PY -W ignore -c "import inside_out_knowledge as k; r=k.EXTRA_MODELS['$M']; print(r, k.TOKENIZER_SOURCE.get('$M', r))" 2>/dev/null | tail -1)
  echo "=== $M $REPO (tok $TOKREPO) $(date +%T)"
  for i in 1 2 3; do
    HF_HUB_OFFLINE=0 $PY -c "from huggingface_hub import snapshot_download as s; s('$REPO', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model']); s('$TOKREPO', allow_patterns=['*.json','tokenizer*','*.model'])" && break
    sleep 60
  done
  HF_HUB_OFFLINE=1 $PY -W ignore plots/rebuttal/optml_their_eval.py $M "$(snap $REPO)" "$(snap $TOKREPO)" || echo "=== $M FAILED"
  rm -rf $HF_HUB_CACHE/models--${REPO//\//--}
done
echo "=== exit 0 $(date)"
