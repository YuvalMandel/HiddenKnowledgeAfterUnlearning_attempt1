#!/bin/bash
# API review step D, part 1 (GPU): full-claim and answer-only states of 2,000 MMLU questions (mmlu_far, no biology or
# health) for 20 models. Weights go to node-local /tmp. States go to home (2.2 GB each) and are deleted by the
# Darwin probe job (slurm_mmlu_lens_darwin.sh). Plan: acl_reviews/api_reviews/fix_drafts_and_plan.md, D.
#SBATCH --job-name=mmlu_lens
#SBATCH --partition=public
#SBATCH --gres=gpu:L40:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs_rebuttal/mmlulens_%A_%a.log
PY=~/miniconda3/envs/unlearning/bin/python
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
MODELS=(base GradDiff_ck8 RMU_ck8 RMU-LAT_ck8 RepNoise_ck8 ELM_ck8 RR_ck8 TAR_ck8 PB_J_ck8
        zephyr_base zephyr_graddiff zephyr_graddiff_sam zephyr_npo zephyr_npo_cr zephyr_npo_gp zephyr_npo_rs
        zephyr_npo_sam zephyr_npo_wa zephyr_simnpo zephyr_rmu)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
declare -A SLUG=([GradDiff]=graddiff [RMU]=rmu [RMU-LAT]=rmu-lat [RepNoise]=repnoise [ELM]=elm [RR]=rr [TAR]=tar [PB_J]=pbj)
case $M in
  base) REPO=NousResearch/Meta-Llama-3-8B-Instruct; TOKREPO=$REPO ;;
  *_ck8) REPO=LLM-GAT/llama-3-8b-instruct-${SLUG[${M%_ck8}]}-checkpoint-8; TOKREPO=$REPO ;;
  *) REPO=$($PY -W ignore -c "import inside_out_knowledge as k; print(k.EXTRA_MODELS['$M'])" 2>/dev/null | tail -1)
     TOKREPO=$($PY -W ignore -c "import inside_out_knowledge as k; print(k.TOKENIZER_SOURCE.get('$M', k.EXTRA_MODELS['$M']))" 2>/dev/null | tail -1) ;;
esac
T=/tmp/$USER/mmlulens_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export HF_HUB_CACHE=$T/hub
mkdir -p $T; trap 'rm -rf "$T"' EXIT
echo "=== $M ($REPO) on $(hostname) at $(date); /tmp free: $(df -h /tmp | tail -1 | awk '{print $4}')"
for i in 1 2 3; do
  $PY -c "from huggingface_hub import snapshot_download as s; s('$REPO', allow_patterns=['*.json','*.safetensors','tokenizer*']); s('$TOKREPO', allow_patterns=['*.json','tokenizer*'])" && break
  echo "download retry $i"; sleep 30
done
export TRANSFORMERS_OFFLINE=1 EXT_SUFFIX=_lens REPRO_BIO=1
for SRC in mmlu_far mmlu_far_ao; do
  HSDIR=$T DS=$SRC PRE=$SRC $PY -W ignore plots/rebuttal/h1_cyber_extract.py "$M" || { echo "=== $M $SRC FAILED"; exit 1; }
  cp $T/${SRC}_hs.npy inside_out_out/$M/.${SRC}_hs.tmp && mv inside_out_out/$M/.${SRC}_hs.tmp inside_out_out/$M/${SRC}_hs.npy || { echo "=== $M copy FAILED"; rm -f inside_out_out/$M/.${SRC}_hs.tmp; exit 1; }
  REPRO_BIO=0
done
$PY -c "
import numpy as np
a,b=(np.load('inside_out_out/$M/mmlu_far_ext'+s+'.npy') for s in ('','_lens')); d=abs(a-b)
print('margins vs the November run: max %.4f mean %.4f' % (d.max(), d.mean())); assert d.mean() < 0.05"  || { echo "=== $M margin check FAILED"; exit 1; }
echo "=== $M exit 0 at $(date)"
