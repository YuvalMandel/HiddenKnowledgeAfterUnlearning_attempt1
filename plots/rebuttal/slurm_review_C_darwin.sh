#!/bin/bash
# Mock-review compute plan, step C (acl_reviews/compute_plan.md), Darwin CPU, states already in home.
#   SET=c2     review_compute_C2.py (same-probe answer-only K, MLP probe) for the 14 models with both states
#              sbatch --export=ALL,SET=c2 --array=0-13 plots/rebuttal/slurm_review_C_darwin.sh
#   SET=repro  fold seed 42 for the base model, full and answer-only claims: must reproduce the published K
#              sbatch --export=ALL,SET=repro --array=0-1 plots/rebuttal/slurm_review_C_darwin.sh
#   SET=seeds  fold seeds 1-4, full and answer-only claims, 9 Llama models (72 tasks)
#              sbatch --export=ALL,SET=seeds --array=0-71%12 plots/rebuttal/slurm_review_C_darwin.sh
# Outputs never overwrite the published files (FOLD_SEED suffixes, review_C2.npz). Resumable (the probe sweep is).
#SBATCH --job-name=review_C
#SBATCH --partition=public
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --time=36:00:00
#SBATCH --exclude=galileo3
#SBATCH --output=logs_rebuttal/reviewC_%x_%A_%a.log
PY=~/miniconda3/envs/unlearning/bin/python
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
LLAMA=(base GradDiff_ck8 RMU_ck8 RMU-LAT_ck8 RepNoise_ck8 ELM_ck8 RR_ck8 TAR_ck8 PB_J_ck8)
BOTH=("${LLAMA[@]}" zephyr_base zephyr_rmu zephyr_graddiff zephyr_graddiff_sam zephyr_npo)
i=$SLURM_ARRAY_TASK_ID
echo "=== $SET task $i on $(hostname) at $(date)"
case $SET in
  c2)    $PY -W ignore plots/rebuttal/review_compute_C2.py "${BOTH[$i]}" || exit 1 ;;
  repro) F=$([ $i = 0 ] && echo bio_hs.npy || echo bio_ao_hs.npy)
         FOLD_SEED=42 $PY -W ignore plots/rebuttal/leace_length_probe.py base $F orig || exit 1 ;;
  di)    # step D probes: sbatch --export=ALL,SET=di --array=0-7 ... (4 Deep Ignorance models x full / answer-only)
         DI=(di_unfiltered di_e2e-strong-filter di_unfiltered-cb di_unfiltered-cb-lat)
         F=$([ $((i % 2)) = 0 ] && echo bio_hs.npy || echo bio_ao_hs.npy)
         $PY -W ignore plots/rebuttal/leace_length_probe.py "${DI[$((i / 2))]}" $F orig || exit 1 ;;
  seeds) M=${LLAMA[$((i / 8))]}; S=$(( (i % 8) / 2 + 1 )); F=$([ $((i % 2)) = 0 ] && echo bio_hs.npy || echo bio_ao_hs.npy)
         echo "--- $M seed $S $F"
         FOLD_SEED=$S $PY -W ignore plots/rebuttal/leace_length_probe.py "$M" $F orig || exit 1 ;;
esac
echo "=== exit 0 at $(date)"
