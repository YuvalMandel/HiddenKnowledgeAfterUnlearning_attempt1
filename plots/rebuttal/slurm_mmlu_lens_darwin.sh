#!/bin/bash
# API review step D, part 2 (CPU): the paper's probe (leace_length_probe.py, condition orig) on the MMLU states.
# Array index = model * 2 + (0 full, 1 answer-only). Deletes the states when the probe file is written.
#SBATCH --job-name=mmlu_probe
#SBATCH --partition=public
#SBATCH --exclude=galileo3
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=20:00:00
#SBATCH --output=logs_rebuttal/mmluprobe_%A_%a.log
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
MODELS=(base GradDiff_ck8 RMU_ck8 RMU-LAT_ck8 RepNoise_ck8 ELM_ck8 RR_ck8 TAR_ck8 PB_J_ck8
        zephyr_base zephyr_graddiff zephyr_graddiff_sam zephyr_npo zephyr_npo_cr zephyr_npo_gp zephyr_npo_rs
        zephyr_npo_sam zephyr_npo_wa zephyr_simnpo zephyr_rmu)
M=${MODELS[$((SLURM_ARRAY_TASK_ID / 2))]}
F=mmlu_far; [ $((SLURM_ARRAY_TASK_ID % 2)) = 1 ] && F=mmlu_far_ao
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 DOMAIN=mmlu_far
echo "=== $M $F on $(hostname) at $(date)"
~/miniconda3/envs/unlearning/bin/python -W ignore plots/rebuttal/leace_length_probe.py $M ${F}_hs.npy orig || { echo "=== $M $F FAILED"; exit 1; }
[ "$KEEP" = 1 ] || rm -f inside_out_out/$M/${F}_hs.npy 
echo "=== $M $F exit 0 at $(date)"
