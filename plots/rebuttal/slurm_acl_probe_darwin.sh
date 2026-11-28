#!/bin/bash
# ACL revamp, CPU half of slurm_acl_gpu_newton.sh, on Darwin (Newton rejects CPU-only jobs; same home): the paper's answer-only probe (leace_length_probe.py
# <m> <dom>_ao_hs.npy orig, best layer and C by validation AUC) on the states the GPU task wrote, then the
# states file is deleted from home. SET=ck (bio, 56 tasks) or SET=fam (cyber, 6 tasks), same indices.
# Task i waits until GPU task i has marked its states file complete (<dom>_ao_hs.size), then probes.
#   sbatch --export=ALL,SET=ck --array=0-55%6 plots/rebuttal/slurm_acl_probe_darwin.sh      (on Darwin)
#   sbatch --export=ALL,SET=fam --array=0-5 plots/rebuttal/slurm_acl_probe_darwin.sh
#SBATCH --job-name=acl_probe
#SBATCH --partition=public
#SBATCH --mem=96G
#SBATCH --cpus-per-task=16
#SBATCH --time=36:00:00
#SBATCH --exclude=galileo3
#SBATCH --output=logs_rebuttal/aclprobe_%x_%A_%a.log
PY=~/miniconda3/envs/unlearning/bin/python
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
. plots/rebuttal/acl_models.sh
M=$(acl_model "$SET" "$SLURM_ARRAY_TASK_ID")
DOM=$([ "$SET" = ck ] && echo bio || echo cyber)
D=inside_out_out/$M
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
echo "=== $SET $M ($DOM) on $(hostname) at $(date)"
if [ ! -e "$D/${DOM}_ao_hs_probe.npz" ]; then
  until [ -s "$D/${DOM}_ao_hs.size" ] && [ "$(stat -c %s $D/${DOM}_ao_hs.npy 2>/dev/null)" = "$(cat $D/${DOM}_ao_hs.size)" ]; do sleep 300; done
  echo "--- states ready at $(date)"
  DOMAIN=$DOM $PY -W ignore plots/rebuttal/leace_length_probe.py "$M" ${DOM}_ao_hs.npy orig || { echo "=== $M probe FAILED"; exit 1; }
fi
rm -f "$D/${DOM}_ao_hs.npy" "$D/${DOM}_ao_hs.size"
echo "=== $M exit 0 at $(date)"
