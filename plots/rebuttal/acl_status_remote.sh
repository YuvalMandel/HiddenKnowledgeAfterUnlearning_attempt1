#!/bin/bash
# Prints one line per ACL revamp task: SET IDX MODEL STATES PROBE MCQ LOG  (y/n/-, LOG = ok|FAILED|running|none)
# Run on Newton or Darwin (same home). Used by acl_status.py.
cd ~/LLMSecurity/HiddenKnowledgeAfterUnlearning_attempt1
. plots/rebuttal/acl_models.sh
for SET in ck fam optml; do
  case $SET in ck) N=56; DOM=bio ;; fam) N=6; DOM=cyber ;; optml) N=18; DOM=- ;; esac
  for ((i = 0; i < N; i++)); do
    M=$(acl_model $SET $i); D=inside_out_out/$M
    if [ $SET = optml ]; then ST=-; PR=-
    else
      PR=$([ -e $D/${DOM}_ao_hs_probe.npz ] && echo y || echo n)
      ST=$([ $PR = y ] || [ -s $D/${DOM}_ao_hs.size ] && echo y || echo n)
    fi
    MC=$([ $SET = ck ] && echo - || { [ -e results/native_mcq_full/$M.npy ] && echo y || echo n; })
    L=$(ls -t logs_rebuttal/aclgpu_*_${i}.log 2>/dev/null | xargs -r grep -l "=== $SET $M " 2>/dev/null | head -1)
    if [ -z "$L" ]; then LG=none
    elif grep -q -E "FAILED|Traceback" $L; then LG=FAILED:$L
    elif grep -q -E "exit 0|nothing to do" $L; then LG=ok
    else LG=running; fi
    P=$(ls -t logs_rebuttal/aclprobe_*_${i}.log 2>/dev/null | xargs -r grep -l "=== $SET $M " 2>/dev/null | head -1)
    [ -n "$P" ] && grep -q -E "FAILED|Traceback" $P && LG="$LG,PROBE_FAILED:$P"
    echo "$SET $i $M $ST $PR $MC $LG"
  done
done
echo "QUEUE $(/usr/local/bin/squeue -u $USER -h -o '%i %T %M' 2>/dev/null | awk '{print $2}' | sort | uniq -c | tr '\n' ' ')"
