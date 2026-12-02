#!/bin/bash
# Three AI reviewers for the ACL paper on Darwin's login node (adapted from run_dac_reviewers.sh of the HTM repo).
# ~/acl_review holds paper/ (paper.pdf, paper.txt only) and prompt.txt (acl_reviews/api_reviewer_prompt.txt).
# The key comes from ~/.anthropic_key, which this script deletes as soon as it has read it. Run it from your own ssh session.
set -u
D=~/acl_review
cd "$D" || exit 1
mkdir -p out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate claude || exit 1
export PATH="$PATH:$HOME/miniconda3/envs/tex/bin"   # pdftoppm, for reading the PDF
[ -f ~/.anthropic_key ] || { echo "no ~/.anthropic_key" | tee -a out/log.txt; exit 1; }
source ~/.anthropic_key
rm -f ~/.anthropic_key
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "the key file was empty" | tee -a out/log.txt; exit 1; }
export ANTHROPIC_API_KEY
MODEL=${MODEL:-claude-opus-5-5}; EFFORT=${EFFORT:-high}; ROUND=${ROUND:-$(date +%m%d-%H%M)}
TAG=${ROUND}_${MODEL#claude-}
who=("machine unlearning and LLM safety" "probing and interpretability of language models"
     "evaluation methodology and statistics in NLP")
echo "[$(date '+%F %T')] round $TAG started, paper $(stat -c '%y %s' paper/paper.pdf)" >> out/log.txt
for i in 0 1 2; do
    n=$((i + 1))
    { printf 'Your expertise: %s.\n' "${who[$i]}"; cat prompt.txt; } > "out/in_$n.txt"
    (
        cd paper
        t=$(date +%s)
        claude --bare -p --model "$MODEL" --effort "$EFFORT" --allowedTools Read,Glob,Grep \
            < "../out/in_$n.txt" > "../out/ai_review_${TAG}_$n.md" 2> "../out/err_${TAG}_$n.txt"
        rc=$?
        echo "[$(date '+%F %T')] reviewer $n exit=$rc minutes=$(( ($(date +%s) - t) / 60 )) bytes=$(wc -c < "../out/ai_review_${TAG}_$n.md")" >> ../out/log.txt
    ) &
done
wait
unset ANTHROPIC_API_KEY
echo "[$(date '+%F %T')] round $TAG done" >> out/log.txt
