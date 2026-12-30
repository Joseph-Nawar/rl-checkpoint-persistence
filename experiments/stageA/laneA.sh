t=$1; n=$2; sd=$3
for gr in 1 2; do for lr in 1e-4 2.5e-4 5e-4 1e-3; do TASK=$t LR=$lr GR=$gr ../env/bin/python -W ignore tune.py tune_${n}_${lr}_$gr.npz $sd 8 >> tune_$n.log 2>&1; done; done
