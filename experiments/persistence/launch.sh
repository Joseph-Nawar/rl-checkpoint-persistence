T0=$(date +%s)
run(){ g=$1 t=$2 s=$3; for a in "full:1" "quarter:0.25"; do n=${a%%:*} f=${a##*:}; [ $(( $(date +%s)-T0 )) -gt 36000 ] && { echo "limit before $g $n" >> conf/limit.txt; return; }
 TASK=$t LR=5e-3 CH=10 SCHED=const UPD=360 LR2F=$f ../env/bin/python -W ignore cont.py conf/${g}_$n.npz $s > conf/${g}_$n.log 2>&1 || echo "FAILED $g $n" >> conf/failed.txt; done; }
mkdir -p conf; run breakout minatar-breakout 9201; run space minatar-space_invaders 9203; run snake Snake-v1 9204; run seaquest minatar-seaquest 9202; echo finished > conf/finished.txt
