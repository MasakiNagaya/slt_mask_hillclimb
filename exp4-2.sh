# nohup bash exp4-2.sh > exp4-2.log 2>&1 &
#exp4-2 sparsity * frozen rate
#!/bin/bash
SPARSITIES=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)

for seed in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    for sp in ${SPARSITIES[@]}; do
        python3 stable_hc.py --input /home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/SKC-0_R0.pt \
            --sparsity $sp --flip_bits 64 --candidates 16 --total_steps 1000 \
            --output_dir ./results-delta0/exp4-2_sparsity-f=0/seed_$seed/ --seed $seed \
            --min_delta 0
    done
done
