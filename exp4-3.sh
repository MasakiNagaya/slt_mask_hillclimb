# nohup bash exp4-3.sh > exp4-3.log 2>&1 &
#exp4-3 sparsity * frozen rate
#!/bin/bash
sp=0.5
L=(0.0 0.1 0.2 0.3 0.4)
P=(0.0 0.1 0.2 0.3 0.4)
for p in ${P[@]}; do
  for l in ${L[@]}; do
        python3 stable_hc.py \
            --input /home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/SKC-0_R0.pt \
            --sparsity $sp --flip_bits 64 --candidates 16 --total_steps 2000 \
            --output_dir ./results-delta0/exp4-3_frozen/ \
            --p_ratio $p --l_ratio $l \
            --freeze_mode score_extreme --score_signed \
            --min_delta 0
    done
done
