
# nohup bash exp4-1.sh > exp4-1b.log 2>&1 &

#exp4-1 flip bits
# FLIP_BITS=(1 2 4 8 16 32 64 128 256 512 1024 2048 4096 8192) 
# for fb in ${FLIP_BITS[@]}; do
#     python3 stable_hc.py \
#         --input /home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/SKC-0_R0.pt \
#         --sparsity 0.5 \
#         --flip_bits $fb \
#         --candidates 16 \
#         --total_steps 20000 \
#         --output_dir ./results-delta0/exp4-1_flipbits/ \
#         --min_delta 0
# done

FLIP_BITS=(8 4) 
for fb in ${FLIP_BITS[@]}; do
    python3 stable_hc.py \
        --input /home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/SKC-0_R0.pt \
        --sparsity 0.5 \
        --flip_bits $fb \
        --candidates 16 \
        --total_steps 50000 \
        --output_dir ./results-delta0/exp4-1_flipbits/ \
        --min_delta 0
done