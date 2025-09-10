#!/bin/bash
OMP_NUM_THREADS=1 python -m cleanrl_utils.benchmark \
    --env-ids HalfCheetah-v4 \
    --command "python cleanrl/sac_ae_continuous_action.py --total-timesteps 2000000" \
    --num-seeds 1 \
    --workers 9 \
    --slurm-gpus-per-task 1 \
    --slurm-ntasks 1 \
    --slurm-total-cpus 10 \
    --slurm-template-path cleanrl_1gpu.slurm_template