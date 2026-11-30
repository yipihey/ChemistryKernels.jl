#!/bin/bash
# usage: jrun.sh script.jl [args]  -- GPU foreground under lock, node 6
cd /zpool/nvme/data/tabel_scratch/chem_jac
flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 julia -t 2 --project=/zpool/nvme/data/tabel_scratch/chem_unified/env_cuda "$@"
