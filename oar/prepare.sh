#!/bin/bash
# Section 7.3, step 1 as an OAR job (Grid'5000): generates data_retrieval/.
# Submit from retrieval_classification/, with mpeg7shapeB.tar.gz in it:
#   oarsub -S ./oar/prepare.sh
# Edit the queue, the conda installation and the environment name below.
#OAR -n cmd_retrieval_prepare
#OAR -q abaca
#OAR -l host=1/core=1,walltime=1:00:00
#OAR -O prepare_%jobid%.out
#OAR -E prepare_%jobid%.err

CONDA_SH=$HOME/miniconda3/etc/profile.d/conda.sh
CONDA_ENV=cmd

source "$CONDA_SH"
conda activate "$CONDA_ENV"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}

python make_bifiltrations.py --archive mpeg7shapeB.tar.gz --out data_retrieval
