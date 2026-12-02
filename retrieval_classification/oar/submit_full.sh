#!/bin/bash
# Section 7.3, full run on Grid'5000 (OAR): one job per chunk of pairs, 1 core
# each. Interrupted chunks can be resubmitted and resume where they stopped.
# Run from retrieval_classification/ on the frontend, after make_bifiltrations.py:
#   bash oar/submit_full.sh
# Edit the queue, the conda installation, the environment name and the path of
# matching_dist (built with ../third_party/hera_time_limit.patch) below.

N_CHUNKS=100
WALLTIME=8:00:00
QUEUE=abaca
CONDA_SH=$HOME/miniconda3/etc/profile.d/conda.sh
CONDA_ENV=cmd
BASE=$PWD
HERA=$(cd .. && pwd)/hera-master/build/matching/matching_dist

N_PAIRS=$(( $(wc -l < $BASE/data_retrieval/pairs.csv) - 1 ))
echo "pairs: $N_PAIRS, jobs: $N_CHUNKS, walltime: $WALLTIME"

mkdir -p $BASE/logs $BASE/jobs $BASE/results

for k in $(seq 0 $((N_CHUNKS - 1))); do
    script=$BASE/jobs/chunk_${k}.sh
    cat > "$script" <<EOS
#!/bin/bash
#OAR -n cmdretr_${k}
#OAR -q ${QUEUE}
#OAR -l host=1/core=1,walltime=${WALLTIME}
#OAR -O $BASE/logs/chunk_${k}.out
#OAR -E $BASE/logs/chunk_${k}.err

source $CONDA_SH
conda activate $CONDA_ENV
export LD_LIBRARY_PATH=\$CONDA_PREFIX/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
cd $BASE
python run_chunk.py --chunk ${k} --n-chunks ${N_CHUNKS} --hera $HERA
EOS
    chmod +x "$script"
    oarsub -S "$script"
done
