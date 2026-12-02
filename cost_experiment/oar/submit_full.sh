#!/bin/bash
# Section 7.1, full run on Grid'5000 (OAR): one job per chunk of pairs, 1 core
# each. Walltime = 4 hours per pair in the chunk (the time limit of Hera is
# 30 minutes per run, and each pair has 8 runs).
# Run from cost_experiment/ on the frontend, after make_bifiltrations.py:
#   bash oar/submit_full.sh
# Edit the queue, the conda installation and the environment name below.

N_CHUNKS=100
QUEUE=abaca
CONDA_SH=$HOME/miniconda3/etc/profile.d/conda.sh
CONDA_ENV=cmd
BASE=$PWD

N_PAIRS=$(( $(wc -l < $BASE/data_cost/pairs_synthetic.csv) + $(wc -l < $BASE/data_cost/pairs_attractors.csv) - 2 ))
PER_JOB=$(( (N_PAIRS + N_CHUNKS - 1) / N_CHUNKS ))
WALLTIME=$(( 4 * PER_JOB )):00:00
echo "pairs: $N_PAIRS, jobs: $N_CHUNKS, pairs per job: $PER_JOB, walltime: $WALLTIME"

mkdir -p $BASE/logs $BASE/jobs $BASE/results

for k in $(seq 0 $((N_CHUNKS - 1))); do
    script=$BASE/jobs/chunk_${k}.sh
    cat > "$script" <<EOS
#!/bin/bash
#OAR -n cmdcost_${k}
#OAR -q ${QUEUE}
#OAR -l host=1/core=1,walltime=${WALLTIME}
#OAR -O $BASE/logs/chunk_${k}.out
#OAR -E $BASE/logs/chunk_${k}.err

source $CONDA_SH
conda activate $CONDA_ENV
export LD_LIBRARY_PATH=\$CONDA_PREFIX/lib:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
cd $BASE
python run_chunk.py --chunk ${k} --n-chunks ${N_CHUNKS}
EOS
    chmod +x "$script"
    oarsub -S "$script"
done
