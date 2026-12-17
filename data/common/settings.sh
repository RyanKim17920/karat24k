# Default values of the data build. The shell scripts source this file and settings.py reads it, so every line is a plain NAME=value.
# The variables GOLDEN_DATA and NPROC, or the arguments of a script, replace a default.
DEFAULT_GOLDEN_DATA=./data_cache         # data root of Stage 0 and run_all.sh
DEFAULT_GOLDEN_SUBDIR=_work/golden_data  # data root of the stages, below $DATA_DIR
DEFAULT_WORKERS=8                        # NPROC of a single script and of stages 05 and 07
DEFAULT_WORKERS_STAGE=16                 # NPROC of stages 01 to 04
DEFAULT_WORKERS_FULL=32                  # NPROC of build_stage0.sh and run_all.sh
DEFAULT_WORKERS_DECON=16                 # NPROC of the decontamination decisions
DEFAULT_WORKERS_SCAN=24                  # NPROC of the decontamination scan
# Not defaults but part of the recipe: these scripts interleave documents over their workers, so another number changes the document order.
POOL_WORKERS=32                          # data/pipeline/pool.py
PREP_WORKERS=16                          # data/base/prep_*.py
