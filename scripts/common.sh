# Shared tuning flags; source with MIMM_COMMON_ONLY=1 for other estimators.
TUNING=(--n-alphas "${N_ALPHAS:-81}" --alpha-min-ratio "${ALPHA_MIN_RATIO:-1e-8}" --relative-tol "${RELATIVE_TOL:-1e-3}" --tol "${TOL:-1e-6}")
if [[ ${MIMM_COMMON_ONLY:-0} == 1 ]]; then return; fi
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1
PYTHON=${PYTHON:-python}
DEVICES=${DEVICES:-cuda:0,cuda:1,cuda:2,cuda:3}
PARALLEL_MODE=${PARALLEL_MODE:-block-warm}
SPARSE=(--group-mode "${GROUP_MODE:-edge}" --weights "${GROUP_WEIGHTS:-unit}" --hac "${HAC:-nw}" --devices "$DEVICES" --parallel-mode "$PARALLEL_MODE" --refine-rounds "${REFINE_ROUNDS:-0}" --refine-points "${REFINE_POINTS:-4}" --refine-max-intervals "${REFINE_MAX_INTERVALS:-8}" --path-solver "${PATH_SOLVER:-prox-newton}" --design-mode "${DESIGN_MODE:-cached}" --save-level "${SAVE_LEVEL:-full}" --save-log --checkpoint-every "${CHECKPOINT_EVERY:-1}" "${TUNING[@]}")

if [[ ${SAVE_FIGURES:-1} == 1 ]]; then SPARSE+=(--save-figures); fi

# Omitted flags must reach Python as omitted, so input series count sets defaults.
if [[ -n ${SELF_RIDGE:-} ]]; then SPARSE+=(--self-ridge "$SELF_RIDGE"); fi
if [[ -n ${OTHER_RIDGE:-} ]]; then SPARSE+=(--other-ridge "$OTHER_RIDGE"); fi
if [[ -n ${MIMM_REFIT_RIDGE:-} ]]; then SPARSE+=(--refit-ridge "$MIMM_REFIT_RIDGE"); fi
SPARSE+=(--chunk-size "${CHUNK_SIZE:-8192}")

printf "[launch] devices=%s, parallel=%s, design=%s, chunk=%s\n" "$DEVICES" "$PARALLEL_MODE" "${DESIGN_MODE:-cached}" "${CHUNK_SIZE:-8192}" >&2
