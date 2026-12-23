_lb_dir="@{rhodir}"; _lb_budget=@{budget_s}; _lb_min=@{min_time}; _lb_discard=@{discard}; _lb_guard=@{guard}; _lb_gt=0
# graceful_stop_before_limit: 0 off, 1 on for the launch that finds a non-empty mitim_last_element, 2 on for every launch (no continuations)
_lb_gs=@{graceful}; _lb_gs_k=@{graceful_intervals}; _lb_gs_min=@{graceful_min_margin_s}; _lb_gs_q=0; _lb_gs_end=0; _lb_gs_m1=0; _lb_gs_m2=0; _lb_gs_done=0; _lb_why=""
set -m 2>/dev/null
# a stop request applies to this launch only (a leftover one would end it at the first restart write)
rm -f "$_lb_dir/mitim_stop"
(( _lb_gs == 2 )) && echo 1 > "$_lb_dir/mitim_last_element"
(
@{cgyro_cmd}
) & _lb_pid=$!
_lb_t0=$(date +%s)
# tag history for cgyro_restart_validate.sh: the last two valid out.cgyro.tag contents, newest first. A
# restart write the filesystem dropped leaves a broken tag and the tag of bin.cgyro.restart.old in .mitim_tag_last
_lb_tagl=$(cat "$_lb_dir/.mitim_tag_last" 2>/dev/null)
_lb_mt() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null; }
# wall seconds this job has left (squeue %L: [D-]HH:MM:SS or MM:SS); nothing when unknown (UNLIMITED, no SLURM)
_lb_left() {
    local id=${SLURM_JOB_ID:-}
    [ -n "${SLURM_ARRAY_JOB_ID:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && id=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
    [ -n "$id" ] && command -v squeue >/dev/null 2>&1 || return 0
    $(command -v timeout >/dev/null 2>&1 && echo "timeout 30") squeue -h -j "$id" -o %L 2>/dev/null | awk 'NR == 1 {
        s = $1; d = 0
        if (s ~ /^[0-9]+-/) { d = substr(s, 1, index(s, "-") - 1); s = substr(s, index(s, "-") + 1) }
        n = split(s, p, ":"); if (n < 2 || n > 3) exit
        for (i = 1; i <= n; i++) if (p[i] !~ /^[0-9]+$/) exit
        print d * 86400 + (n == 3 ? p[1] * 3600 + p[2] * 60 + p[3] : p[1] * 60 + p[2]) }'
}
_lb_tree() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; _lb_tree "$c"; done; }
# TERM the launch and wait until its whole process tree is gone: mpirun/prterun puts every rank in
# its own process group, so the group kill alone returns while ranks still hold the node/GPUs
_lb_kill() {
    local pids="$_lb_pid $(_lb_tree $_lb_pid)" i
    kill -TERM -- -$_lb_pid 2>/dev/null || pkill -TERM -P $_lb_pid
    for i in $(seq 1 60); do kill -0 $pids 2>/dev/null || return 0; sleep 1; done
    kill -KILL -- -$_lb_pid 2>/dev/null; kill -KILL $pids 2>/dev/null
}
while kill -0 $_lb_pid 2>/dev/null; do
    for _lb_i in $(seq 1 20); do kill -0 $_lb_pid 2>/dev/null || break; sleep 1; done
    if [ -f "$_lb_dir/out.cgyro.tag" ]; then
        _lb_tag=$(<"$_lb_dir/out.cgyro.tag")
        if [ "$_lb_tag" != "$_lb_tagl" ] && printf '%s\n' "$_lb_tag" | awk 'NR==1 {i = ($1 ~ /^[0-9]+$/ && $1+0 > 0)} NR==2 {t = ($1 ~ /^[-+]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][-+]?[0-9]+)?$/)} END {exit !(i && t)}'; then
            [ -f "$_lb_dir/.mitim_tag_last" ] && mv -f "$_lb_dir/.mitim_tag_last" "$_lb_dir/.mitim_tag_prev"
            printf '%s\n' "$_lb_tag" > "$_lb_dir/.mitim_tag_last"; _lb_tagl=$_lb_tag
            # restart interval: mtimes of the last two restart writes of this launch (a leftover tag is older than it)
            if (( _lb_gs > 0 )); then _lb_m=$(_lb_mt "$_lb_dir/out.cgyro.tag"); (( ${_lb_m:-0} >= _lb_t0 )) && { _lb_gs_m1=$_lb_gs_m2; _lb_gs_m2=$_lb_m; }; fi
        fi
    fi
    kill -0 $_lb_pid 2>/dev/null || break
    # graceful_stop_before_limit: the last element of a radius (no continuation follows) asks for its own stop,
    # once, when the job's wall time left (squeue, every 10 min) falls within max(min margin, k x restart
    # interval), so it ends at a restart write instead of at the scheduler's kill
    if (( _lb_gs > 0 && _lb_gs_done == 0 )) && [ -s "$_lb_dir/mitim_last_element" ]; then
        _lb_now=$(date +%s)
        if (( _lb_now - _lb_gs_q >= 600 )); then
            # an answer that does not parse keeps the deadline already known
            _lb_gs_q=$_lb_now; _lb_l=$(_lb_left); [ -n "$_lb_l" ] && _lb_gs_end=$(( _lb_now + _lb_l ))
        fi
        _lb_mg=$_lb_gs_min
        (( _lb_gs_m1 > 0 )) && _lb_mg=$(awk -v k="$_lb_gs_k" -v dt=$(( _lb_gs_m2 - _lb_gs_m1 )) -v m="$_lb_gs_min" 'BEGIN {x = k * dt; printf "%d", (x > m ? x : m)}')
        if (( _lb_gs_end > 0 && _lb_now >= _lb_gs_end - _lb_mg )); then
            _lb_gs_done=1; _lb_why=" reason=deadline left=$(( _lb_gs_end - _lb_now ))s margin=${_lb_mg}s"
            : > "$_lb_dir/mitim_stop"
        fi
    fi
    # stop request: the wall budget (if any) is spent, or mitim_stop was dropped (scheduler, mitim_kill_cgyro)
    _lb_stop=0; [ -f "$_lb_dir/mitim_stop" ] && _lb_stop=1
    # cost guard (run.cost_guard): mitim_guard.py judges cost per a/cs and flux vs target at most every
    # 2 min. Its STOP ends the launch at once, not at the next restart write (hours away on a radius
    # this slow): CGYRO writes bin.cgyro.restart to a .part file and renames it, so the blob on disk is
    # whole, only older than the end of the flux trace. No python3 or no verdict means no stop.
    if (( _lb_stop == 0 && _lb_guard == 1 )) && (( $(date +%s) - _lb_gt >= 120 )) && [ -f "$_lb_dir/mitim_guard.json" ]; then
        _lb_gt=$(date +%s)
        # bounded: this loop is also what honors mitim_stop, a read hung on the filesystem must not freeze it
        _lb_v=$($(command -v timeout >/dev/null 2>&1 && echo "timeout 60") python3 "$_lb_dir/mitim_guard.py" "$_lb_dir" 2>/dev/null)
        echo "$(date '+%Y-%m-%d %H:%M:%S') ${_lb_v:-WAIT no verdict (python3 missing?)}" > "$_lb_dir/mitim_guard.status"
        if [ "${_lb_v%% *}" = "STOP" ]; then
            echo "GUARD ${_lb_v#STOP } elapsed=$(( $(date +%s) - _lb_t0 ))s" > "$_lb_dir/mitim_budget.tag"
            _lb_kill
            break
        fi
    fi
    if (( _lb_stop == 0 )); then (( _lb_budget > 0 )) || continue; (( $(date +%s) - _lb_t0 < _lb_budget )) && continue; fi
    _lb_t=$(tail -n1 "$_lb_dir/out.cgyro.time" 2>/dev/null | awk '{print $1+0}')
    if ! awk -v t="${_lb_t:-0}" -v m="$_lb_min" 'BEGIN{exit !(t>=m)}'; then
        (( _lb_stop == 0 )) && continue
        # a main radius is never discarded (the evaluation needs it): stopped below min_time it is accepted like any stop
        if (( _lb_discard == 1 )); then
        echo "DISCARD t=${_lb_t:-0} min_time=$_lb_min elapsed=$(( $(date +%s) - _lb_t0 ))s" > "$_lb_dir/mitim_discard.tag"
        _lb_kill
        break
        fi
    fi
    # past min_time: stop right after the next restart write (out.cgyro.tag is rewritten with
    # every bin.cgyro.restart) so the blob a later iteration warm-starts from is whole
    _lb_m0=$(_lb_mt "$_lb_dir/out.cgyro.tag")
    while kill -0 $_lb_pid 2>/dev/null && [ "$(_lb_mt "$_lb_dir/out.cgyro.tag")" = "$_lb_m0" ]; do
        (( _lb_stop == 1 )) && [ ! -f "$_lb_dir/mitim_stop" ] && break
        sleep 5
    done
    # the stop request was withdrawn while waiting (mitim_stop removed): back to watching, the budget is judged again
    if (( _lb_stop == 1 )) && [ ! -f "$_lb_dir/mitim_stop" ]; then _lb_why=""; continue; fi
    sleep 5
    _lb_t=$(tail -n1 "$_lb_dir/out.cgyro.time" 2>/dev/null | awk '{print $1+0}')
    echo "$([ $_lb_stop = 1 ] && echo STOP || echo BUDGET) t=$_lb_t elapsed=$(( $(date +%s) - _lb_t0 ))s budget=${_lb_budget}s min_time=$_lb_min$_lb_why" > "$_lb_dir/mitim_budget.tag"
    _lb_kill
    break
done
wait $_lb_pid 2>/dev/null; _lb_rc=$?
# cost guard, abort branch: CGYRO ended on its own with the Cash-Karp abort (dt collapsed). When
# mitim_guard.py --abort judges the radius over-driven (heat flux far above target, t >= abort_floor_time)
# the abort is accepted as a guard stop, so the radius counts as finished instead of failing again
# on the next launch. Otherwise mitim_abort.tag records the verdict: the abort stays an error, and a later
# rescue_interrupted refuses to continue the radius with the same numerics. Any other abort stays the error it is.
if (( _lb_guard == 1 )) && [ ! -f "$_lb_dir/mitim_budget.tag" ] && [ -f "$_lb_dir/mitim_guard.json" ] \
    && grep -qs "^ERROR: (CGYRO) Cash-Carp step exceeded" "$_lb_dir/out.cgyro.info"; then
    _lb_v=$($(command -v timeout >/dev/null 2>&1 && echo "timeout 60") python3 "$_lb_dir/mitim_guard.py" "$_lb_dir" --abort 2>/dev/null)
    echo "$(date '+%Y-%m-%d %H:%M:%S') ${_lb_v:-WAIT no verdict (python3 missing?)}" > "$_lb_dir/mitim_guard.status"
    if [ "${_lb_v%% *}" = "STOP" ]; then
        echo "GUARD ${_lb_v#STOP } reason=cash_karp_abort elapsed=$(( $(date +%s) - _lb_t0 ))s" > "$_lb_dir/mitim_budget.tag"
    else
        echo "ABORT ${_lb_v:-WAIT no verdict} reason=cash_karp_abort" > "$_lb_dir/mitim_abort.tag"
    fi
fi
(exit $_lb_rc)
