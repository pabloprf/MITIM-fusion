_lb_dir="@{rhodir}"; _lb_budget=@{budget_s}; _lb_min=@{min_time}; _lb_discard=@{discard}; _lb_guard=@{guard}; _lb_gt=0
set -m 2>/dev/null
# a stop request applies to this launch only (a leftover one would end it at the first restart write)
rm -f "$_lb_dir/mitim_stop"
(
@{cgyro_cmd}
) & _lb_pid=$!
_lb_t0=$(date +%s)
# tag history for cgyro_restart_validate.sh: the last two valid out.cgyro.tag contents, newest first. A
# restart write the filesystem dropped leaves a broken tag and the tag of bin.cgyro.restart.old in .mitim_tag_last
_lb_tagl=$(cat "$_lb_dir/.mitim_tag_last" 2>/dev/null)
_lb_mt() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null; }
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
        fi
    fi
    kill -0 $_lb_pid 2>/dev/null || break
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
    if (( _lb_stop == 1 )) && [ ! -f "$_lb_dir/mitim_stop" ]; then continue; fi
    sleep 5
    _lb_t=$(tail -n1 "$_lb_dir/out.cgyro.time" 2>/dev/null | awk '{print $1+0}')
    echo "$([ $_lb_stop = 1 ] && echo STOP || echo BUDGET) t=$_lb_t elapsed=$(( $(date +%s) - _lb_t0 ))s budget=${_lb_budget}s min_time=$_lb_min" > "$_lb_dir/mitim_budget.tag"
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
