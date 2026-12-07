# LangTable whole-proposal set: the units of a batch. Sourced by sim_lt_wp_gg.sbatch,
# label_lt_wp.sbatch and mv_lt_wp_gg.sbatch (from the checkout root), so the three
# jobs agree on names and seeds.
# Same unit names and seeds as the rewind and no-rewind sets (datagen_lt_larg.sh,
# datagen_lt_hs_m5.sh):
#   unit b<b>_<task>_c<c> = 54 episodes from 200000 + b*2700 + t*540 + c*54
# so batch b = seeds 200000 + b*2700 .. + 2699: five tasks, 10 units a task.
LTWP_TASKS=(green_cube_blue_moon red_moon_green_star red_pentagon_blue_moon
            yellow_pentagon_red_moon yellow_star_blue_cube)
# 54 is the set's unit size; a test of the three jobs can run shorter units, in
# a root of its own (LTWP_ROOT) and with the same LTWP_EP for all three
LTWP_EP=${LTWP_EP:-54}
# parked in the rewind set (restore check) and left out of the no-rewind set so
# the sets match; left out here for the same reason
LTWP_SKIP_UNITS=${LTWP_SKIP_UNITS-b2_yellow_star_blue_cube_c0}

ltwp_units() {   # <batch number>: one line "<unit> <task> <first seed> <episodes>" per unit
  local b=$1 c t n
  case "$b" in ''|*[!0-9]*) echo "ltwp_units: batch '$b' is not a number" >&2; return 1 ;; esac
  for c in 0 1 2 3 4 5 6 7 8 9; do
    for t in 0 1 2 3 4; do
      n=b${b}_${LTWP_TASKS[$t]}_c$c
      case " $LTWP_SKIP_UNITS " in *" $n "*) continue ;; esac
      echo "$n ${LTWP_TASKS[$t]} $((200000 + b * 2700 + t * 540 + c * 54)) $LTWP_EP"
    done
  done
}

ltwp_n_units() {   # <batch number>: how many units the batch has
  ltwp_units $1 | wc -l
}
