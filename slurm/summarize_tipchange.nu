#!/usr/bin/env nu

# Summarise the scores on hand-labelled real tip changes: one row per
# variant, mean over seeds.
#
#   nu slurm/summarize_tipchange.nu <dir>...
#
# Expects <dir>/<variant>_seed<n>/<run>/tipchange.json, written by
# `spm-transformer --tip-change-eval <run> --tip-labels <csv>`.

def mean [values: list] {
  let finite = ($values | where {|v| $v != null })
  if ($finite | is-empty) { "-" } else { $finite | math avg | math round --precision 3 }
}

def main [...dirs: path] {
  let runs = ($dirs | each {|dir| glob $"($dir | path expand)/*/*/tipchange.json" } | flatten | each {|file|
    {
      variant: ($file | path dirname | path dirname | path basename | str replace --regex '_seed\d+$' '')
      r: (open $file)
    }
  })
  if ($runs | is-empty) {
    print $"no tipchange.json under ($dirs | str join ', ')"
    return
  }
  let groups = ($runs | group-by variant --to-table | sort-by variant)

  print "What was scored (from the labels)"
  print ($runs | first | get r.counts)

  print "\nPrediction moves within 8 lines"
  print ($groups | each {|g|
    {
      variant: $g.variant
      runs: ($g.items | length)
      "at the change": (mean ($g.items | each {|x| $x.r.movement.at_change }))
      "away from it": (mean ($g.items | each {|x| $x.r.movement.away_from_change }))
      "no change": (mean ($g.items | each {|x| $x.r.movement.no_change }))
    }
  })

  let with_change = ($groups | where {|g| $g.items | all {|x| $x.r.class_change != null } })
  if ($with_change | is-empty) {
    print "\nno real class change with both states and 16 clean lines before, 32 after"
    return
  }
  print $"\nReal class changes \(($with_change | first | get items | first | get r.class_change.pairs) changes\): new state, by lines after the change \(balanced\)"
  print ($with_change | each {|g|
    let steps = ($g.items | first | get r.class_change.after | get lines)
    $steps | enumerate | reduce --fold {variant: $g.variant} {|s, row|
      $row | insert ($s.item | into string) (mean ($g.items | each {|x| $x.r.class_change.after | get $s.index | get new_class }))
    }
  })
  print "\nSame lines on their own (fresh start, balanced)"
  print ($with_change | each {|g|
    let steps = ($g.items | first | get r.class_change.after | get lines)
    $steps | enumerate | reduce --fold {variant: $g.variant} {|s, row|
      $row | insert ($s.item | into string) (mean ($g.items | each {|x| $x.r.class_change.after | get $s.index | get fresh_start }))
    }
  })
  print "\nOf those right before the change"
  print ($with_change | each {|g|
    {
      variant: $g.variant
      "right before": (mean ($g.items | each {|x| $x.r.class_change.right_before }))
      "not switched in 32": (mean ($g.items | each {|x| $x.r.class_change.not_switched }))
      "median delay": ($g.items | each {|x| $x.r.class_change.median_delay | default "-" } | str join " ")
    }
  })
}
