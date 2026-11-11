#!/usr/bin/env nu

# Summarise splice evaluations: one row per variant, mean over seeds.
#
#   nu slurm/summarize_splice.nu <dir>
#
# Expects <dir>/<variant>_seed<n>/<run>/splice.json, written by
# `spm-transformer --splice-eval <run>`.

def mean [values: list<float>] {
  $values | math avg | math round --precision 3
}

def main [dir: path] {
  let runs = (glob $"($dir)/*/*/splice.json" | each {|file|
    {
      variant: ($file | path dirname | path dirname | path basename | str replace --regex '_seed\d+$' '')
      splice: (open $file)
    }
  })
  if ($runs | is-empty) {
    print $"no splice.json under ($dir)"
    return
  }
  let groups = ($runs | group-by variant --to-table | sort-by variant)

  print "Class change: share predicting the new class, by lines after the cut (balanced)"
  print ($groups | each {|g|
    let steps = ($g.items | first | get splice.change.after | get lines)
    $steps | enumerate | reduce --fold {variant: $g.variant} {|s, row|
      $row | insert ($s.item | into string) (mean ($g.items | each {|r| $r.splice.change.after | get $s.index | get new_class }))
    }
  })

  print "\nSame lines without the old scan in front (fresh start, balanced)"
  print ($groups | each {|g|
    let steps = ($g.items | first | get splice.change.after | get lines)
    $steps | enumerate | reduce --fold {variant: $g.variant} {|s, row|
      $row | insert ($s.item | into string) (mean ($g.items | each {|r| $r.splice.change.after | get $s.index | get fresh_start }))
    }
  })

  print "\nClass change, scans that were right on the last line before the cut"
  print ($groups | each {|g|
    {
      variant: $g.variant
      "right before": (mean ($g.items | each {|r| $r.splice.change.right_before }))
      "not switched in 32": (mean ($g.items | each {|r| $r.splice.change.not_switched }))
      "median delay": ($g.items | each {|r| $r.splice.change.median_delay | default "-" } | str join " ")
      "still old at 32": (mean ($g.items | each {|r| $r.splice.change.after | last | get old_class }))
    }
  })

  print "\nPrediction 8 lines after the cut differs from the last line before"
  print ($groups | each {|g|
    {
      variant: $g.variant
      "class change": (mean ($g.items | each {|r| $r.splice.change.prediction_changed }))
      "same class (control)": (mean ($g.items | each {|r| $r.splice.control.prediction_changed }))
      "control accuracy at 32": (mean ($g.items | each {|r| $r.splice.control.after | last | get new_class }))
    }
  })
}
