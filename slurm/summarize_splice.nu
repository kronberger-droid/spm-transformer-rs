#!/usr/bin/env nu

# Summarise splice evaluations: one row per variant, mean over seeds.
#
#   nu slurm/summarize_splice.nu [--valid] <dir>...
#
# Several directories are read as one, e.g. a job and the rerun of its
# failed tasks.
#
# Expects <dir>/<variant>_seed<n>/<run>/splice.json, written by
# `spm-transformer --splice-eval <run>`; with `--valid`, the
# splice_valid.json of `--splice-split valid`.

def mean [values: list<float>] {
  $values | math avg | math round --precision 3
}

def main [
  ...dirs: path
  --valid # read splice_valid.json and print the full-scan validation scores too
] {
  let name = if $valid { "splice_valid.json" } else { "splice.json" }
  # `path expand` drops a trailing slash, which glob would reject as `//`.
  let runs = ($dirs | each {|dir| glob $"($dir | path expand)/*/*/($name)" } | flatten | each {|file|
    {
      variant: ($file | path dirname | path dirname | path basename | str replace --regex '_seed\d+$' '')
      splice: (open $file)
      results: (open ($file | path dirname | path join "results.json"))
    }
  })
  if ($runs | is-empty) {
    print $"no ($name) under ($dirs | str join ', ')"
    return
  }
  let groups = ($runs | group-by variant --to-table | sort-by variant)

  if $valid {
    # What splicing costs on whole, unspliced scans.
    print "Whole validation scans"
    print ($groups | each {|g|
      {
        variant: $g.variant
        runs: ($g.items | length)
        "mean AUROC": (mean ($g.items | each {|r| $r.results.valid.mean_auroc }))
        "balanced accuracy": (mean ($g.items | each {|r| $r.results.valid.balanced_accuracy }))
      }
    })
    print ""
  }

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
