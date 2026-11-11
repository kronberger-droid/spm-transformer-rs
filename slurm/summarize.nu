#!/usr/bin/env nu

# Summarise a comparison: one row per variant, mean and spread over seeds.
#
#   nu slurm/summarize.nu /share/rusty-tip/data/checkpoints/compare_<job id>
#
# Expects <dir>/<variant>_seed<n>/<run>/results.json as written by
# slurm/compare.nu.

def spread [values: list<float>] {
  let mean = ($values | math avg)
  let half_range = (($values | math max) - ($values | math min)) / 2
  $"($mean | math round --precision 3) ± ($half_range | math round --precision 3)"
}

def main [dir: path] {
  let runs = (glob $"($dir)/*/*/results.json" | each {|file|
    let result = (open $file)
    let variant = ($file | path dirname | path dirname | path basename | str replace --regex '_seed\d+$' '')
    {
      variant: $variant
      best_epoch: $result.best_epoch
      valid_auroc: $result.valid.mean_auroc
      test_auroc: $result.test.mean_auroc
      test_balanced: $result.test.balanced_accuracy
      by_lines: ($result.test_by_lines? | default [])
    }
  })

  if ($runs | is-empty) {
    print $"no results.json under ($dir)"
    return
  }

  print "Test split, mean ± half range over seeds"
  print ($runs | group-by variant --to-table | each {|group|
    {
      variant: $group.variant
      seeds: ($group.items | length)
      "balanced acc.": (spread $group.items.test_balanced)
      "mean AUROC": (spread $group.items.test_auroc)
      "valid AUROC": (spread $group.items.valid_auroc)
      "best epoch": ($group.items.best_epoch | str join " ")
    }
  } | sort-by variant)

  let causal = ($runs | where {|run| ($run.by_lines | length) > 0 })
  if ($causal | is-not-empty) {
    print "\nTest balanced accuracy by number of lines seen, mean over seeds"
    let steps = ($causal | first | get by_lines | get lines)
    print ($causal | group-by variant --to-table | each {|group|
      $steps | enumerate | reduce --fold {variant: $group.variant} {|step, row|
        let values = ($group.items | each {|run| $run.by_lines | get $step.index | get balanced_accuracy })
        $row | insert ($step.item | into string) ($values | math avg | math round --precision 3)
      }
    } | sort-by variant)
  }
}
