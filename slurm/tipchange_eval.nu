#!/usr/bin/env nu
#
#SBATCH --job-name=spm-tipchange-eval
#SBATCH --output=/share/rusty-tip/logs/tipchange_eval_%j.out
#SBATCH --error=/share/rusty-tip/logs/tipchange_eval_%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus=l40s:1
#SBATCH --partition=GPU-l40s

# Score every trained run under the given job directories on the
# hand-labelled real tip changes, then summarise:
#
#   with-env {CODE_DIR: "~/rust/spm-transformer-rs-control", JOB_DIRS: "splice_1253040 splice_1253115"} { sbatch slurm/tipchange_eval.nu }
#
# The labels are /share/rusty-tip/data/tip_change_labels.csv, as downloaded
# from `tools/label-tip-changes.html`. Each run gets a `tipchange.json`.

let code_dir = ($env.CODE_DIR? | default $"($env.HOME)/rust/spm-transformer-rs" | path expand)
let container = "/share/rusty-tip/apptainer/stm-transformer.sif"
let data_dir = "/share/rusty-tip/data"
let job_dirs = ($env.JOB_DIRS? | default "" | split row " " | where {|d| $d != "" })
if ($job_dirs | is-empty) {
  print "set JOB_DIRS to the checkpoint directories to score, e.g. splice_1253040"
  exit 1
}

let tmp_dir = ($code_dir | path join "target" "tmp")
mkdir $tmp_dir
print "Building with CUDA support..."
^apptainer exec --nv --bind $"($code_dir):/app" --env "TMPDIR=/app/target/tmp" $container sh -c "cd /app && cargo build --release --features cuda --bin spm-transformer"
if $env.LAST_EXIT_CODE != 0 {
  print "Build failed"
  exit 1
}

# Every run directory holds a config.json; a failed run has no model.
let runs = ($job_dirs | each {|j| glob $"($data_dir)/checkpoints/($j)/*/*/model.mpk" } | flatten | each {|m| $m | path dirname })
print $"($runs | length) runs to score"
for run in $runs {
  let inside = ($run | str replace $data_dir "/data")
  print $"\n=== ($inside)"
  ^apptainer exec --nv --bind $"($code_dir):/app" --bind $"($data_dir):/data" $container /app/target/release/spm-transformer --data-path /data/hsi100.npz --tip-labels /data/tip_change_labels.csv --tip-change-eval $inside
}

print ""
nu $"($code_dir)/slurm/summarize_tipchange.nu" ...($job_dirs | each {|j| $"($data_dir)/checkpoints/($j)" })
