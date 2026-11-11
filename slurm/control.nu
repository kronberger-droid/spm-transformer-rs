#!/usr/bin/env nu
#
#SBATCH --job-name=spm-control
#SBATCH --output=/share/rusty-tip/logs/control_%j.out
#SBATCH --error=/share/rusty-tip/logs/control_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus=a100:1
#SBATCH --partition=GPU-a100

# Build and train in one job, from any checkout:
#
#   CODE_DIR=~/rust/spm-transformer-rs-control MODEL=cnn sbatch slurm/control.nu
#
# Every setting below can be overridden from the submitting environment,
# since sbatch exports it to the job.

let code_dir = ($env.CODE_DIR? | default $"($env.HOME)/rust/spm-transformer-rs" | path expand)
let container = "/share/rusty-tip/apptainer/stm-transformer.sif"
let data_dir = "/share/rusty-tip/data"

let model = ($env.MODEL? | default "cnn")
let settings = {
  MODEL: $model
  DATA_PATH: ($env.DATA_PATH? | default "/data/hsi100.npz")
  CHECKPOINT_BASE_DIR: ($env.CHECKPOINT_BASE_DIR? | default $"/data/checkpoints/control_($model)")
  NUM_EPOCHS: ($env.NUM_EPOCHS? | default "40")
  BATCH_SIZE: ($env.BATCH_SIZE? | default "32")
  LEARNING_RATE: ($env.LEARNING_RATE? | default (if $model == "cnn" { "0.001" } else { "0.0001" }))
  WARMUP_EPOCHS: ($env.WARMUP_EPOCHS? | default (if $model == "cnn" { "2" } else { "5" }))
  WEIGHT_DECAY: ($env.WEIGHT_DECAY? | default "0.01")
  EARLY_STOPPING_PATIENCE: ($env.EARLY_STOPPING_PATIENCE? | default "8")
  SPLIT_CHUNK: ($env.SPLIT_CHUNK? | default "64")
  SEED: ($env.SEED? | default "42")
  NUM_WORKERS: $env.SLURM_CPUS_PER_TASK
  SLURM_JOB_ID: $env.SLURM_JOB_ID
}

print $"Job ($env.SLURM_JOB_ID) on ($env.SLURM_NODELIST), GPU ($env.CUDA_VISIBLE_DEVICES? | default 'none')"
print $"Code: ($code_dir)"
print ($settings | table --expand)

# /tmp is not writable inside the container on every node, and rustc needs a
# temp dir. Keep it next to the build output instead.
let tmp_dir = ($code_dir | path join "target" "tmp")
mkdir $tmp_dir

print "\nBuilding with CUDA support..."
^apptainer exec --nv --bind $"($code_dir):/app" --env "TMPDIR=/app/target/tmp" $container sh -c "cd /app && cargo build --release --features cuda --bin spm-transformer"
if $env.LAST_EXIT_CODE != 0 {
  print "Build failed"
  exit 1
}

let env_args = ($settings | items {|key, value| ["--env" $"($key)=($value)"] } | flatten)
print "\nTraining..."
^apptainer exec --nv --bind $"($code_dir):/app" --bind $"($data_dir):/data" --env "TMPDIR=/app/target/tmp" ...$env_args $container /app/target/release/spm-transformer
exit $env.LAST_EXIT_CODE
