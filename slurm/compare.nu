#!/usr/bin/env nu
#
#SBATCH --job-name=spm-compare
#SBATCH --output=/share/rusty-tip/logs/compare_%A_%a.out
#SBATCH --error=/share/rusty-tip/logs/compare_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus=l40s:1
#SBATCH --partition=GPU-l40s
#SBATCH --array=0-17%4

# CNN control against the causal scan-line model, three seeds each, on one
# fixed split, plus the causal model with one piece switched off at a time.
#
#   CODE_DIR=~/rust/spm-transformer-rs-control sbatch slurm/compare.nu
#
# Build first with slurm/control.nu or let the first task do it; cargo locks
# the target directory, so tasks that start together wait for each other.

let code_dir = ($env.CODE_DIR? | default $"($env.HOME)/rust/spm-transformer-rs" | path expand)
let container = "/share/rusty-tip/apptainer/stm-transformer.sif"
let data_dir = "/share/rusty-tip/data"

# What every causal run uses unless a variant says otherwise.
let sequential = {MODEL: "sequential", LEARNING_RATE: "0.0003", WARMUP_EPOCHS: "3", FLIP: "true", NOISE_STD: "0.1", AMPLITUDE: "true", MAX_START_LINE: "32"}
let cnn = {MODEL: "cnn", LEARNING_RATE: "0.001", WARMUP_EPOCHS: "2", FLIP: "false", NOISE_STD: "0"}

let variants = [
  {name: "cnn", settings: $cnn}
  {name: "cnn_augmented", settings: ($cnn | merge {FLIP: "true", NOISE_STD: "0.1"})}
  {name: "sequential", settings: $sequential}
  {name: "sequential_no_augmentation", settings: ($sequential | merge {FLIP: "false", NOISE_STD: "0"})}
  {name: "sequential_no_amplitude", settings: ($sequential | merge {AMPLITUDE: "false"})}
  {name: "sequential_fixed_start", settings: ($sequential | merge {MAX_START_LINE: "0"})}
]
let seeds = [1 2 3]

let task = ($env.SLURM_ARRAY_TASK_ID | into int)
let variant = ($variants | get ($task // ($seeds | length)))
let seed = ($seeds | get ($task mod ($seeds | length)))

let settings = ($variant.settings | merge {
  SEED: ($seed | into string)
  SPLIT_SEED: "42"
  DATA_PATH: "/data/hsi100.npz"
  CHECKPOINT_BASE_DIR: $"/data/checkpoints/compare_($env.SLURM_ARRAY_JOB_ID)/($variant.name)_seed($seed)"
  NUM_EPOCHS: "60"
  BATCH_SIZE: "32"
  WEIGHT_DECAY: "0.01"
  EARLY_STOPPING_PATIENCE: "10"
  SPLIT_CHUNK: "64"
  NUM_WORKERS: $env.SLURM_CPUS_PER_TASK
  SLURM_JOB_ID: $env.SLURM_ARRAY_JOB_ID
  SLURM_ARRAY_TASK_ID: $env.SLURM_ARRAY_TASK_ID
})

print $"Task ($task): ($variant.name), seed ($seed), on ($env.SLURM_NODELIST)"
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
