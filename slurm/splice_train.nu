#!/usr/bin/env nu
#
#SBATCH --job-name=spm-splice
#SBATCH --output=/share/rusty-tip/logs/splice_%A_%a.out
#SBATCH --error=/share/rusty-tip/logs/splice_%A_%a.err
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus=l40s:1
#SBATCH --partition=GPU-l40s
#SBATCH --array=0-11%4

# Does training on spliced scans make the causal model follow a tip change?
# The causal model of `compare.nu` at four splice probabilities, three seeds
# each, every run scored on spliced validation scans after training.
#
#   CODE_DIR=~/rust/spm-transformer-rs-control sbatch slurm/splice_train.nu
#   nu slurm/summarize_splice.nu --valid /share/rusty-tip/data/checkpoints/splice_<job>
#
# Probability 0 is the baseline, retrained here so that every variant runs
# the same code.

let code_dir = ($env.CODE_DIR? | default $"($env.HOME)/rust/spm-transformer-rs" | path expand)
let container = "/share/rusty-tip/apptainer/stm-transformer.sif"
let data_dir = "/share/rusty-tip/data"

let sequential = {MODEL: "sequential", LEARNING_RATE: "0.0003", WARMUP_EPOCHS: "3", FLIP: "true", NOISE_STD: "0.1", AMPLITUDE: "true", MAX_START_LINE: "32"}
let variants = [
  {name: "splice_0", settings: ($sequential | merge {SPLICE_PROB: "0"})}
  {name: "splice_0.25", settings: ($sequential | merge {SPLICE_PROB: "0.25"})}
  {name: "splice_0.5", settings: ($sequential | merge {SPLICE_PROB: "0.5"})}
  {name: "splice_0.75", settings: ($sequential | merge {SPLICE_PROB: "0.75"})}
]
let seeds = [1 2 3]

let task = ($env.SLURM_ARRAY_TASK_ID | into int)
let variant = ($variants | get ($task // ($seeds | length)))
let seed = ($seeds | get ($task mod ($seeds | length)))
let run_base = $"checkpoints/splice_($env.SLURM_ARRAY_JOB_ID)/($variant.name)_seed($seed)"

let settings = ($variant.settings | merge {
  SEED: ($seed | into string)
  SPLIT_SEED: "42"
  DATA_PATH: "/data/hsi100.npz"
  CHECKPOINT_BASE_DIR: $"/data/($run_base)"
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
let apptainer = [exec --nv --bind $"($code_dir):/app" --bind $"($data_dir):/data" --env "TMPDIR=/app/target/tmp"]

print "\nTraining..."
^apptainer ...$apptainer ...$env_args $container /app/target/release/spm-transformer
if $env.LAST_EXIT_CODE != 0 {
  exit $env.LAST_EXIT_CODE
}

# The training run made one timestamped directory under the base.
let run_dir = (ls $"($data_dir)/($run_base)" | where type == dir | get name | first | path basename)
print $"\nSplice evaluation on validation scans of ($run_dir)..."
^apptainer ...$apptainer $container /app/target/release/spm-transformer --data-path /data/hsi100.npz --splice-split valid --splice-eval $"/data/($run_base)/($run_dir)"
exit $env.LAST_EXIT_CODE
