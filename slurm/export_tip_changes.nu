#!/usr/bin/env nu
#
#SBATCH --job-name=spm-tipchange-export
#SBATCH --output=/share/rusty-tip/logs/tipchange_export_%j.out
#SBATCH --error=/share/rusty-tip/logs/tipchange_export_%j.err
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gpus=l40s:1
#SBATCH --partition=GPU-l40s

# Write the real tip changes of the validation and test chunks, one image
# per scene, for labelling with `tools/label-tip-changes.html`:
#
#   CODE_DIR=~/rust/spm-transformer-rs-control sbatch slurm/export_tip_changes.nu
#
# The output lands in /share/rusty-tip/data/tip_changes_export.json. The
# export needs no GPU; the job asks for one only because the binary is
# built with CUDA, like every other job here.

let code_dir = ($env.CODE_DIR? | default $"($env.HOME)/rust/spm-transformer-rs" | path expand)
let container = "/share/rusty-tip/apptainer/stm-transformer.sif"
let data_dir = "/share/rusty-tip/data"

let tmp_dir = ($code_dir | path join "target" "tmp")
mkdir $tmp_dir

print "Building with CUDA support..."
^apptainer exec --nv --bind $"($code_dir):/app" --env "TMPDIR=/app/target/tmp" $container sh -c "cd /app && cargo build --release --features cuda --bin spm-transformer"
if $env.LAST_EXIT_CODE != 0 {
  print "Build failed"
  exit 1
}

# The split options are the defaults, which every run of 3.10 to 3.12 used.
^apptainer exec --nv --bind $"($code_dir):/app" --bind $"($data_dir):/data" $container /app/target/release/spm-transformer --data-path /data/hsi100.npz --split-seed 42 --split-chunk 64 --export-tip-changes /data/tip_changes_export.json
exit $env.LAST_EXIT_CODE
