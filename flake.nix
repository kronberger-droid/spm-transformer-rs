{
  description = "spm-transformer: tip-state classification from STM scan lines";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # The toolchain rides its own input so it is not welded to the nixpkgs pin:
    # `nix flake update rust-overlay` gets the newest stable without dragging
    # the whole package set forward.
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = {
    nixpkgs,
    rust-overlay,
    ...
  }: let
    forAllSystems = nixpkgs.lib.genAttrs ["x86_64-linux" "aarch64-linux"];
  in {
    devShells = forAllSystems (system: let
      pkgs = import nixpkgs {
        inherit system;
        overlays = [rust-overlay.overlays.default];
      };
      # `default` bundles rustc/cargo/clippy/rustfmt; rust-analyzer and rust-src
      # ride along as extensions. Stable, as in the cluster's container, so
      # what builds here builds there.
      toolchain = pkgs.rust-bin.stable.latest.default.override {
        extensions = ["rust-analyzer" "rust-src"];
      };
      # For py/build_dataset.py and py/dataset_checks.
      python = pkgs.python3.withPackages (ps:
        with ps; [
          numpy
          scipy
          matplotlib
          h5py
          scikit-learn
        ]);
    in {
      default = pkgs.mkShell {
        nativeBuildInputs = [
          toolchain
          pkgs.cargo-expand
          pkgs.nushell
          python
        ];
      };
    });
  };
}
