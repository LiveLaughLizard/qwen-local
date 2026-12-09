# Build and run environment on NixOS. `nix-shell`, then `make serve-256k` (or `make help`); one-shot:
# `nix-shell --run 'make serve-256k'`. rustup installs the toolchain pinned in rust-toolchain.toml; ash
# loads libvulkan.so.1 at run time, and the RADV driver comes from the system (/run/opengl-driver).
{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell {
  packages = with pkgs; [ rustup glslang vulkan-loader vulkan-tools clang gnumake curl ];
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
  shellHook = ''
    if [ -z "$AMD_ENGINE_QUIET" ]; then
      echo "amd-engine: make serve-256k | make serve-512k | make serve-128k | make build | make help"
    fi
  '';
}
