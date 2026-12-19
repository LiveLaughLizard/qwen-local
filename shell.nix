# Muse Glimmer 1.5 build and Vulkan runtime for NixOS. Run nix-shell, then make help.
# The Vulkan loader comes from Nix and the RADV driver from /run/opengl-driver.
{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell {
  packages = with pkgs; [ rustup glslang vulkan-loader vulkan-tools clang gnumake curl git patch cmake ninja shaderc vulkan-headers pkg-config python3 ];
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
  shellHook = ''
    if [ -z "$AMD_ENGINE_QUIET" ]; then
      echo "glimmer: make serve-fast | make serve-500k | make serve | make chat | make help"
    fi
  '';
}
