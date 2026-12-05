{
  description = "WHOISU - aesthetic contour-based object detection";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in {
      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          python = pkgs.python312.withPackages (ps: [
            ps.numpy
            ps.opencv4
          ]);
        in {
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.ffmpeg
              pkgs.pkg-config
            ];
            shellHook = ''
              export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
              echo "WHOISU development shell ready"
              echo "Run: python -m whoisu --help"
            '';
          };
        });
    };
}
