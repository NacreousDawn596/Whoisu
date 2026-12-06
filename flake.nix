{
  description = "WHOISU - geometric and open-vocabulary scene analysis";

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
          openVocabularyPython = pkgs.python312.withPackages (ps: [
            ps.numpy
            ps.opencv4
            ps.torch
            ps.transformers
            ps.safetensors
            ps.pillow
          ]);
          yoloWorldPython = pkgs.python312.withPackages (ps: [
            ps.numpy
            ps.opencv4
            ps.torch
            ps.torchvision
            ps.pillow
          ]);
          commonPackages = [
            pkgs.ffmpeg
            pkgs.pkg-config
          ];
        in {
          default = pkgs.mkShell {
            packages = [ python ] ++ commonPackages;
            shellHook = ''
              export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
              echo "WHOISU development shell ready"
              echo "Run: python -m whoisu --help"
            '';
          };

          open-vocabulary = pkgs.mkShell {
            packages = [ openVocabularyPython ] ++ commonPackages;
            shellHook = ''
              export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
              echo "WHOISU open-vocabulary shell ready (PyTorch CPU build)"
              echo "Grounding DINO: python -m whoisu image input.jpg --backend grounding-dino"
            '';
          };

          yolo-world = pkgs.mkShell {
            packages = [ yoloWorldPython ] ++ commonPackages;
            shellHook = ''
              export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
              echo "WHOISU YOLO-World shell ready (PyTorch CPU build)"
              echo "Create a venv and install: pip install -r requirements-yolo-world.txt"
              echo "Run: python -m whoisu image input.jpg --backend yolo-world"
            '';
          };
        });
    };
}
