{
  description = "Marrow — low-memory, SIMD & GPU-accelerated ML/DL framework written in Blood 0.0.30";

  inputs = {
    blood-nix.url = "github:grisetio/blood-nix/099288efcd8903807f3d17ecc854bed8f050d4e5";
    nixpkgs.follows = "blood-nix/nixpkgs";
  };

  outputs = {
    self,
    blood-nix,
    nixpkgs,
  }: let
    inherit (nixpkgs) lib;
    systems = ["x86_64-linux" "aarch64-linux" "aarch64-darwin"];
    forAllSystems = f: lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});

    mkMarrow = {
      system,
      pkgs,
      targetCpu ? null,
      pnameSuffix ? "",
      descSuffix ? "",
    }: let
      inherit (pkgs.stdenv.hostPlatform) isLinux;
    in
      blood-nix.lib.${system}.buildBloodPackage {
        pname = "marrow${pnameSuffix}";
        version = "0.0.3";
        src = ./.;
        entry = "marrow.main";
        binName = "marrow";
        release = true;
        doCheck = true;

        env = lib.optionalAttrs (targetCpu != null) {
          BLOOD_CPU = targetCpu;
        };

        nativeBuildInputs = lib.optionals isLinux [pkgs.patchelf];

        postFixup = lib.optionalString isLinux ''
          patchelf --add-rpath "/run/opengl-driver/lib" "$out/bin/marrow"
        '';

        meta = {
          description = "Low-memory, SIMD & GPU-accelerated ML/DL framework written in Blood${descSuffix}";
          homepage = "https://github.com/SyedMuzamilM/marrow";
          license = lib.licenses.mit;
          mainProgram = "marrow";
          platforms = systems;
        };
      };

    mkCudaPkgs = system:
      import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };

    mkMarrowCuda = system: let
      pkgs = nixpkgs.legacyPackages.${system};
      cudaPkgs = mkCudaPkgs system;
      cp = cudaPkgs.cudaPackages_12;
      base = mkMarrow {
        inherit system pkgs;
        targetCpu = if pkgs.stdenv.hostPlatform.isLinux then "generic" else null;
      };
      cudaLibPath =
        lib.makeLibraryPath [
          (lib.getLib cp.cuda_nvrtc)
          (lib.getLib cp.libcublas)
        ]
        + ":/run/opengl-driver/lib";
    in
      pkgs.symlinkJoin {
        name = "marrow-cuda-${base.version}";
        paths = [base];
        nativeBuildInputs = [pkgs.makeWrapper];
        postBuild = ''
          rm "$out/bin/marrow"
          makeWrapper "${base}/bin/marrow" "$out/bin/marrow" \
            --prefix LD_LIBRARY_PATH : "${cudaLibPath}"
          ln -sfn "$out/bin/marrow" "$out/bin/marrow-cuda"
        '';
        meta = base.meta // {mainProgram = "marrow-cuda";};
      };
  in {
    packages = forAllSystems (system: pkgs: let
      baselineCpu = if pkgs.stdenv.hostPlatform.isLinux then "generic" else null;
    in
      rec {
        marrow = mkMarrow {
          inherit system pkgs;
          targetCpu = baselineCpu;
        };
        default = marrow;
      }
      // lib.optionalAttrs (system == "x86_64-linux") {
        marrow-avx2 = mkMarrow {
          inherit system pkgs;
          targetCpu = "x86-64-v3";
          pnameSuffix = "-avx2";
          descSuffix = " (x86-64-v3 / AVX2)";
        };
        marrow-cuda = mkMarrowCuda system;
      });

    apps = forAllSystems (system: _pkgs: let
      marrowPkg = self.packages.${system}.marrow;
    in
      rec {
        marrow = {
          type = "app";
          program = "${marrowPkg}/bin/marrow";
        };
        default = marrow;
      }
      // lib.optionalAttrs (system == "x86_64-linux") {
        marrow-avx2 = {
          type = "app";
          program = "${self.packages.${system}.marrow-avx2}/bin/marrow";
        };
        marrow-cuda = {
          type = "app";
          program = "${self.packages.${system}.marrow-cuda}/bin/marrow-cuda";
        };
      });

    overlays.default = final: _prev: {
      marrow = mkMarrow {
        system = final.stdenv.hostPlatform.system;
        pkgs = final;
        targetCpu = if final.stdenv.hostPlatform.isLinux then "generic" else null;
      };
    };

    checks = forAllSystems (system: pkgs: {
      marrow = mkMarrow {
        inherit system pkgs;
        targetCpu = if pkgs.stdenv.hostPlatform.isLinux then "generic" else null;
      };
    });

    devShells = forAllSystems (system: pkgs: let
      inherit (pkgs.stdenv.hostPlatform) isLinux;
    in
      {
        default = blood-nix.lib.${system}.mkDevShell {
          src = ./.;
          packages =
            [
              pkgs.just
              pkgs.git
              pkgs.python3
            ]
            ++ lib.optionals isLinux [pkgs.pkg-config];
          shellHook = lib.optionalString isLinux ''
            export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          '';
        };
      }
      // lib.optionalAttrs (system == "x86_64-linux") {
        cuda = let
          cudaPkgs = mkCudaPkgs system;
          cp = cudaPkgs.cudaPackages_12;
          cudaLibPath =
            lib.makeLibraryPath [
              (lib.getLib cp.cuda_nvrtc)
              (lib.getLib cp.libcublas)
            ]
            + ":/run/opengl-driver/lib";
        in
          blood-nix.lib.${system}.mkDevShell {
            src = ./.;
            packages = [
              pkgs.just
              pkgs.git
              pkgs.python3
              pkgs.pkg-config
              cp.cuda_nvcc
              cp.cuda_cudart
            ];
            shellHook = ''
              export LD_LIBRARY_PATH="${cudaLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              export NVCC_FLAGS="-I${cp.cuda_cudart}/include"
              echo "Marrow CUDA 12 devShell (NVRTC + cuBLAS + nvcc)"
            '';
          };
      });
  };
}
