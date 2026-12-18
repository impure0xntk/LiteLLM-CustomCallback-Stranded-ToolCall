{
  description = "LiteLLM Custom Callback - Stranded Tool Calls Detection";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        # Use nixpkgs with problem handler for litellm's sphinx dependency
        pkgs = import nixpkgs {
          inherit system;
          config = {
            problems.handlers = {
              sphinx.unsupportedPython = "warn";
            };
          };
        };
        pythonPackages = pkgs.python311Packages;

        # The callback package (built from pyproject.toml)
        callback-python = pythonPackages.buildPythonPackage rec {
          pname = "litellm-callback-stranded-tool-calls";
          version = "0.1.0";
          src = self;
          format = "pyproject";
          propagatedBuildInputs = [
            pythonPackages.litellm
          ];
          pythonImportsCheck = [ "callbacks.stranded_tool_calls" ];
          doCheck = false;
          meta = with pkgs.lib; {
            description = "LiteLLM callback to detect stranded tool_calls responses";
            license = licenses.asl20;
            maintainers = [ maintainers.impure0xntk ];
          };
        };

        # Python environment with litellm for running the proxy
        litellm-env = pythonPackages.buildEnv {
          name = "litellm-callback-env";
          paths = [
            pythonPackages.litellm
            pythonPackages.pyyaml
            pythonPackages.requests
          ];
        };
      in
      {
        devShells.default = pkgs.mkShell {
          name = "litellm-callback-dev";
          buildInputs = [
            pkgs.python311
            pythonPackages.litellm
            pythonPackages.pyyaml
            pythonPackages.pytest
            pythonPackages.ruff
            pkgs.git
          ];
          shellHook = ''
            export PYTHONPATH="$PWD:$PYTHONPATH"
            echo "🐍 LiteLLM Callback Dev Shell"
            echo "  Run tests: python tests/test_stranded_tool_calls.py"
            echo "  Validate config: python -c \"import yaml; print(yaml.safe_load(open('config.yaml')))\""
            echo "  Lint: ruff check callbacks/"
          '';
        };

        packages = {
          inherit callback-python litellm-env;
          default = callback-python;
        };

        checks = {
          test = pkgs.runCommandLocal "test" {
            buildInputs = [
              pkgs.python311
              pythonPackages.litellm
              pythonPackages.pyyaml
            ];
          } ''
            mkdir -p $out
            cd ${self}
            python3 tests/test_stranded_tool_calls.py
            echo "All checks passed" > $out/result
          '';

          package-test = pkgs.runCommandLocal "package-test" {
            buildInputs = [
              (pythonPackages.python.withPackages (ps: [
                callback-python
                ps.litellm
                ps.pyyaml
              ]))
            ];
          } ''
            mkdir -p $out
            cd $TMPDIR
            STRANDED_TEST_USE_INSTALLED_PACKAGE=1 python3 ${self}/tests/test_stranded_tool_calls.py
            echo "Installed package test passed" > $out/result
          '';

          lint = pkgs.runCommandLocal "lint" {
            nativeBuildInputs = [ pythonPackages.ruff ];
          } ''
            export RUFF_CACHE_DIR=$TMPDIR/ruff_cache
            ruff check ${self}/callbacks/stranded_tool_calls.py
            mkdir -p $out
            touch $out/result
          '';
        };
      });
}
