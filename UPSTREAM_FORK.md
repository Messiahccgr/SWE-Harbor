# Harbor fork provenance

SWE-Harbor packages [Harbor v0.28.0](https://github.com/harbor-framework/harbor/tree/0520dd80f3e3a184adffdc0ca6912777849ec93c) as `harbor==0.28.0+trinity`. The source snapshot preserves the upstream [license](LICENSE), [citation](CITATION.cff), [README](UPSTREAM_README.md), workspace packages, documentation and tests. Upstream repository automation under `.github/` is omitted.

## Changes in this fork

- [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) record the fork version, pin RapidFuzz for similarity grading and provide a `swe-test` dependency group.
- [src/harbor/cli/main.py](src/harbor/cli/main.py) registers the `swe-ark` command group.
- [swe_harbor](src/harbor/swe_harbor/) and [swe_ark](src/harbor/swe_ark/) implement the evaluation protocol and graph runner. The upstream trial, job, environment and agent factories retain their original implementations.
- [Harness tests](tests/swe_ark/) and [statement tests](tests/unit/test_ark_statement_scope.py) exercise the fork without a separate dataset construction checkout.
- The [project README](README.md) and [Docker guide](SWE_ARK.md) describe installation and evaluation.

The evaluator consumes published release bundles. Dataset construction tools, benchmark bundles, model credentials and evaluation runs are outside this repository.
