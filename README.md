# SWE-KERNEL-BENCH

SWE-KERNEL-BENCH is a benchmark of GPU kernel optimization tasks derived from
real-world open-source pull requests.

This repository is being prepared for its initial release. The task-loader
package, benchmark tasks, reference results, and installation instructions will
be added with the initial package import.

## Contributing

Use the [issue tracker](https://github.com/IBM/swe-kernel-bench/issues) for bug
reports and feature proposals. See [CONTRIBUTING.md](CONTRIBUTING.md) for the
contribution process and DCO sign-off requirements.

The project is maintained by [@matanor](https://github.com/matanor). See
[MAINTAINERS.md](MAINTAINERS.md) for contact information,
[SECURITY.md](SECURITY.md) for private vulnerability reporting, and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations.

## Tests

The repository includes one mocked test to demonstrate CI before the package
import. Run it locally with:

```sh
python -m pip install pytest
python -m pytest --tb=short tests
```

`.travis.yml` configures these tests on Python 3.11. Automated pull-request builds
require this repository to be enabled in Travis CI with pull-request builds
turned on.

## License

Project software is licensed under [Apache License 2.0](LICENSE).

IBM-authored benchmark metadata, release manifests, reference results, and the
task format specification are licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Task code retains its applicable upstream licenses. The task release will
identify each task's source repository, revision, applicable licenses, and
required attribution notices.
