# Contributing

Bug reports and pull requests are welcome. Open an [issue](https://github.com/hud-evals/rua/issues) first for anything larger than a small fix, so we can agree on the shape before you write it.

## Develop

rua uses [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

`uv run pytest -m slow` runs the tests that take minutes.

The docs in [`docs/`](docs/) are a [Mintlify](https://mintlify.com) site. Preview them with `npx mint dev` from that folder. Change the docs in the same pull request as the code they describe.

## Release

`.github/workflows/release.yml` builds and uploads to PyPI with trusted publishing when a `v*` tag is pushed or a GitHub release is published, never on a push to `main`. The version comes from the git tag through hatch-vcs, so the build is `0.4.2.devN+g<sha>` anywhere off a tag. It refuses to upload while any dependency is a direct URL.

To release: merge to `main`, then push the tag (`git tag v0.5.0 && git push origin v0.5.0`). There is no version to edit in the code. Checkouts need the tags (`git fetch --tags`) to build a real version.
