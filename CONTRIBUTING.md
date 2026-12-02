# Contributing

Bug reports and pull requests are welcome. Open an [issue](https://github.com/hud-evals/rua/issues) first for anything larger than a small fix, so we can agree on the shape before you write it.

## Develop

rua uses [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

`uv run pytest -m e2e` runs the LeRobot dataset tests, which skip when `lerobot` is not installed, and `-m slow` runs the tests that take minutes. The YAM tests render with MuJoCo; on a machine with no display, set `MUJOCO_GL=egl`.

The docs in [`docs/`](docs/) are a [Mintlify](https://mintlify.com) site. Preview them with `npx mint dev` from that folder. Change the docs in the same pull request as the code they describe.

## Release

`.github/workflows/release.yml` builds and uploads to PyPI with trusted publishing when a `v*` tag is pushed or a GitHub release is published, never on a push to `main`. It checks that the tag matches `rua.__version__` and refuses to upload while any dependency is a direct URL.

To release: bump `__version__` in `src/rua/__init__.py`, merge to `main`, then push the tag (`git tag v0.2.0 && git push origin v0.2.0`).
