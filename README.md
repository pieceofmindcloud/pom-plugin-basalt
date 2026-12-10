# Basalt

A POM plugin (`plugin_code: basalt`): a native `cdylib` loaded by
`pom-plugin-host`, with its own menu, screens and i18n embedded in the binary.

## Layout

| Path | What it is |
|---|---|
| `src/abi.rs` | C ABI v1 boundary (`create`, `ingest`, `query`, `free_buffer`, `shutdown`) |
| `src/lib.rs` | entry `pom_basalt_plugin_v1` and the operation dispatch |
| `src/context.rs` | `host.configure`: gateway, workspace root, host API, preferences |
| `ui/manifest.json` | `pom-plugin-ui/v1`: menu, routes, screens, i18n, docs, assets |
| `ui/src/host/` | the only code that reads `__POM_HOST__` (SDK helpers, `ready()`) |
| `ui/src/screens/` | one export per screen named in the manifest |
| `i18n/` | catalogs with bare keys; the build prefixes `basalt.` |
| `release/manifest.json` | release contract: ABI, `feature_set`, preferences schema and engine routes |
| `src/turn.rs` | `turn` engine route: Chat Completions, listen probability, token bans and usage |
| `scripts/` | UI build, native build, packaging, CI plan, license server upload and turn benchmark |
| `tests/contract.rs` | static contract checks of both manifests |

## Experimental micro-turn engine route

The plugin declares `turn` in `release/manifest.json` and publishes it in the
inference service's run-time `routes`. The POM engine gateway exposes it as
`POST /v1/engines/basalt/turn` and the bridge handles it at
`POST /pom/route/turn` on loopback. The route accepts `application/json` and
returns JSON, has a 10-second timeout, and reports token usage.

A request supplies `model` and either `messages` (`system`, `user` and
`assistant` string-content messages) or a raw `prompt`, plus optional
`max_tokens` (default 16), `stop`, `session_id`, `listen_threshold` and
`listen_prefix` (default `<`). The engine call is greedy, uses thinking-off
Chat Completions and requests 20 first-token alternatives. Basalt's raw
`/v1/completions` endpoint does not return logprobs, so `prompt` is wrapped as
one user message. When the reply starts with `listen_prefix` but the summed
probability of first-position alternatives beginning with that exact prefix is
below `listen_threshold`, the bridge tokenizes those alternatives with
`parse_special: true`, bans their ids with `logit_bias: -100` and retries once.
The answer includes the final text, listen decision, original `p_listen`,
attempt count, top candidates, token counts, timings and `x_pom.usage`.

`scripts/bench-turn.py` measures the same append-only, fixed-session loop
against a running Basalt OpenAI API; see its `--help` for connection options.

## Build and verify

```bash
scripts/build-ui.sh
POM_UI_REQUIRE_DIST=1 cargo test --locked
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
tests/test_ci_plan.sh
scripts/package.sh --platform linux-x86_64 --version 0.1.0
```

`scripts/package.sh` writes `dist-release/pom-plugin-basalt-<platform>.<ext>`, its
metadata and `pom-plugin-<platform>.json`, the manifest a GitHub release
attaches so the POM can install it from **Plugins > Add from GitHub**.

## Release

Run the **Publish plugin release** workflow with the platforms and a
`vX.Y.Z` tag per platform. A prerelease stays on GitHub; a stable release is
also uploaded to the license server (`POM_RELEASE_TOKEN`, `POM_RELEASE_API`
secrets), the POM's fallback when GitHub refuses or rate-limits.

## Local development in a POM node

With `POM_DEV_MODE=1` and this repository mounted next to the POM (under
`/opt/pom/dev-plugins`), **Plugins** offers a rebuild that runs the
`development.rebuild` steps of `ui/manifest.json`, then `cargo build`, and
installs the result without a license.
