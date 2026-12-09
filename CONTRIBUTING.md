# Contributing

Contributions start with an Issue and resolve through a linked Pull Request.
`CHANGELOG.md` is a concise user-facing release index following
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), not a decision
or implementation log.

## Branch model

`main` is the stable release line and the default branch. It is a release
pointer only: it takes no direct commits and only fast-forwards onto a released
commit. `v1` is the 1.x development line, where fixes, enhancements, and
releases for the current major integrate. Target all 1.x pull requests at `v1`.
A 1.x release lands on `v1`, fast-forwards `main` onto it, waits for `main`
push CI to pass, and tags the release commit.

## Pull requests and validation

Run the full validation gate before opening a pull request:

```sh
just validate
```

- New public items require rustdoc covering summary, errors, panics, layout,
  and ownership contracts.
- The MSRV is Rust 1.93 (edition 2024) and rises only in minor releases, never
  in patch releases.
- Commit subjects use `<type>: <short imperative summary>` (≤72 characters);
  one crate per pull request; dependencies land and go green before consumer
  pins, and nothing is published without explicit authorization.
- Public Issues, PRs, commits, and docs must stand alone without private host
  aliases or local planning references.
