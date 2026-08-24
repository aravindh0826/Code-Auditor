# context-engine-compiler image

Real toolchains used by `find_errors` (via `src/compiler_service.py`) for
every language besides Python (Python uses the local `ast`/`pyflakes`
checker in `lint_tool.py` — no Docker needed for that one).

| Extension | Tool run |
|---|---|
| .c, .h | `gcc -fsyntax-only` |
| .cpp, .cc, .hpp | `g++ -fsyntax-only` |
| .java | `javac` |
| .go | `go vet` + `gofmt -l` |
| .rs | `rustc --crate-type lib` |
| .js, .jsx | `node --check` |
| .ts, .tsx | `tsc --noEmit` |
| .php | `php -l` |
| .rb | `ruby -c` |
| .cs | `mcs -target:library` (Mono) |

## Isolation per file checked

Each `find_errors` call on a non-Python file runs exactly one
`docker run --rm` against this image:
- `--network none` — no outbound network access from inside
- `--memory 512m --cpus 1 --pids-limit 128` — resource caps
- the only writable/readable path is a fresh temp dir holding just that
  one source file, destroyed the moment the container exits
- a hard wall-clock timeout (`CE_COMPILER_TIMEOUT_SECONDS`, default 30s)
  kills the container if a pathological input hangs the compiler

This container never stays running — `compile_check()` in
`compiler_service.py` starts one, reads its output, and it's gone.

## Building

```
docker compose build compiler
```

or standalone:

```
docker build -t context-engine-compiler:latest ./docker/compiler
```

The app container (see `../../docker-compose.yml`) launches these as
sibling containers over a mounted `/var/run/docker.sock` — it does not
run Docker-in-Docker, it talks to the host's Docker daemon.
