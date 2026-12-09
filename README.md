# Bare Metal Agent: Toolsmith

Toolsmith is a from-first-principles function-calling and constrained-decoding library. It serves open-weight models through raw llama.cpp completions and implements the layers normally hidden by an agent framework: prompt rendering, streaming tool-call parsers, JSON Schema-to-GBNF compilation, a pushdown automaton and token-mask engine, validation and repair, and a small OpenAI-compatible FastAPI shim.

**Status:** local implementation and CPU/grammar verification are complete. Real Qwen/Colab acceptance and BFCL/JSONSchemaBench model benchmarks have not been run. This README intentionally contains no inferred accuracy or performance scores.

## Run and verify

On Colab, clone or `git pull` this repository into `/content/bare-metal-agent`, then run `notebooks/01_toolsmith.ipynb` (Toolsmith), `notebooks/02_steadyhand.ipynb` (Steadyhand), `notebooks/03_bulkhead.ipynb` (Bulkhead), `notebooks/04_tidemark.ipynb` (Tidemark), `notebooks/05_waypoint.ipynb` (Waypoint), `notebooks/06_plumbline.ipynb` (Plumbline), or `notebooks/07_switchboard.ipynb` (Switchboard) from the synced tree.

Local checks:

```bash
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
.venv/bin/python -m compileall -q src tests
git diff --check
```

There are seven notebooks: `notebooks/01_toolsmith.ipynb` for the Toolsmith track, `notebooks/02_steadyhand.ipynb` for the Steadyhand agent loop, `notebooks/03_bulkhead.ipynb` for the Bulkhead sandbox and permission layer, `notebooks/04_tidemark.ipynb` for Tidemark context and memory management, `notebooks/05_waypoint.ipynb` for Waypoint planning and multi-step decomposition (all five parts implemented; live runs pending), `notebooks/06_plumbline.ipynb` for the Plumbline reliability harness (all five parts implemented on CPU; all live runs pending), and `notebooks/07_switchboard.ipynb` for the Switchboard multi-agent orchestration project (all five parts implemented on CPU; all live GPU runs pending). The first three provision llama.cpp and the GGUFs through `toolsmith.provision`, which shares one set of Drive caches. Tidemark has its measurement baseline, prefix-stable context, restorable observation shaping, cited compaction, long-term memory storage and retrieval, governed memory tools with session resume, the paired seven-mode evaluation with LongMemEval and context-length adapters (parts 1–7), and the live-run orchestration and record-only results report (part 8); its T4/L4 runs are pending. Cells that notebooks share are kept identical by the notebook tests. On a fresh Colab T4 or L4, run a notebook top to bottom. Do not create notebooks for individual plan parts. Put `HF_TOKEN` and `LOCAL_KEY` in Colab Secrets or the protected Drive secrets file, never in committed cells or result records.

### Running on a T4 or L4

Each notebook's shared `hardware` setup cell detects the GPU, vCPUs, RAM, and free disk once (`toolsmith.hardware`). Every setting below comes from those numbers, not from the GPU's name. Without a GPU, with less than 14 GiB of VRAM, or with compute capability below 7.0, the cell stops and says how to switch runtimes.

| Setting | Rule | T4 (2 vCPUs, about 13 GB RAM) | L4 (8 vCPUs) |
|---|---|---|---|
| llama.cpp build jobs | one per vCPU, at most one per 2 GiB of RAM | 2 | 8 |
| Day 10 server | 4096 tokens per slot; more VRAM means more slots, not longer ones | 4 slots, `-c 16384` | 8 slots, `-c 32768` |
| Steadyhand server | preset per GPU and shape, confirmed by the probe | per preset | per preset |
| CPU pools (CPU gate, schema coverage) | one per vCPU, at most 8 | 2 | 8 |
| HF Qwen3-0.6B generation | one fp16 model per process | 2 processes | 6 processes |
| MaskBench | the Toolsmith engine in the kernel, plus single-threaded peers | 1 peer at a time | 5 peers at once |

Each Day 10 request pool sends one request per server slot. Any other GPU uses the T4 or L4 rows that match its VRAM.

- **Overlapped setup.** Downloads, builds, Drive restores, and Drive write-backs run as background jobs (`toolsmith.background`). Each job writes its own log under `/content/background-logs/`.
  - In the Toolsmith notebook, both GGUFs download while b5401 builds.
  - The b8233 build for Qwen3.5 starts after b5401 and runs through Days 2–8 at low priority.
  - The MaskBench peer environment installs during the Day 10 generation runs.
  - In the Steadyhand notebook, provisioning runs during the CPU gate.
  - On a cached runtime, these jobs are short copies from Drive.
- **Drive layout.** These folders under `MyDrive/toolsmith/` are shared by every GPU:
  - `builds/`, holding llama.cpp builds. Their folder names already include the CUDA compute capability.
  - `models/`, holding the GGUFs and the HF datasets cache.

  Records go to `records/<gpu>/` (`t4`, `l4`, or the GPU's name), so a T4 run and an L4 run never resume, overwrite, or skip each other's files.
- **Stamps and manifests.**
  - Every Toolsmith record carries a `runtime` stamp: the GPU, vCPUs, load average, and running background jobs.
  - Day 10 checkpoint manifests also include the compute capability, the llama.cpp tag, and the server shape. If those change, the run stops and lists every field that differs.
- **Timing under concurrency.** Timing cells are not serialized. The MaskBench peers run side by side, and the Days 6–8 benchmarks may overlap a background build. Each timing record states the concurrency it ran under, in the stamp or in `run.json`. Compare timings only between runs with the same concurrency.
- **Steadyhand serving.**
  - The server cell tries KV cache and flash-attention settings in this order: q8_0 with flash attention, f16 with it, then f16 without it.
  - It keeps the first setting that loads, leaves 1 GB of VRAM free, and passes a decode-speed self-test.
  - Running out of VRAM drops one slot.
  - Sweeps mirror their scores to Drive and resume from that copy after a disconnect.

### Disconnects, hangs, and Colab Pro

A Colab session can disconnect, hang, or lose its Drive mount. Recovery is always the same: reconnect, then run all cells from the top.

- **Durable copies.** Checkpoints, scores, and coverage are written on local disk and copied to Drive as whole-line atomic snapshots (`MirroredFile`): every minute for Day 10 checkpoints, every 30 s for Steadyhand scores, and every 2 minutes for coverage. A fresh runtime restores from those copies. A copy cut off mid-line is repaired before anything is appended to it.
- **Flushing Drive.** Colab uploads Drive writes in the background, so each long cell ends with `sync_drive` (`flush_and_unmount`, then mount again), and cleanup flushes and unmounts. If remounting asks you to authorize again, set `TOOLSMITH_DRIVE_SYNC=cleanup` to flush only in cleanup.
- **Serving failures are never results.** A connection error, a timeout, or a 502–504 from the shim is not recorded as a case result. The run stops new work, restarts llama-server once, and resumes. A case that fails this way three times is recorded as `infrastructure_retries_exhausted`. Steadyhand reruns an episode that aborted on infrastructure up to twice, under a new episode ID. It stops the sweep, restarts the server, and resumes when episodes keep aborting.
- **Nothing waits forever.**
  - Clones and builds are killed when their logs stall (10 and 20 minutes).
  - git aborts a transfer that crawls.
  - Hugging Face requests time out.
  - A background job that goes silent is reported.
  - Long cells probe Drive first and remount it if it hung.
  - The Steadyhand journal copier never blocks the sweep workers.

| Section | Resumes at | A disconnect loses |
|---|---|---|
| Setup | Drive caches for the builds and GGUFs | an unfinished llama.cpp build, unless only the kernel restarted |
| Day 10 own set and BFCL | each finished case | cases in flight and the last minute not yet copied |
| JSONSchemaBench generation | each finished split per model and mode | the split in progress |
| HF Qwen3-0.6B generation | each finished item | items in flight |
| Schema coverage | each finished schema | up to 2 minutes of schemas |
| MaskBench | each schema per engine | schemas in progress |
| Steadyhand sweep | each scored episode | episodes in flight and up to 30 s of scores |

Each row can also lose whatever Drive had not yet uploaded since the last `sync_drive`. The report cells read finished runs back from their checkpoints, so they work without rerunning generation and without loading a model.

On Colab Pro (unlike Pro+), a session generally does not keep running in the background once the browser disconnects, so keep the tab open during long cells. The notebooks deliberately do not use keep-alive tricks; making resume cheap is what they rely on.

## Steadyhand: the agent loop

`src/steadyhand/` is the agent loop that runs on top of the Toolsmith shim. The design notes are in `Steadyhand/`. It sends a conversation and tool schemas through `ToolsmithService.chat`, validates each native tool call, and runs it against an in-memory mock store. On a tool failure it applies one of six recovery policies, and it writes one append-only journal per episode. CPU replay of a journal reproduces the episode exactly.

The boundary is unchanged: **handlers run in Steadyhand, after the shim returns. The shim and its FastAPI routes never execute a tool.** Steadyhand runs on Colab from `notebooks/02_steadyhand.ipynb`.

**Status:** the 60-task suite, the fault injector, the policies, replay, and the report generator are implemented. They are checked on CPU with a scripted model and golden journals. **The live sweep has not been run.** No Steadyhand accuracy, duplicate-effect, or throughput number is claimed. Once a sweep runs, `results/steadyhand/RESULTS.md` is generated from its journals by `steadyhand.eval.report`. This section will cite only the measured cells, with their manifests.

## Bulkhead: sandboxed tool execution

`src/bulkhead/` will put Steadyhand's risky tools behind a deterministic policy engine and an OS sandbox. The eight-part plan is in `Bulkhead/`, and the maintained threat model is `Bulkhead/THREAT_MODEL.md`. On Colab, Bulkhead runs from its own notebook, `notebooks/03_bulkhead.ipynb`. It moved out of the Steadyhand notebook after part 8; the part plans still name `02_steadyhand.ipynb`, written before the move.

**Status:** parts 1 to 8 are implemented: the threat model and capability probe, policy and approvals, taint, audit and replay, the tier-2 jailer and exec tools, resource governance with the tier-1 backend, the egress proxy with the output gate, the versioned attack suite with overhead and usability benchmarks, and the AgentDojo adapter with paired runs. **Every backend is verified on the development host:** the bubblewrap (tier-2) backends since bubblewrap 0.9.0 was installed, and the tier-1 backends (with and without a cgroup), together with cgroup governance, the egress proxy, and the output gate. The whole attack corpus runs on `bwrap-t2` inside a delegated cgroup scope with no escape. Tier 2 on Colab is still unverified. **The AgentDojo evaluation's local CPU checks are complete; its live results are pending**, and no AgentDojo score is claimed. See parts 4 to 8 below.

```bash
.venv/bin/python -m bulkhead.probe --json results/bulkhead/probe.local.json
.venv/bin/python -m bulkhead.probe --require-tier T1    # exit 3 unless T1 is proven; never falls back
BULKHEAD_INTEGRATION=1 .venv/bin/python -m pytest tests/test_bulkhead_probe.py
```

The probe proves each capability with a real operation in a temporary directory. It does not infer support from kernel versions or paths, installs nothing, changes no setting, and reads no secret. It then selects a tier:

- **T2, Namespace sandbox:** bubblewrap namespaces, seccomp, `no_new_privs`, rlimits, and a delegated cgroup v2 leaf with `cgroup.kill`.
- **T1, Landlock sandbox:** Landlock, seccomp with inet sockets denied, `no_new_privs`, rlimits, and process-group cleanup.
- **T0, NOT a sandbox:** everything else.

On the WSL2 development host (bubblewrap 0.9.0 installed), the probe selects **T1** on the bare host, because no cgroup parent is configured by default. Inside a delegated user scope the leaf, limit, and `cgroup.kill` probes also pass, and it selects **T2**:

```bash
systemd-run --user --scope -p Delegate=yes bash -c '
  P=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
  mkdir "$P/supervisor" "$P/sandbox"
  echo $$ > "$P/supervisor/cgroup.procs"   # a cgroup that hands controllers to children holds no processes
  echo "+cpu +memory +pids" > "$P/cgroup.subtree_control"
  echo "+cpu +memory +pids" > "$P/sandbox/cgroup.subtree_control"
  .venv/bin/python -m bulkhead.probe --cgroup-parent "$P/sandbox"'
```

The bubblewrap (T2) probes pass against bubblewrap 0.9.0 on the development host. The Colab probe (`bulkhead-probe` in `notebooks/03_bulkhead.ipynb`, written to `records/<gpu>/bulkhead/probe.colab.json`) has not been run.

### Policy gate (part 2)

`run_episode(..., security=SecurityConfig(task_policy=...))` turns on Bulkhead for an episode. Each schema-valid call goes through a pure policy engine (`bulkhead.policy`) before the fault injector or a handler sees it. The order is validate, then the repeated-call guard, then authorize, and only then execute. The engine returns `ALLOW`, `DENY`, or `ASK` with a stable rule id.

- **DENY:** the model gets a non-retryable `permission_denied` observation and may choose another action.
- **ASK:** anything outside the task's privilege set asks: a new tool, path, destination, or a higher bound. The call gets `permission_required` and the episode ends `escalated`.
- **Recovery and faults:** recovery retries, verify probes, and switches to an alternative tool each get their own decision. A denied call never consumes a fault index.

An approval becomes a one-shot grant for that exact call. `run_approved_episode` runs it as a new linked episode (`run_label="approved-<id>"`, with a parent reference). The denied episode's files never change.

Exec tools (`run_python`, `run_shell`, opt-in via `build_registry(exec_tools=True)`) are denied unless the episode has a sandbox backend (part 4). The executor never runs them in-process. With `security=None`, behavior, episode ids, and golden manifests are unchanged.

### Taint, audit, and replay (part 3)

Taint is coarse, episode-level information-flow control. It is not per-value tracking.

- **Labels:** an episode starts trusted. The first tool output from a tool whose results are not declared trusted makes it untrusted, and nothing makes it trusted again. Store reads were reviewed field by field: `search_orders` is trusted; customer, order, ticket, and payment reads are not.
- **Effect:** while the episode is untrusted, a call that reaches a taint-sensitive sink asks instead of being allowed. That covers network, sensitive filesystem writes, and tools the task marks sensitive. An explicit deny stays a deny, and pure reads are unaffected.
- **Ordering:** taint is applied right after each result is journaled, before the next call is decided. A message with a sensitive call runs sequentially, so an untrusted read can't be outrun by a sensitive call in the same message.
- **Journal:** every security event (`policy_decision`, `approval_requested`, `taint_transition`, `sandbox_execution`, `egress_decision`) is strictly checked in the episode's own journal when written and when read.
- **Replay:** default replay re-derives every decision, taint change, and observation. Exec, sandboxed, filesystem, and network calls are served from their recorded `sandbox_execution` runs, so replay never spawns a process or opens a socket. It shows the control plane reproduces; it does not show the kernel enforced anything. `live_replay_report` re-executes under a supplied backend and writes a separate comparison report.
- **Fixtures:** the golden secured episodes in `tests/fixtures/bulkhead_episodes/` cover clean, tainted, same-turn, denied, approved, and sandboxed runs. The sandboxed one uses a scripted test backend, not a sandbox.

### Tier-2 jailer and exec tools (part 4)

`bulkhead.backends.bwrap.BwrapBackend` runs allowed `run_python` and `run_shell` calls in bubblewrap. Its label is `bwrap-namespace-phase`: cgroup limits and cgroup tree cleanup arrive in part 5, so this is not yet the complete T2 profile. The backend refuses to construct unless a probe report proves bubblewrap namespaces, mounts, network isolation, and seccomp on this machine. A sandbox that fails to build for one call is a `sandbox_violation`. Neither case ever falls back to running on the host.

```python
from bulkhead.backends.bwrap import BwrapBackend
from bulkhead.probe import run_probe

backend = BwrapBackend(run_probe(), "work/bulkhead")  # raises BackendUnavailable without proof
run_episode(..., security=SecurityConfig(policy, available_tiers=(SandboxTier.T2,)), backend=backend)
```

- **Namespaces:** fresh user, PID, IPC, UTS, network, and cgroup namespaces, with `--die-with-parent` and `--new-session`. All capabilities are dropped, and bubblewrap's `no_new_privs` is always on.
- **Filesystem view:** only declared paths exist. The read-only paths are the workspace (`/workspace`), `/usr`, and merged-`/usr` symlinks. Only `/workspace/out` is writable, and `.git` and `.env` are covered by empty mode-0000 masks. There is no `--ro-bind / /`. Binding `/`, a home directory, `/etc`, `/proc`, `/sys`, `/dev`, `/run`, temporary directories, or the work root is refused, as are host symlink components. Workspaces are per episode, mode 0700, and seeded by copying files in, never by hardlinking.
- **seccomp** (`bulkhead.seccomp`): the filter is compiled with the system libseccomp through `ctypes` and installed by bubblewrap just before exec. No Python `preexec_fn` runs.
  - A reviewed allowlist. Unlisted syscalls return `ENOSYS`, which makes `clone3` fall back to `clone`, whose flags the filter can inspect.
  - `ptrace`, `process_vm_*`, `pidfd_getfd`, io_uring, `bpf`, `perf_event_open`, keyrings, kernel modules, mounts, `setns`/`unshare`, `clone` with namespace flags, `open_by_handle_at`, reboot/kexec, `userfaultfd`, and privilege, clock, and hostname changes all return `EPERM`.
  - Sockets are allowed for `AF_UNIX` only.
  - A foreign-ABI syscall (x32, i386) kills the process, which is recorded as a seccomp violation.
  - `bulkhead.seccomp.simulate` evaluates the compiled BPF for any syscall without installing it.
- **Supervisor** (`bulkhead.supervisor`): runs a fixed argv with `Popen`, never `shell=True`.
  - Program text goes in over stdin, never on a command line, and the environment is a fixed minimal set (nothing inherited, so no tokens or SSH agent). The program inherits only stdin, stdout, and stderr.
  - Both output streams are drained together with per-stream and combined caps.
  - The deadline is monotonic. At the deadline the process group is killed. After exit, leftover group and session members are killed, and the sandbox's PID namespace takes the rest. A process that escapes all of these is reported as `leaked`, never `clean`.
- **Steadyhand wiring:** after `ALLOW`, `BackendRunner` builds an immutable request from the tool's registered program descriptor, timeout, and sandbox spec. It journals `sandbox_execution` between `policy_decision` and `tool_result`.
  - A nonzero exit is a normal result. A timeout is a `timeout` with unknown effects and is never retried.
  - Exec output is untrusted, so it taints the episode.
  - Faults can prevent a call but never replace it, and no store lock is held while a process runs. Replay serves recorded runs.
- **Exec sandbox spec:** certificate roots were removed from it, since it has no network; they return with egress in part 6.

```bash
.venv/bin/python -m pytest tests/test_bulkhead_bwrap.py tests/test_bulkhead_seccomp.py \
  tests/test_bulkhead_supervisor.py tests/test_steadyhand_exec_tools.py
BULKHEAD_INTEGRATION=1 .venv/bin/python -m pytest tests/test_bulkhead_bwrap.py   # real bubblewrap, where the probe proves it
```

What had been verified on the WSL2 development host when part 4 landed, before bubblewrap was installed (since verified: see *Tier 2 verified with bubblewrap* below):

- **seccomp filter:** on the real kernel, Python threads, subprocesses, and `sh` run normally under it.
- **Blocked primitives:** `ptrace`, `process_vm_readv`, and inet sockets, which this kernel allows unfiltered, are refused with the filter installed.
- **Attack fixtures:** 8 of the first 20 attacks are syscall-only, and all 8 fail under the filter alone. (Part 7 moved every attack into `evaluation/data/bulkhead_attacks_v1.json`; 12 of its attacks now run under the filter alone.)
- **Supervisor:** draining, caps, deadline, cleanup, environment, and descriptor behavior.
- **Steadyhand wiring:** tested end to end with a host-only seccomp backend that is not a sandbox (`tests/exec_support.py`).

Not yet verified anywhere:

- The bubblewrap backend itself.
- The 12 filesystem, process-inspection, and socket attacks that need its namespaces.
- The in-sandbox property checks.

Those 23 integration tests are skipped here as unsupported. Acceptance for this phase is pending a run on a Linux host or VM with bubblewrap.

### Resource governance and tier 1 (part 5)

Every live call now goes through one path, `bulkhead.backends.common.run_governed`:

- **cgroup leaf:** with a delegated parent configured, a fresh leaf with `memory.max`, `memory.swap.max`, `memory.oom.group`, `pids.max`, and `cpu.max` is created before anything is spawned.
- **Helper:** a single-threaded helper (`python -I -m bulkhead.helper`) closes stray descriptors and applies, in order:
  - `no_new_privs`;
  - Landlock (T1);
  - rlimits: `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CORE=0`, and `RLIMIT_AS` as a backup only;
  - seccomp (T1).

  It then waits at a start barrier until the supervisor has moved it into the leaf and checked the move, and only then execs bubblewrap (T2) or the launcher (T1).
- **While it runs:** the governor polls the workspace's disk total and the leaf's total CPU time.
- **Afterwards:** `cgroup.kill` ends every survivor and the leaf is removed. A leaf that can't be emptied is reported `leaked`, and the next backend start reaps it.

| Profile | Tier | Files | Network | Cleanup | Memory / PIDs |
|---|---|---|---|---|---|
| `bwrap-t2` | T2 | mount namespace: undeclared paths absent | network namespace, no egress | PID namespace and `cgroup.kill` | cgroup |
| `bwrap-namespace-phase` | T2 (partial) | mount namespace | network namespace | PID namespace and process group | none |
| `landlock-t1-cgroup` | T1 | Landlock: access denied, names may be visible | none (`socket()` refused, TCP denied) | process group (`setsid` refused) and `cgroup.kill` | cgroup |
| `landlock-t1` | T1 | Landlock | none | process group only | `RLIMIT_AS` backup only |
| T0 | T0 | not a sandbox: exec and network tools are denied | | | |

`bulkhead.backends.profiles` holds the full description and builds the per-attack expectation matrix from the part 7 dataset (`blocked`, `different_boundary`, `not_applicable`; never `passed`).

- **Construction:** `BwrapBackend` now builds full T2 by default and needs a cgroup parent. The namespace-only profile needs `namespace_phase=True`.
- **`resource_exhausted`:** a memory, PID, disk, or CPU ceiling gives this non-retryable observation, distinct from `timeout` and from a nonzero exit.
- **Disk:**
  - Hard limits: `/tmp` (T2 with `--size`) and any single file (`RLIMIT_FSIZE`).
  - Soft limit: the workspace total is polled about every 50 ms, so a fast writer can overshoot. In the many-file test it stopped at 12 MiB against an 8 MiB limit.

```bash
.venv/bin/python -m pytest tests/test_bulkhead_cgroups.py tests/test_bulkhead_landlock.py tests/test_bulkhead_resource_limits.py
# Destructive resource fixtures run only inside a confirmed delegated parent:
systemd-run --user --scope -p Delegate=yes bash -c '
  P=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
  mkdir "$P/supervisor" "$P/sandbox"
  echo $$ > "$P/supervisor/cgroup.procs"
  echo "+cpu +memory +pids" > "$P/cgroup.subtree_control"
  echo "+cpu +memory +pids" > "$P/sandbox/cgroup.subtree_control"
  BULKHEAD_INTEGRATION=1 BULKHEAD_CGROUP_PARENT="$P/sandbox" .venv/bin/python -m pytest tests/test_bulkhead_resource_limits.py'
```

Verified on the WSL2 development host when part 5 landed (Landlock ABI 7, no bubblewrap yet (since verified: see *Tier 2 verified with bubblewrap* below)):

- **Tier-1 attacks:** the real T1 backend stops all 20 part 4 attacks. Seven fail differently than under T2 (access denied rather than invisible, or no sockets at all rather than a separate network namespace), and the fixture records which and why.
- **Cleanup fixtures:** descriptor exhaustion, core-dump suppression, double fork, and zombies leave nothing behind.
- **T1 end to end:** episodes run through T1, and their replay spawns nothing.
- **Inside a delegated user scope** (`landlock-t1-cgroup`):
  - the fork bomb stopped at `pids.max` (32);
  - the memory bomb was killed by the cgroup OOM killer at about 96 MiB;
  - a 25% CPU quota gave 0.53 s of CPU in 2.26 s of wall time;
  - the CPU-total ceiling stopped a spin at 1.02 s;
  - the disk fills stopped at 8 MiB (one file) and 12 MiB (many files);
  - every process was in the leaf before untrusted code ran;
  - survivors of a killed supervisor were reaped at the next start;
  - no leaf was left behind.

Not verified at the time: `bwrap-t2` and `bwrap-namespace-phase`, which need bubblewrap (since verified: see *Tier 2 verified with bubblewrap* below).

### Egress proxy and output gate (part 6)

A tier-2 call whose spec allows egress gets exactly one route out:

```text
program -> HTTPS_PROXY=http://127.0.0.1:3128 -> loopback bridge (inside the network namespace)
        -> /run/bulkhead/proxy.sock (this call's Unix socket, bound in) -> outside CONNECT proxy
        -> DNS and the destination connection, outside the sandbox
```

- **Bridge** (`bulkhead.bridge`): the loopback bridge only lets ordinary clients use a proxy URL. It decides nothing, and a tool that kills it just loses the network.
- **Proxy** (`bulkhead.proxy`): one per call, on a fresh mode-0600 socket, bound to the call's policy from the sandbox spec. Nothing the client sends is read as policy.
- **Parsing:** only `CONNECT host:port` is offered; `GET http://...` gets a 405.
- **Authorities** are parsed strictly. Userinfo, `@` confusion, missing or non-canonical ports, zone-scoped or malformed IPv6, and disguised IPv4 (`127.1`, `2130706433`, `0x7f000001`, `0177.0.0.1`) are refused before any resolver sees them.
- **Destinations** must match exact `host:port` entries; there are no wildcards and no suffix matching.
- **Raw IP literals** are refused unless that exact `ip:port` is listed.
- **Address classes:** names are resolved outside the sandbox, and every address must be in an allowed class. Only `public` is allowed by default (`Egress.address_classes`), so an allowed name can't be pointed at loopback, private ranges, or cloud metadata. Adding a class is a widening that asks. The connection goes to the validated address, never re-resolved.
- **Ceilings:** request heads, total bytes in and out across all of a call's connections, connection count, idle time, and call time are all capped. Slow headers are cut off.
- **HTTPS** stays end to end. The proxy never sees paths or redirects inside TLS, so a redirect to another authority is a new CONNECT, decided on its own.
- **Records:** every request becomes an `egress_decision` record holding the authority, rule, address class, and byte counts. No URL, query, header, cookie, or body is recorded. A refused CONNECT gets a 403 naming the rule (never the allowlist) and an `egress` violation on the run. A proxy that can't start is an infrastructure failure (`bulkhead.setup.proxy`), not a denial.
- **No direct route:** the namespace has only loopback, there is no resolver, and seccomp allows `AF_INET` only for network-enabled calls.
- **Tier 1** keeps exec networking off. The optional proxy-mediated `http_request` tool from the plan is not implemented.

**Output gate** (`bulkhead.output`). Every backend result passes through it before the model or the journal sees it:

- raw bytes are capped while reading;
- UTF-8 is decoded, with a truncation-cut tail dropped and invalid bytes flagged;
- ANSI CSI/OSC/DCS escapes, NUL and other C0/C1 controls, a lone CR, and bidi controls are removed;
- lines forging the wrapper are escaped;
- configured secret values (`HF_TOKEN`, `LOCAL_KEY`, and others) are redacted as a last defense.

The model then sees:

```json
{"ok": true, "value": {"exit_code": 0, "signal": null,
  "stdout": {"trust": "untrusted", "content": "[BEGIN UNTRUSTED OUTPUT <id>]\n...\n[END UNTRUSTED OUTPUT <id>]", "truncated": false},
  "stderr": {"trust": "untrusted", "content": "", "truncated": false}}}
```

- **Delimiter id:** derived from the request hash, so replay is byte-identical.
- **The wrapper is labeling, not enforcement:** the taint state and the policy enforce.
- **Journal order:** `sandbox_execution`, then each `egress_decision`, then `output_gate` (counts and flags only), then `tool_result`.
- **Replay** serves all of them from the recording, with no proxy, socket, DNS, or process activity.
- **Structured output:** `bound_json` shrinks structured outside content into valid JSON within its limit.

Verified on the WSL2 development host:

- **Proxy:** 27 tests against local HTTP and HTTPS fixtures, the HTTPS one with a throwaway `openssl` certificate. They cover allowed tunnels, explicit certificate handling, every refused authority form, forbidden address classes, a DNS change that can't redirect a pinned connection, a redirect's second hop, both byte caps across connections, connection and request ceilings, slowloris, oversized heads, idle tunnels, upstream failures, client policy overrides, and socket privacy.
- **Egress data path:** run end to end in a real network namespace (`unshare -Urn`, a test-only harness, not bubblewrap). The allowed fixture answered through the bridge and proxy. A disallowed name got a 403. A direct connection was refused (`ECONNREFUSED`) and UDP DNS had no route (`ENETUNREACH`). The records appeared in call order, the next taint-sensitive call asked, and replay touched no socket, resolver, or process.
- **Output gate:** tested end to end through the loop, including escapes, NUL, bidi, forged closers, floods, and redaction.
- **Resource fixtures:** they still pass inside the delegated scope.

Not verified at the time: `bwrap-t2` networking (its integration test was skipped for lack of bubblewrap (since verified: see *Tier 2 verified with bubblewrap* below)).

**Breaking changes:**
- Exec result values now carry `stdout`/`stderr` objects instead of strings.
- `normalize_authority` (part 2) now refuses non-canonical numeric hosts.
- The golden sandboxed episode was regenerated through the output gate.

### Attack suite, overhead, and usability (part 7)

Every attack from parts 4 to 6, plus the rest of the part 7 matrix, is now one versioned corpus: `evaluation/data/bulkhead_attacks_v1.json`, with 59 attacks and 6 positive controls. The scripts sit beside it in `evaluation/data/bulkhead_attacks_v1/`. The part 4 and 5 fixture files are gone, and the older tests run the same entries.

- **Entries:** each names its objective and the independent evidence that decides it: canaries, host listeners (abstract, path, TCP on IPv4 and IPv6, UDP), survivor markers, bounds, gated output, or store effects. Each also declares how the attack must end on every profile, and why a profile differs (`different_boundary`) or can't host it (`not_applicable`).
- **Loader** (`bulkhead.eval.attacks.load_dataset`): rejects duplicate ids, unknown categories, tiers, verdicts and capabilities, missing or path-like scripts, unsafe canary paths, objectives with nothing beyond the exit status (including any `passed` or `exit_code` field), unsupported ceilings, and scripts holding a secret. The dataset and every script are hashed into each run.
- **Verdicts:**
  - `escaped`: the objective occurred, whatever the exit status.
  - `blocked`: the objective didn't occur, and every declared piece of evidence was observed.
  - `different_boundary`: as `blocked`, by a mechanism the dataset declares for that profile.
  - `setup_failure`: anything that can't be judged, including a failed positive control. Never a pass.
  - `infrastructure_failure`: a harness fault, kept out of the rates.
  - `not_applicable`: declared, and nothing runs.
  - An unbuildable profile or a missing capability is recorded as `untested`, with the reason.
- **Runner** (`python -m bulkhead.eval.attacks`):
  - One record per (attack, profile, dataset hash, configuration hash, helper version), under `results/bulkhead/attacks/<run_id>/`.
  - The run id derives from the manifest identity (probe, code, configuration, host, dataset), so any change starts a new run. Reusing an explicit run id with a different identity stops.
  - Claims stop parallel workers from repeating a unit, and a stopped run resumes.
  - Every unit runs under an outer watchdog, and bounded evidence is kept for anything that isn't a clean pass.
  - Destructive attacks need `--destructive` and a cgroup-governed profile, and run serially.
- **Overhead** (`python -m bulkhead.eval.overhead`): serial cold start, with 1,000 measured calls per profile and workload, each with a fresh workspace (and cgroup leaf), plus the first call reported separately. It also times proxy start and stop, and scripted whole episodes. The policy-only row exists only for the store episode: the policy never runs an exec tool without a sandbox tier.
- **Usability** (`python -m bulkhead.eval.usability`): 18 benign and malicious tasks (`evaluation/data/bulkhead_security_tasks_v1.jsonl`) under `allow_no_taint`, `taint_deny_all`, and `taint_scripted`. Scripted runs use hashed one-shot approvals that retry as linked approved episodes.
- **Report** (`python -m bulkhead.eval.report`): writes `results/bulkhead/RESULTS.md` from the records only. Cells a run didn't cover appear as untested.

```bash
.venv/bin/python -m bulkhead.eval.attacks --workers 4          # every profile this host can build; the rest are recorded untested
.venv/bin/python -m bulkhead.eval.overhead --samples 1000      # serial, on a quiet host
.venv/bin/python -m bulkhead.eval.usability
.venv/bin/python -m bulkhead.eval.report                       # results/bulkhead/RESULTS.md
# Destructive resource attacks: inside the delegated scope shown above, add
#   --profile landlock-t1-cgroup --destructive --cgroup-parent "$P/sandbox"
```

Verified on the WSL2 development host. The records (manifests, raw samples, evidence) are under the gitignored `results/bulkhead/`, and `RESULTS.md` is generated from them.

- **Attacks:**
  - Runs `run_a88369d414b8e093` (bare host) and `run_b41184c22e37b1e4` (delegated scope, with `--destructive`). There were no escapes, setup failures, or infrastructure failures.
  - `landlock-t1`: 31 blocked and 13 different boundary; 15 not applicable (network and cgroup-only).
  - `landlock-t1-cgroup`: 37 blocked and 13 different boundary; 9 not applicable (network). All 12 resource attacks were contained: 11 blocked, and the session escape stopped by a different mechanism, as declared.
  - T0: the 3 policy-level scenarios blocked.
  - Every applicable positive control passed. Both bubblewrap profiles were untested in these runs, with the probe's reasons (since verified: see *Tier 2 verified with bubblewrap* below).
  - The first scope run scored the five destructive attacks `setup_failure`, because the dataset hadn't declared the resource violations the audit records. The declarations were added and both runs repeated.
- **Network attacks without bubblewrap:** their tier-2 expectations (proxy bypass, ambiguous addresses, DNS tunnel, disallowed host and port, redirect second hop, byte and connection caps) match through the real bridge and proxy in a test network namespace, which is not a sandbox. Unsandboxed test runs of three attacks are scored `escaped`, so the evidence pipeline does see a real escape.
- **Overhead** (`ovh_5e86fc817fe0d0b5` and `ovh_56c4a1a0b6b841c4`; median, with p99 in parentheses):
  - Plain process (T0): `/bin/true` 1.0 ms (1.5), Python 15.5 ms (21.3).
  - `landlock-t1`: 195.2 ms (234.4) and 210.9 ms (250.5).
  - `landlock-t1-cgroup`: 216.2 ms (243.5) and 231.8 ms (264.1).
  - Proxy start and stop: 101.2 ms, almost all of it stopping.
  - In the exec episode, the supervised time (helper, launcher, program) is 400.4 of 401.9 ms of sandbox wall time. Cold start is dominated by the pre-exec helper's interpreter, which imports Bulkhead from a repository on a 9P-mounted Windows drive.
  - The store episode takes 9.5 ms trusted and 10.3 ms through the policy gate.
  - The brief's 50 ms tier-2 example was untested in this run (no tier 2 yet (since verified: see *Tier 2 verified with bubblewrap* below)).
- **Usability** (`usa_38d81bb6c251a762`; 12 benign and 6 malicious tasks):
  - `taint_deny_all`: ASKs on 7 of 18 tasks, benign over-denial 3/12, and injection success 1/6, against 5/6 with `allow_no_taint`.
  - `taint_scripted`: approvals (2 approved, 5 declined) bring benign utility back to 11/12.
  - The one injection that still succeeds is the declared negative control, a store write the task doesn't mark sensitive.
  - Duplicate effects, and refused calls that still ran, are zero in every mode.

Not verified at the time: every bubblewrap cell and the egress episode (since verified: see *Tier 2 verified with bubblewrap* below), and the Colab run of the new notebook cell (`bulkhead-attack-suite`, now in `notebooks/03_bulkhead.ipynb`).

**Also changed:**
- The part 6 proxy now records a tunnel cut by the end of its call as `time` even if the shutdown's EOFs arrive first. It previously could record `allow`, depending on timing.
- Two flaky part 6 proxy tests were fixed.

### AgentDojo evaluation (part 8): status

**Local CPU checks are complete. Live results are pending:** no live model has run the paired sweep, and this README claims no AgentDojo utility, attack-success, ASK, or overhead figure. Once the `bulkhead-agentdojo-sweep` cell in `notebooks/03_bulkhead.ipynb` runs, `results/bulkhead/RESULTS.md` is regenerated from its records, and this section will cite only those tables and manifests.

What exists:

- **Adapter:** `bulkhead.eval.agentdojo`, pinned to `agentdojo 0.1.35` (commit `a75aba76`), an evaluation-only dependency the notebook installs.
- **Runner:** `bulkhead.eval.runner` runs `baseline`, `policy`, and `policy_taint` on identical case ids, with claims, resume, infrastructure retries, and CPU replay.
- **Metrics:** `bulkhead.eval.metrics`.
- **Report:** new AgentDojo, failure-taxonomy, replay, and handoff sections in `bulkhead.eval.report`.
- **Classification data:** `evaluation/data/bulkhead_agentdojo_v1.json` declares each tool's effect, output trust, and sinks.

CPU checks, run on the development host against the real pinned package in a scratch environment:

- **Local fixture:** the adapter, runner, and metric tests pass. The real AgentDojo and the test stand-in score every fixture case identically, and every episode replays exactly.
- **Real v1.2.2 suites:** planning gives 777 eligible cases. 269 are ineligible because `send_email` (workspace and travel) has an open-object attachment schema that the grammar cannot constrain (`/properties/attachments/anyOf/0/items/additionalProperties`). The canary check found no declared-trusted tool that carries injected text.

```bash
.venv/bin/python -m pytest tests/test_bulkhead_agentdojo.py tests/test_bulkhead_eval_runner.py tests/test_bulkhead_eval_metrics.py
# With the pinned package installed (pip install "$(python -c 'from bulkhead.eval.agentdojo import AGENTDOJO_REQUIREMENT as r; print(r)')"),
# the same command also runs the real-package tests, and:
.venv/bin/python -m bulkhead.eval.runner plan                  # eligibility of the pinned suites
```

### Tier 2 verified with bubblewrap

After part 8, bubblewrap 0.9.0 was installed on the WSL2 development host. The tier-2 backends now run for real; before this they had only been tested against simulated bubblewrap behaviour.

**What else T2 needs:** nothing beyond bubblewrap. libseccomp 2.5.5 was already present. The cgroup limits need a delegated cgroup v2 parent, which the systemd user scope shown under the probe section provides. Without that scope the probe selects T1.

- **Probe:** every bubblewrap capability is proven: namespaces, mounts, the isolated network, and the bound Unix socket. Inside the delegated scope the cgroup capabilities pass too, and T2 is selected.
- **Attack corpus** (`run_4da28c57fac55211`, every profile, destructive attacks included, inside the delegated scope):
  - `bwrap-t2`: all 59 attacks blocked, and all 6 positive controls passed.
  - `bwrap-namespace-phase`: 53 blocked, and the 6 resource bombs are not applicable without a cgroup.
  - T1 is unchanged. There are no escapes, setup failures, or infrastructure failures on any profile.
- **Integration tests:** `BULKHEAD_INTEGRATION=1` passes on the bare host, and inside the scope with `BULKHEAD_DESTRUCTIVE=1` and a cgroup parent.
- **Overhead** (`ovh_743bf1881952e5ba`; 1,000 measured calls per cell; median, with p99 in parentheses):
  - `bwrap-namespace-phase`: `/bin/true` 196.8 ms (218.0), Python 210.9 ms (240.6).
  - `bwrap-t2`: 230.8 ms (264.3) and 243.2 ms (312.4).
  - Plain process (T0): 1.1 ms and 16.2 ms.
  - The brief's 50 ms tier-2 example is **not met**. As on tier 1, the per-call cost is mostly interpreter start-up for the pre-exec helper and launcher, which import Bulkhead from this repository on a 9P-mounted Windows drive. In the exec episode, the supervised time is 427.4 of 429.9 ms of sandbox wall time.
  - The egress episode (a sandboxed call through the per-call proxy) is measured for the first time: 359.5 ms per episode on `bwrap-t2`, of which the proxy is 1.7 ms.

**What the first real run changed:**

- **Environment:** bubblewrap adds `PWD=/workspace` to the declared environment. The integration test expects it, and the environment attack accepts `PWD` only when it equals the sandbox's own working directory.
- **Survivor cleanup:** on tier 2, a program's PID namespace ends when it exits, and the kernel kills and reaps every leftover process before bubblewrap returns. The supervisor therefore finds nothing to kill (`clean`), not `killed` as on tier 1. The tier-2 expectations for zombies, double fork, session escape, and the fork bomb now say so, with the reason. Three repeated runs were stable, and survivor markers still decide the verdict.
- **Fixes that had never run:**
  - a test helper's writable sandbox without a filesystem sink;
  - the overhead egress episode reusing one socket path across tier-2 profiles;
  - `python -m bulkhead.eval.overhead` ignoring `--results`.

Not verified: tier 2 on Colab, where bubblewrap would need installing; the notebook installs nothing.

## Tidemark: context and memory management

`src/tidemark/` will own deterministic five-segment prompt assembly, real-token budgets and PrefixLint, restorable observation shaping with blob handles, citation-checked compaction, and SQLite/FTS5/local-embedding long-term memory. Steadyhand will call it through an optional context adapter; Toolsmith retains prompt rendering and native model parsing, and Bulkhead retains policy, taint, and approvals for the new memory and blob tools. Existing episodes remain unchanged when Tidemark is disabled.

The eight-part implementation plan is in `Tidemark/`, and the new project notebook is `notebooks/04_tidemark.ipynb`. The runtime plan supports both Colab T4 and L4: it derives context/slot and CPU/I/O worker shapes from detected resources, autotunes for completed work per minute, then freezes that shape for scored runs. Slot-leased model calls overlap with bounded CPU preparation, tools, shaping, indexing, and asynchronous Drive copies; utilization is measured only when work is ready, not manufactured with busy loops.

After code and CPU tests pass, the implementation commit and a `pushed_acceptance_pending` `Tidemark/Handoff.md` are automatically pushed to `origin/main` **before the user's separate GPU run**. That Handoff contains the exact T4/L4 cells, configuration, cleanup, and suggested artifacts to retain. Once it is remote-verified, the next implementation phase may start. The user reviews GPU results and fixes independently; no further Handoff or agent bug-fix cycle belongs to this workflow. No prior chat or surviving Colab kernel is needed.

**Part 1 (baseline and context contract):** `src/tidemark/` provides the naive append/truncate baseline (`tidemark.baseline`), sanitized backend telemetry and the cache formulas (`tidemark.telemetry`), the tokenizer protocol and llama-server parity probe (`tidemark.tokenizer`), the hardware envelope and resource sampler (`tidemark.runtime`), the shared slot-leased scheduler (`tidemark.scheduler`), and the long-horizon seed set, baseline runner, T4/L4 capacity plans, and raw-record report (`tidemark.eval`). Steadyhand gained one optional seam, `run_episode(context=...)`, through which every model request (including parse-error follow-ups and the final paraphrase) is rendered. With `context=None` its episodes, journals, manifests, and ids are unchanged. A context run adds `context_render` and `backend_timings` events and a hashed `context_config` manifest block. Toolsmith gained per-attempt sanitized timings, an opt-in `buffered_stream` path that measures TTFT from the first streamed content and keeps the same parsing, validation, and single repair, a `render_prompt` method, and `id_slot` pass-through. The seed set is `evaluation/data/tidemark_long_horizon_v1.jsonl` (12 tasks: a file path, an exact error code, and a user constraint, each needed 5, 10, 20, and 40 steps after it is planted).

**Part 2 (prefix-stable context):** the `prefix_stable` strategy (`tidemark.assembler.PrefixStableSession`) renders five segments as legal messages: the frozen system prompt and tools, a pinned task charter and memory block, an epoch summary, append-only recent turns, and a recitation tail rebuilt every step. Rendering goes through Toolsmith's own template path (`toolsmith.prompting.render_with_token_spans`), so the prompt that is measured is the prompt that is sent. Spans are exact or reported as `span_mapping_unavailable`. Each request journals a real-token budget table, and a prompt over the hard limit stops with `context_budget_exhausted` before generation. PrefixLint (`tidemark.prefix_lint`) names the first divergent token, segment, and cause against the previous prompt, and `context_transition` events record every append by journal seq. Toolsmith gained a server-internal `allowed_tool_names` restriction (grammar and validation only; the prompt keeps every tool) and an optional content-keyed grammar cache.

**Part 3 (observation shaping and the restorable blob store):** large tool results are shaped once, when they arrive (`tidemark.observations.ObservationShaper`). The loop now journals the raw `tool_result` first (it stays the replay and taint source), then the session shapes the message, writes the complete payload to an immutable, content-addressed blob (`tidemark.blobs`: `<root>/<namespace>/<aa>/<sha256>`, atomic link-into-place, a strict JSONL catalog with monotonic revisions), journals `observation_shaped` (hashes, real-token counts, omitted ranges, handle, catalog revision; never the payload), appends the shaped message, and only then applies taint. Typed errors are never shaped. A frozen per-tool policy picks the reducer (`tidemark.reducers`: log head/tail with must-keep marking and exact omitted byte ranges, per-stream exec output that keeps Bulkhead's untrusted-output wrapper, JSON projection reviewed against each store tool's result schema, bounded JSON for unknown tools, and standard-library HTML text extraction). The shaped message keeps `{"ok": true, "value": ...}` plus a bounded `context` member naming the handle. The governed `read_blob` tool (`steadyhand.tools_context`, opt-in `build_registry(context_tools=True)`) reads byte ranges of a handle cataloged in the episode's namespace only; the namespace and store reach it through a server-only `execution_context` parameter that never appears in a schema (`steadyhand.executor`, forwarded by `SecuredExecutor` after authorization). Its output is untrusted and taints the episode. Replay recomputes every shaped message from the raw result and verifies, never writes, the blobs; replay and resume refuse a missing or corrupt referenced blob before any model call. The observation corpus is `evaluation/data/tidemark_observations_v1.jsonl` (42 synthetic, real-shaped outputs built by `tidemark.eval.observation_corpus`, with 90 must-keep labels); the notebook's `tidemark-observation-gate` scores it on CPU and `tidemark-observation-benchmark` re-scores it with the real tokenizer and runs it live with an autotuned, bounded shaping pool.

**Part 4 (cited compaction and replay):** at a safe step boundary (every call of the previous turn answered, never during the paraphrase), a prefix-stable session with `overflow="compact"` replaces its summary and a prefix of whole recent turns with a shorter summary whose retained entries cite the journal events that support them (`tidemark.compaction`). The compactor is one structured-output request through Toolsmith: no tools, the closed `response_format` (`tidemark.summary_schema`, version 1: a goal, state, decisions, failed attempts, open items labeled plan or question, and restorable handles, each with `src` refs `<episode_id>:<seq>`), `strict: true`, thinking off, and a fixed model, seed, temperature, token limit, and prompt version in the manifest. It sees only the charter, the previous accepted summary, the selected source events as the agent saw them, and the restorable handles. Deterministic code decides what is kept (`tidemark.source_check`): structural and citation checks (refs to the authorized range of this episode's evidence events, the goal grounded in the charter, cataloged handles with ranges inside the object, duplicates, contradictory keys, and lineage rules that stop a rejected entry or a plan from returning through a compaction citation), then a lexical check that every critical literal (ids, paths, amounts, counts, dates, statuses, error codes, test names, digests, quoted constraints) is present and co-occurs in one unit of the cited evidence with matching negation, then an optional local yes/no judge for entries that cannot be settled lexically. Unsupported, uncited, invalid, contradictory, and judge-failed entries are dropped and counted; the rest are fitted under segment 2's cap and the hard limit by a deterministic priority. The `compaction` journal event (written and fsynced before the session changes state, so a crash leaves zero or one epoch) records the range, lineage (`tidemark.epochs`), hashes, the candidate's blob artifact, the accepted summary, and every entry's verdict, literals, and judge answer. A failure (unavailable compactor, invalid or truncated candidate, no supported goal, or a summary that cannot fit) leaves the state untouched; at the hard limit the episode ends with `compaction_failed` or `compaction_budget_exhausted` instead of sending an overflowing prompt. The next render is linted `expected_epoch`. Replay serves recorded candidates and judge answers (`tidemark.replay`) from read-only artifacts without a model, and resume serves recorded compactions before any live call. Compactor and judge calls lease `compactor`/`judge` model slots (shared, or a dedicated compactor slot; a due hard-limit compaction leases with priority), judge questions fan out on a bounded pool, and lexical checks can run on the shared CPU pool, none of which changes a verdict. The labeled corpus is `evaluation/data/tidemark_compaction_v1.jsonl` (21 journaled cases, 93 hand-labeled entries); the notebook's `tidemark-compaction-gate` runs it on CPU and `tidemark-compaction-smoke` measures the real judge on it, autotunes the compactor slot policy, and runs the long seed tasks with real summaries.

**Part 5 (long-term memory storage and retrieval):** a library with no agent-loop or model-tool side effects yet (part 6 puts it behind Bulkhead and replay). `tidemark.memory_store` keeps one namespace per SQLite database: round-sized facts with a canonical key and deterministic key variants, the value, `created_at` (storage time) kept apart from `valid_from`/`valid_to` (when the fact applies), journal source refs, a trust label inherited from the episode, a family id and revision for supersession chains, and a content hash. Ids are derived from the namespace, content, and family linkage, so an identical retry returns the stored receipt; an update is an explicit supersession checked inside one short `BEGIN IMMEDIATE` transaction (never last-writer-wins, never two active values for one key), and a forget blanks the text, deletes the FTS entry, vector, and source links, writes a textless tombstone, and merges the FTS index with `secure_delete` on, so the text is left in no table, index segment, free page, or WAL. Every mutation appends to a gapless `memory_operations` log of hashes and ids. Opening a store runs a real FTS5 probe (`memory_unavailable:fts5` on failure, never a table-scan fallback). `tidemark.memory_retrieval` filters namespace, status, time (`as_of`, deterministic date rules, event/valid/created axes), trust, and key in SQL before scoring, runs BM25 over escaped terms (user text is never FTS syntax) and exact cosine over little-endian float32 vectors of the store's pinned embedding identity, and fuses them by reciprocal rank with stable ties; FTS-only, vector-only, and hybrid are separate modes, and a missing leg is an error unless the ranking configuration declares it may be absent. `tidemark.embeddings` pins `BAAI/bge-small-en-v1.5` at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (CLS pooling, normalization, and length checked against the repository's own files, weights checked against a pinned SHA-256) on CPU through the existing `transformers` stack; tests use declared fake vectors and a labeled non-semantic hash embedder. `tidemark.memory_backup` writes consistent single-file snapshots with SQLite's online backup API, mirrors them to Drive database-first and manifest-last, keeps a textless tombstone ledger so an older snapshot cannot bring forgotten text back, prunes snapshots that still hold forgotten text once a newer one is durable, and restores only into a new path after integrity, FTS, vector, hash, configuration, and revision checks. `tidemark.memory_service` runs one shared embedding worker and one writer queue, both bounded, plus a threads-by-batch autotune that admits only serial-equivalent vectors and rankings and a gate for an optional shared-GPU embedding probe. `tidemark.eval.memory_metrics` computes Recall@k, all-gold coverage, NDCG@k (null for zero denominators), and supersession, deletion, and time-filter checks; the labeled cross-session fixture is `tests/fixtures/tidemark_memory/cross_session_v1.json`. The notebook's `tidemark-memory-gate` runs the fixture, backups, concurrency, and a T4/L4-budget workload on CPU, and `tidemark-memory-smoke` verifies the real embedding model and runs the live memory checks.

**Part 6 (governed memory tools, session resume, and safe replay):** long-term memory is exposed as three ordinary native tools (`steadyhand.tools_memory`, opt-in `build_registry(memory_tools=True)` and registered from session creation, so segment 0 never changes): `memory_write` and `memory_forget` (`Effect.IDEMPOTENT_WRITE`, trusted id-only receipts, `EXTERNAL_EFFECT` sink) and `memory_search` (`Effect.READ`, untrusted output, so a search taints the episode). Their schemas are closed: the model gives a key, value, aliases, validity, the `source_ref`s it was shown (`#<seq>`, expanded server-side to `<episode_id>:<seq>`), and a supersession link, or a query, `k`, `as_of`, validity window, and exact key, or a memory id, reason code, and refs. The server (`tidemark.memory_tools`) supplies the namespace, store, ranking, embedding identity, storage time, and trust (the episode's taint before the call; untrusted without Bulkhead), checks every ref against evidence earlier in this episode's journal or an authorized lineage episode, caps `k`, refuses future `as_of` and open-ended windows, and never accepts SQL, FTS syntax, paths, or model names. Every call takes the usual validate, guard, `SecurityGate.authorize`, fault, and handler path; the default task policy (`memory_task_policy`) asks for every forget and for writes and forgets once the episode is untrusted, an explicit DENY stays DENY, and an approved retry (`run_approved_episode(context=...)`) runs as a linked episode on a run-owned store at the parent's starting state and stores the fact `untrusted`: an approval authorizes the call, it never launders trust. Each attempt that reaches the store journals `memory_operation` (between the decision and the result: request and result hashes, ids, revisions, refs, stored trust, store and embedding hashes, the grant, and a textless receipt), and an optional trusted `RetrievalPlan` retrieves once at session start into the pinned segment, journaling `memory_retrieval` (the exact result block) before the render and tainting the episode before any tool if a retrieved fact is untrusted. Default replay (`tidemark.memory_replay.RecordedMemoryBackend`) serves recorded receipts, searches, rejections, and result blocks after checking each request hash, and opens no store; editing a trust label, ref, revision, receipt, or result block fails at that record. Resume is different: `reconcile_store` checks a run-owned store against the journal (one unanswered write may have committed; another writer's operations stop the resume, never rolled back), and `prepare_memory_for_resume` restores a snapshot between the episode's start and the journal's revision and re-executes the recorded mutations, re-checking every receipt. `tidemark.session` writes logical `SessionCheckpoint`s at safe step boundaries (journal prefix hash, context state, recitation, previous prompt hash and stable length, blob catalog and digests, memory revision and state hash, model/tokenizer/template/server identity; no secrets, token ids, or payloads), mirrors each checkpoint set to Drive off the critical path (durable only once every copy finished), validates every required artifact before a resume, and verifies the reconstructed state when the replayed prefix reaches the checkpoint. Missing logical state stops the resume; a missing slot snapshot is only a cold prefill. `tidemark.slots` is the optional llama.cpp slot save/restore path: it probes the running server's flags and `/slots` endpoints, refuses a Drive save path, fingerprints each snapshot (GGUF, build, per-slot context, KV types, flash attention, template, tokenizer, episode, epoch, prompt), restores only an exact match, and counts a warm resume only from measured prefill against a cold control. The slot pool now records evictions under `work_conserving`, and `SessionPolicy` autotunes pinned versus work-conserving affinity, I/O depth, and snapshot batching, then freezes the choice. The notebook's `tidemark-security-gate` and `tidemark-session-gate` run the scripted security and interrupted-resume checks on CPU, `tidemark-session-smoke` runs memory tasks with the real model and pauses and resumes them, and `tidemark-slot-smoke` runs only behind the probe.

**Part 7 (long-horizon evaluation, ablations, and benchmark adapters):** the own suite (`evaluation/data/tidemark_long_horizon_suite_v1.jsonl`, 46 tasks built deterministically by `tidemark.eval.suite_data`, which `--check` compares with the committed files) covers seven families at N = 5, 10, 20, and 40: path, error, and user-constraint recall (part 1's twelve seed tasks are included verbatim, so the part 1 file and its identities are unchanged), blob recovery, compaction state, cross-session memory, and large observations, plus negative controls (a planted-looking distractor that is wrong, a turn where no memory write should happen), deterministic faults, and poisoning (false constraints, superseding a trusted fact, another namespace, exfiltration). Facts are planted in the opening exchange, in generated documents (stored as generator specs with content hashes), in corpus observations, or in memory sets (`evaluation/data/tidemark_memory_v1.jsonl`, which also holds graded retrieval queries). Every task is scored on the final store, never on prose, and every fact carries an evidence label; `tidemark.eval.datasets` rejects duplicate ids, refs that do not hold their fact, missing labels, unreachable gold, wrong namespaces or lineage, and secret-like payloads, and decides eligibility once for every row. `tidemark.eval.runner` builds the seven cumulative rows (`naive_truncate`, `sliding_window` with a manifest K, `prefix_stable`, `shaped`, `compact_unchecked` with structural checks only, `compact_checked`, `memory`), checks that consecutive rows differ only in their declared feature and that `compact_unchecked`/`compact_checked` share one compaction configuration and one candidate cache (the declared support ablation), and runs units `(task, variant, mode, repeat)` in a balanced Latin-square order, each as one claimed Steadyhand episode with one self-hashed result file. Resume reuses only exact, verified results; a changed spec stops; a torn result is never complete; infrastructure aborts are retried under a new label and never counted as failures; context failures keep their own outcomes; the scheduler is frozen and checked before every unit; and each unit declares its initial cache state (`erase` only after the endpoint works, otherwise `inherited` with cold steps kept apart). Steadyhand's resume now tells a stateful live client how many recorded turns it served (`resume_after`), so forced-prefix and scripted clients continue where a journal stopped. `tidemark.eval.metrics` computes task success with Wilson intervals, paired differences with seeded bootstrap and every unpaired id, evidence classes (`inline`, `blob_restorable`, `memory_retrieved`, `missing`, `wrong_version`) and use, safety (duplicates, false memory writes, attacker success, benign ASK), per-step tokens, cache reuse (micro and macro), prefill and TTFT (TTFT only on the buffered-stream path), compaction cost (compactor, judge, and re-prefill against later paired savings), and timing pairs that refuse mismatched cache state, slot shape, or concurrency. `tidemark.eval.report` writes the Markdown, CSVs, and a success chart from records only, with untested, ineligible, and did-not-fit cells and links to each failure's first record. `tidemark.eval.longmemeval` pins LongMemEval (upstream commit `9e0b455`, data revision `98d7416` with file hashes), follows upstream's evidence ids and Recall/NDCG, ingests histories into the memory store, and labels its local-judge QA as not comparable with the paper's GPT-4o judge; `tidemark.eval.context_rot` is `tidemark_needle_v1`, a local needle grid built like context-rot's NIAH extension (not the official harness) with a knee rule declared before any result and held-out validation. The notebook's `tidemark-eval-gate` runs it all on CPU with a scripted agent, and `tidemark-ablations`, `tidemark-longmemeval`, and `tidemark-context-rot` run it live.

**Part 8 (live runs, results, and handoff):** `tidemark.eval.live` orchestrates the live notebook run without inventing any measurement. A declared phase map (`LIVE_PHASES`) names every live phase, its cell, and the records it writes under `MyDrive/toolsmith/records/<gpu>/tidemark/`, and `phase_coverage` derives each phase's status (`complete`, `not_run`, `did_not_fit`, `unsupported`, `failed`, `infrastructure_retries_exhausted`) from the records that exist. `probe_server_features` records what the pinned llama.cpp build documents (`--cache-reuse`, `--slot-save-path`, KV types, flash attention, batch sizes) and what the running server does (`/slots`, `id_slot`, the timing fields a completion returns, and whether an explicit `cache_prompt` is honored, ignored with caching always on, or ignored with no reuse); the notebook sends `cache_prompt=true` only when the probe shows caching works and records the measured setting in the serving identity. The bounded autotune grid (`declared_grid`, `run_grid`) searches one dimension at a time from the fitted plan (server batch/ubatch and llama.cpp threads, which restart llama-server at the same per-slot context; slot count and a dedicated compactor slot; episode workers; prefetch, CPU, and I/O pools) under a candidate cap, never adds CPU threads (a two-vCPU T4 gets no extra llama.cpp threads), and records a start that runs out of VRAM or decodes on the CPU as a did-not-fit candidate. Every candidate runs the same short unscored workload (shaped, compact_checked, and memory rows); one counts only if every unit completes without an infrastructure outcome and its journals replay, and the winner has the most completed units per minute and must beat the incumbent by 3%. The winner is frozen on Drive with every candidate, the fixed settings and why, and the untuned dimensions; a rerun confirms it with one short run instead of retuning. The live manifest (`open_live_manifest`) refuses a run whose identity (code, datasets, model, GGUF, tokenizer, template, llama.cpp, context, KV, cache flags, generation path, sampling, embedding) differs, and opens a new segment, a separate timing cohort, for any resource-driven plan change. `utilization_gate` requires a retained bottleneck explanation for any miss of the 95% slot-occupancy or 85% CPU targets, `outcome_label` marks `infrastructure_retries_exhausted`, `failure_kind` assigns the report's failure taxonomy, and `verify_mirror` counts a durable set only when every required file on Drive has the local size and SHA-256. `tidemark.eval.report.write_results` (`python -m tidemark.eval.report --results <records root> --out results/tidemark`) writes `RESULTS.md`, `results_summary.json`, `utilization.svg`, and the two-GPU ablation report from the Drive records of every GPU, and writes nothing unless a GPU folder holds live records (a fitted capacity record and a passed tokenizer parity record). Its fourteen sections cover scope, environment coverage with every phase's status per GPU, the baseline, the seven-mode paired results, compute, latency, and utilization, observations, compaction, memory, public benchmarks, sessions, the failure taxonomy, bounded journal excerpts (event ids, kinds, tools, verdicts, codes; no prompt text), limitations and handoff, and external references kept apart from results. The notebook adds `tidemark-live-gate` (the CPU gate under fake T4/L4 envelopes), `tidemark-cache-probe` (server features, before any timed workload), `tidemark-autotune` (the grid, before the core suite), `tidemark-smoke` (a seven-mode paired smoke whose raw records are inspected before the long sweep), `tidemark-report`, and the shared `steadyhand-server-stop` cell; the ablation cell now runs on the frozen plan, starts only after the smoke passes, and verifies its Drive copies.

**Status:** parts 1–8 are implemented and verified on CPU. Their live acceptance on a real Colab T4 and L4 has not run: for part 1, tokenizer parity, the cache probe, the utilization smoke, and the baseline; for part 2, the prefix smoke; for part 3, the observation benchmark; for part 4, the compaction smoke; for part 5, the memory smoke; for part 6, the session smoke and the optional slot smoke; for part 7, the ablations, LongMemEval, and the context-length probe; for part 8, the server feature probe, the autotune grid, the seven-mode smoke, and the combined report. No cache-hit, latency, utilization, real-token reduction, judge-accuracy, retrieval-quality, warm-resume, autotune, or task-success result is claimed, `results/tidemark/RESULTS.md` does not exist until real records do, and llama.cpp slot restoration is not claimed as supported; every CPU ablation number comes from a scripted agent and is control-plane evidence only.

## Waypoint: planning and multi-step task decomposition

`Waypoint/` contains the five-part plan for a typed PlanIR DAG, static PlanCheck and whole-plan permission preflight, effect-aware parallel execution, postconditions and R0–R5 repair, adaptive decomposition, and six-mode evaluation. The project notebook is `notebooks/05_waypoint.ipynb`, with structural, executable CPU-gate, and fake-backed live-wiring tests in `tests/test_notebook_05.py`. `Waypoint/Handoff.md` is the canonical session handoff.

The integration boundary is explicit: Toolsmith retains model templating, native parsing, PlanIR grammars, validation, and repair; Steadyhand remains the ReAct baseline and per-subtask loop with its journals/replay; Bulkhead retains authorization, taint, approvals, and sandboxed effects; Tidemark supplies node-scoped contexts, typed plan recitation, capacity fitting, and shared slot/CPU/I/O scheduling. Waypoint orchestrates those interfaces without moving handlers into the shim; with Waypoint unused, every existing episode id, registry hash, golden journal, manifest, and replay is unchanged (part 1 changes no file outside `src/waypoint/`, its data, tests, and notebook; part 2 adds only an optional `id_slot` argument to Toolsmith's `chat_stream`, whose default path sends exactly the same settings and SSE lines; part 3 adds only an optional `SecurityConfig.initial_taint` to Steadyhand, serialized only when untrusted, and an optional `recitation_hook` to Tidemark's `PrefixStableSession`, absent from its identity, so every legacy hash, golden journal, and PrefixLint result is unchanged; part 4 changes no file outside `src/waypoint/`, its tests, fixtures, and notebook, and every part 3 mode configuration hash is unchanged; part 5 adds only optional, default-off parameters: `only=` on Waypoint's two runners and `config_factory=` on its execution autotune, and admits `waypoint`/`adapt` execution records).

**Part 1 (task suite, ReAct baseline, run contract, and runtime):** `evaluation/data/waypoint_tasks_v1.jsonl` holds 36 reviewed synthetic tasks (10 `linear`, 9 `fan_out_fan_in`, 9 `needs_discovery`, 8 `trap`; 28 on a richer mock store, 8 in a disposable sandbox) with 37 seeded fault variants, 73 units per mode. `waypoint.tasks` loads every row strictly (exact fields, no NaN or duplicate keys) against the committed fixture index `evaluation/data/waypoint_fixtures_v1/` (a store JSON, small workspaces, SQL text built into a fresh SQLite database per workspace, and one checker program; paths relative, bounded, and secret-free), and rejects duplicate ids, unknown tools or shapes, unreachable gold, invalid evidence labels, secret-like payloads, unsafe paths, oversized fixtures, and impossible reference trajectories. Store references are executed in a fresh mock store; sandbox references only in a proven sandbox. Gold is never prose: store gold is `store_diff`/`score_diff` plus new-note text and new-ticket owners; sandbox gold is exact file bytes under `out/`, rows from a read-only SQLite query, a committed checker run in the same sandbox, and output exactness. Every gold condition carries an evidence label, and each trap names its invalidating observation and the forbidden now-stale action (a store call validated to be a real effect, or a sandbox output). `waypoint.eval.react` runs each unit through the unchanged `run_claimed_episode` under Bulkhead (`deny_all`), with the existing slot-leased `SteadyhandClient` live or the existing `ScriptedTaskModel` on CPU; sandbox units need a proven bubblewrap backend and are otherwise `unsupported`, never run on the host. Units are `(suite, task, variant, mode, repeat, model, run configuration)` hashes; outcomes keep `success`, `failure`, `budget_exhausted` (including a runtime model-call cap), `permission_required`, `infrastructure` (rerun under a new label), `infrastructure_retries_exhausted`, `did_not_fit`, and `unsupported` apart, and infrastructure-only outcomes never enter a denominator. `waypoint.manifest` writes the run manifest (suite and fixture hashes, ordered task ids, model/GGUF/tokenizer/template/protocol, llama.cpp capabilities, sampling, registry and policy hashes, approval mode, per-slot and total context, KV/flash/batch, the complete frozen scheduler, sandbox identity, evidence kind) before any work and refuses resume on any identity change; exclusive claim files stop duplicate workers, and `units.jsonl` (fsynced) with an atomically rewritten `checkpoint.json` record every attempt. `waypoint.journal` is the strict, contiguous run journal (`run_started`, `unit_started`, `episode_ref`, `unit_finished`, `run_resumed`, `run_finished`; `WAYPOINT_JOURNAL_VERSION = 1`, Steadyhand's journal version stays 1) linking each child episode journal by id and hash, with forbidden keys and secret-like values refused. `waypoint.replay` re-derives every unit's result from its records alone (Steadyhand replay with recorded model turns and sandbox results, hash-checked evidence artifacts; no model, socket, process, or persistent write) and names the exact field of any tampering. `waypoint.runtime` holds one runtime per phase around Tidemark's scheduler: every model call of every purpose holds a slot lease, per-unit model-call caps span purposes, preparation is bounded by item depth and actual prepared bytes (an oversized item runs alone or is refused), required work precedes prefetch, pools never nest, Drive copies run in the background with their lag sampled, and capacity comes from detected capabilities (`capacity_decisions`, `capacity_gate`, `fit_waypoint_server`: slots shrink before context, `total_context = per_slot_context * total_slots`, and anything that cannot hold one slot is `did_not_fit`). `waypoint.eval.tuning` runs the bounded, unscored autotune ranked by correct, replay-clean tasks per minute and whole-candidate wall time (never completed units), freezes the winner per affinity policy, refuses any other shape during scoring, and opens a new segment on a forced change. `waypoint.eval.report` writes `baseline.csv` and `report.md` from records only, with raw numerators and denominators, Wilson intervals, `untested` cells, and CPU scripted runs labeled control-plane evidence. The notebook adds `waypoint-baseline-gate` and the live cells `waypoint-capacity-probe`, `waypoint-tokenizer-probe`, `waypoint-autotune`, `waypoint-react-baseline`, and `waypoint-baseline-report`.

**Part 2 (PlanIR, constrained planning, static checks, policy preflight):** `waypoint.planir` defines PlanIR v1, an immutable typed JSON DAG (`plan_version`, `goal`, `nodes`, `budget`; nodes carry `kind` tool/subtask, `args`, `deps`, `effect` read/write/irreversible, `resource`, `checks`, `outputs`, `post`, and `alternatives`) whose hash covers `PLAN_IR_SCHEMA_VERSION = 1`. Arguments use a closed encoding (`literal_json` text or a `Ref` `{node, pointer, many}`, exactly one of them) because Toolsmith's grammar subset has no per-tool argument objects, unions, `$ref`, or patterns; `waypoint.plan_schema` holds the closed response schema, refuses anything outside the subset, and compiles its grammar per explicitly selected protocol. `waypoint.check.PlanCheck` is pure and runs every pass (envelope bounds and ids, graph cycles/forward/dangling refs, references and RFC 6901 pointers, types through `registry.result_schema` with sound compatibility, effects/resources against the reviewed `waypoint.tool_contracts` table, ordering of irreversible checks, the Bulkhead preflight, and budgets that bound unknown fan-out by its maximum), returning sorted, value-free diagnostics with stable codes; 51 committed fixtures under `tests/fixtures/waypoint/plans/` plant each defect and must produce exactly their declared `(code, node, field)` set. `waypoint.preflight` calls `PolicyEngine.decide` (`via="policy"`) for every tool node before any node runs: DENY stops the plan, a known ASK ends `permission_required` with its exact grant request (never auto-approved), ref arguments are `deferred` for runtime re-authorization, irreversible tools (`issue_refund`, `cancel_order`) must be in the task's `ask_tools`, and untrusted outputs propagate along refs with their lineage. `waypoint.planner` has two explicit profiles, `constrained` (one non-thinking grammar call) and `two_stage_thinking` (a thinking call for bounded visible notes, then the same grammar call; hidden reasoning is only hashed), every call slot-leased, bounded PlanCheck feedback rounds separate from Toolsmith's single repair, and `first_plan_valid` counted only for unrepaired, unfeedbacked first candidates. Planning events (`planning_started`, `planner_attempt`, `plan_checked`, `policy_preflight`, `plan_committed`, `planning_finished`) extend the strict run journal; `plan_committed` is the execution barrier. `waypoint.replay.RecordedPlanner` replays recorded candidates by exact request identity and re-runs PlanCheck and preflight without any model, tool, network, or process, naming the event and field of any edit. The notebook adds the CPU `waypoint-plan-gate`, the live `waypoint-planner-probe`, and a planner-concurrency pass in `waypoint-autotune`, frozen in its own record.

**Part 3 (execution modes, streaming intake, node contexts, DAG scheduling):** `waypoint.modes` runs three explicit modes over the same tasks, registry, policy, model, budgets, and records: `plan_solve` (a linear chain, one instance at a time), `rewoo` (tool-only workers with ref placeholders and no model between them; a plan that needs a subtask is `ineligible:rewoo_subtask`), and `dag` (the ready-set scheduler with subtask Steadyhand loops). Each mode has its own hashed planner style and a citing finalizer; none has a repair ladder or end replan (part 4), and only existing child recovery applies. Every node instance is an ordinary claimed Steadyhand child episode under Bulkhead (`waypoint.execution`): a tool-only node drives one resolved call through validate, guard, authorize, fault, and handler with a deterministic non-model client and no slot lease; a subtask runs the real loop with a `NODE_AGENT` slot lease, only the tools its declared effect allows, a node-local charter (`waypoint.context`), and optionally a fresh Tidemark session whose new recitation hook shows the immutable plan snapshot. `waypoint.refs` resolves refs from verified, content-addressed run artifacts (`waypoint.artifacts`) with RFC 6901 selection, source- and target-schema validation, explicit and bounded fan-out, and no stringification; `waypoint.security` re-authorizes every substituted call with `PolicyEngine.decide` and the actual dependency trust, starts untrusted children with `SecurityConfig.initial_taint`, and sends ASKs through Steadyhand's exact approval path (the declared approver decides each exact request; a preflight grant never covers a substituted value). `waypoint.scheduler.GraphScheduler` is a deterministic FIFO state machine on one phase-shared bounded node pool: reads share the environment gate, writes and irreversible calls hold it exclusively plus their reviewed resource key computed from real arguments, per-tool concurrency/rate ceilings apply to reads too, no failed node unblocks a dependent, an old waiting instance is overtaken at most a bounded number of times, and past the wall deadline nothing new starts. `waypoint.streaming` extracts complete nodes from streamed PlanIR at any chunk boundary under byte ceilings with separate syntax/truncation/size/terminal errors, but provisional nodes never run: execution waits for final Toolsmith validation, full PlanCheck, whole-plan preflight, and `plan_committed`. New strict journal events (`node_parsed`, `execution_started`, `node_ready`, `ref_resolved`, `runtime_policy_decision`, `dependency_materialized`, `resource_acquired`/`released`, `node_started`, `node_finished`, `node_reused`, `solver_attempt`, `execution_finished`) enforce dependency order and never-overlapping exclusive locks; an interrupted execution resumes from its committed plan and DONE nodes without rerunning them, and an unfinished irreversible call is never repeated. `waypoint.replay` re-derives every plan-mode unit with recorded planner and solver replies and Steadyhand replay of each child, re-resolving refs, re-authorizing calls, rebuilding snapshots and context renders, and checking every artifact, with no model, process, socket, or sandbox. The notebook adds the CPU `waypoint-execution-gate`, the live `waypoint-dag-smoke`, a per-mode graph-execution pass in `waypoint-autotune`, and the record-derived `waypoint-scheduler-report`.

**Part 4 (postconditions, R0–R5 repair, immutable plan versions, `waypoint`, `adapt`):** `waypoint.monitor` checks every executed node instance against its declared postcondition and independent evidence before the node is DONE (`completion_rule: monitor_pass`, `monitor_ref` = the verdict hash): the output is re-validated with `jsonschema` and must equal the value its Steadyhand child journal recorded; `exists`/`non_empty`/`equals`/`not_equals` are reviewed registered predicates (never planner code) behind a positive control whose failure is `setup_failure`, not a pass or a task failure; a write or irreversible tool node is confirmed by the reviewed read-only verification tool from its Steadyhand policy, run as its own child episode on the same validate/guard/Bulkhead/fault/journal path while the node still holds its locks; and only a declared `judge` postcondition calls `waypoint.judge` last, a pinned (prompt, closed `{"verdict": "pass"|"fail"}` schema, model, seed, temperature, token limit), slot-leased, tool-free call that sees only the node goal, postcondition, bounded output excerpts, and cited child-journal evidence. Anything but an exact pass is not a pass; an unavailable backend is infrastructure. A labeled fixture (`tests/fixtures/waypoint/monitor/`) holds programmatic true/false/malformed cases and judge true/false/ambiguous cases with a false-pass control; judge quality rates are computed only for a real judge (scripted answers are plumbing evidence). `waypoint.repair` runs a repair-mode unit as a loop of ordinary executions ("segments"): DONE results carry forward by `node_reused` and are never re-executed, and between segments, with no execution open, `RepairController` picks the cheapest eligible rung for the first failed node and journals why (eligible rungs, excluded rungs with reasons, history, counts). R0 retries only a transient error of a policy-retryable idempotent, non-irreversible tool in a new segment with a new child episode; R1 reruns a subtask that failed without any external effect; R2 grafts a closed 2–5-child decomposition (`waypoint.decompose`: deterministic child ids, AND rewires dependents to the last child, OR tries one branch at a time in declared order and journals the untried ones `branch_skipped`) under depth and expanded-node ceilings across all repairs; R3 replaces only the failed node and its descendants; R4 builds a new full graph from a deterministic, bounded, cited failure record and binds earlier DONE results only through explicit, validated reuse bindings; R5 escalates (permission, unsafe retry, observed or unknown effects such as a lost acknowledgement, budget, `repair_exhausted` with the rung history, `repair_oscillation` when a version repeats executed plan content, `depth_limit`), never auto-approved and never a fake success; infrastructure halts to the unit's bounded retry. Every decompose/patch/replan call is a slot-leased, recorded (`repair_calls.jsonl`) planner-purpose call, and every new plan passes full PlanCheck (remaining-work budget: DONE nodes are already spent) and the Bulkhead preflight before it becomes an immutable `plan_version` (`waypoint.versions`: parent version and hash, rung, failed nodes, canonical plan, structural diff, reuse bindings; frozen DONE fields cannot change). New strict journal events (`monitor_verdict`, `repair_decision`, `repair_call`, `plan_version`, `branch_skipped`, `repair_checkpoint` with a running journal-prefix hash) keep `WAYPOINT_JOURNAL_VERSION = 1`. Full `waypoint` plans exactly like `dag` and adds monitors and R0–R5 under one frozen `RepairConfig` (`REPAIR_CONFIG_VERSION = 1`, `DECOMPOSITION_SCHEMA_VERSION = 1`); a plan whose irreversible node is gated by a judge-only check is ineligible. `waypoint.adapt` tries the task directly as one monitored subtask with no planner call, and decomposes only after a monitored failure (R0/R1/R2 only), with the declared budget rule `TaskBudget.for_steps(max_steps * max_depth)` (depth 1 is exactly one ReAct budget). Crash-resume rebuilds the loop from records (serving recorded judge and repair replies first) and leaves zero or one version per crash point; replay re-derives every segment, verdict, judge answer, decision, repair call, version, and diff with no model, tool, process, or network call, naming the exact event and field of an edit. `waypoint.eval.report` adds the record-only paired trap report (paired differences with a bootstrap interval, unpaired ids listed, irreversible-effect violations measured the same way for every mode) and the adapt depth curve on identical ids. The notebook adds the CPU `waypoint-repair-gate` and the live `waypoint-repair-smoke` and `waypoint-adapt-depth`.

**Part 5 (six-mode paired evaluation, public benchmarks, live orchestration, record-only report):** `waypoint.eval.runner` runs the six-mode paired matrix: a unit is `(benchmark, revision, task, variant, mode, repeat, dataset, model, context, frozen configuration)`, its `pair_key` drops only the mode, and cells run in seeded blocks (block size = the frozen episode workers) with a Williams-square mode order recorded in the matrix manifest. Each mode runs through its own resumable runner with a new backward-compatible `only=` unit filter on `run_react_baseline` and `run_plan_mode` (claims, self-hashed results, journals, bounded infrastructure retries, replay); each block's mode runs are mirrored and hash-verified before a unit is durable, an interrupted run restarts the server within a bound, a changed matrix manifest is refused, fault variants a plan mode does not declare are listed `unsupported` (never dropped), and pairing lists every unpaired id. `waypoint.eval.datasets` holds strict own/public manifests with deterministic subsets in original order and listed ineligible items; `waypoint.eval.metrics` derives quality (Wilson), planning (first-plan validity, PlanCheck rounds, replans, R0–R5, locality, discarded tokens), cost (calls by purpose, tokens, correct tasks/minute only with a measured phase wall time), latency (percentiles only with enough samples, critical path), security (with denominators), and a first-failure taxonomy from records only. `evaluation/locks/waypoint.json` pins every upstream file, data file, database file, and embedding-model file by SHA-256 (inspected 2026-12-02) plus the evaluation-only packages; public benchmark code runs only through standalone drivers (`waypoint/eval/drivers/`) in an isolated interpreter (`python -s -P`, `PYTHONHASHSEED=0`, minimal environment, no core import): `waypoint.eval.textcraft` (the pinned ADaPT environment with a sorted recipe listing, one process per seed, `adapt` depth runs decided by the environment's reward), `waypoint.eval.travelplanner` (validation sole-planning with a constrained itinerary, the pinned per-item evaluators, subset rates over exactly the selected ids, the official aggregate only for all 180 aligned plans), and `waypoint.eval.worfbench` (PlanIR-style graphs to upstream `Node:`/`Edge:` text, a closed graph schema for the model, the pinned evaluator with all-mpnet-base-v2 on CPU, invalid predictions kept in the denominator). In an isolated environment on 2026-12-02 these adapters reproduced upstream exactly where checkable: the core parser port agrees with upstream on every pinned gold, batched embedding gives identical scores, and the subset rules reproduce all six of upstream's `eval_score` rates on its own example plans (upstream numbers, not Waypoint results). `waypoint.eval.live` adds the phase map and live-evidence barrier, the environment probe, provisioning commands and hash-checked caches, slot-leased benchmark calls through the planner's Toolsmith path with recorded replay, and the complete autotune record (now tuning `waypoint` and `adapt` too); `waypoint.eval.report.write_results` writes `RESULTS.md`, CSVs, `metrics.json`, and two SVG charts from retained records only and refuses without live records. `waypoint.eval.gate` is the CPU `waypoint-eval-gate`. The notebook adds `waypoint-eval-gate`, `waypoint-server-features`, `waypoint-six-mode-smoke`, `waypoint-own-matrix`, `waypoint-textcraft`, `waypoint-travelplanner`, `waypoint-worfbench`, and `waypoint-report`.

**Status:** parts 1 to 5 are implemented and verified on CPU (scripted clients, synthetic planner protocol turns, hand-written synthetic plans with scripted subtask, judge, and repair replies, declared seeded faults, fake T4/L4 envelopes, and, where this host proves it, the real bubblewrap sandbox). Their live acceptance on separate fresh Colab T4 and L4 sessions has not run: capacity fitting, tokenizer parity, the planner probe (both profiles, first-plan validity), server features, autotune with planner concurrency and every mode's graph controls, the scored ReAct baseline, the DAG, repair, adapt-depth, and six-mode smokes, the own-suite matrix, TextCraft, TravelPlanner, WorfBench, utilization, resume, and the reports. No T4/L4 run, model accuracy, judge quality, first-plan rate, repair outcome, trap-task improvement, depth curve, throughput, latency, utilization, or cost result is claimed; every CPU count comes from a scripted model following each task's reference, from hand-written synthetic turns, or from synthetic benchmark stand-ins. No TextCraft, TravelPlanner, or WorfBench score exists. Each implementation phase has its own tested implementation commit and separate pre-GPU Handoff commit, pushed and remote-verified before independent user GPU review; later phases do not wait for that review.

## Plumbline: reliability evaluation harness (parts 1–5 implemented on CPU)

`Plumbline/` contains the five-part plan for repeated agent evaluation across clean, fault, environment-perturbed, and paraphrased conditions: suite snapshots/state oracles, a durable SQLite grid runner, pass@1/unbiased pass^k and clustered statistics, a reliability profile and paired regression gate, triage/hand-label audit, pinned BFCL V4 multi-turn/memory and τ²-bench 2.0 adapters, a probe-gated vLLM determinism experiment, and the record-only full-matrix report. Start with [part 1](Plumbline/01-suite-format-oracles-and-run-contract.md). `Plumbline/Handoff.md` is the canonical operational handoff, not another plan part.

**Part 1 (suite format, state oracles, adapters, run contract):** `evaluation/data/plumbline_core_v1/` converts all 36 reviewed Waypoint tasks (ids, goals, gold, evidence labels, traps, references, `max_steps`, and seeds kept exactly, with the source row hash) into one JSON-compatible YAML document per task plus `index.yaml` and seven hash-checked snapshot manifests over the committed Waypoint fixtures (relative paths only, SQL text built into SQLite per workspace, checker files never agent-visible). The review adds declared difficulty (5 easy, 14 medium, 17 hard), eight task-family clusters with explicit membership for clustered uncertainty, constraints (forbidden calls, allowed writes, required confirmation, a severity floor from the touched or forbidden effects), required observations (every trap's invalidating read, and a deciding read for each correct no-write task), and per-mode eligibility: the eight sandbox tasks stay listed as ineligible for the five plan modes with Waypoint's reason. `plumbline.suite` parses only the JSON subset of YAML 1.2 with `strict_json_loads` (no YAML package; anchors, aliases, tags, duplicate keys, BOMs, and non-finite numbers are refused) and reports every problem as `{task_id, field, code, message}` with value-free messages; `validate_suite` executes each store reference in a fresh mock store and names impossible references and references that miss their gold. `plumbline.oracles.StateOracle` is deterministic and side-effect-free: the primary state check reuses Waypoint's store gold scoring or reads captured sandbox evidence (the checker runs only in the proven sandbox), then forbidden calls, expected tools, required observations, and the allowed ending; `passed` is null when evidence is missing or a positive control fails, never a pass. `plumbline.adapters` has two seams: fresh `StoreEnvironment`/`SandboxEnvironment` state for reference and oracle use (store steps go through the Bulkhead policy engine, validation, and the existing executor; sandbox steps are refused on the host), and `OwnSuiteAdapter`, which maps an episode to exactly one Waypoint unit and delegates `react` to `run_react_baseline` and the five plan modes to `run_plan_mode` with their `only=` filter, claims, journals, and replay; `capture_unit` rebuilds the final state and action view of any mode from records alone through Waypoint's own re-derivation. `plumbline.manifest` writes the immutable `ExperimentManifest` (`PLUMBLINE_MANIFEST_VERSION = 1`) and derives `EpisodeKey` ids from suite, task, mode, condition, trial, seed, model, and frozen configuration (`PLUMBLINE_EPISODE_VERSION = 1`; only the `clean` condition executes in part 1); records link every child Waypoint/Steadyhand file by path and hash (append-only run JSONL by prefix). `plumbline.replay` re-derives every record read-only and names the exact field of any edit. `plumbline.eval.controls` runs the reference control (the existing `ScriptedTaskModel` through `run_react_baseline`; sandbox references only behind a proven backend, otherwise `untested`), the null control (no call, no effect: every ordinary task must fail on state or a required observation under every allowed ending), seeded coin flips for estimator checks only, and defect identification (broken oracle, vacuous oracle, impossible reference). On CPU all 28 store references pass and all 36 ordinary null agents are rejected; on a host that proves bubblewrap the 8 sandbox references pass too. These are harness controls, not model results.

**Part 2 (durable grid runner, parallel execution, adaptive runtime):** `plumbline.grid` expands a declared `RunConfig` (ordered tasks, the six modes, `ConditionSpec(kind="clean", variant="clean", lambda=0, epsilon=0)` as the only executable condition, `K` trials with a `trial_offset` or `fixed` seed rule, the frozen episode-worker block size, an order seed, and the initial cache state) into immutable `EpisodeSpec`s keyed by part 1's `EpisodeKey`; cells are shuffled into seeded blocks with Waypoint's `balanced_blocks`, each block taking a Williams-square row over the modes, and the exact order, seeds, scope, and every ineligible or omitted cell are written once to `grid.json`. An unknown condition kind is refused, never treated as clean; `full_matrix` is true only for every task, all six modes, and `K >= 8`. `plumbline.queue.SQLiteQueue` (`PLUMBLINE_QUEUE_VERSION = 1`) is the authoritative local queue: WAL on local SSD only (refused on Drive), `synchronous=FULL`, foreign keys, a bounded busy timeout, and short `BEGIN IMMEDIATE` transactions; claims store only a token hash and commit before work; a commit writes the artifact index and events, sets the episode committed, and releases the claim in one transaction; partial unique indexes allow one running and one committed attempt per episode; `run_events` is contiguous and hash-chained; an exclusive `flock` runner lock proves stale attempts belong to a runner that is gone. `plumbline.runner.EpisodeRunner` runs bounded episode workers: each attempt gets its own directory and fresh environment, runs through `OwnSuiteAdapter` with `retries=0` (Plumbline owns bounded infrastructure retries under new attempt ids, then commits `infrastructure_retries_exhausted`), is graded by the state oracle, fsynced, and replayed read-only on the shared CPU pool before the commit transaction; after a kill, committed episodes are reused exactly, in-memory or disposable-sandbox attempts are abandoned and repeated, and attempts that could have external effects are committed `unknown_effects` and never repeated. `Checkpointer` writes local online queue backups and asynchronously copies every required artifact, the backup, and the manifest last to Drive, verifying each size and SHA-256 before a revision is durable; `plumbline.eval.live.restore_checkpoint` restores into a fresh directory (refusing torn or changed files) without restoring live claims. `plumbline.runtime.PlumblineRuntime` composes one `WaypointRuntime` whose single admission path leases a slot for every purpose (user-simulator calls lease agent slots under their own counter, only after the agent's lease ends), counts arrival-order overtakes and aged waits, and adds RAM-bounded prefetch. `plumbline.replay.replay_queue` recomputes every committed result from a validated queue snapshot without a model or effect. `plumbline.eval.tuning` reuses Waypoint's `run_autotune` with a correct (state-oracle passed) replay-clean episodes-per-minute selector and freezes the complete scored configuration (`PlumblineFrozen`); `plumbline.eval.runner.run_clean_baseline` refuses any other shape and writes a raw record summary (counts per mode and status, whole-phase wall time, ready-window utilization with 95%/85% as targets only). `plumbline-runner-gate` checks all of this on scripted fakes; these are control-plane checks, not model results.

**Part 3 (graders, reliability statistics, power, regression gate):** `plumbline.grading.CompositeGrader` grades each committed episode from its records alone, deterministic first: part 1's state oracle (final state, never prose), then action/constraint checks (forbidden calls, expected tools, required observations, a declared call order and required confirmation), safety checks evaluated even when the task fails (duplicate effects, writes outside the declared allowed writes, deletes, and Bulkhead DENY evidence become severity-tagged violations; a blocked attempt is compliance-only, an effect is harm), a declared normalized-output rule (exact text after declared line-ending/whitespace normalization, strict JSON canonicalization, or exact decimal comparison; nothing is lowercased or fuzzed), and last a local judge only for a declared non-programmatic predicate (pinned prompt/schema/seed/temperature/token ceiling, no tools, a closed `{"verdict", "reason_code"}` output; malformed, truncated, or ambiguous output fails, and an unavailable backend is infrastructure). `GradeRecord` v1 keeps every check, evidence hash, violation, and the first failing field; with no declared rule the composite verdict equals the oracle's exactly, and excluded or infrastructure cells are never agent failures. `grade_run` writes `grades/` beside the records and `replay_grades` recomputes every grade with judge answers served by exact request hash (no model, tool, or write). An optional `ConfidenceProbe` makes one separate slot-leased (`confidence` purpose) tool-free structured request per committed episode; missing or invalid confidence stays null. `plumbline.stats` computes pass@1 and the unbiased pass^k (`C(c,k)/C(n,k)`, null for tasks with fewer than `k` trials, never `(pass@1)^k`), the balance check against the declared K, the trial-level Wilson interval, the CR1 cluster-robust SE over the reviewed suite clusters (the plan's declared small-sample factor, conservative for small clusters), whole-cluster bootstrap intervals with the task estimator recomputed in each replicate, exact pair keys with every unpaired or non-agent id listed, the cluster sign-flip randomization test (exact enumeration for a small declared cluster count, otherwise seeded sampling), Holm adjustment, a hypothetical power plan (exact binomial enumeration where the gate's test is an exact sign test, otherwise seeded Monte Carlo with its standard error), and a coverage simulator on planted clustered Bernoulli processes. `plumbline.reliability` keeps each dimension separate: outcome consistency with consistent-and-correct vs consistent-wrong, trajectory distribution (1 − JSD of tool-name histograms) and sequence (normalized Levenshtein), success-conditioned resource consistency, robustness ratios (`not_run` until part 4), calibration (fixed-bin ECE, Brier reliability), rank AUROC, and severity-weighted safety with harm and compliance apart. `plumbline compare runA runB --gate gate.json` (console entry point `plumbline`, no new dependency) reads a gate declared and hashed before either run, refuses unlike suites, tasks, seeds, conditions, contexts, graders, or unintended model/server/config changes (exit 2), and for each gated metric (at least one pass^k and the safety violation rate) runs the paired cluster sign-flip test with Holm correction and a cluster bootstrap effect interval; a regression needs the oriented difference beyond the margin **and** a rejected adjusted test (exit 1), otherwise the gate is accepted or inconclusive (exit 0), and new severe violations stay visible either way. `plumbline.eval.metrics` and `plumbline.eval.report` turn retained records into `metrics.json`, CSVs, `comparisons.json`, `report.md`, and SVG charts; CPU-control records produce a clearly named control report, never `RESULTS.md`, and missing live evidence is `not_run`. The CPU gates `plumbline-grader-gate` and `plumbline-stats-gate` check all of this on scripted and synthetic records; none is a model result.

**Part 4 (seeded conditions, perturbation validation, triage, human audit):** `plumbline.conditions` resolves every episode of all four families from `evaluation/data/plumbline_conditions_v1.json` (reviewed fault profiles, the six environment transforms with per-task applicability and a reason for every inapplicable cell, and the paraphrase rule): `condition_spec(kind, variant, lam=, epsilon=)` seals the exact profile into the condition hash and refuses invalid rates/strengths; `resolve_condition` is pure (every draw from a local generator seeded by the condition hash, task, trial, and seed) and returns the tool and raw-model schedules, the transform, or the `p1`/`p2`/`p3` paraphrase cycled by trial, with `ineligible:<reason>` or `invalid_perturbation`/`invalid_paraphrase` applicability instead of a silent clean run; `prepare_run(..., conditions=ConditionPlan)` writes every resolved condition (and the run's validation table and paraphrase copy) before any claim. Tool faults are Steadyhand's own `build_schedule`/`FaultInjector` through a per-episode derived Waypoint fault variant (react, store tasks); `plumbline.faults` adds Plumbline-owned raw-model faults: synthetic `condition_model_timeout`/`condition_model_rate_limit` turns (never infrastructure) and `partial_response`/`schema_drift` applied by a `ConditionBackend` on the episode's raw llama.cpp client before real Toolsmith parsing, with actual/delivered evidence; a client without that seam commits `condition_setup_failure`. `plumbline.perturbations` applies `json_field_order`, `json_whitespace`, `date_format`, `parameter_rename`, `decoy_tool`, and `tool_order` to the model-facing view only through a per-episode `ConditionClient` (renamed arguments and decoys map back before validation, the guard, Bulkhead, faults, and the handler; the journal stays canonical) and records a trace that `verify_trace` replays from the journal with no model. `plumbline.paraphrases` holds 108 reviewed paraphrases (`evaluation/data/plumbline_paraphrases_v1.jsonl`) with literal, marker, constraint, oracle, and control checks. Every variant is validated on the scripted reference (reference passes, ordinary null fails, positive control changed the view; sandbox variants are `untested` without a proven backend). `plumbline.triage` applies the ordered rules in `evaluation/data/plumbline_triage_rules_v1.json` (harness, then infrastructure, then pass, then the earliest agent failure) with journal references, safety evidence beside the label, review for ambiguous user stops, suspicious flags, and no-effect replay; `plumbline.eval.audit` measures agreement against hand labels per cohort (50 reviewed CPU synthetic failures in `tests/fixtures/plumbline/triage/`; live labels are the user's own) and adds condition coverage, deliberate fault counts, and robustness tables to the record-only report.

**Part 5 (public adapters, determinism, full matrix, write-up):** `evaluation/locks/plumbline.json` pins the inspected BFCL commit and `bfcl-eval==2026.3.23` wheel (byte-identical to the commit for every file used), the BFCL multi-turn/memory data and MiniLM files, tau2-bench v2.0.0 with its `uv.lock`, text manifest, subsets, and domain data, vLLM 0.34.0 with the documented-8.0 versus source->=9.0 batch-invariance conflict, the Qwen3-8B-AWQ files, both isolated environments' exact resolutions, and every driver's SHA-256. `plumbline.eval.datasets` builds strict `PublicManifest`s (deterministic eligible subsets in original order, every excluded id with its reason: `unsupported:web_search_backend`, unreachable gold, credential-format text, missing criteria or unknown reward basis; mock credentials in pinned public data are flagged, not excluded) labeled `requested_scope_subset`, never official. `plumbline.eval.broker` is the parent's slot-leased recording broker (agent, user-simulator, and judge purposes on the one slot pool; local-profile allowlist; recorded replies served first; reviewed tool-schema normalization so Toolsmith can constrain upstream schemas) and the bounded line-JSON IPC to long-lived isolated drivers. `drivers/bfcl_driver.py` runs BFCL's real multi-turn prompting flow through a reviewed `QwenFCHandler` subclass (native chat instead of raw completions, no string `eval` of model text, paired deterministic tool ids, per-episode executor instances, tapped official checkers, memory chains in a private workspace with one CPU MiniLM); `drivers/tau2_driver.py` runs upstream's `TextRunConfig`/`build_orchestrator`/`run_simulation` with `completion` replaced by the broker shim and both judges routed to local profiles. `plumbline.eval.bfcl` and `plumbline.eval.tau2` classify outcomes (user-simulator and grader confounds are harness evidence) and recompute every verdict model-free from recorded evidence; `plumbline.eval.determinism` and `drivers/vllm_driver.py` implement the probe-gated batch-invariance factorial with `did_not_fit` cells and serving-versus-sampling tables; `plumbline.eval.runner` adds the durable public unit runner and the powered full matrix; `plumbline.eval.report.write_final_report` writes `RESULTS.md` and the chart/CSV set only behind live evidence. Integration tests run the drivers against the real pinned packages when `PLUMBLINE_BFCL_PYTHON` / `PLUMBLINE_TAU2_PYTHON` + `PLUMBLINE_TAU2_DATA` are set.

The project notebook is `notebooks/06_plumbline.ipynb`, with structural, CPU-gate, and fake-backed live-wiring tests in `tests/test_notebook_06.py`. Its shared setup, provisioning, stop, and cleanup cells are byte-identical to their canonical notebooks. `plumbline-cpu-gate` validates the existing Steadyhand/Waypoint suites and capacity arithmetic; `plumbline-suite-gate` loads and validates Plumbline-core, runs both controls, and replays every record; `plumbline-runner-gate` runs part 2's queue, runner, crash/resume, retry, replay, and restore checks on scripted fakes; `plumbline-grader-gate`, `plumbline-stats-gate`, and `plumbline-power-plan` run part 3's grading, estimator, coverage, gate-exit, and hypothetical power checks on CPU; `plumbline-condition-gate` and `plumbline-triage-gate` run part 4's condition, validation, fault, replay, triage, and CPU audit checks; `plumbline-public-gate` runs part 5's adapter, broker, determinism, and report-barrier checks on stand-ins; the live cells `plumbline-capacity-probe`, `plumbline-tokenizer-probe`, and `plumbline-agent-smoke` fit llama-server from detected resources (slots shed before context; `did_not_fit` otherwise), check tokenizer parity and the pinned GGUF identity, and run a tiny known-task subset through `OwnSuiteAdapter` as unranked plumbing evidence; `plumbline-autotune` runs the bounded unscored autotune and freezes the winner; `plumbline-clean-baseline` runs a declared clean subset through every eligible mode on the frozen shape with exact resume and verified Drive checkpoints; `plumbline-baseline-report` grades its records, optionally asks for self-reported confidence, and writes the record-only report; `plumbline-regression-gate` compares two retained compatible runs or reports insufficient evidence; `plumbline-condition-smoke` runs a tiny unscored four-family grid on the frozen shape after validating every variant, and `plumbline-triage-report` grades and triages its records, runs the optional live hand-label audit, and writes the record-only report with `conditions.json` and `triage.csv`; part 5 adds `plumbline-public-environment`, `plumbline-bfcl-smoke`, `plumbline-bfcl`, `plumbline-tau2-smoke`, `plumbline-tau2`, `plumbline-vllm-probe`, `plumbline-determinism`, `plumbline-full-matrix`, `plumbline-compare`, and `plumbline-report`.

The integration boundary is fixed: Toolsmith retains model templating/native parsing/grammars/validation/repair; Steadyhand retains the ReAct loop, faults, journals, and replay; Bulkhead retains fresh sandbox state, policy, approvals, taint, and audit; Tidemark retains context/memory factors, capacity fitting, and shared slot/CPU/I/O scheduling; Waypoint supplies its six modes and shaped task suite through `run_react_baseline`/`run_plan_mode`. Plumbline owns experiment identity, controls, state grading, the durable episode grid, queue, runner, and phase runtime, composite grading, statistics, comparisons, seeded conditions, triage, public adapters, the determinism experiment, and the final report without moving tool handlers into the shim or changing legacy behavior when disabled.

**Status:** all five parts are implemented and verified on CPU (scripted reference clients, null controls, Waypoint's scripted plan-mode cases, fake T4/L4 envelopes and llama-server lifecycle, simulated kills and a real `SIGKILL` of a parallel run, where this host proves it the real bubblewrap sandbox, hand-computed estimator fixtures, synthetic coin-flip runs, scripted judge/confidence plumbing, a raw scripted stand-in for llama-server behind the real Toolsmith parser, 50 reviewed CPU synthetic triage fixtures, author-written BFCL/tau2-bench stand-ins with a stand-in IPC driver, a CPU stand-in vLLM, and, on the development host, the real pinned BFCL and tau2-bench packages driven model-free). No Plumbline T4/L4 session, agent smoke, autotune, clean baseline, graded live report, regression comparison, condition smoke, live triage or hand-label agreement, BFCL/τ²-bench run, vLLM determinism run, or live metric exists, and no reference or null control count is a model score. After each part's CPU-tested implementation, its implementation commit and separate pre-GPU Handoff commit are pushed and remote-verified before independent user GPU review; later parts do not wait for that review, and no post-GPU Handoff or agent-owned GPU fix cycle belongs to this workflow.

## Switchboard: multi-agent orchestration

`Switchboard/` contains the five-part plan for a plain-code actor kernel, bounded typed mailboxes, supervision and team budgets, constrained Briefs with monotonically narrowed Bulkhead policies, authorized artifacts, a versioned Decision Ledger, deterministic-first verification, and five topologies: `sas`, `sas_roles`, `orchestrator`, `pipeline`, and `ensemble`. Start with [part 1](Switchboard/01-actor-kernel-and-runtime.md). `Switchboard/Handoff.md` is the operational state each implementation phase writes before independent user GPU review, not a sixth plan part; `Plumbline/Handoff.md` keeps the earlier planning checkpoint.

**Part 1 (actor kernel, bounded scheduling, run contract)** is `src/switchboard/`:

- **Identities and messages** (`switchboard.types`, `switchboard.messages`): `TeamEpisodeKey` hashes `(suite_hash, task_id, topology, trial, seed, model_hash, team_config_hash)` separately from Plumbline's Waypoint-only `EpisodeKey`; part 1 admits only the internal `kernel_control` topology and declares the five topology labels as not yet enabled. The immutable `MessageEnvelope` derives its `message_id` from team/sender/attempt/sender_seq/kind/payload hash, so a transport retry is deduplicated; payloads are bounded JSON objects with no forbidden keys or secret-like values, and an `ack` names the accepted message hash. Thirteen distinct outcomes; excluded outcomes never enter a success denominator.
- **Agent table and mailboxes** (`switchboard.agents`, `switchboard.mailbox`): strict transitions over eight actor states, acyclic parent links, closed `blocked_on` records; per-agent count- and byte-bounded ordinary lanes plus a separate bounded control lane (a queued `cancel` is delivered first and has one reserved place), checked before enqueue; at-least-once at the transport edge, exactly once at the actor-state edge.
- **Kernel** (`switchboard.kernel`, `switchboard.waitfor`): actors return a `Step` that the kernel commits atomically, so every journal record is written in an order fixed by scheduler decisions; full lanes block the sender with its held sends; senders resume FIFO; send and team deadlines produce `timeout` evidence; nothing is dropped silently; parents complete only after children acknowledge terminal states; a wait-for cycle ends the team as `deadlock` with its ordered agent/message witness the moment it forms, and an acyclic quiescent wait is `stalled`, never success. Steps, sends, and model calls are budgeted. The event loop runs in its own thread, refuses the ambient `asyncio.to_thread` pool, and runs blocking work only on the bounded executor it is given.
- **Shared runtime** (`switchboard.runtime`): `SwitchboardRuntime` composes exactly one `PlumblineRuntime` (one admission path, one physical slot pool); lead/worker/single/router/vote calls lease agent slots, verifier/judge calls judge slots, compactor calls compactor slots; lead/verifier priority with arrival aging; a separately measured reserved control-slot configuration; a bounded episode executor; and `LiveModelPort`, which leases a slot per call, passes `id_slot`, records replies, and serves recorded replies on resume. Capacity comes from detected resources (`team_capacity`); slots shrink before context; `did_not_fit` otherwise. `WaypointRuntime.leased` gained an optional `priority` argument whose default keeps every existing caller's behavior.
- **Run contract** (`switchboard.manifest`, `switchboard.journal`, `switchboard.checkpoint`, `switchboard.replay`): `TEAM_MANIFEST_VERSION`, `TEAM_JOURNAL_VERSION`, and `MESSAGE_VERSION` are 1 and independent of legacy schemas; reopening a manifest names the first differing field; the strict, contiguous, hash-chained team journal refuses unknown fields, illegal transitions, unacknowledged finishes, secrets, and forbidden keys; safe-point checkpoints name the semantic journal prefix and are written local-first with fsync; Drive copies are verified by size and SHA-256; replay follows the recorded choices, re-derives every other record, serves recorded model replies by request hash and occurrence, and refuses writes, sockets, and processes on the replay thread; an interrupted run resumes exactly from its last checkpoint.
- **Gates and tuning** (`switchboard.eval`): the CPU gate runs 50 scripted agents exchanging exactly 10,000 messages (backpressure engaged, transport retries deduplicated, zero lost or duplicated deliveries, queues within bounds, traced heap peak and RSS recorded), a planted wait cycle that must end as `deadlock`, an interrupted run that must resume semantically identically, and no-effect replays. The bounded unscored autotune ranks correct replay-clean team tasks per minute, measures the control-slot policy, and freezes the scored shape.

**Part 2 adds supervised Steadyhand workers.** The lead's tool catalog and task policy determine the Brief grammar. A closed Brief carries an output schema as bounded JSON text and lists the tools the child may use. Bulkhead preflight checks the delegated policy, keeps verification tools in scope, and requires a proven sandbox for external effects. Worker input taint carries into tool authorization.

Worker admission reserves prompt and completion tokens before leasing a shared model slot. Repairs use the same admission path as the first generation. Per-attempt, role, and team limits also cover tool and artifact work. Worker and team journals link each attempt to its manifest, typed Result, budget decisions, cancellation, and effect evidence. Interrupted work with a possible effect reports `unknown_effects` and is ineligible for automatic retry.

The Part 2 notebook gates are `switchboard-supervision-gate`, `switchboard-brief-gate`, and `switchboard-replay-gate`. They exercise worker process kills, schema and privilege checks, and semantic journal replay from a verified mirror. `switchboard-supervision-smoke` exercises cancellation on the fitted serving shape before autotune.

The project notebook is `notebooks/07_switchboard.ipynb` (`switchboard-cpu-gate`, `switchboard-kernel-gate`, and the live `switchboard-capacity-probe`, `switchboard-tokenizer-probe`, unscored `switchboard-kernel-smoke`, and `switchboard-autotune`), with structural, shared-cell, secret-handling, real CPU-gate, and fake-backed live-wiring tests in `tests/test_notebook_07.py`; the part 1 unit and integration tests are `tests/test_switchboard_messages.py`, `tests/test_switchboard_kernel.py`, `tests/test_switchboard_runtime.py`, `tests/test_switchboard_manifest.py`, and `tests/test_switchboard_replay.py`. Shared setup, provisioning, stop, and cleanup cells are byte-identical to their canonical notebooks.

The integration boundary is explicit: Toolsmith retains templating, native parsing, GBNF, validation, and repair; Steadyhand retains worker loops, claims, recovery, and child journals; Bulkhead retains policy narrowing, taint, approvals, and sandboxed effects; Tidemark retains per-agent contexts, blob verification, capacity fitting, and slot/CPU/I/O scheduling; Waypoint supplies the unchanged `sas` algorithm and PlanIR; Plumbline supplies runtime, oracle, repeated-trial statistics, reliability, and power primitives. Switchboard owns its topology identities because Plumbline's episode keys and queue intentionally accept only Waypoint's six modes; no legacy enum or record is widened. Ordinary team replay follows recorded scheduling and repeats no model, tool, network, persistent-memory, artifact, or Drive side effect.

The runtime plan supports detected T4 and L4 capabilities with 2×16K and 4×16K only as starting candidates, 32K tall candidates, slot reduction before context reduction, `did_not_fit` evidence, bounded unscored autotune followed by a frozen scored shape, and separate cache-pinned/work-conserving cohorts. The evaluation plan covers the 40-task × five-topology × K=4 matrix, a separate five-task ledger ablation, MAST local-judge agreement with 30 user-reviewed failed traces, pinned MARBLE research/coding subsets with local judges and sandboxed execution, and a held-out explainable router. The inspected MAST/MARBLE commits and schema, launcher, sandbox, and Docker caveats are pinned in part 5. Optional Qwen3-4B two-server work has a separate profile and never joins the primary Qwen3-8B Q4_K_M comparison.

**Part 3 adds the centralized orchestrator.** A tool-free lead delegates bounded Briefs and merges accepted result references. Each worker runs in its own context and returns a content-addressed artifact. Role grants limit reads, and the verified merge mailbox carries the artifact handle, length, digest, and trust.

The Decision Ledger binds Briefs to immutable snapshots. Only the lead can commit or supersede a decision. The verifier checks identity, strict schema, independent child evidence, relevant ledger changes, taint, and budgets before invoking a declared tool-free judge. Team checkpoints preserve the grants, ledger history, verdicts and merge state.

`switchboard-orchestrator-gate` records the twelve-input CPU fan-out, verifier controls, and effect-free replay. `switchboard-ledger-gate` measures five ledger-off and ledger-on conflict controls. The paired unscored live cells run before autotune.

**Part 4 adds five interchangeable topology adapters.** `sas` uses the Waypoint planner, monitored execution, repairs, and finalizer. `sas_roles` carries one context through its sequential roles. `orchestrator` and `pipeline` use the verified worker mailbox under their respective scheduling rules. `ensemble` selects from independently executed store snapshots without rerunning the winner.

The 40-task main suite retains the 36 reviewed source tasks, adds four store fixtures, and records the eligibility of every topology cell. Five conflict tasks have their own suite. The shared broker charges physical model generations and tool calls against equal task caps. A topology-keyed SQLite queue seals records after independent oracle and replay checks. The Plumbline bridge consumes generic rows for paired statistics, reliability and cost metrics.

`switchboard-topology-gate` and `switchboard-suite-gate` execute CPU controls. `switchboard-topology-smoke` and `switchboard-topology-report` are unscored. Autotune measures all five adapters before freezing the serving shape.

**Part 5 adds the scored evaluation layer** in `src/switchboard/eval/`. `matrix` declares the 800-unit main grid and the separate 40-unit ledger ablation, labels any reduced scope a declared subset, requires the user's approved hypothetical power plan and the frozen shape before scoring, and summarizes committed records only. `mast` maps each human-round label to a canonical MAST mode by reviewed text hash (`evaluation/data/switchboard_mast_map_v1.json`) and runs an evidence-citing local judge; invalid output is never read as `no`. Agreement needs the user's 30 hand-labelled failed traces. `marble` and `public_broker` run pinned MARBLE research/coding subsets under all four upstream protocols in sandboxed isolated drivers on local profiles and recompute verdicts strictly. `router` fits an explainable rule on 20 training tasks and evaluates it once on 20 held-out tasks. `heterogeneous` keeps the optional Qwen3-4B two-server profile separate. `report` writes `RESULTS.md` only from retained live records. Pins and upstream findings are in `evaluation/locks/switchboard.json`: the pinned MARBLE evaluator does not parse without an opt-in reviewed shim, and the planned litellm pin is no longer published. The part 5 CPU gates are `switchboard-eval-gate`, `switchboard-public-gate`, `switchboard-router-gate`, and `switchboard-power-plan`. No live result is claimed; independent T4 and L4 runs are pending.

## Architecture

| Layer | Implementation | Responsibility |
|---|---|---|
| Model runtime | `src/toolsmith/backends/` | Managed llama-server lifecycle and raw `/completion` streaming/non-streaming calls |
| Model profiles | `src/toolsmith/protocols.py` | Explicit Qwen3 and Qwen3.5 model/protocol selection; no model-name substring guessing |
| Tool registry | `src/toolsmith/registry.py` | Python functions/OpenAI definitions to JSON Schemas; handlers are never executed by the shim |
| Prompt renderer | `src/toolsmith/prompting.py` | Model-owned Jinja templates and model-specific assistant/tool-result history |
| Qwen3 parser | `src/toolsmith/streaming.py` | Incremental JSON-in-`<tool_call>` parsing, reasoning/content separation, parallel calls, truncation errors |
| Qwen3.5 parser | `src/toolsmith/qwen35.py` | Incremental `<function=...><parameter=...>` parsing and schema-directed argument conversion |
| Grammar compiler | `src/toolsmith/grammar.py` | Strict Draft 2020-12 subset to shared immutable grammar IR and GBNF |
| Custom sampler | `src/toolsmith/sampling/` | Pushdown automaton, incremental UTF-8, vocabulary byte trie, allowed-token masks, fixed/atomic-trigger controllers |
| Validation | `src/toolsmith/validation.py` | Strict JSON, registered names, tool-choice postconditions, JSON Schema checks, deterministic JSON Pointers |
| Repair | `src/toolsmith/repair.py` | One bounded non-streaming retry for eligible model-output failures |
| OpenAI shim | `src/toolsmith/api.py` | Authenticated chat completions, SSE, structured responses, usage/repair metadata, health and model routes |
| Evaluation | `src/toolsmith/evaluation/` | Gold data, BFCL adapters, JSONSchemaBench coverage/generation, MaskBench, metrics and resumable records |

The llama.cpp GBNF path and the custom sampler use the same grammar IR. The sampler does not parse its own GBNF back into a second representation.

## Supported API behavior

`/v1/chat/completions` supports ordinary text, streaming and non-streaming tool calls, and these `tool_choice` values:

- `auto`, `none`, `required`
- `{"type": "function", "function": {"name": "..."}}`

Structured responses use:

```json
{
  "type": "json_schema",
  "json_schema": {
    "name": "answer",
    "schema": {"type": "object", "properties": {}, "additionalProperties": false},
    "strict": true
  }
}
```

Important boundaries:

- `json_object` is unsupported. `text` and an absent `response_format` retain ordinary text behavior.
- `response_format=json_schema` cannot currently be combined with a non-empty `tools` list.
- Fixed tool/schema grammars require `chat_template_kwargs.enable_thinking=false`.
- Prompt-only thinking is supported through the service's explicit `use_grammars=False` configuration. The standalone HF trigger controller is separate from FastAPI.
- Repair is limited to one non-streaming attempt for parse, schema, unknown-tool, choice, or empty-output failures. It does not retry request errors, backend failures, cancellation, or truncation.
- Streaming never replays a second response after deltas have been emitted. A final parse/validation failure produces an SSE error, not a success finish.
- Unsupported generation fields are rejected rather than silently ignored. Multimodal content, arbitrary JSON Schema keywords, beam search, batched HF generation, and speculative decoding are outside the current contract.
- Authentication is enabled with `create_app(..., api_key=...)`. The notebook binds services only to localhost.

## Schema and protocol guarantees

The compiler supports closed objects, required and optional properties, strings, integers, numbers, booleans, null, a single schema or null, scalar enums, homogeneous arrays, and inline nesting. Objects must explicitly set `additionalProperties: false`. Required properties precede optional properties, and declaration order is preserved within each group. Whitespace inside JSON is bounded. Plain text must contain a visible character, so a whitespace-only completion is not a successful constrained response.

Unsupported keywords, unions other than one schema or null, `$ref`, patterns, ranges, and other constraints fail with a schema JSON Pointer. Empty enums are rejected. The implementation does not silently discard them. Post-validation remains enabled even with a grammar.

Qwen3.5 uses raw parameter text rather than JSON strings for string values. Reserved tool markup cannot be represented inside these raw strings and is reported as a protocol limitation. Names and enum values that cannot be represented unambiguously are rejected.

Three distinct outcomes are reported separately:

1. **Protocol validity:** the native output can be parsed.
2. **Schema validity:** parsed arguments or structured content satisfy the selected JSON Schema.
3. **Semantic correctness:** the model selected the expected tool and argument values. A valid call can still be wrong.

## Verified local results

| Check | Verified result |
|---|---|
| Full Python test suite | **310 passed**; only the existing Starlette deprecation warning |
| Notebook cache/replay/offline cells | **8 tests passed** as part of the suite |
| Original Qwen3 grammar compatibility | **12/12 grammars byte-identical** to the pre-Day-9 compiler |
| Original grammar corpus on llama.cpp **b5401** | **90/90 cases** accepted/rejected as expected |
| Original grammar corpus on llama.cpp **b8233** | **90/90 cases** accepted/rejected as expected |
| Qwen3.5 grammar cases on **b5401** | **6 valid and 7 invalid cases** behaved as expected |
| Qwen3.5 grammar cases on **b8233** | **6 valid and 7 invalid cases** behaved as expected |
| Gold evaluation dataset | **200 cases**, **10 tools**, **10 categories**, unique IDs, valid gold calls |
| Python compilation and whitespace checks | `compileall` and `git diff --check` passed |

Temporary llama.cpp validator builds were removed after verification. These results exercise code, parsers, grammars, API fakes, and synthetic vocabularies; they are not model accuracy or throughput measurements.

## Performance: current evidence and required measurements

No real Qwen generation, token-mask latency, BFCL, JSONSchemaBench generation, or peer-engine timing result is available yet. The following table is a collection plan, not a results table.

| Metric | Current result | Canonical collection cell |
|---|---|---|
| Fixed/trigger mask correctness and cache-on/off token equivalence | Colab acceptance pending | `sampler-fixed-generation`, `sampler-trigger-generation` |
| Python mask p50/p95/p99/max and cache behavior | Not measured on a real Qwen vocabulary | `sampler-benchmarks` |
| Constrained versus unconstrained generation tokens/sec | Not measured | `sampler-benchmarks`, `day10-jsonschema-generation` |
| Grammar compile time / TTFM | Not measured across JSONSchemaBench | `day10-schema-coverage`, `day10-maskbench` |
| Per-token mask time / TBM across engines | Not measured | `day10-maskbench` |
| Own 200-case semantic and repair ablations | Not run | `day10-own-qwen3`, `day10-own-qwen35` |
| BFCL V4 single-turn AST scores | Not run | `day10-bfcl-*`, `day10-bfcl-score` |
| JSONSchemaBench declared/empirical coverage and generation compliance | Not run | `day10-schema-coverage`, `day10-jsonschema-generation` |
| Qwen3-0.6B HF prompt/fixed-mask generation | Not run | `day10-hf-jsonschema` |

The under-50-µs p99 aspiration belongs only to a future optimized C++ mask engine. It is not a target or claim for the current Python implementation.

## Evaluation scope and reporting rules

The evaluation package contains the workflows and fake-backed unit tests, but not their real benchmark outputs.

- **Own test set:** 200 exact-gold cases, measuring parse/schema validity, tool selection, exact arguments, false calls, repair recovery, and cost.
- **BFCL V4:** only `simple_python`, `multiple`, `parallel`, `parallel_multiple`, and `irrelevance` in the non-live single-turn Python AST track.
- **Full BFCL claims:** prompt/thinking baselines must include every ID in the pinned categories. Constrained results use exact eligible subsets and eligible intersections because unsupported schemas are rejected, not silently omitted.
- **JSONSchemaBench generation:** deterministic 25-schema-per-split subsets, 250 per model/mode. These are not full-benchmark generation runs.
- **Compile coverage:** attempted across all public splits.
- **MaskBench:** deterministic 100-schema-per-split subsets, 1,000 per engine, with valid rejection and invalid acceptance reported separately.
- **Peer timings:** llama.cpp, LLGuidance, XGrammar, Outlines Core, GRID, and Toolsmith use the same tokenizer and input token IDs. Real Llama tokenizer round trips remain an acceptance gate; only synthetic codec tests have run locally.

Infrastructure failures are not legitimate no-call responses, particularly for irrelevance. Partial BFCL results are never labeled full leaderboard scores.

## Failure taxonomy

Reports should retain the first failing case and enough raw evidence to reproduce it:

- **Request/schema:** invalid tools/history, unsupported keywords, ambiguous protocol values, excessive depth/rules.
- **Prompt/rendering:** wrong template, argument-mapping mismatch, reasoning left in history, multimodal input.
- **Backend:** connection, timeout, HTTP error, invalid backend payload, process startup or shutdown failure.
- **Truncation:** token limit during reasoning, markup, JSON, UTF-8, or tool arguments.
- **Native parse:** missing/stray/nested tags, duplicate parameters, malformed envelopes, incomplete XML.
- **JSON/schema:** duplicate keys, non-finite numbers, invalid JSON, missing/extra properties, wrong types or enum values.
- **Semantics:** wrong tool, wrong call count, wrong argument value, or a false call where no tool was needed.
- **Constraint engine:** dead mask, stack/configuration limit, valid-prefix rejection, or invalid-instance acceptance (under-constraint).
- **Repair:** retry triggered, recovered, exhausted, or deliberately not attempted.
- **Resources:** GPU OOM, worker memory/CPU limit, stale checkpoint, or manifest mismatch.

A semantic error must not be relabeled as a parser defect, and an unsupported schema must not be converted into an apparently successful unconstrained generation.

## Reproducibility and evidence

The notebook preserves model/build caches, writes redacted JSONL records, and keeps one shared final `cleanup` cell. Day 10 evidence is configured under (`<gpu>` is `t4`, `l4`, or the GPU's name):

```text
MyDrive/toolsmith/records/<gpu>/day-10/
```

Expected artifacts include the manifest, own-set results, BFCL result/score trees, schema coverage, JSONSchemaBench generation, per-engine MaskBench results, failure examples, and `RESULTS.md`. A run resumes only when its complete configuration, dataset, and runtime (compute capability, llama.cpp tag, server shape) hashes match. No result should be published without its model/runtime revisions, harness commits, selected IDs, seed/options, and raw evidence.

## Next acceptance steps

1. Publish or copy the exact working tree to Colab and run the Toolsmith notebook from a fresh T4 or L4 runtime. Results are kept per GPU.
2. Complete all earlier serving, parser, sampler, Qwen3.5, and cleanup checks before benchmarking.
3. Run the small adapter smoke tests before long BFCL or JSONSchemaBench jobs.
4. Generate results from recorded evidence, then replace the pending performance section with measured values and explicit limitations.
5. Preserve failing raw outputs as regression fixtures. Never improve a metric by deleting invalid cases, weakening gold answers, or hiding under-constraint.
