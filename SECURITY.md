# Security policy

## Supported versions

Fixes go into the `main` branch and the next release. Only the latest release (currently 7.0.1)
is supported.

## What counts as a security problem

RustyNNUE reads files and commands that may come from other people:

- network files (`EvalFile`, or a `brain.bin` next to the executable)
- Polyglot opening books (`BookFile`)
- Syzygy tablebases (`SyzygyPath`)
- training data and Leela Chess Zero archives (`datagen`, `train`, `lc0conv` and the other data
  tools)
- UCI commands from a GUI or another program

A crash, memory corruption, code execution or file access outside the expected folders that such
input can trigger is a security problem. A wrong move, a lost game or a time loss is a normal bug:
please open an issue for those.

## Reporting a problem

Please do not report security problems in a public issue. Report them privately on the
repository's **Security** tab with **Report a vulnerability**, and include:

- the version and build (the `id name` line and the executable's name)
- the file or input that triggers the problem, or the steps to create it
- what happens, for example the crash message

The maintainer answers in the private report, and the fix is published with credit to the
reporter (unless you prefer to stay anonymous) once a fixed version is available.
