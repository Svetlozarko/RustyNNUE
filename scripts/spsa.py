#!/usr/bin/env python3
"""SPSA tuning of RustyNNUE's search parameters (OpenBench's algorithm), driving fastchess.

    py scripts/spsa.py --engine target/release/rusty.exe --net nets/net1.bin --group pruning \
        --iterations 2000 --pairs 8 --concurrency 7 --tc 8+0.08 --state spsa_pruning.json

Each iteration perturbs every tuned parameter by +-c_k (random signs), plays --pairs game pairs
between the "plus" and the "minus" engine (each opening twice, colours swapped) and moves each
parameter by a_k / c_k * (wins - losses) * sign. Gains as in OpenBench: c = c_end * N^gamma,
a = r_end * c_end^2 * (A + N)^alpha with A = 0.1 N, c_k = c / (k + 1)^gamma and a_k =
a / (A + k + 1)^alpha, where c_end is the step and r_end the rate of the engine's `spsa` listing
(`name, int, value, min, max, c_end, r_end`). Values are floats internally and rounded when sent.

--fixed "name=value ..." sets options on both engines without tuning them (for example search
candidates that passed their tests but are not defaults yet); a tuned parameter keeps its SPSA
value. --params takes a file of OpenBench lines (a subset of a group).

The state file (JSON) is rewritten after every iteration: an interrupted run continues where it
stopped when started again with the same --state. At the end (or with --report) the tuned values
are printed as OpenBench lines, as `setoption` commands and as a diff against the start.

Only the standard library is used (Python 3.8+). fastchess runs in a scratch directory, so its
autosave file never lands in the working directory.
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

GAMMA = 0.101
ALPHA = 0.602


def read_listing(lines):
    """OpenBench SPSA lines -> list of parameter dicts."""
    params = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 7 or parts[1] != "int":
            continue
        name, _, value, lo, hi, c_end, r_end = parts
        params.append({"name": name, "value": float(value), "start": float(value), "min": float(lo),
                       "max": float(hi), "c_end": float(c_end), "r_end": float(r_end)})
    return params


def engine_listing(engine, group):
    out = subprocess.run([engine, "spsa", group], capture_output=True, text=True, timeout=60).stdout
    params = read_listing(out.splitlines())
    if not params:
        sys.exit("no parameters for group '%s' (engine said: %s)" % (group, out.strip()[:200]))
    return params


def gains(p, k, n):
    """c_k and a_k of parameter p at iteration k (0-based) of an n-iteration run."""
    big_a = 0.1 * n
    c = p["c_end"] * n ** GAMMA
    a = p["r_end"] * p["c_end"] ** 2 * (big_a + n) ** ALPHA
    return c / (k + 1) ** GAMMA, a / (big_a + k + 1) ** ALPHA


def clamp(p, v):
    return min(p["max"], max(p["min"], v))


RESULT_RE = re.compile(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)")


def play(args, plus, minus, seed, workdir):
    """Plays the iteration's game pairs; returns (wins, losses, draws) of the plus engine."""
    def engine_args(name, values):
        # args=--tune: only in Tune mode does the engine list its search parameters as UCI
        # options, and fastchess drops option settings the engine did not list.
        a = ["-engine", "cmd=" + args.engine, "name=" + name, "args=--tune"]
        if args.net:
            a.append("option.EvalFile=" + args.net)
        if args.nodes > 0:
            a.append("nodes=%d" % args.nodes)
        a += ["option.%s=%d" % (k, round(v)) for k, v in values.items()]
        # --fixed settings go to both engines (e.g. candidates not yet made defaults); a tuned
        # parameter always takes its SPSA value.
        a += ["option." + kv for kv in args.fixed.split() if kv.split("=")[0] not in values]
        return a

    tc = "60+1" if args.nodes > 0 else args.tc
    cmd = [args.fastchess] + engine_args("plus", plus) + engine_args("minus", minus) + [
        "-each", "proto=uci", "tc=" + tc, "option.Threads=1", "option.Hash=%d" % args.hash,
        "option.OwnBook=false",
        "-openings", "file=" + args.book, "format=epd", "order=random", "-srand", str(seed),
        "-rounds", str(args.pairs), "-games", "2", "-repeat", "-recover",
        "-concurrency", str(args.concurrency),
        "-draw", "movenumber=40", "movecount=8", "score=10",
        "-resign", "movecount=3", "score=600",
        "-autosaveinterval", "0", "-ratinginterval", "1000000"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=workdir).stdout
    found = RESULT_RE.findall(out)
    if not found:
        raise RuntimeError("fastchess gave no result:\n" + out[-2000:])
    games, w, l, d = (int(x) for x in found[-1])
    if games != 2 * args.pairs:
        raise RuntimeError("expected %d games, fastchess reported %d" % (2 * args.pairs, games))
    return w, l, d


def save(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def report(state):
    params = state["params"]
    print("# %d iterations, %d games (W %d L %d D %d of the plus engine)" % (
        state["k"], state["games"], state["w"], state["l"], state["d"]))
    print("# OpenBench lines")
    for p in params:
        print("%s, int, %d, %d, %d, %g, %g" % (p["name"], round(p["value"]), p["min"], p["max"], p["c_end"], p["r_end"]))
    print("# setoption commands")
    for p in params:
        print("setoption name %s value %d" % (p["name"], round(p["value"])))
    print("# changes (start -> tuned, in steps of c_end)")
    for p in sorted(params, key=lambda p: -abs(p["value"] - p["start"]) / p["c_end"]):
        if round(p["value"]) != round(p["start"]):
            print("%-24s %6d -> %6d  (%+.1f c_end)" % (p["name"], round(p["start"]), round(p["value"]),
                                                     (p["value"] - p["start"]) / p["c_end"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--net", default="", help="EvalFile for both engines")
    ap.add_argument("--book", default="UHO_Lichess_4852_v1.epd")
    ap.add_argument("--fastchess", default="fastchess")
    ap.add_argument("--group", default="", help="engine `spsa <group>` listing (pruning, lmr, history, ...)")
    ap.add_argument("--params", default="", help="file with OpenBench lines instead of --group")
    ap.add_argument("--fixed", default="", help='"name=value ..." set on both engines (not tuned)')
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--pairs", type=int, default=8, help="game pairs per iteration")
    ap.add_argument("--concurrency", type=int, default=max(1, (os.cpu_count() or 2) // 2 - 1))
    ap.add_argument("--tc", default="8+0.08")
    ap.add_argument("--nodes", type=int, default=0,
                    help="fixed nodes per move instead of --tc (a 60+1 clock stays as a safety net): "
                         "no clock noise and several times the games per hour; tunes for strength "
                         "per node, so confirm the result with a clock-based SPRT")
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--state", default="spsa_state.json")
    ap.add_argument("--report", action="store_true", help="print the state's values and exit")
    args = ap.parse_args()

    if os.path.exists(args.state):
        with open(args.state) as f:
            state = json.load(f)
        print("resuming %s at iteration %d of %d" % (args.state, state["k"], state["n"]))
    else:
        if args.report:
            sys.exit("no state file %s" % args.state)
        if args.params:
            with open(args.params) as f:
                params = read_listing(f.read().splitlines())
        elif args.group:
            params = engine_listing(args.engine, args.group)
        else:
            sys.exit("give --group or --params")
        state = {"n": args.iterations, "k": 0, "games": 0, "w": 0, "l": 0, "d": 0, "seed": args.seed, "params": params}
        save(args.state, state)
    if args.report:
        report(state)
        return
    for path in (args.engine, args.book) + ((args.net,) if args.net else ()):
        if not os.path.exists(path):
            sys.exit("not found: " + path)
    args.engine, args.book = os.path.abspath(args.engine), os.path.abspath(args.book)
    if args.net:
        args.net = os.path.abspath(args.net)
    if shutil.which(args.fastchess) is None and not os.path.exists(args.fastchess):
        sys.exit("fastchess not found: " + args.fastchess)
    if os.path.exists(args.fastchess):
        args.fastchess = os.path.abspath(args.fastchess)

    rng = random.Random(state["seed"] * 1_000_003 + state["k"])
    workdir = tempfile.mkdtemp(prefix="spsa_")
    print("tuning %d parameters, %d iterations of %d pairs at %s, concurrency %d%s" % (
        len(state["params"]), state["n"], args.pairs,
        ("%d nodes per move" % args.nodes) if args.nodes > 0 else args.tc, args.concurrency,
        (", fixed " + args.fixed) if args.fixed else ""))
    t0 = time.time()
    try:
        while state["k"] < state["n"]:
            k = state["k"]
            plus, minus, flips, cks = {}, {}, [], []
            for p in state["params"]:
                ck, _ = gains(p, k, state["n"])
                flip = rng.choice((-1, 1))
                plus[p["name"]] = clamp(p, p["value"] + ck * flip)
                minus[p["name"]] = clamp(p, p["value"] - ck * flip)
                flips.append(flip)
                cks.append(ck)
            w, l, d = play(args, plus, minus, state["seed"] * 100_003 + k, workdir)
            result = w - l
            for p, flip, ck in zip(state["params"], flips, cks):
                _, ak = gains(p, k, state["n"])
                p["value"] = clamp(p, p["value"] + ak / ck * result * flip)
            state["k"] += 1
            state["games"] += w + l + d
            state["w"] += w
            state["l"] += l
            state["d"] += d
            save(args.state, state)
            if state["k"] % 10 == 0 or state["k"] == state["n"]:
                rate = state["games"] / max(1.0, time.time() - t0) * 3600
                moved = sorted(state["params"], key=lambda p: -abs(p["value"] - p["start"]) / p["c_end"])[:4]
                print("iter %d/%d, %d games (%.0f/h this run) | most moved: %s" % (
                    state["k"], state["n"], state["games"], rate,
                    ", ".join("%s %.1f->%.1f" % (p["name"], p["start"], p["value"]) for p in moved)), flush=True)
    except KeyboardInterrupt:
        print("interrupted; state saved in " + args.state)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    report(state)


if __name__ == "__main__":
    main()
