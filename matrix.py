"""Run an auditable inference experiment matrix and export comparable CSV."""
import argparse
import csv
import hashlib
import itertools
import json
import pathlib
import subprocess
import sys
import time

METRICS = (
    "requests", "successful", "elapsed_s", "requests_per_s", "ttft_p50_s",
    "ttft_p95_s", "latency_p50_s", "latency_p95_s", "aggregate_output_tokens_per_s",
)

def positive_list(value):
    try:
        values = [int(x) for x in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("Use comma-separated positive integers")
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError("Use comma-separated positive integers")
    return list(dict.fromkeys(values))

def cases(concurrency, tokens, repetitions):
    return [{"concurrency": c, "max_tokens": t, "repeat": r}
            for c,t,r in itertools.product(concurrency, tokens, range(1,repetitions+1))]

def write_csv(rows, path):
    fields = ("precision", "model", "revision", "gpu", "rocm", "engine",
              "concurrency", "max_tokens", "repeat", "exit_code") + METRICS
    with path.open("w", newline="", encoding="utf-8") as file:
        writer=csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="Model checkpoint revision")
    parser.add_argument("--precision", choices=("bf16","fp16","int4","int8","other"), required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--rocm", required=True)
    parser.add_argument("--engine", required=True, help="Engine version or image digest")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--concurrency", type=positive_list, default=[1,2,4,8])
    parser.add_argument("--output-tokens", type=positive_list, default=[128,512])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Only print the plan; no requests or files")
    args = parser.parse_args()
    if args.repetitions < 1 or args.requests < 1 or args.warmup < 0 or args.timeout <= 0:
        parser.error("Invalid repetition, request count, warmup or timeout")
    plan = cases(args.concurrency, args.output_tokens, args.repetitions)
    entry = pathlib.Path(__file__).with_name("benchmark.py")
    metadata = {k:getattr(args,k) for k in ("precision","model","revision","gpu","rocm","engine","requests","warmup")}
    manifest = {"schema":"rocm-matrix/v1", "metadata":metadata, "cases":plan,
                "benchmark_sha256":hashlib.sha256(entry.read_bytes()).hexdigest()}
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    # Never overwrite existing experiment results.
    try:
        args.run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("Run directory already exists; choose a fresh path")
    manifest["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    (args.run_dir/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    rows=[]
    for case in plan:
        name="c{concurrency}-t{max_tokens}-r{repeat}".format(**case)
        dest=args.run_dir/(name+".json")
        command=[sys.executable,str(entry),"--base-url",args.base_url,"--model",args.model,
                 "--requests",str(args.requests),"--concurrency",str(case["concurrency"]),
                 "--max-tokens",str(case["max_tokens"]),"--warmup",str(args.warmup),
                 "--timeout",str(args.timeout),"--output",str(dest)]
        # Child uses OPENAI_API_KEY from the environment, never printed in reports.
        proc=subprocess.run(command,capture_output=True,text=True)
        row=metadata | case | {"exit_code":proc.returncode}
        if dest.exists():
            row.update(json.loads(dest.read_text(encoding="utf-8"))["summary"])
        rows.append(row)
        write_csv(rows,args.run_dir/"summary.csv")  # incremental evidence, including failures
        print(f"{name}: {'OK' if proc.returncode==0 else 'FAILED'}",flush=True)
    return 0 if all(row["exit_code"]==0 for row in rows) else 1

if __name__=="__main__":
    raise SystemExit(main())
