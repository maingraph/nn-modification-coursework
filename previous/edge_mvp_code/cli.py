import os
import click
import subprocess

@click.group()
def cli():
    pass

@cli.command()
@click.option("--out", required=True)
@click.option("--epochs", default=1, type=int)
@click.option("--limit-train", default=20000, type=int)
@click.option("--limit-val", default=5000, type=int)
def train(out, epochs, limit_train, limit_val):
    cmd = [
        "python", "-m", "edge_mvp.train",
        "--out", out,
        "--epochs", str(epochs),
        "--limit-train", str(limit_train),
        "--limit-val", str(limit_val),
    ]
    click.echo(" ".join(cmd))
    subprocess.check_call(cmd)

@cli.command()
@click.option("--in-path", required=True)
@click.option("--out-path", required=True)
@click.option("--sparsity", default=0.5, type=float, help="Target sparsity (0.0-1.0)")
@click.option("--epochs", default=1, type=int, help="Fine-tuning epochs")
@click.option("--limit-train", default=10000, type=int)
@click.option("--limit-val", default=2000, type=int)
def prune(in_path, out_path, sparsity, epochs, limit_train, limit_val):
    """Apply weight pruning to a Keras model."""
    cmd = [
        "python", "-m", "edge_mvp.prune",
        "--in", in_path,
        "--out", out_path,
        "--sparsity", str(sparsity),
        "--epochs", str(epochs),
        "--limit-train", str(limit_train),
        "--limit-val", str(limit_val),
    ]
    click.echo(" ".join(cmd))
    subprocess.check_call(cmd)

@cli.command()
@click.option("--in-path", required=True)
@click.option("--out-path", required=True)
@click.option("--mode", type=click.Choice(["fp32", "dynamic", "fp16", "int8"]), required=True)
@click.option("--rep-samples", default=200, type=int)
def export(in_path, out_path, mode, rep_samples):
    cmd = [
        "python", "-m", "edge_mvp.export_tflite",
        "--in", in_path,
        "--out", out_path,
        "--mode", mode,
        "--rep-samples", str(rep_samples),
    ]
    click.echo(" ".join(cmd))
    subprocess.check_call(cmd)

@cli.command()
@click.option("--models", multiple=True, required=True)
@click.option("--out", required=True)
@click.option("--json", required=True)
@click.option("--warmup", default=30, type=int)
@click.option("--runs", default=300, type=int)
@click.option("--threads", default=1, type=int)
def benchmark(models, out, json, warmup, runs, threads):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    cmd = [
        "python", "-m", "edge_mvp.benchmark",
        "--out", out,
        "--json", json,
        "--warmup", str(warmup),
        "--runs", str(runs),
        "--threads", str(threads),
    ] + ["--models"] + list(models)
    click.echo(" ".join(cmd))
    subprocess.check_call(cmd)

@cli.command()
@click.option("--csv", required=True)
@click.option("--outdir", required=True)
@click.option("--html", default="report.html", help="HTML report filename")
def report(csv, outdir, html):
    cmd = [
        "python", "-m", "edge_mvp.report", 
        "--csv", csv, 
        "--outdir", outdir,
        "--html", html
    ]
    click.echo(" ".join(cmd))
    subprocess.check_call(cmd)

if __name__ == "__main__":
    cli()
