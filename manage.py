"""One command runner for Windows, Linux and macOS.

    python manage.py <command>

Pipeline
    data        download, clean and run EDA
    train       tune, track and package the model   (--quick for a smoke run)
    test        ruff + pytest
    serve       run the API locally on :8000
    mlflow      open the MLflow UI on :5000

Container and cluster
    docker      build the image, run it, call /predict, stop it
    deploy      start Minikube if needed, build the image, load it into the cluster, apply k8s/
    smoke       call /health and /predict on the deployed API
    load        send test traffic to the deployed API   (--requests N)
    monitor     port-forward API :8080, Grafana :3000, Prometheus :9090
    status      show pods, services and ingress
    destroy     delete everything in k8s/

    all         data -> train -> test -> docker -> deploy -> smoke

Only the standard library is used here, and every tool is called the same way
on every OS; nothing depends on bash, PowerShell or make.
"""
from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
IMAGE = "heart-api:1.0.0"
NAMESPACE = "heart-mlops"
SAMPLE = ROOT / "sample_request.json"


# ------------------------------------------------------------------ helpers
def run(*cmd: str, check: bool = True) -> int:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    code = subprocess.call(list(cmd), cwd=ROOT)
    if check and code != 0:
        raise SystemExit(f"command failed with exit code {code}: {' '.join(cmd)}")
    return code


def tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        hint = "scripts/setup_windows.ps1" if sys.platform == "win32" else "scripts/setup_linux.sh"
        raise SystemExit(f"'{name}' was not found on PATH. Install it first (see {hint} and the README).")
    return path


def require_model() -> None:
    if not (ROOT / "models" / "model.joblib").exists():
        raise SystemExit("models/model.joblib is missing - run `python manage.py train` first.")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_port(port: int, timeout: float = 30) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.5)
    raise SystemExit(f"nothing is listening on 127.0.0.1:{port} after {timeout:.0f}s")


def http(method: str, url: str, body: bytes | None = None, timeout: float = 10) -> str:
    request = urllib.request.Request(url, data=body, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode()


def wait_for_http(url: str, timeout: float = 40) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            http("GET", url, timeout=3)
            return
        except Exception:  # noqa: BLE001 - keep polling until the deadline
            if time.time() > deadline:
                raise SystemExit(f"{url} did not become ready within {timeout:.0f}s") from None
            time.sleep(1)


def check_predict(base_url: str) -> None:
    print("GET  /health  ->", http("GET", f"{base_url}/health"))
    answer = json.loads(http("POST", f"{base_url}/predict", SAMPLE.read_bytes()))
    print("POST /predict ->", json.dumps(answer))
    if answer["prediction"] not in (0, 1) or not 0.5 <= answer["confidence"] <= 1:
        raise SystemExit("unexpected /predict response")
    print("OK")


@contextmanager
def port_forward(service: str, remote: int, local: int | None = None, address: str = "127.0.0.1"):
    """kubectl port-forward for the duration of the block; works without tunnel or hosts entries."""
    local = local or free_port()
    process = subprocess.Popen(
        [tool("kubectl"), "-n", NAMESPACE, "port-forward", "--address", address, f"svc/{service}", f"{local}:{remote}"],
        stdout=subprocess.DEVNULL,
    )
    try:
        wait_for_port(local)
        yield local
    finally:
        process.terminate()
        process.wait(timeout=10)


# ----------------------------------------------------------------- commands
def cmd_data(_):
    run(PY, "scripts/download_data.py")
    run(PY, "-m", "src.data")
    run(PY, "-m", "src.eda")


def cmd_train(args):
    run(PY, "-m", "src.train", *(["--quick"] if args.quick else []))


def cmd_test(_):
    run(PY, "-m", "ruff", "check", ".")
    run(PY, "-m", "pytest", "--cov")


def cmd_serve(_):
    require_model()
    run(PY, "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", check=False)


def cmd_mlflow(_):
    run(PY, "-m", "mlflow", "ui", "--backend-store-uri", "sqlite:///mlflow.db", check=False)


def cmd_docker(_):
    require_model()
    docker = tool("docker")
    run(docker, "build", "-t", IMAGE, ".")
    port = free_port()
    subprocess.call([docker, "rm", "-f", "heart-api-test"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run(docker, "run", "-d", "--name", "heart-api-test", "-p", f"{port}:8000", IMAGE)
    try:
        wait_for_http(f"http://127.0.0.1:{port}/ready")
        check_predict(f"http://127.0.0.1:{port}")
        run(docker, "logs", "--tail", "5", "heart-api-test")
    finally:
        run(docker, "rm", "-f", "heart-api-test", check=False)


def cmd_deploy(args):
    require_model()
    docker, minikube, kubectl = tool("docker"), tool("minikube"), tool("kubectl")
    if subprocess.call([minikube, "status"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
        run(minikube, "start", "--driver=docker", f"--cpus={args.cpus}", f"--memory={args.memory}")
    run(minikube, "addons", "enable", "ingress")

    # Build with Docker on the host, then copy the image into the cluster.
    # (`minikube image build` is unreliable on Windows and with the containerd runtime.)
    run(docker, "build", "-t", IMAGE, ".")
    run(minikube, "image", "load", IMAGE)

    # The Ingress object is validated by the ingress controller's webhook,
    # so the controller has to be ready before the manifests are applied.
    run(
        kubectl, "-n", "ingress-nginx", "wait", "--for=condition=ready", "pod",
        "-l", "app.kubernetes.io/component=controller", "--timeout=300s",
    )
    for attempt in range(1, 7):
        if run(kubectl, "apply", "-k", "k8s/", check=False) == 0:
            break
        print(f"apply failed (attempt {attempt}/6) - the ingress webhook may still be starting; retrying in 15s")
        time.sleep(15)
    else:
        raise SystemExit("kubectl apply -k k8s/ kept failing; see the error above")

    # Pick up a rebuilt image when the tag has not changed.
    run(kubectl, "-n", NAMESPACE, "rollout", "restart", "deployment/heart-api")
    for deployment in ("heart-api", "prometheus", "grafana"):
        run(kubectl, "-n", NAMESPACE, "rollout", "status", f"deployment/{deployment}", "--timeout=300s")
    cmd_status(args)
    print("\nDeployed. Next: `python manage.py smoke`, then `python manage.py monitor`.")


def cmd_smoke(_):
    with port_forward("heart-api", 8080) as port:
        check_predict(f"http://127.0.0.1:{port}")


def cmd_load(args):
    with port_forward("heart-api", 8080) as port:
        run(PY, "scripts/load_test.py", "--url", f"http://127.0.0.1:{port}", "--requests", str(args.requests))


def cmd_monitor(args):
    targets = [("heart-api", 8080, 8080), ("grafana", 3000, 3000), ("prometheus", 9090, 9090)]
    host = "<this-machine-ip>" if args.address == "0.0.0.0" else "127.0.0.1"
    try:
        with (
            port_forward(*targets[0], address=args.address),
            port_forward(*targets[1], address=args.address),
            port_forward(*targets[2], address=args.address),
        ):
            print(f"\nAPI docs    http://{host}:8080/docs")
            print(f"Grafana     http://{host}:3000   (admin / admin)")
            print(f"Prometheus  http://{host}:9090/targets")
            print("\nPress Ctrl+C to stop.")
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        print("\nstopped")


def cmd_status(_):
    run(tool("kubectl"), "-n", NAMESPACE, "get", "pods,svc,ingress", "-o", "wide", check=False)


def cmd_destroy(_):
    run(tool("kubectl"), "delete", "-k", "k8s/", "--ignore-not-found", check=False)


def cmd_all(args):
    for step in (cmd_data, cmd_train, cmd_test, cmd_docker, cmd_deploy, cmd_smoke):
        step(args)


COMMANDS = {
    "data": cmd_data, "train": cmd_train, "test": cmd_test, "serve": cmd_serve, "mlflow": cmd_mlflow,
    "docker": cmd_docker, "deploy": cmd_deploy, "smoke": cmd_smoke, "load": cmd_load,
    "monitor": cmd_monitor, "status": cmd_status, "destroy": cmd_destroy, "all": cmd_all,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--quick", action="store_true", help="train: tiny grids")
    parser.add_argument("--requests", type=int, default=300, help="load: number of requests")
    parser.add_argument("--cpus", default="2", help="deploy: Minikube CPUs")
    parser.add_argument("--memory", default="4096", help="deploy: Minikube memory in MB")
    parser.add_argument(
        "--address", default="127.0.0.1",
        help="monitor: bind address; use 0.0.0.0 on a remote VM to open the pages from your laptop",
    )
    arguments = parser.parse_args()
    COMMANDS[arguments.command](arguments)
