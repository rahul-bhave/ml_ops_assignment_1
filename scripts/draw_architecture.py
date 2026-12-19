"""Draws docs/architecture.png.  Run from the project root: python scripts/draw_architecture.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(13, 7.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 7.2); ax.axis("off")
def box(x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=color, ec="#333", lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
def group(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc="none", ec="#888", lw=1, ls="--"))
    ax.text(x + 0.12, y + h - 0.22, title, fontsize=10, weight="bold", color="#444")
def arrow(a, b, label="", rad=0.0, dy=0.12):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=1.2, color="#333", connectionstyle=f"arc3,rad={rad}"))
    if label: ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, label, ha="center", fontsize=8, color="#333")
B, G, O, P, Y = "#dbe9f6", "#dcefdc", "#fde6cf", "#ece0f3", "#fff5c2"
group(0.2, 4.0, 8.0, 3.0, "Development / training (local or CI runner)")
box(0.4, 5.0, 1.5, 0.9, "UCI Heart\nDisease data\n(download script)", Y)
box(2.2, 5.0, 1.5, 0.9, "Cleaning +\nEDA\n(src.data, src.eda)", B)
box(4.0, 5.0, 1.8, 0.9, "sklearn Pipeline\nGridSearchCV x 3\n(src.train)", B)
box(6.2, 5.9, 1.8, 0.8, "MLflow tracking\n+ model registry", P)
box(6.2, 4.3, 1.8, 0.9, "model.joblib\n+ metadata.json", G)
arrow((1.9, 5.45), (2.2, 5.45)); arrow((3.7, 5.45), (4.0, 5.45))
arrow((5.8, 5.6), (6.2, 6.2)); ax.text(5.0, 6.25, "params, metrics, plots", ha="center", fontsize=8, color="#333"); arrow((5.8, 5.3), (6.2, 4.85))
group(8.6, 4.0, 4.2, 3.0, "GitHub Actions CI/CD")
box(8.8, 5.9, 1.8, 0.7, "1  ruff + pytest", O); box(10.8, 5.9, 1.8, 0.7, "2  train + artifacts", O)
box(8.8, 4.6, 1.8, 0.9, "3  docker build\n+ smoke test\n(+ push to GHCR)", O); box(10.8, 4.6, 1.8, 0.9, "4  deploy to\nMinikube + verify", O)
arrow((10.6, 6.25), (10.8, 6.25)); arrow((11.7, 5.9), (9.9, 5.5), rad=0.0); arrow((10.6, 5.05), (10.8, 5.05))
group(0.2, 0.3, 12.6, 3.3, "Minikube cluster  (namespace heart-mlops)")
box(0.5, 1.4, 1.5, 0.9, "Client\ncurl / Swagger", Y)
box(2.5, 2.2, 1.9, 0.8, "Ingress (NGINX)\nheart.local", B); box(2.5, 0.8, 1.9, 0.8, "Service\nLoadBalancer :8080", B)
box(5.2, 1.2, 2.6, 1.4, "Deployment heart-api x 2\nFastAPI in Docker\n/predict  /health  /metrics\nJSON request logs", G)
box(8.7, 2.2, 1.8, 0.8, "Prometheus\n(pod discovery)", P); box(10.9, 2.2, 1.7, 0.8, "Grafana\ndashboard", P)
box(8.7, 0.8, 1.8, 0.8, "kubectl logs\n(stdout JSON)", P)
arrow((2.0, 2.0), (2.5, 2.5)); arrow((2.0, 1.7), (2.5, 1.25)); arrow((4.4, 2.5), (5.2, 2.1)); arrow((4.4, 1.2), (5.2, 1.7))
arrow((8.7, 2.5), (7.8, 2.2), "scrape", dy=0.2); arrow((10.5, 2.6), (10.9, 2.6)); arrow((7.8, 1.5), (8.7, 1.2))
arrow((7.1, 4.3), (6.6, 2.6)); ax.text(5.9, 3.75, "baked into image", ha="center", fontsize=8, color="#333"); arrow((11.7, 4.6), (7.3, 2.6), rad=-0.05); ax.text(10.9, 3.75, "kubectl apply -k k8s/", ha="center", fontsize=8, color="#333")
fig.tight_layout(); fig.savefig("docs/architecture.png", dpi=160, bbox_inches="tight")
