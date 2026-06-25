"""
plot_loss.py
============
Plot training loss curves from a loss_history_*.json file produced by train.py.

Usage:
    python network/plot_loss.py processed/loss_history_unet_attn.json
    python network/plot_loss.py processed/loss_history_unet_attn.json --out loss.png
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Plot training loss curves")
    parser.add_argument("history",
                        help="Path to loss_history_<model>.json written by train.py")
    parser.add_argument("--out", default=None,
                        help="Save to file instead of opening browser "
                             "(e.g. loss.png — requires plotly-kaleido or matplotlib)")
    args = parser.parse_args()

    with open(args.history) as f:
        history = json.load(f)

    epochs  = [h["epoch"]   for h in history]
    loss    = [h["loss"]    for h in history]
    # "data" = training loss (MSE or Huber); old files used "mse" key
    data       = [h.get("data", h.get("mse", 0)) for h in history]
    data_label = "data"
    smooth  = [h["smooth"]  for h in history]
    val_mse = [h["val_mse"] for h in history]
    lrs     = [h["lr"]      for h in history]
    has_val = any(v is not None for v in val_mse)

    model_name = Path(args.history).stem.replace("loss_history_", "")

    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            subplot_titles=["Loss", "Learning Rate"],
            vertical_spacing=0.12,
            row_heights=[0.75, 0.25],
        )

        fig.add_trace(go.Scatter(x=epochs, y=loss,   name="total",
                                 line=dict(color="#4C72B0")), row=1, col=1)
        fig.add_trace(go.Scatter(x=epochs, y=data,   name=data_label,
                                 line=dict(color="#DD8452")), row=1, col=1)
        fig.add_trace(go.Scatter(x=epochs, y=smooth, name="smooth",
                                 line=dict(color="#55A868", dash="dot")), row=1, col=1)
        if has_val:
            val_y = [v if v is not None else None for v in val_mse]
            fig.add_trace(go.Scatter(x=epochs, y=val_y, name="val_mse",
                                     line=dict(color="#C44E52", dash="dash")), row=1, col=1)

        fig.add_trace(go.Scatter(x=epochs, y=lrs, name="lr",
                                 line=dict(color="#8172B2"), showlegend=False), row=2, col=1)

        fig.update_yaxes(type="log", title_text="loss (log scale)", row=1, col=1)
        fig.update_yaxes(type="log", title_text="lr (log scale)",   row=2, col=1)
        fig.update_xaxes(title_text="epoch", row=2, col=1)
        fig.update_layout(
            title=f"Training curves — {model_name}",
            height=600,
            legend=dict(x=1.0, y=1.0, xanchor="right"),
        )

        if args.out:
            fig.write_image(args.out)
            print(f"Saved to {args.out}")
        else:
            fig.show()

    except ImportError:
        # Fallback: matplotlib (not in requirements, but commonly available)
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

        axes[0].semilogy(epochs, loss,   label="total",     color="#4C72B0")
        axes[0].semilogy(epochs, data,   label=data_label,  color="#DD8452")
        axes[0].semilogy(epochs, smooth, label="smooth", color="#55A868", linestyle=":")
        if has_val:
            val_y = [v if v is not None else float("nan") for v in val_mse]
            axes[0].semilogy(epochs, val_y, label="val_mse", color="#C44E52", linestyle="--")
        axes[0].set_ylabel("Loss (log scale)")
        axes[0].set_title(f"Training curves — {model_name}")
        axes[0].legend()

        axes[1].semilogy(epochs, lrs, color="#8172B2")
        axes[1].set_ylabel("Learning Rate (log scale)")
        axes[1].set_xlabel("Epoch")

        plt.tight_layout()
        if args.out:
            plt.savefig(args.out, dpi=150)
            print(f"Saved to {args.out}")
        else:
            plt.show()


if __name__ == "__main__":
    main()
