"""Use a non-interactive matplotlib backend in tests (graph figures are only saved to files)."""
import matplotlib

matplotlib.use("Agg")
