"""
Action-chunked behaviour-cloning policy.

The network maps one observation to the NEXT k joint increments (an 'action
chunk'). At run time the chunk is executed open-loop and the policy is queried
again every k steps. Chunking reduces compounding error and jitter, the idea
behind ACT and many VLA action heads.

Two interchangeable MLP back-ends with the same architecture:
PyTorch (used when installed) and a pure-NumPy fallback.
"""
import numpy as np

from ..kinematics import forward_kinematics
from .env import with_tool

OBS_DIM = 16  # q(7) + cube(3) + nominal TCP(3) + (cube - TCP)(3)


def featurize(obs: dict, p_tool) -> np.ndarray:
    """Turn a raw observation into the policy input vector.

    The TCP position from nominal forward kinematics is added as a feature, a
    cheap proprioceptive cue that makes the mapping much easier to learn.
    """
    tcp = forward_kinematics(obs["q"], p_tool)[:3, 3]
    return np.concatenate([obs["q"], obs["cube"], tcp, obs["cube"] - tcp])


class NumpyMLP:
    """Two-hidden-layer ReLU MLP trained with Adam and MSE, written in NumPy."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 256, seed: int = 0):
        """Initialise weights with He initialisation."""
        rng = np.random.default_rng(seed)
        sizes = [d_in, hidden, hidden, d_out]
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def _forward(self, X):
        """Run the network and keep the activations needed for backprop."""
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.maximum(z, 0) if i < len(self.W) - 1 else z)
        return acts

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return network outputs for a batch of inputs."""
        return self._forward(X)[-1]

    def fit(self, X, Y, epochs=60, batch=256, lr=1e-3, seed=0, verbose=False):
        """Train with mini-batch Adam on mean-squared error; return the loss history."""
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step, history = 0, []
        for ep in range(epochs):
            idx = rng.permutation(len(X))
            losses = []
            for s in range(0, len(X), batch):
                bi = idx[s:s + batch]
                acts = self._forward(X[bi])
                err = acts[-1] - Y[bi]
                losses.append(float(np.mean(err ** 2)))
                g = 2 * err / err.size
                gW, gb = [None] * len(self.W), [None] * len(self.b)
                for i in reversed(range(len(self.W))):
                    gW[i] = acts[i].T @ g
                    gb[i] = g.sum(0)
                    if i > 0:
                        g = (g @ self.W[i].T) * (acts[i] > 0)
                step += 1
                for j, (p, gr) in enumerate(zip(params, gW + gb)):
                    m[j] = 0.9 * m[j] + 0.1 * gr
                    v[j] = 0.999 * v[j] + 0.001 * gr ** 2
                    p -= lr * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
            history.append(float(np.mean(losses)))
            if verbose:
                print(f"    epoch {ep + 1}/{epochs} loss {history[-1]:.5f}")
        return history


class TorchMLP:
    """Same MLP in PyTorch (preferred when torch is installed)."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 256, seed: int = 0):
        """Build the torch network."""
        import torch
        torch.manual_seed(seed)
        self.torch = torch
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, d_out))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return network outputs for a batch of inputs."""
        with self.torch.no_grad():
            return self.net(self.torch.as_tensor(X, dtype=self.torch.float32)).numpy()

    def fit(self, X, Y, epochs=60, batch=256, lr=1e-3, seed=0, verbose=False):
        """Train with mini-batch Adam on mean-squared error; return the loss history."""
        t = self.torch
        Xt, Yt = t.as_tensor(X, dtype=t.float32), t.as_tensor(Y, dtype=t.float32)
        opt = t.optim.Adam(self.net.parameters(), lr=lr)
        g = t.Generator().manual_seed(seed)
        history = []
        for ep in range(epochs):
            idx, losses = t.randperm(len(Xt), generator=g), []
            for s in range(0, len(Xt), batch):
                bi = idx[s:s + batch]
                loss = t.nn.functional.mse_loss(self.net(Xt[bi]), Yt[bi])
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            history.append(float(np.mean(losses)))
            if verbose:
                print(f"    epoch {ep + 1}/{epochs} loss {history[-1]:.5f}")
        return history


def make_mlp(d_in: int, d_out: int, seed: int = 0, backend: str = "auto"):
    """Return a TorchMLP if PyTorch is available (or requested), else a NumpyMLP."""
    if backend in ("auto", "torch"):
        try:
            return TorchMLP(d_in, d_out, seed=seed)
        except ImportError:
            if backend == "torch":
                raise
    return NumpyMLP(d_in, d_out, seed=seed)


class ChunkPolicy:
    """Behaviour-cloning policy that predicts k future actions and executes them open-loop."""

    def __init__(self, nominal, k: int = 5, dq_scale: float = 0.08, seed: int = 0, backend: str = "auto"):
        """Create an untrained policy with chunk size k."""
        self.p_tool = with_tool(nominal)
        self.k, self.dq_scale = k, dq_scale
        self.net = make_mlp(OBS_DIM, 7 * k, seed, backend)
        self.mu = np.zeros(OBS_DIM)
        self.sd = np.ones(OBS_DIM)
        self.reset()

    def reset(self):
        """Forget any partially executed chunk (call at the start of an episode)."""
        self.queue = []

    def fit(self, X, Y, **kw):
        """Normalise inputs, scale targets to about [-1, 1] and train the network."""
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return self.net.fit((X - self.mu) / self.sd, Y / self.dq_scale, **kw)

    def predict_chunk(self, obs: dict) -> np.ndarray:
        """Return the predicted (k, 7) action chunk for one observation."""
        x = (featurize(obs, self.p_tool) - self.mu) / self.sd
        return self.net.predict(x[None])[0].reshape(self.k, 7) * self.dq_scale

    def __call__(self, obs: dict) -> np.ndarray:
        """Return the next action, querying the network only when the chunk is used up."""
        if not self.queue:
            self.queue = list(self.predict_chunk(obs))
        return self.queue.pop(0)


def build_chunk_dataset(episodes: list, k: int):
    """Turn recorded episodes into (features, next-k expert actions) training pairs.

    Each episode is a list of (features, expert_action) per step. Chunks that run
    past the end of an episode are padded with zero actions ('stay still').
    """
    X, Y = [], []
    for ep in episodes:
        feats = np.array([f for f, _ in ep])
        acts = np.array([a for _, a in ep])
        padded = np.vstack([acts, np.zeros((k, 7))])
        for t in range(len(ep)):
            X.append(feats[t])
            Y.append(padded[t:t + k].ravel())
    return np.array(X), np.array(Y)
