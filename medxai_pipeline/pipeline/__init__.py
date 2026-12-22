"""
Pipeline module initialization.

Uses lazy imports to avoid conflicts between original and copied modules.
"""

__all__ = [
    "compute_ecut",
    "batch_ecut", 
    "compute_gcfs",
    "run_actor_critic",
    "run_pipeline",
]


def __getattr__(name):
    """Lazy module attribute access."""
    if name == "compute_ecut":
        from .ecut import compute_ecut
        return compute_ecut
    elif name == "batch_ecut":
        from .ecut import batch_ecut
        return batch_ecut
    elif name == "run_ecut":
        # Alias for compatibility
        from .ecut import compute_ecut
        return compute_ecut
    elif name == "compute_gcfs":
        from .gcfs import full_gcfs_evaluation
        return full_gcfs_evaluation
    elif name == "run_actor_critic":
        # Use new v2 implementation
        from .actor_critic import run_actor_critic
        return run_actor_critic
    elif name == "run_pipeline":
        from .actor_critic import run_pipeline
        return run_pipeline
    elif name == "actor_critic_loop":
        # Alias for compatibility - use v2
        from .actor_critic import run_actor_critic
        return run_actor_critic
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
