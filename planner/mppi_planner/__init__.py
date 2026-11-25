"""CostNav-MPPI local planner with lazy public optimizer imports."""

__all__ = ["CostMPPI", "Options"]


def __getattr__(name):
    # ROS Python imports this package before starting the separate Torch worker.
    if name in __all__:
        from .mppi_opt.controller import CostMPPI, Options

        return {"CostMPPI": CostMPPI, "Options": Options}[name]
    raise AttributeError(name)
