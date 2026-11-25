"""Deployment resources shared by online workers and offline tools.

Launch/configuration stay under Entrance. No evaluation module is imported here.
"""

from common.paths import ROOT

# Keep production weights independent of disposable run directories. The bundle
# also contains the historical fixed-Z map used only by offline regression tools.
FROZEN = ROOT / "weights/planner/costnav_mppi"
CONTROLLER_SOURCE = ROOT / "planner/mppi_planner/mppi_opt/controller.py"
