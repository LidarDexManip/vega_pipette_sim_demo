"""Run the two-rack tube policy live: the tube moves from a pocket of one rack to a pocket of the other (both racks
placed at random on the table, in two colours). The runner is vega_pipette.pick_place with the two-rack task; its
options are the same.

  python -m vega_pipette.two_racks --gui --realtime                    # simulator window + live dashboard
  python -m vega_pipette.two_racks --record-video                      # headless, one mp4 per camera
"""
from .pick_place import main

if __name__ == "__main__":
    main("two-racks")
