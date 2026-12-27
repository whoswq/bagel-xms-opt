# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the spin-adapted MR-CISD +Q solver with the standard memory-saving options."""

from .offload import main

if __name__ == "__main__":
    main(optimized=True)
