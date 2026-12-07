"""Run a script with a MuJoCo GL context made before the script imports anything.

    python swm-next/verifier/gl_first.py <script.py> [its arguments ...]

On Vista's CPU nodes MuJoCo renders through Mesa's software renderer (llvmpipe).
There datagen_v3c_sim.py segfaults when it builds its environment: the first EGL
context of the process (mujoco/egl GLContext.__init__, called from make_env) is
made after the simulator's imports. With one context made and freed before those
imports, the simulator runs (diagnostic job 1198990, 2026-12-06: plain start
= segfault, this launcher = episode written). The script itself runs unchanged:
same arguments, its own folder first on sys.path, __name__ == "__main__".

Not reproducible on Vista's login node: its 8 GB virtual-memory cap fails the
first render by itself ("LLVM ERROR: Unable to allocate section memory!").

GL_FIRST_KEEP=1 keeps the first context alive for the whole run instead of
freeing it once it has been made current (works as well, but the context's
destructor raises an EGLError at interpreter exit).
"""
import os
import runpy
import sys

import mujoco

_ctx = mujoco.GLContext(64, 64)
_ctx.make_current()
if os.environ.get("GL_FIRST_KEEP") != "1":
    _ctx.free()
    _ctx = None

script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
