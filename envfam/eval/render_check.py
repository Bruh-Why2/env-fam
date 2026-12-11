"""Can the simulators render here? Run by slurm/check.sh in the simulator environment, with the settings
slurm/eval.sh gives the simulators (CUDA_VISIBLE_DEVICES="", MUJOCO_EGL_DEVICE_ID=$EF_RENDER_DEVICE).

    python envfam/eval/render_check.py

Lists every EGL device the node offers and whether a display opens on it (vendor and version), then opens
an offscreen OpenGL context exactly as robosuite does when a LIBERO env resets, and prints the renderer
(llvmpipe = Mesa's software renderer). Exit code 1 if robosuite's context cannot be made: every rollout
would fail with "Cannot initialize a EGL device display".
"""

import os
import sys


def main() -> int:
    vendor_file = os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES")
    print(f"render settings: MUJOCO_GL={os.environ.get('MUJOCO_GL')} PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM')} "
          f"MUJOCO_EGL_DEVICE_ID={os.environ.get('MUJOCO_EGL_DEVICE_ID')} "
          f"EGL vendor file={vendor_file or 'not set: every installed driver (NVIDIA first)'}"
          f"{'' if not vendor_file or os.path.exists(vendor_file) else ' (MISSING)'}")

    from mujoco.egl import egl_ext as EGL

    devices = EGL.eglQueryDevicesEXT()
    print(f"EGL devices: {len(devices)}")
    for index, device in enumerate(devices):
        display = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, device, None)
        try:
            if display == EGL.EGL_NO_DISPLAY or not EGL.eglInitialize(display, None, None):
                raise RuntimeError(f"EGL error {hex(EGL.eglGetError())}")
            vendor = EGL.eglQueryString(display, EGL.EGL_VENDOR)
            version = EGL.eglQueryString(display, EGL.EGL_VERSION)
            print(f"  device {index}: opens: {vendor.decode()} EGL {version.decode()}")
            EGL.eglTerminate(display)
        except Exception as error:
            print(f"  device {index}: does not open ({error})")

    try:
        from robosuite.renderers.context.egl_context import EGLGLContext
        from OpenGL import GL

        context = EGLGLContext(max_width=64, max_height=64, device_id=-1)  # robosuite's default device_id
        context.make_current()
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
    except Exception as error:
        print(f"robosuite cannot render on device {os.environ.get('MUJOCO_EGL_DEVICE_ID')}: {error}")
        return 1
    print(f"render ok: robosuite renders with {renderer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
