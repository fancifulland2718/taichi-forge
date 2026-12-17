import numpy as np
from taichi_forge._lib import core as _ti_core

import taichi_forge as ti

import ctypes


def cook_image_to_bytes(img):
    """
    Takes a NumPy array or Taichi field of any type.
    Returns a NumPy array of uint8.
    This is used by ti.tools.imwrite.
    """
    if not isinstance(img, np.ndarray):
        img = img.to_numpy()

    if img.dtype in [np.uint16, np.uint32, np.uint64]:
        # 255 divides 2**bits - 1 for each supported width. Divide first
        # to get floor(value * 255 / max) without overflowing even uint64.
        img = (img // (np.iinfo(img.dtype).max // 255)).astype(np.uint8)
    elif img.dtype in [np.float16, np.float32, np.float64]:
        if img.dtype == np.float16:
            img = img.astype(np.float32)
        img = (np.clip(img, 0, 1) * 255.0).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise ValueError(f"Data type {img.dtype} not supported in ti.tools.imwrite")

    assert len(img.shape) in [2, 3], "Image must be either RGB/RGBA or greyscale"

    if len(img.shape) == 2:
        img = img.reshape(*img.shape, 1)

    assert img.shape[2] in [1, 3, 4], "Image must be either RGB/RGBA or greyscale"

    return img.swapaxes(0, 1)[::-1, :]


def imresize(img, w, h=None):
    """Resize an image to a specific size.

    Args:
        img (Union[ti.field, np.ndarray]): A field of of array with shape `(width, height, ...)`
        w (int): The output width after resize.
        h (int, optional): The output height after resize, will be the same as width if not set. Default to `None`.

    Returns:
        np.ndarray: An output image after resize input.
    """
    if not isinstance(img, np.ndarray):
        img = img.to_numpy()
    if h is None:
        h = w
    if (w, h) == img.shape[:2]:
        return img
    assert isinstance(w, int) and isinstance(h, int) and w > 1 and h > 1
    u, v = (img.shape[0]) / (w), (img.shape[1]) / (h)
    x = np.clip(np.arange(w) * u, 0, img.shape[0] - 1).astype(np.int32)
    y = np.clip(np.arange(h) * v, 0, img.shape[1] - 1).astype(np.int32)
    return img[tuple(np.meshgrid(x, y))].swapaxes(0, 1)


def imwrite(img, filename):
    """Save a field or NumPy array as an 8-bit image.

    Args:
        img (Union[ti.field, np.ndarray]): Grayscale, RGB or RGBA data with
            width first and height second. Unsigned 8/16/32/64-bit channels
            map to floor(value * 255 / dtype_max). Floating-point channels
            are clipped to [0, 1], scaled by 255 and truncated. Half precision
            is promoted to f32 before scaling.
        filename (str): The filename to save to.
    """
    img = cook_image_to_bytes(img)
    img = np.ascontiguousarray(img)
    ptr = img.ctypes.data
    resy, resx, comp = img.shape
    _ti_core.imwrite(filename, ptr, resx, resy, comp)


def imread(filename, channels=0):
    """Load image from a specific file.

    Args:
        filename (str): An image filename to load from.
        channels (int, optional): The channels hint of input image, Default to 0.

    Returns:
        np.ndarray : An output image loaded from given filename.
    """
    ptr, resx, resy, comp = _ti_core.imread(filename, channels)
    img = np.copy(np.ctypeslib.as_array((ctypes.c_uint8 * resx * resy * comp).from_address(ptr))).reshape(
        resy, resx, comp
    )
    _ti_core.imfree(ptr)
    return img.swapaxes(0, 1)[:, ::-1, :]


def imshow(img, title="imshow"):
    """Display a taichi_forge.field or a numpy.ndarray in a Taichi GUI window or an interactive Ipython notebook.
    For an interactive Ipython environment, the image will be shown in the notebook.

    Args:
        img (Union[ti.field, np.ndarray]): A field of of array with shape `(width, height)` or `(height, width, 3)` or `(height, width, 4)`.
        title (str, optional): The title of GUI window. Default to `imshow`.
    """
    try:  # check if we are in Ipython environment
        get_ipython()
    except:
        if not isinstance(img, np.ndarray):
            img = img.to_numpy()
            assert len(img.shape) in [
                2,
                3,
            ], "Image must be either RGB/RGBA or greyscale"

        with ti.GUI(title, res=img.shape[:2]) as gui:
            img = gui.cook_image(img)
            while gui.running:
                if gui.get_event(ti.GUI.ESCAPE):
                    gui.running = False

                gui.set_image(img)
                gui.show()
    else:
        import IPython.display  # pylint: disable=C0415
        import PIL.Image  # pylint: disable=C0415

        img = cook_image_to_bytes(img)
        IPython.display.display(PIL.Image.fromarray(img))


__all__ = ["imread", "imresize", "imshow", "imwrite"]
