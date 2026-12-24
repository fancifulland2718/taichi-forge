import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

from taichi_forge.tools._executables import executable

from taichi_forge._lib.utils import get_os_name
from taichi_forge.tools.image import imwrite

FRAME_FN_TEMPLATE = "%06d.png"
FRAME_DIR = "frames"

# Write the frames to the disk and then make videos (mp4 or gif) if necessary


def _run(*args):
    subprocess.run([get_ffmpeg_path(), "-nostdin", *args], shell=False, check=True)


def _filter(input_fn, output_fn, expression):
    _run("-i", os.path.abspath(input_fn), "-vf", expression, os.path.abspath(output_fn))


def scale_video(input_fn, output_fn, ratiow, ratioh):
    _filter(input_fn, output_fn, f"scale=iw*{ratiow:.4f}:ih*{ratioh:.4f}")


def crop_video(input_fn, output_fn, x_begin, x_end, y_begin, y_end):
    _filter(input_fn, output_fn, f"crop=iw*{x_end-x_begin:.4f}:ih*{y_end-y_begin:.4f}:"
                                 f"iw*{x_begin:.4f}:ih*{1-y_end:.4f}")


def accelerate_video(input_fn, output_fn, speed):
    _filter(input_fn, output_fn, f"setpts={1 / speed:.4f}*PTS")


def get_ffmpeg_path():
    return executable("ffmpeg")


def mp4_to_gif(input_fn, output_fn, framerate):
    with TemporaryDirectory() as directory:
        palette = os.path.join(directory, "palette.png")
        source = os.path.abspath(input_fn)
        filters = ("palettegen" if get_os_name() == "win" else
                   f"fps={float(framerate):g},scale=320:640:flags=lanczos,palettegen")
        _run("-loglevel", "error", "-i", source, "-vf", filters, "-y", palette)
        _run("-loglevel", "error", "-i", source, "-i", palette, "-lavfi", "paletteuse",
             "-y", os.path.abspath(output_fn))


class VideoManager:
    """Utility class for exporting results to `mp4` and `gif` formats.
    This class relies on `ffmpeg`.

    Args:
        output_dir (str): directory to save the frames.
        video_filename (str): filename for the video. default filename is video.mp4.
        width, height (int): resolution of the video.
        post_processor (object): any object that implements the `process(img)`
            method, which accepts an image as a `numpy.ndarray` and returns
            the process image.
        framerate (int): frame rate of the video.
        automatic_build (bool): automatically generate the resulting video or not.

    Example::

        >>> video_manager = ti.tools.VideoManager(output_dir="./output", framerate=24, automatic_build=False)
        >>> for i in range(50):
        >>>     render()
        >>>     img = pixels.to_numpy()
        >>>     video_manager.write_frame(img)
        >>>
        >>> video_manager.make_video(gif=True, mp4=True)

    Returns:
        An instance of :class:`taichi_forge.tools.VideoManager` class.
    """

    def __init__(
        self,
        output_dir,
        video_filename=None,
        width=None,
        height=None,
        post_processor=None,
        framerate=24,
        automatic_build=True,
    ):
        assert (width is None) == (height is None)
        self.width = width
        self.height = height
        self.directory = output_dir
        self.frame_directory = os.path.join(self.directory, FRAME_DIR)
        os.makedirs(self.frame_directory, exist_ok=True)
        self.video_filename = video_filename
        self.next_video_checkpoint = 4
        self.framerate = framerate
        self.post_processor = post_processor
        self.frame_counter = 0
        self.frame_fns = []
        self.automatic_build = automatic_build

    def get_output_filename(self, suffix):
        if not self.video_filename:
            return os.path.join(self.directory, "video" + suffix)
        filename, extension = os.path.splitext(self.video_filename)
        if extension is not None:
            print(f"Warning: file extension {extension} will be disregarded!")
        return os.path.join(self.directory, filename + suffix)

    def write_frame(self, img):
        """Write an `numpy.ndarray` `img` to an image file.

        The filename will be automatically determined by this manager
        and the frame counter.
        """
        if img.shape[0] % 2 != 0:
            print("Warning: height is not divisible by 2! Dropping last row")
            img = img[:-1]
        if img.shape[1] % 2 != 0:
            print("Warning: width is not divisible by 2! Dropping last column")
            img = img[:, :-1]
        if self.post_processor:
            img = self.post_processor.process(img)
        if self.width is None:
            self.width = img.shape[0]
            self.height = img.shape[1]
        assert os.path.exists(self.directory)
        fn = FRAME_FN_TEMPLATE % self.frame_counter
        self.frame_fns.append(fn)
        imwrite(img, os.path.join(self.frame_directory, fn))
        self.frame_counter += 1
        if self.frame_counter % self.next_video_checkpoint == 0:
            if self.automatic_build:
                self.make_video()
                self.next_video_checkpoint *= 2

    def get_frame_directory(self):
        """Returns path to the directory where the image files are located in."""
        return self.frame_directory

    def write_frames(self, images):
        """Write a list of `numpy.ndarray` `images` to image files."""
        for img in images:
            self.write_frame(img)

    def clean_frames(self):
        """Delete all previous image files in the saved directory."""
        for fn in os.listdir(self.frame_directory):
            if fn.endswith(".png") and fn in self.frame_fns:
                os.remove(os.path.join(self.frame_directory, fn))

    def make_video(self, mp4=True, gif=True):
        """Convert the image files to a `mp4` or `gif` animation."""
        if not (mp4 or gif):
            return
        inputs = os.path.join(self.frame_directory, FRAME_FN_TEMPLATE)
        with TemporaryDirectory() as directory:
            fn = self.get_output_filename(".mp4") if mp4 else os.path.join(directory, "video.mp4")
            make_video(inputs, self.width, self.height, self.framerate, 1, fn)
            if gif:
                mp4_to_gif(fn, self.get_output_filename(".gif"), self.framerate)


def interpolate_frames(frame_dir, mul=4):
    # TODO: remove dependency on cv2 here
    import cv2  # pylint: disable=C0415

    files = os.listdir(frame_dir)
    images = []
    images_interpolated = []
    for f in sorted(files):
        if f.endswith("png"):
            images.append(cv2.imread(f) / 255.0)  # pylint: disable=E1101

    for i in range(len(images) - 1):
        images_interpolated.append(images[i])
        for j in range(mul - 1):
            alpha = 1 - j / mul
            images_interpolated.append(images[i] * alpha + images[i + 1] * (1 - alpha))

    images_interpolated.append(images[-1])

    os.makedirs("interpolated", exist_ok=True)
    for i, img in enumerate(images_interpolated):
        cv2.imwrite(f"interpolated/{i:05d}.png", img * 255.0)  # pylint: disable=E1101


def ffmpeg_common_args(frame_rate, input_fn, width, height, crf, output_path):
    return [
        get_ffmpeg_path(), "-nostdin", "-y", "-loglevel", "error", "-framerate", str(frame_rate),
        "-i", os.path.abspath(input_fn), "-s:v", f"{width}x{height}", "-c:v", "libx264",
        "-profile:v", "high", "-crf", str(crf), "-pix_fmt", "yuv420p", os.path.abspath(output_path),
    ]


def make_video(input_files, width=0, height=0, frame_rate=24, crf=20, output_path="video.mp4"):
    """Convert a list of image files to a `gif` or `mp4` animation.

    Args:
        input_files (list[str]): the list of image file names.
        width (int): output video width.
        height (int): output video height.
        frame_rate (int): framerate of the output video.
        crf (int): quality of the output video, the lower the better quality,
            but also larger file size.
        output_path (str): path to the output video.
    """
    if isinstance(input_files, list):
        from PIL import Image  # pylint: disable=C0415

        with Image.open(input_files[0]) as img:
            width, height = img.size
        with TemporaryDirectory() as tmp_dir:
            for i, inp in enumerate(input_files):
                shutil.copyfile(inp, os.path.join(tmp_dir, FRAME_FN_TEMPLATE % i))
            make_video(os.path.join(tmp_dir, FRAME_FN_TEMPLATE), width - width % 2,
                       height - height % 2, frame_rate, crf, output_path)
    elif isinstance(input_files, str):
        if not width or not height:
            raise ValueError("Video dimensions must be nonzero")
        command = ffmpeg_common_args(frame_rate, input_files, width, height, crf, output_path)
        subprocess.run(command, shell=False, check=True)
    else:
        assert (
            False
        ), f'input_files should be list (of files) or str (of file template, e.g., "%04d.png") instead of {type(input_files)}'


__all__ = ["VideoManager"]
