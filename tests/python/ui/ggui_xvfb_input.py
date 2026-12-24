"""Exercise native input on an isolated Xvfb display with its default XKB map."""
import subprocess
import time

import taichi_forge as ti


def run():
    def send(*args):
        return subprocess.check_output(["xdotool", *args], text=True, timeout=5).strip()

    first = ti.ui.Window("ForgeInputFirst", (320, 240), pos=(20, 15))
    second = ti.ui.Window("ForgeInputSecond", (300, 220), pos=(410, 35))
    try:
        first.get_gui().text("Input")
        first.show()
        second.show()
        a = send("search", "--name", "^ForgeInputFirst$")
        b = send("search", "--name", "^ForgeInputSecond$")
        send("windowfocus", "--sync", a)
        send("mousemove", "80", "80")
        first.get_events()
        send("keydown", "62")  # Right Shift on Xvfb's default keyboard.
        send("keydown", "a")
        second.poll_events()
        assert first.is_pressed("RightShift") and not first.is_pressed("LeftShift")
        assert first.is_pressed("A") and not second.is_pressed("a")
        shift, letter = first.get_events(poll=False)
        assert shift.key == ti.ui.SHIFT and letter.key == "a"
        assert letter.modifiers & ti.ui.MOD_SHIFT
        assert first.is_pressed(f"Scan{letter.scancode}")
        send("keyup", "a", "62")
        first.get_events()
        assert not first.is_pressed(ti.ui.SHIFT, "A")
        # One present pumps the whole batch. A Shift-click and two taps
        # must survive even when every key is up by the next frame.
        send("keydown", "62")
        send("mousedown", "1")
        send("mouseup", "1")
        send("keyup", "62")
        send("key", "space", "space")
        first.show()
        assert not first.is_pressed(ti.ui.SHIFT, ti.ui.LMB, ti.ui.SPACE)
        presses = [e for e in first.get_events(poll=False) if e.type == ti.ui.PRESS]
        assert [e.key for e in presses] == [ti.ui.SHIFT, ti.ui.LMB, ti.ui.SPACE, ti.ui.SPACE]
        assert presses[1].device == "mouse" and presses[1].modifiers & ti.ui.MOD_SHIFT
        assert not first.get_events(poll=False)
        send("mousedown", "8")
        button, = first.get_events()
        assert button.device == "mouse" and button.key == "Mouse4"
        assert first.is_pressed(button.key) and not second.is_pressed(button.key)
        send("mouseup", "8")
        first.get_events()
        # This X11 media key has no GLFW token. Never index held keys by -1.
        send("keydown", "XF86AudioRaiseVolume")
        unknown, = first.get_events()
        assert unknown.code == -1 and unknown.key == f"Scan{unknown.scancode}"
        assert first.is_pressed(unknown.key)
        send("windowfocus", "--sync", b)
        second.poll_events()
        assert not first.is_pressed(unknown.key)
        send("keyup", "XF86AudioRaiseVolume")
        send("windowfocus", "--sync", a)
        first.get_events()
        first.set_input_events(text=True, repeat=True)
        send("keydown", "z")
        time.sleep(1.0)
        send("keyup", "z")
        assert first.get_event(ti.ui.TEXT) and first.event.text == "z"
        assert first.get_event(ti.ui.REPEAT, poll=False)
        assert first.event.key == "z"
        assert len(first.get_events(ti.ui.PRESS, poll=False)) == 1
        assert not second.get_events(ti.ui.TEXT)
    finally:
        second.destroy()
        first.destroy()


if __name__ == "__main__":
    # Probe and tear down a headless session first. The next Vulkan device
    # must retain its own display connection through both real swapchains.
    ti.init(arch=ti.vulkan, enable_fallback=False)
    try:
        ti.ui.Window("Probe", (64, 64), show_window=False).destroy()
    finally:
        ti.reset()
    ti.init(arch=ti.vulkan, enable_fallback=False)
    try:
        run()
    finally:
        ti.reset()
